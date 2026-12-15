"""Combine the full friction runs (pod_full_run.sh, one pod per seed) into one table.

Expects ROOT/seed{s}/runs/eval_{tag}_s{s}_sub{ns}/multiobj_rollout_episode_rows.csv, tag in none_mu0, none_mu1, prox_mu1.
Metric: x_exact_h{H} = NEXUS's own position error at horizon H frames (sim units, objects ~1 across).
Prints, per substep count:
  1) mean error per model at H = 6/12/24/48, mean +- std over seeds
  2) mean error at H=48 per floor mu
  3) per-episode pairs at H=48: share of episodes where prox_mu1 beats each baseline (same seed, same episode)
Usage: python aggregate_full.py ROOT [--seeds 0,1,2] [--out results/full_summary.json]
"""
import argparse
import csv
import json
import pathlib

import numpy as np

TAGS = ("none_mu0", "none_mu1", "prox_mu1")
HS = (6, 12, 24, 48)
ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--out", default=None)
args = ap.parse_args()
seeds = [int(s) for s in args.seeds.split(",")]


def load(seed, tag, ns):
    """{episode key: row} for one eval. Key = (file, episode in file, group, repeat, k_tuple); same data on every pod."""
    p = pathlib.Path(args.root) / f"seed{seed}/runs/eval_{tag}_s{seed}_sub{ns}/multiobj_rollout_episode_rows.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    return {(r["file_index"], r["episode_index"], r["group_index"], r["repeat_index"], r["k_tuple"]): r for r in rows}


summary = {}
for ns in (8, 16):
    ev = {(s, t): load(s, t, ns) for s in seeds for t in TAGS}
    have = {k: v for k, v in ev.items() if v is not None}
    if not have:
        continue
    print(f"\n=== {ns} substeps ===  evals found: {len(have)} of {len(ev)}")
    keysets = [set(v) for v in have.values()]
    common = set.intersection(*keysets)
    print(f"episodes per eval: {sorted(set(len(k) for k in keysets))}, common to all: {len(common)}")
    S = summary[f"sub{ns}"] = {}
    # 1) overall, per seed then mean +- std over seeds
    print("model       " + "".join(f"   H={h:<10}" for h in HS))
    for t in TAGS:
        per_seed = [[np.mean([float(ev[s, t][k][f"x_exact_h{h}"]) for k in common]) for h in HS] for s in seeds if ev[s, t]]
        if not per_seed:
            continue
        m, sd = np.mean(per_seed, 0), np.std(per_seed, 0)
        S[t] = {"mean": m.tolist(), "std_over_seeds": sd.tolist(), "n_seeds": len(per_seed)}
        print(f"{t:<10}  " + "".join(f"  {a:.4f}+-{b:.4f}" for a, b in zip(m, sd)))
    # 2) H=48 by floor mu (mu rounded, float32 in the csv)
    mus = sorted({round(float(next(iter(have.values()))[k]["floor_mu"]), 2) for k in common})
    print("H=48 by mu  " + "".join(f"  mu={m:<6}" for m in mus))
    for t in TAGS:
        row = []
        for m in mus:
            ks = [k for k in common if round(float(next(iter(have.values()))[k]["floor_mu"]), 2) == m]
            vals = [np.mean([float(ev[s, t][k]["x_exact_h48"]) for k in ks]) for s in seeds if ev[s, t]]
            row.append(float(np.mean(vals)) if vals else float("nan"))
        S.setdefault(t, {})["h48_by_mu"] = dict(zip(map(str, mus), row))
        print(f"{t:<10}  " + "".join(f"  {v:.4f}  " for v in row))
    # 3) paired wins at H=48
    for base in ("none_mu0", "none_mu1"):
        wins, n = 0, 0
        for s in seeds:
            if ev[s, "prox_mu1"] and ev[s, base]:
                a = np.array([float(ev[s, "prox_mu1"][k]["x_exact_h48"]) for k in common])
                b = np.array([float(ev[s, base][k]["x_exact_h48"]) for k in common])
                wins += int((a < b).sum()); n += len(a)
        if n:
            S[f"prox_mu1_beats_{base}"] = wins / n
            print(f"prox_mu1 better than {base} on {wins}/{n} episode-seeds ({100 * wins / n:.0f}%)")
if args.out:
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1))
    print("wrote", args.out)
