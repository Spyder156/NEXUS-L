"""Inspect the outputs of pod_full_run.sh (dry run or real): data, checkpoints, evals. Prints PASS/FAIL lines.
Usage: python inspect_run.py <W> <seed> [expected_episodes]
"""
import csv
import glob
import pathlib
import sys

import numpy as np
import torch

W, SEED = pathlib.Path(sys.argv[1]), int(sys.argv[2])
EXP = int(sys.argv[3]) if len(sys.argv) > 3 else None
ok = True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


files = sorted(glob.glob(str(W / "data/fric2/shard_*/*.npz")))
mus, groups, n = [], [], 0
slow_ok = []
for f in files:
    d = np.load(f, allow_pickle=True)
    n += len(d["floor_mu"]); mus += [round(float(m), 2) for m in d["floor_mu"]]; groups += list(d["group_index"])
    oid, pos = d["object_id"], d["pos"]
    for e in range(len(d["floor_mu"])):
        for o in (0, 1):
            c = pos[e][:, oid == o].mean(1); sp = np.linalg.norm(np.diff(c[:, [0, 2]], axis=0) * 24, axis=1)
            P, Q = pos[e][:, oid == o], pos[e][:, oid == 1 - o]
            touching = min(np.linalg.norm(P[t][:, None] - Q[t][None], axis=-1).min() for t in range(16, len(P))) < 0.09
            toppling = P[16:, :, :].mean(1)[:, 1].min() < P[16].mean(0)[1] - 0.05
            if d["floor_mu"][e] >= 0.5 and P[-1, :, 1].min() < 0.06 and not touching and not toppling:   # sliding alone on the floor
                slow_ok.append(sp[-1] < sp[16] + 1e-6 or sp[-1] < 0.05)
check(EXP is None or n == EXP, f"episodes: {n}" + (f" (expected {EXP})" if EXP else ""))
check(set(mus) <= {0.0, 0.15, 0.3, 0.5, 0.8} and len(set(mus)) >= 3, f"mu values per episode: { {m: mus.count(m) for m in sorted(set(mus))} }")
ug = sorted(set(int(g) for g in groups))
check(len(ug) == len(ug) and min(ug) >= 0, f"unique group_index values: {len(ug)} ({ug[:6]}...)")
check(len(slow_ok) == 0 or np.mean(slow_ok) > 0.9, f"objects on the floor at high mu slow down: {np.mean(slow_ok) if slow_ok else float('nan'):.2f} of {len(slow_ok)}")
for tag in ("none_mu0", "none_mu1", "prox_mu1"):
    cks = sorted(glob.glob(str(W / f"runs/ckpt/full_{tag}_s{SEED}_*/last.pth")))
    check(len(cks) == 1, f"checkpoint {tag}: {cks[0].split('/')[-2] if cks else 'missing'}")
    if cks:
        a = torch.load(cks[0], map_location="cpu", weights_only=False)["args"]
        want_f = "prox" if tag.startswith("prox") else "none"; want_m = tag.endswith("1")
        check(a.get("floor_friction") == want_f and bool(a.get("mu_feature")) == want_m and int(a.get("n_substeps")) == 8,
              f"  args: floor_friction={a.get('floor_friction')} mu_feature={a.get('mu_feature')} n_substeps={a.get('n_substeps')} epochs={a.get('epochs')} seed={a.get('seed')}")
    for ns in (8, 16):
        p = W / f"runs/eval_{tag}_s{SEED}_sub{ns}/multiobj_rollout_episode_rows.csv"
        rows = list(csv.DictReader(open(p))) if p.exists() else []
        check(len(rows) > 0 and "floor_mu" in rows[0], f"  eval sub{ns}: {len(rows)} episodes, RE@48 {np.mean([float(r['x_exact_h48']) for r in rows]) if rows else float('nan'):.3f}")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
