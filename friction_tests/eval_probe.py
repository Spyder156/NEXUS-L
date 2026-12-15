"""Trained-model probe: the flat box from make_probe_episodes.py kicked at v0 = 1 on the floor, one episode
per mu. Each checkpoint runs through their own loader (MultiObjectDataset, graph config from the checkpoint)
and their rollout call (model_kwargs_for_step; acc_clip 100; 4 substeps = their eval default, or --n_substeps),
48 frames from the true initial state, closed loop.
Reports box (object 0) travel and final speed vs the simulator and vs Coulomb v0^2/(2 mu g), g = 4.
Usage: python eval_probe.py [--n_substeps N] <ckpt.pth> [<ckpt.pth> ...]   (writes probe_<run>[_subN].json next to this script)
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "NEXUS_fric"))
from nexus.dataset_multi_object import MultiObjectDataset, resolve_inferred_graph_config  # noqa: E402
from nexus.eval_multi_object_rollout import load_model  # noqa: E402
from nexus.train_multi_object import model_kwargs_for_step, to_device  # noqa: E402

PROBE = "/media/raghav/HardDrive1/NEXUS_Friction/probe_slide/*.npz"
ap = argparse.ArgumentParser()
ap.add_argument("ckpts", nargs="+")
ap.add_argument("--n_substeps", type=int, default=4)
args = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
results = {}
for ck in args.ckpts:
    model, cfg = load_model(ck, dev)
    ds = MultiObjectDataset(data=PROBE, mode="all", split=1.0, split_by="episode", n_objects=2, rollout_steps=48,
                            min_stored_states=49, worker_cache_size=1, **resolve_inferred_graph_config(cfg))
    run = pathlib.Path(ck).parent.name
    rows = []
    for idx, (_, ep, t) in enumerate(ds.windows.tolist()):
        if t != 0:
            continue
        b = to_device(ds[idx], dev)
        box = (b["object_id"] == 0) & (b["types"] == 0)
        x, v = b["x"], b["v"]
        cx = [x[box, 0].mean().item()]
        with torch.no_grad():
            for s in range(48):
                x, v = model(x, v, b["types"], b["dt"], b["edge_index_struct"], b["rest_lengths"], n_substeps=args.n_substeps,
                             force_clip=0.0, acc_clip=100.0, **model_kwargs_for_step(b, s))
                x, v = x.detach(), v.detach()
                cx.append(x[box, 0].mean().item())
        gt_cx = [b["x"][box, 0].mean().item()] + [b["rollout_x_next"][s][box, 0].mean().item() for s in range(48)]
        mu = round(float(b["floor_mu"]), 2)                 # float32 in the data
        cx, gt_cx = np.array(cx), np.array(gt_cx)
        rows.append({"mu": mu, "travel_model": cx[-1] - cx[0], "travel_sim": gt_cx[-1] - gt_cx[0],
                     "travel_coulomb": 2.0 if mu == 0 else 1.0 / (2 * mu * 4.0),
                     "final_speed_model": (cx[-1] - cx[-2]) * 24, "final_speed_sim": (gt_cx[-1] - gt_cx[-2]) * 24,
                     "cx_model": cx.tolist(), "cx_sim": gt_cx.tolist()})
    rows.sort(key=lambda r: r["mu"])
    results[run] = rows
    print(f"\n{run}  (floor_friction={cfg.get('floor_friction', 'none')}, mu_feature={cfg.get('mu_feature', False)}, {args.n_substeps} substeps)")
    for r in rows:
        print(f"  mu={r['mu']:.2f}: box travel model {r['travel_model']:.3f} | simulator {r['travel_sim']:.3f} | Coulomb {r['travel_coulomb']:.3f}"
              f" || speed at 2 s: model {r['final_speed_model']:+.3f}, simulator {r['final_speed_sim']:+.3f}")
out = pathlib.Path(__file__).resolve().parent / ("probe_" + "_vs_".join(results) + ("" if args.n_substeps == 4 else f"_sub{args.n_substeps}") + ".json")
out.write_text(json.dumps(results))
print(f"[saved] {out}")
