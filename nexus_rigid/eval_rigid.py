"""Evaluate zero-shot physics vs the learned contact head on every test split (full 48-frame rollouts from
the true first frame). Metric: marker distance (mm; position + rotation) per object, reported at 12, 24 and
48 frames (0.5, 1, 2 s), for both objects and for object A (the one the scene acts on) alone.
Usage: python eval_rigid.py --data ROOT --ckpt RUN/best.pt [--ckpt RUN2/best.pt ...] --out results.json
"""
import argparse
import json

import torch

import rollout_b as RB
from train_rigid import ContactHead, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/media/raghav/HardDrive1/NEXUS_Friction/mj_scenes")
ap.add_argument("--ckpt", action="append", default=[])
ap.add_argument("--out", default="eval_rigid.json")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--splits", default="test_same,test_scene,test_shape,test_mu")
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()
dev = torch.device(args.device)
models = {"zero_shot": None}
for c in args.ckpt:
    ck = torch.load(c, map_location=dev)
    h = ContactHead(mode=ck["args"].get("mode", "dials"), feat_mode=ck["args"].get("feat", "full")).to(dev); h.load_state_dict(ck["head"]); h.eval()
    models[c] = h
res = {}
for split in args.splits.split(","):
    eps = RB.load(f"{args.data}/{split}/ep_*.npz", args.limit)
    res[split] = {"n": len(eps)}
    for name, head in models.items():
        e = evaluate(eps, head, dev, torch.float32, 4, 20)                   # (49, N, 2) mm
        res[split][name] = {"both": [float(e[k].mean()) for k in (12, 24, 48)], "A": [float(e[k, :, 0].mean()) for k in (12, 24, 48)],
                            "curve_both": e.mean((1, 2)).tolist()}
        print(f"{split:<11} {name[-40:]:<40} mm @0.5/1/2 s  both {res[split][name]['both']}  A {res[split][name]['A']}", flush=True)
json.dump(res, open(args.out, "w"), indent=1)
