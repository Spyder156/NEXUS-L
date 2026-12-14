"""Export Part C of the results page: the learned contact part vs physics alone (zero-shot) vs MuJoCo.
Uses run 1 heads (pod1_20261214, trained before the finger-sphere fix) evaluated on the FIXED engine.
Output: ../viz/learned_data.json. Errors: marker distance (position + rotation), mm.
"""
import json
import pathlib

import numpy as np
import torch

import rollout_b as RB
from engine_b import Batch
from push_scene import wrap, yaw_deg
from train_rigid import ContactHead, evaluate

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = "/media/raghav/HardDrive1/NEXUS_Friction/mj_scenes"
RUN = pathlib.Path("/media/raghav/HardDrive1/NEXUS_Friction/rigid_runs/pod1_20261214/runs")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
heads = {}
for s in (0, 1):
    h = ContactHead().to(dev); h.load_state_dict(torch.load(RUN / f"seed{s}/best.pt", map_location=dev)["head"]); h.eval()
    heads[s] = h
L = {"splits": {}, "breakdown": [], "curves": {}, "anim": [], "push_box_err": {}}
names = {1: "sphere", 2: "box", 3: "capsule"}
for split in ("test_same", "test_scene", "test_shape", "test_mu"):
    eps = RB.load(f"{DATA}/{split}/ep_*.npz")
    ez = evaluate(eps, None, dev, torch.float32, 4, 20)
    el = torch.stack([evaluate(eps, heads[s], dev, torch.float32, 4, 20) for s in (0, 1)]).mean(0)   # seed average
    L["splits"][split] = {"n": len(eps), "zero": [float(ez[k].mean()) for k in (12, 24, 48)], "learned": [float(el[k].mean()) for k in (12, 24, 48)]}
    if split == "test_same":
        groups = {}
        for i, ep in enumerate(eps):
            groups.setdefault((str(ep["scene"]), names[int(ep["kind"][0])]), []).append(i)
        for (sc, sh), ix in sorted(groups.items()):
            L["breakdown"].append({"scene": sc, "shape": sh, "n": len(ix), "zero": float(ez[24, ix, 0].mean()), "learned": float(el[24, ix, 0].mean())})
        pb = [i for i, ep in enumerate(eps) if str(ep["scene"]) == "push" and int(ep["kind"][0]) == 2]
        L["push_box_err"] = {"n": len(pb), "zero": ez[:, pb, 0].mean(1).tolist(), "learned": el[:, pb, 0].mean(1).tolist()}
        # animations: 6 pushed-box episodes, 3 with B in the way, 3 without
        withb = [i for i in pb if np.linalg.norm(eps[i]["x"][0, 1, [0, 2]]) < 2.0][:3]
        without = [i for i in pb if i not in withb][:3]
        sel = [eps[i] for i in withb + without]
        B = Batch(sel, device=dev)
        roll = {"zero": RB.rollout(B, sel, [0] * len(sel), 48, params_fn=None),
                "learned": RB.rollout(B, sel, [0] * len(sel), 48, params_fn=heads[1])}
        for j, ep in enumerate(sel):
            item = {"mu": float(ep["mu"]), "with_b": bool(np.linalg.norm(ep["x"][0, 1, [0, 2]]) < 2.0), "kind": ep["kind"].tolist(),
                    "size": np.round(ep["size"], 4).tolist(), "finger": np.round(ep["finger_x"][:, [0, 2]], 4).tolist(),
                    "truth": np.round(np.concatenate([ep["x"][:, :, [0, 2]], yaw_deg(torch.as_tensor(ep["q"]))[..., None].numpy()], -1), 4).tolist()}
            for key, (xp, qp) in roll.items():
                x = xp[:, j].cpu(); q = qp[:, j].cpu().double()
                item[key] = np.round(torch.cat([x[:, :, [0, 2]].double(), yaw_deg(q)[..., None]], -1).numpy(), 4).tolist()
            L["anim"].append(item)
    print(split, L["splits"][split], flush=True)
for s in (0, 1):
    d = json.load(open(RUN / f"seed{s}/log.json"))
    L["curves"][f"seed{s}"] = {"it": [e["it"] for e in d["evals"]], "val24": [e["val24"] for e in d["evals"]], "zero24": d["zero_shot"]["val24"]}
out = ROOT / "viz" / "learned_data.json"
out.write_text(json.dumps(L, separators=(",", ":")))
print("wrote", out, f"{out.stat().st_size / 1e3:.0f} kB")
for r in L["breakdown"]:
    print(r)
