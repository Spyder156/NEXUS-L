"""Export the data behind viz/rigid_page (friction results, rigid engine tests, MuJoCo comparison).
Output: ../viz/rigid_data.json. Our frame: +y up, SI units. Side views use (x, y); top views use (x, z).
"""
import csv
import glob
import json
import math
import pathlib
import re

import numpy as np
import torch

import push_scene
from engine import Shape, World, step
from push_scene import errors, rollout, wrap, yaw_deg

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "viz" / "rigid_data.json"
torch.set_num_threads(8)
r4 = lambda a: np.round(np.asarray(a, float), 4).tolist()  # noqa: E731
G = 9.81
D = {}


def zangle(q):
    """Rotation angle about world z of wxyz quaternion(s) (for motion in the x-y plane), rad."""
    q = torch.as_tensor(q)
    return 2 * torch.atan2(q[..., 3], q[..., 0])


# =============================================================== friction results (trained NEXUS)
FR = ROOT / "friction_tests" / "results"
rows = {k: list(csv.DictReader(open(FR / f"eval_{k}" / "multiobj_rollout_episode_rows.csv"))) for k in ("none_best", "prox_last")}
H = [6, 12, 24, 48]
mus = sorted({round(float(r["floor_mu"]), 2) for r in rows["none_best"]})
fric = {"horizons": H, "mus": mus,
        "re": {k: [float(np.mean([float(r[f"x_exact_h{h}"]) for r in v])) for h in H] for k, v in rows.items()},
        "re48_mu": {k: [float(np.mean([float(r["x_exact_h48"]) for r in v if round(float(r["floor_mu"]), 2) == m])) for m in mus] for k, v in rows.items()},
        "n_mu": [sum(1 for r in rows["none_best"] if round(float(r["floor_mu"]), 2) == m) for m in mus],
        "n_eps": len(rows["none_best"])}
pj = json.load(open(glob.glob(str(ROOT / "friction_tests" / "probe_*.json"))[0]))
runs = list(pj)
fric["probe"] = {"mu": [r["mu"] for r in pj[runs[0]]], "truth": [r["travel_sim"] for r in pj[runs[0]]],
                 "none": [r["travel_model"] for r in pj[runs[0]]], "prox": [r["travel_model"] for r in pj[runs[1]]]}
curves = {}
for k in ("none", "prox"):
    vals = [float(m.group(1)) for m in re.finditer(r'valid=\{"loss": ([0-9.e-]+)', (FR / f"train_curve_{k}.txt").read_text())]
    curves[k] = vals
fric["valid_loss"] = curves
D["fric"] = fric

# =============================================================== T1 ball off a sphere
R0, r, th0, h = 1.0, 0.1, 0.05, 1 / 480
t1 = {"R": R0, "r": r, "th0": th0, "runs": []}
for lab, mu, want in (("slides (no friction)", 0.0, 2 / 3), ("rolls (mu = 100)", 100.0, 10 / 17)):
    w = World(gravity=G); w.add(Shape.sphere(R0), 0.0, [0, 0, 0], mu=mu)
    b = w.add(Shape.sphere(r), 1.0, [(R0 + r) * math.sin(th0), (R0 + r) * math.cos(th0), 0.0], mu=mu)
    st = w.init_state(); ct = None; fr = []; cos_leave = None; k_leave = None
    for k in range(int(2.2 / h)):
        st, ct = step(w, st, h, iters=30, warm=ct)
        N = float(ct["ln"].sum()) / h if ct is not None and "ln" in ct else 0.0
        c = float(st["x"][b, 1] / st["x"][b].norm())
        if N > 0:
            cos_leave, k_leave = c, len(fr)
        if k % 8 == 0:
            fr.append([float(st["x"][b, 0]), float(st["x"][b, 1]), float(zangle(st["q"][b])), N])
        if float(st["x"][b, 1]) < -0.6:
            break
    t1["runs"].append({"label": lab, "want": want * math.cos(th0), "got": cos_leave, "leave_frame": k_leave,
                       "frames": r4(fr), "fps": 60})
D["t1"] = t1

# =============================================================== T2 stopping distance
t2 = []
for mu in (0.2, 0.5):
    for hh in (1 / 240, 1 / 96):
        w = World(gravity=G); w.add(Shape.plane(), 0.0, [0, 0, 0], mu=mu)
        b = w.add(Shape.box(0.2, 0.1, 0.15), 2.0, [0, 0.1, 0], mu=mu)
        st = w.init_state(); st["v"][b, 0] = 2.0; ct = None
        for _ in range(int(2 / hh)):
            st, ct = step(w, st, hh, warm=ct)
        t2.append({"mu": mu, "h": round(1 / hh), "got": float(st["x"][b, 0]), "want": 4 / (2 * mu * G)})
D["t2"] = t2

# =============================================================== T3 tipping (side view)
t3 = {"half": [0.1, 0.3], "runs": []}
for mu in (0.30, 0.37):
    w = World(gravity=G); w.add(Shape.plane(), 0.0, [0, 0, 0], mu=mu)
    b = w.add(Shape.box(0.1, 0.3, 0.1), 1.0, [0, 0.3, 0], mu=mu)
    st = w.init_state(); st["v"][b, 0] = 3.0; ct = None; fr = []
    for k in range(int(1.5 * 240)):
        st, ct = step(w, st, 1 / 240, warm=ct)
        if k % 4 == 0:
            fr.append([float(st["x"][b, 0]), float(st["x"][b, 1]), float(zangle(st["q"][b]))])
    t3["runs"].append({"mu": mu, "frames": r4(fr), "fps": 60})
D["t3"] = t3

# =============================================================== T6 bounce heights
t6 = {"runs": []}
for e in (0.0, 0.5, 1.0):
    w = World(gravity=G); w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.0, e=e)
    b = w.add(Shape.sphere(0.1), 1.0, [0, 1.1, 0], mu=0.0, e=e)
    st = w.init_state(); ct = None; ys = []
    for k in range(int(1.6 * 960)):
        st, ct = step(w, st, 1 / 960, iters=10, warm=ct)
        if k % 8 == 0:
            ys.append(float(st["x"][b, 1]) - 0.1)
    t6["runs"].append({"e": e, "y": r4(ys), "dt": 8 / 960})
D["t6"] = t6

# =============================================================== T7 two-box collision (side view)
t7 = {"runs": []}
for e in (0.0, 1.0):
    w = World(gravity=G); w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.0)
    a = w.add(Shape.box(0.1, 0.1, 0.1), 1.0, [0, 0.1, 0], mu=0.0, e=e)
    b = w.add(Shape.box(0.1, 0.1, 0.1), 1.0, [0.3, 0.1, 0], mu=0.0, e=e)
    st = w.init_state(); st["v"][a, 0] = 1.0; ct = None; fr = []
    for k in range(int(0.9 * 240)):
        st, ct = step(w, st, 1 / 240, warm=ct)
        if k % 4 == 0:
            fr.append([float(st["x"][a, 0]), float(st["x"][b, 0]), float(st["v"][a, 0]), float(st["v"][b, 0])])
    t7["runs"].append({"e": e, "frames": r4(fr), "fps": 60})
D["t7"] = t7

# =============================================================== MuJoCo comparison (top view)
orig = push_scene.build
eps = []
err = {"grid": {"pos": [], "yaw": []}, "corner": {"pos": [], "yaw": []}}
for f in sorted(glob.glob("/media/raghav/HardDrive1/NEXUS_Friction/mj_push_check/ep_*.npz")):
    ep = dict(np.load(f))
    item = {"name": pathlib.Path(f).stem, "mu": float(ep["mu"]), "with_b": bool(ep["with_b"]),
            "half": r4(ep["half"][:, [0, 2]]), "finger": r4(ep["finger_x"][:, [0, 2]]),
            "truth": r4(np.concatenate([ep["x"][:, :, [0, 2]], yaw_deg(torch.as_tensor(ep["q"]))[..., None].numpy()], -1))}
    for key, npe in (("grid", 5), ("corner", 2)):
        push_scene.build = lambda e_, mu=None, n_per_edge=npe, dtype=torch.float64: orig(e_, mu, n_per_edge, dtype)
        x, q = rollout(ep, sub=4)
        dp, dy = errors(ep, x, q)
        item[key] = r4(torch.cat([x[:, :, [0, 2]], yaw_deg(q)[..., None]], -1))
        err[key]["pos"].append(dp[:, 0].tolist()); err[key]["yaw"].append(dy[:, 0].tolist())
    eps.append(item)
push_scene.build = orig
D["mj"] = {"episodes": eps, "fps": 24,
           "err": {k: {m: np.mean(np.array(v[m]), 0).round(3).tolist() for m in ("pos", "yaw")} for k, v in err.items()}}

OUT.write_text(json.dumps(D, separators=(",", ":")))
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
print("t1:", [(x["label"], round(x["got"], 4), round(x["want"], 4)) for x in t1["runs"]])
print("mj mean err at 1 s:", {k: (round(v["pos"][24], 1), round(v["yaw"][24], 1)) for k, v in D["mj"]["err"].items()})
