"""Export the data behind the visualisation page (../viz/). Re-runs the same setups as t1..t5 and keeps
trajectories and per-position forces. Output: ../viz/viz_data.json.

Side views: x to the right, y up (floor at y = 0). Top views: x to the right, z down the page.
Positions in sim units (objects ~1 across), rounded to 4 decimals. dt = 1/24 s per stored frame.
"""
import json
import pathlib

import numpy as np

from common import G, R_P, floor_grid, gt, gt_args, gt_run, gt_springs, lattice, nexus_force, nexus_model, nexus_scene

OUT = pathlib.Path(__file__).resolve().parents[1] / "viz" / "viz_data.json"
r4 = lambda a: np.round(np.asarray(a, float), 4).tolist()  # noqa: E731
data = {"r_p": R_P, "g": G, "dt": 1 / 24}

# ============================================================== Test 1 (same setup as t1)
rng = np.random.default_rng(0)
N = 64
obj = np.stack([rng.uniform(-0.6, 0.6, N), rng.uniform(0.0, 0.035, N), rng.uniform(-0.6, 0.6, N)], 1)
x, types, oid, env_n, n_dyn = nexus_scene([obj], floor_grid(32, 1.0))
v = np.zeros_like(x); v[:n_dyn] = rng.normal(0, 1, (n_dyn, 3))
v[: n_dyn // 2, 1] = -np.abs(v[: n_dyn // 2, 1])
kw1 = dict(types=types, object_id=oid, x_init=x.copy(), edge_index_struct=np.zeros((2, 0), np.int64),
           rest_lengths=np.zeros(0), edge_coef_k1=None, edge_object_id=None, k_triplet=np.array([100.0]),
           particle_radius=R_P, env_normals=env_n, gravity=np.array([0.0, -4.0, 0.0]), gravity_on=0.0)
env = x[n_dyn:]
nn = np.argsort(np.linalg.norm(obj[:, None] - env[None], axis=-1), 1)[:, :8]
dxe = obj[:, None] - env[nn]
ang = np.degrees(np.arccos(np.clip(dxe[..., 1] / np.linalg.norm(dxe, axis=-1), -1, 1)))
rows = []
for cd in (True, False):
    for sd in (None, 0, 1, 2, 3, 4):
        if not cd and sd is None:
            continue
        F, FU, FR = nexus_force(nexus_model(1, sd, cd), x, v, **kw1)
        rows.append({"weights": ("as released" if sd is None else f"random set {sd + 1}"), "detach": cd,
                     "max_side": float(np.linalg.norm(F[:n_dyn][:, [0, 2]], axis=1).max()),
                     "max_up": float(np.abs(F[:n_dyn, 1]).max())})
# example ball: penetration near 0.02, widest spread of link angles
pen = R_P - obj[:, 1]
i0 = int(np.argmin(np.abs(pen - 0.02) + 0.0001 * (90 - ang.min(1))))  # depth first, angle spread as tie-break
F, FU, FR = nexus_force(nexus_model(1, None), x, np.zeros_like(x), **kw1)
per_link = (1 / 8) * 80000 * pen[i0]                     # released init: w = 1/k_con, k = 80000, push = w k phi
assert np.isclose(FU[i0, 1], 8 * per_link) and np.allclose(FU[i0, [0, 2]], 0), "per-link decomposition mismatch"
data["t1"] = {
    "ball": r4(obj[i0]), "links": r4(env[nn[i0]]), "link_angles": r4(ang[i0]), "per_link_up": float(per_link),
    "total_up": float(FU[i0, 1]), "angle_hist": np.histogram(ang.ravel(), bins=9, range=(0, 90))[0].tolist(),
    "angle_mean": float(ang.mean()), "n_links": int(ang.size), "weights": rows,
}

# ============================================================== Test 2 (same as t2)
m2 = nexus_model(2, None)


def probe_force(slab, p):
    xx, tt, oo, _, _ = nexus_scene([p[None], slab], None)
    kw = dict(types=tt, object_id=oo, x_init=xx.copy(), edge_index_struct=np.zeros((2, 0), np.int64),
              rest_lengths=np.zeros(0), edge_coef_k1=None, edge_object_id=None, k_triplet=np.array([100.0, 100.0]),
              particle_radius=R_P, env_normals=None, gravity=np.array([0.0, -4.0, 0.0]), gravity_on=0.0)
    return nexus_force(m2, xx, np.zeros_like(xx), **kw)[0][0]


def slab_of(s, n=9):
    g = (np.arange(n) - n // 2) * s
    gx, gz = np.meshgrid(g, g, indexing="ij")
    return np.stack([gx.ravel(), np.zeros(n * n), gz.ravel()], 1)


def support(slab, px, pz):
    dl2 = (slab[:, 0] - px) ** 2 + (slab[:, 2] - pz) ** 2
    ok = dl2 < (2 * R_P) ** 2
    return float(np.sqrt((2 * R_P) ** 2 - dl2[ok]).max()) if ok.any() else None


s2, h2 = 0.06, 0.075
slab = slab_of(s2)
pxs = np.linspace(-s2 / 2, 1.5 * s2, 97)
F2 = np.array([probe_force(slab, np.array([px, h2, 0.0])) for px in pxs])
one = (pxs >= 0) & (pxs <= s2 + 1e-12)
prof = {}
for s in (0.06, 0.10, 0.15):
    sl = slab_of(s); t = np.linspace(0, 1, 121)
    prof[f"{s:.2f}"] = {"diag": [support(sl, ti * s, ti * s) for ti in t], "row": [support(sl, ti * s, 0.0) for ti in t]}
data["t2"] = {"s": s2, "h": h2, "px": r4(pxs), "fx": r4(F2[:, 0]), "fy": r4(F2[:, 1]),
              "sheet_x": r4(np.arange(-2, 4) * s2), "work_one_period": float(np.trapezoid(F2[one, 0], pxs[one])),
              "profiles": prof, "profile_t": r4(np.linspace(0, 1, 121))}

# ============================================================== Test 2c
src2c = open("t2c_spacing_estimate.py").read()
ns2c = {}
exec(src2c.split("for k, p in shapes.items():")[0], ns2c)
data["t2c"] = [{"shape": k, "spacing": float(ns2c["nn_spacing"](p))} for k, p in ns2c["shapes"].items()]

# ============================================================== Tests 3 + 4 (same as t3_t4)
args1 = gt_args(1)
blk = lattice(4, 3, 4, 0.1, origin=(-0.15, R_P, -0.15))
oid1 = np.zeros(len(blk), np.int64)
e1, rest1, eo1 = gt_springs([blk], args1)
kv1 = np.array([500.0], np.float32)
row1 = np.isclose(blk[:, 2], blk[:, 2].min())                # one depth row of the block for side views
pos3 = gt_run(blk, np.tile([1.0, 0.0, 0.0], (len(blk), 1)), oid1, e1, rest1, eo1, kv1,
              np.array([0.0, -G, 0.0], np.float32), args1, 49)
data["t3"] = {"frames": [r4(p[row1][:, :2]) for p in pos3], "cx": r4(pos3[:, :, 0].mean(1)),
              "vx": r4(np.diff(pos3[:, :, 0].mean(1)) * 24), "v0": 1.0, "mu_ref": 0.3}

t4 = {"angles": [], "gt_a": [], "nexus_a": []}
for th in (2.0, 10.0, 30.0):
    rr = np.radians(th)
    g = np.array([G * np.sin(rr), -G * np.cos(rr), 0.0], np.float32)
    pos = gt_run(blk, np.zeros_like(blk), oid1, e1, rest1, eo1, kv1, g, args1, 49)
    tt = np.arange(49) / 24
    xs, ty, oo, en, nd = nexus_scene([pos[10]], floor_grid(32, 1.0))
    vv = np.zeros_like(xs); vv[:nd] = np.random.default_rng(1).normal(0, 1, (nd, 3))
    kw = dict(types=ty, object_id=oo, x_init=np.concatenate([blk, xs[nd:]]), edge_index_struct=e1.T.copy(),
              rest_lengths=rest1.astype(float), edge_coef_k1=(1 / rest1).astype(float), edge_object_id=eo1,
              k_triplet=np.array([500.0]), particle_radius=R_P, env_normals=en, gravity=g.astype(float), gravity_on=1.0)
    Fn = nexus_force(nexus_model(1, 0), xs, vv, **kw)[0]
    t4["angles"].append(th); t4["gt_a"].append(float(np.polyfit(tt, pos[:, :, 0].mean(1), 2)[0] * 2))
    t4["nexus_a"].append(float(Fn[:nd, 0].sum() / nd))
    if th == 10.0:
        t4["frames_10deg"] = [r4(p[row1][:, :2]) for p in pos]
data["t4"] = t4

# ============================================================== Test 5 (same scene/run as t5)
ns5 = {}
exec(open("t5_block_on_block.py").read().split("# ---------------------------------------------------------------- 5a")[0], ns5)
scene, run = ns5["scene"], ns5["run"]


def side_rows(s, x0, nA):
    """Indices for side views: A's middle depth row (z = 0) and B's depth row just behind it (z = +s/2)."""
    A, B = x0[:nA], x0[nA:]
    ia = np.where(np.isclose(A[:, 2], 0.0))[0]
    ib = nA + np.where(np.isclose(B[:, 2], s / 2))[0]
    return ia, ib


def pack_run(s, pos, rel, on_b, nA, window=None):
    ia, ib = side_rows(s, pos[0], nA)
    if window is not None:
        ib = ib[(pos[0][ib, 0] > window[0]) & (pos[0][ib, 0] < window[1])]
    return {"a": [r4(p[ia][:, :2]) for p in pos], "b": [r4(p[ib][:, :2]) for p in pos],
            "rel": r4(rel), "on_b": on_b.astype(int).tolist()}


t5 = {}
# 5a
s = 0.15
pos, rel, nA, nB, on_b = run(s)
dAB = [float(np.linalg.norm(p[:nA, None] - p[None, nA:], axis=-1).min()) for p in pos]
x0 = pos[0]
win = (x0[:nA, 0].min() - 3 * s, x0[:nA, 0].max() + 3 * s)
t5["a"] = pack_run(s, pos, rel, on_b, nA, window=win)
t5["a"].update({"s": s, "min_dist": r4(dAB), "a_bottom_y": r4(pos[:, :nA, 1].min(1)),
                "top_a": r4(x0[:nA][np.isclose(x0[:nA, 1], x0[:nA, 1].min())][:, [0, 2]]),
                "top_b": r4(x0[nA:][np.isclose(x0[nA:, 1], x0[nA:, 1].max()) & (x0[nA:, 0] > win[0]) & (x0[nA:, 0] < win[1])][:, [0, 2]])})
# 5b
t5["b"] = {"rhos": [0.05, 0.1, 0.2, 0.4, 0.8], "runs": {}}
for s in (0.06, 0.10):
    out = []
    for rho in t5["b"]["rhos"]:
        x, *_, nA, nB = scene(s)
        ext = np.zeros_like(x); ext[:nA, 0] = rho * G
        pos, rel, nA, nB, on_b = run(s, ext=ext)
        last_on = int(np.where(on_b)[0].max())
        item = {"rho": rho, "slip_end": float(rel[-1] - rel[12]), "left_b_frame": None if on_b.all() else int(np.argmin(on_b)),
                "slip_while_on_b": float(rel[last_on] - rel[12]), "mu_req": rho * nB / (nA + nB)}
        if s == 0.06 and rho in (0.4, 0.8):
            item["anim"] = pack_run(s, pos, rel, on_b, nA)
        out.append(item)
    t5["b"]["runs"][f"{s:.2f}"] = out
# 5c
s = 0.06
t5["c"] = {"s": s, "kicks": []}
for u0 in (0.25, 0.5, 1.0):
    x, *_, nA, nB = scene(s)
    kick = np.zeros_like(x); kick[:nA, 0] = u0 * (nA + nB) / nB
    pos, rel, nA, nB, on_b = run(s, kick=kick)
    item = {"u0": u0, "u_rel": r4(np.diff(rel) * 24 / u0), "on_b": on_b.astype(int).tolist(), "nA": nA, "nB": nB}
    if u0 in (0.25, 1.0):
        item["anim"] = pack_run(s, pos, rel, on_b, nA)
    t5["c"]["kicks"].append(item)
data["t5"] = t5

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
print("t1 example ball:", data["t1"]["ball"], "per-link up", round(per_link, 2), "x8 =", round(data["t1"]["total_up"], 2))
print("t2 work one period:", data["t2"]["work_one_period"])
print("t4:", t4["angles"], [round(a, 4) for a in t4["gt_a"]], [round(a, 4) for a in t4["nexus_a"]])
for s_, runs in t5["b"]["runs"].items():
    print("5b", s_, [(r["rho"], round(r["slip_while_on_b"], 4), r["left_b_frame"]) for r in runs])
