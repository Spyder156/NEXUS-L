"""F2: known-answer tests of the friction step inside NEXUS (NEXUS_fric/nexus/model_multi_object.py).

B0  floor_friction="none" reproduces the original NEXUS bit for bit (released + random weights), and
    "prox" with mu = 0 equals "none".
B1  lambda_n: at rest, the floor normal forces NEXUS feeds the friction law add up to the weight N*g.
B2  slide: settled block kicked to v0 = 1.0. Coulomb: stop distance v0^2/(2 mu g), stop time v0/(mu g).
B3  slope via tilted gravity, mu = 0.3: stick below atan(0.3) = 16.7 deg with no creep, else
    a = g (sin - mu cos).
B4  steady push rho*g per particle, mu = 0.3: stays if rho < mu, else a = (rho - mu) g.
B5  same slope / slide with the smoothed explicit variant (eps = 0.14), for comparison.
NEXUS with released init (learned coefficients = their scales), 64 substeps, acc_clip off, float64, CPU.
Block = 48 particles, k = 500; floor = point cloud with normals; g = 4; 1 frame = 1/24 s.
"""
import sys
import time

import numpy as np
import torch

from common_fric import G, NexusBlock, nexus

torch.set_num_threads(8)
which = sys.argv[1] if len(sys.argv) > 1 else "all"
dt = 1 / 24
T = 48


def fit_a(cx, start=12):
    t = np.arange(len(cx)) * dt
    return 2 * np.polyfit(t[start:], cx[start:], 2)[0]


# ------------------------------------------------------------------ B0
if which in ("all", "b0"):
    print("B0  identity with the original model (one frame, 4 substeps, random sliding state)")
    for seed in (None, 0, 1):
        up = nexus(original=True, seed=seed); nn_ = nexus("none", seed=seed); px = nexus("prox", seed=seed)
        blk = NexusBlock(nn_, n_sub=4)
        rng = np.random.default_rng(3)
        x = blk.x0.clone(); x[: blk.nb, 1] -= 0.02
        v = torch.zeros_like(x); v[: blk.nb] = torch.tensor(rng.normal(0, 1, (blk.nb, 3)))
        outs = []
        for m, mu in ((up, None), (nn_, 0.4), (px, 0.0)):
            blk.m = m
            kw = dict(blk.kw); g = torch.tensor([0.0, -G, 0.0], dtype=torch.float64)
            if mu is not None:
                kw["floor_mu"] = mu
            xo, vo = m(x, v, blk.types, dt, blk.edges, blk.rest, n_substeps=4, acc_clip=100.0, gravity=g, **kw)
            outs.append((xo.detach(), vo.detach()))
        same1 = torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
        same2 = torch.equal(outs[1][0], outs[2][0]) and torch.equal(outs[1][1], outs[2][1])
        print(f"    weights {'released' if seed is None else 'random ' + str(seed)}: none == original: {same1};  prox(mu=0) == none: {same2}")

# ------------------------------------------------------------------ shared settled state
blk = NexusBlock(nexus("prox"))
t0 = time.time()
xs, vs = blk.settled(24)
print(f"\n(settle: 24 frames in {time.time() - t0:.1f} s)")

# ------------------------------------------------------------------ B1
def floor_lambda(m, x, v):
    """(N,) floor normal force magnitude NEXUS feeds the friction law, and its max tangential part."""
    xr = x.clone().requires_grad_(True); vr = v.clone().requires_grad_(True)
    _, _, diag = m._energy_and_dissipation(xr, vr, types=blk.types, edge_index_struct=blk.edges, rest_lengths=blk.rest,
                                           gravity=torch.tensor([0.0, -G, 0.0], dtype=torch.float64), **blk.kw)
    F = -torch.autograd.grad(diag["U_floor_contact_tensor"], xr, retain_graph=True)[0]
    gr = torch.autograd.grad(diag["R_floor_contact_tensor"], vr, allow_unused=True)[0]
    F = F - (gr if gr is not None else 0)
    return F[: blk.nb].norm(dim=1), F[: blk.nb][:, [0, 2]].abs().max()


if which in ("all", "b1"):
    # Newton check at one instant: sum(lambda) - M g = M * a_y(centroid). One substep of h, acc_clip off.
    x1, v1 = xs.clone(), torch.zeros_like(xs)
    for _ in range(6):                                            # a few frames so the block is mid-bounce
        _, x1, v1 = blk.run(x1, v1, 1)
    lam, tang = floor_lambda(blk.m, x1, v1)
    h = dt / 64
    xn, vn = blk.m(x1, v1, blk.types, h, blk.edges, blk.rest, n_substeps=1, acc_clip=0.0,
                   gravity=torch.tensor([0.0, -G, 0.0], dtype=torch.float64), floor_mu=0.0, **blk.kw)
    ay = ((vn - v1)[: blk.nb, 1].mean() / h).item()
    print(f"B1  one instant: sum(lambda) - N g = {lam.sum().item() - blk.nb * G:+.4f}; N * a_y = {blk.nb * ay:+.4f}"
          f"  (must match; tangential part of floor force {tang.item():.1e})")
    # time average over 2 s of free resting/bouncing: average acceleration -> 0, so mean sum(lambda) -> N g
    sums = []
    x2, v2 = x1, v1
    for _ in range(48):
        sums.append(floor_lambda(blk.m, x2, v2)[0].sum().item())
        _, x2, v2 = blk.run(x2, v2, 1)
    print(f"    sum(lambda) over 2 s: mean {np.mean(sums):.3f} (min {np.min(sums):.1f}, max {np.max(sums):.1f}) vs weight N g = {blk.nb * G:.3f}")

bottom = (xs[: blk.nb, 1] - xs[: blk.nb, 1].min()).abs().numpy() < 0.02


def slide(model_blk, mu, frames=T):
    v = vs.clone(); v[: model_blk.nb, 0] = 1.0
    pos, _, _ = model_blk.run(xs.clone(), v, frames, mu=mu)
    cx = pos[:, :, 0].mean(1) - pos[0, :, 0].mean()
    vb = np.diff(pos[:, bottom, 0].mean(1)) / dt
    return cx, vb


# ------------------------------------------------------------------ B2
if which in ("all", "b2"):
    print("\nB2  slide: settled block kicked to v0 = 1.0 (NEXUS + prox friction)")
    for mu in (0.3, 0.5):
        cx, vb = slide(blk, mu)
        st = np.where(np.abs(vb) < 1e-3)[0]
        t_stop = st[0] * dt if st.size else float("nan")
        creep = 1000 * abs(cx[-1] - cx[st[0] + 1]) if st.size else float("nan")
        print(f"    mu={mu:.1f}: stop distance {cx[-1]:.4f} vs {1 / (2 * mu * G):.4f} ({100 * (cx[-1] * 2 * mu * G - 1):+.1f}%) | "
              f"contact layer stops at {t_stop:.3f}s vs {1 / (mu * G):.3f}s | centroid moves {creep:.3f} mm after that")

# ------------------------------------------------------------------ B3
if which in ("all", "b3"):
    print("\nB3  slope via tilted gravity, mu = 0.3 (sticks below 16.70 deg)")
    for th in (10.0, 16.0, 17.5, 20.0, 30.0):
        r = np.radians(th)
        pos, _, _ = blk.run(xs.clone(), vs.clone(), T, gravity=(G * np.sin(r), -G * np.cos(r), 0.0), mu=0.3)
        cx = pos[:, :, 0].mean(1)
        print(f"    theta={th:4.1f}: {1000 * (cx[12] - cx[0]):8.3f} mm in first 0.5 s, {1000 * (cx[-1] - cx[12]):9.3f} mm in next 1.5 s"
              f" | a = {fit_a(cx):.4f} vs Coulomb {max(0.0, G * (np.sin(r) - 0.3 * np.cos(r))):.4f}")

# ------------------------------------------------------------------ B4
if which in ("all", "b4"):
    print("\nB4  steady sideways push rho*g per particle, mu = 0.3")
    for rho in (0.2, 0.28, 0.32, 0.5):
        pos, _, _ = blk.run(xs.clone(), vs.clone(), T, mu=0.3, ext=(rho * G, 0.0, 0.0))
        cx = pos[:, :, 0].mean(1)
        print(f"    rho={rho:.2f}: {1000 * (cx[12] - cx[0]):8.3f} mm in first 0.5 s, {1000 * (cx[-1] - cx[12]):9.3f} mm in next 1.5 s"
              f" | a = {fit_a(cx):.4f} vs Coulomb {max(0.0, (rho - 0.3) * G):.4f}")

# ------------------------------------------------------------------ B5
if which in ("all", "b5"):
    print("\nB5  smoothed explicit variant (eps = 0.14), same tests")
    sm = NexusBlock(nexus("smooth", eps=0.14))
    for mu in (0.3,):
        cx, vb = slide(sm, mu)
        print(f"    slide mu={mu}: distance {cx[-1]:.4f} vs Coulomb {1 / (2 * mu * G):.4f}; bottom-layer speed at 2 s {vb[-1]:+.4f}")
    for th in (10.0, 16.0):
        r = np.radians(th)
        pos, _, _ = sm.run(xs.clone(), vs.clone(), T, gravity=(G * np.sin(r), -G * np.cos(r), 0.0), mu=0.3)
        cx = pos[:, :, 0].mean(1)
        print(f"    slope theta={th:4.1f} (should stick): {1000 * (cx[-1] - cx[12]):9.3f} mm in 1.5 s after settling"
              f" -> creep speed {1000 * (cx[-1] - cx[36]) / 0.5:.1f} mm/s")

# ------------------------------------------------------------------ B6: does sticking settle or creep?
if which in ("b6",):
    print("B6  sticking cases run for 6 s: displacement in each 1-second window (should shrink to ~0)")
    for lab, kw in (("slope 16 deg", dict(gravity=(G * np.sin(np.radians(16)), -G * np.cos(np.radians(16)), 0.0))),
                    ("push rho=0.28", dict(ext=(0.28 * G, 0.0, 0.0)))):
        pos, _, _ = blk.run(xs.clone(), vs.clone(), 144, mu=0.3, **kw)
        cx = pos[:, :, 0].mean(1); bx = pos[:, bottom, 0].mean(1)
        print(f"    {lab:<14} centroid mm per 1 s: " + " ".join(f"{1000 * (cx[i + 24] - cx[i]):7.3f}" for i in range(0, 144, 24))
              + " | contact layer: " + " ".join(f"{1000 * (bx[i + 24] - bx[i]):7.3f}" for i in range(0, 144, 24)))
