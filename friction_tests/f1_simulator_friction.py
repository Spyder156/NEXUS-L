"""F1: known-answer tests of the friction step added to their simulator (NEXUS_fric/scripts/...).

A0  mu = 0 must reproduce the original simulator bit for bit (block with a sideways kick).
A1  unit test of apply_floor_friction on hand-computed numbers.
A2  slide: settled block kicked to v0 = 1. Coulomb: stops after d = v0^2 / (2 mu g), t = v0 / (mu g).
A3  slope (gravity tilted by theta, floor stays y = 0): sticks if tan(theta) < mu (no creep),
    else slides with a = g (sin theta - mu cos theta).
A4  push: horizontal force f = rho g on every particle. Stays if rho < mu, else a = (rho - mu) g.
g = 4, dt = 1/24, 64 substeps (their defaults). Block = 48 particles, k = 500.
"""
import numpy as np

from common_fric import G, gt, gt_args, gt_up, run_sim, settle

args = gt_args(1)
dt = float(args.dt)

# ------------------------------------------------------------------ A0
print("A0  mu = 0 vs original simulator (kicked block, 24 frames)")
(sc, xs) = settle(args, 12)
blk, oid, edges, rest, eoid, kv = sc
v0 = np.tile(np.float32([1.0, 0.0, 0.3]), (len(blk), 1))
p_new, v_new, _ = run_sim(gt, xs, v0, oid, edges, rest, eoid, kv, (0, -G, 0), args, 24, floor_mu=0.0)
p_old, v_old, _ = run_sim(gt_up, xs, v0, oid, edges, rest, eoid, kv, (0, -G, 0), args, 24)
print(f"    positions identical: {np.array_equal(p_new, p_old)}, velocities identical: {np.array_equal(v_new, v_old)}")

# ------------------------------------------------------------------ A1
print("\nA1  apply_floor_friction on hand-computed cases (h = 0.01, mu = 0.5, mass 1)")
v = np.float32([[1.0, -0.2, 0.0], [0.03, 0.0, 0.04], [0.6, 0.0, 0.8], [1.0, 0.0, 0.0]])
fn = np.float32([10.0, 10.0, 10.0, 0.0])
out = gt.apply_floor_friction(v, fn, 0.5, 0.01)
want = np.float32([[0.95, -0.2, 0.0], [0.0, 0.0, 0.0], [0.57, 0.0, 0.76], [1.0, 0.0, 0.0]])
for i, lab in enumerate(["sliding fast: loses h*mu*N = 0.05", "slow (0.05): stops exactly", "diagonal: keeps direction", "no contact: unchanged"]):
    print(f"    {lab:<36} got {np.round(out[i], 4)}  want {want[i]}")
print(f"    all match: {np.allclose(out, want, atol=1e-6)}; KE never increases: {bool(np.all((out ** 2).sum(1) <= (v ** 2).sum(1) + 1e-7))}")

# ------------------------------------------------------------------ A2
print("\nA2  slide: settled block kicked to v0 = 1.0 in x; stop distance / time vs Coulomb")
T = 49
bottom = np.isclose(xs[:, 1], xs[:, 1].min())   # contact layer: the particles friction acts on
for mu in (0.1, 0.3, 0.5):
    vk = np.zeros_like(xs); vk[:, 0] = 1.0
    pos, _, _ = run_sim(gt, xs, vk, oid, edges, rest, eoid, kv, (0, -G, 0), args, T, floor_mu=mu)
    cx = pos[:, :, 0].mean(1) - pos[0, :, 0].mean()
    vb = np.diff(pos[:, bottom, 0].mean(1)) / dt          # bottom-layer speed; the springy block rocks after stopping
    t_want = 1.0 / (mu * G); t_end = (T - 1) * dt
    d_want = 1.0 / (2 * mu * G) if t_want < t_end else t_end - 0.5 * mu * G * t_end ** 2
    stopped = np.where(np.abs(vb) < 1e-3)[0]
    t_stop = stopped[0] * dt if stopped.size else float("nan")
    creep = 1000 * abs(pos[-1, bottom, 0].mean() - pos[stopped[0] + 1, bottom, 0].mean()) if stopped.size else float("nan")
    lab = "stop distance" if t_want < t_end else "distance at 2 s (still sliding)"
    print(f"    mu={mu:.1f}: {lab} {cx[-1]:.4f} vs {d_want:.4f} ({100 * (cx[-1] / d_want - 1):+.1f}%) | "
          f"contact layer stops at {t_stop:.3f}s vs {t_want:.3f}s | creep after stopping {creep:.4f} mm")

# ------------------------------------------------------------------ A3
print("\nA3  slope via tilted gravity, mu = 0.3 (sticks below atan(0.3) = 16.70 deg)")
mu = 0.3
for th in (10.0, 15.0, 16.0, 17.5, 20.0, 30.0):
    r = np.radians(th)
    g = (G * np.sin(r), -G * np.cos(r), 0.0)
    pos, _, _ = run_sim(gt, xs, np.zeros_like(xs), oid, edges, rest, eoid, kv, g, args, T, floor_mu=mu)
    t = np.arange(T) * dt; cx = pos[:, :, 0].mean(1)
    a_fit = 2 * np.polyfit(t[12:], cx[12:], 2)[0]
    a_want = max(0.0, G * (np.sin(r) - mu * np.cos(r)))
    print(f"    theta={th:4.1f}: moved {1000 * (cx[12] - cx[0]):8.3f} mm in first 0.5 s, {1000 * (cx[-1] - cx[12]):9.3f} mm in next 1.5 s | a = {a_fit:.4f} vs Coulomb {a_want:.4f}"
          f" | {'STICK' if np.tan(r) < mu else 'SLIDE'} expected")

# ------------------------------------------------------------------ A4
print("\nA4  steady sideways push f = rho*g per particle, mu = 0.3")
for rho in (0.2, 0.28, 0.32, 0.5):
    ext = np.zeros_like(xs); ext[:, 0] = rho * G
    pos, _, _ = run_sim(gt, xs, np.zeros_like(xs), oid, edges, rest, eoid, kv, (0, -G, 0), args, T, ext=ext, floor_mu=mu)
    t = np.arange(T) * dt; cx = pos[:, :, 0].mean(1)
    a_fit = 2 * np.polyfit(t[12:], cx[12:], 2)[0]
    print(f"    rho={rho:.2f}: moved {1000 * (cx[12] - cx[0]):8.3f} mm in first 0.5 s, {1000 * (cx[-1] - cx[12]):9.3f} mm in next 1.5 s | a = {a_fit:.4f} vs Coulomb {max(0.0, (rho - mu) * G):.4f}")
