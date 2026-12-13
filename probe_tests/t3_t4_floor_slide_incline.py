"""Tests 3 + 4: sliding block and incline (tilted gravity), object vs flat floor.

GT = their simulator (compute_forces, 64 substeps/frame, dt 1/24 s). Block = 4x3x4 lattice,
spacing 0.1, k = 500 (their stiffest), bottom layer starts at y = r_p (just touching the floor).
NEXUS = their model force path, block taken from the GT run while in contact, random velocities,
random weights: sum of x/z forces over the block.

Test 3 known answer (frictionless): centroid v_x stays exactly v0 = 1.0 forever; NEXUS sum F_x = 0.
  With Coulomb mu = 0.3 it would stop after t = v0/(mu g) = 0.83 s, distance v0^2/(2 mu g) = 0.42.
Test 4 known answer (frictionless): gravity tilted by theta -> centroid a_x = g sin(theta) for EVERY
  theta, starting from rest; NEXUS sum F_x / N = g sin(theta).
  With Coulomb mu = 0.3 it would stick for theta < atan(0.3) = 16.7 deg.
"""
import numpy as np

from common import G, R_P, gt_args, gt_run, gt_springs, lattice, nexus_force, nexus_model, nexus_scene, floor_grid

args = gt_args(1)
blk = lattice(4, 3, 4, 0.1, origin=(-0.15, R_P, -0.15))
oid = np.zeros(len(blk), np.int64)
edges, rest, eoid = gt_springs([blk], args)
kv = np.array([500.0], np.float32)
T, dt = 49, float(args.dt)
print(f"block: {len(blk)} particles, {len(edges)} springs; GT substeps {args.substeps}, dt {dt:.4f}")


def nexus_sum_fx(x_state, gravity, seeds=(None, 0, 1, 2)):
    rng = np.random.default_rng(1)
    x, types, oid_all, env_n, n_dyn = nexus_scene([x_state], floor_grid(32, 1.0))
    v = np.zeros_like(x); v[:n_dyn] = rng.normal(0, 1, (n_dyn, 3))
    kw = dict(types=types, object_id=oid_all, x_init=np.concatenate([blk, x[n_dyn:]]),
              edge_index_struct=edges.T.copy(), rest_lengths=rest.astype(np.float64),
              edge_coef_k1=(1.0 / rest).astype(np.float64), edge_object_id=eoid, k_triplet=np.array([500.0]),
              particle_radius=R_P, env_normals=env_n, gravity=np.asarray(gravity, float), gravity_on=1.0)
    out = []
    for sd in seeds:
        F, _, _ = nexus_force(nexus_model(1, sd), x, v, **kw)
        out.append((F[:n_dyn, 0].sum() / n_dyn, F[:n_dyn, 2].sum() / n_dyn, np.abs(F[:n_dyn]).max()))
    return out


# ---------------------------------------------------------------- Test 3: slide
print("\nTest 3: block on floor, pushed sideways once (v0 = 1.0 in x)")
pos = gt_run(blk, np.tile([1.0, 0.0, 0.0], (len(blk), 1)), oid, edges, rest, eoid, kv,
             np.array([0.0, -G, 0.0], np.float32), args, T)
cx = pos[:, :, 0].mean(1)
vx = np.diff(cx) / dt
miny = pos[:, :, 1].min(1)
print(f"  GT : floor contact frames {int((miny < R_P).sum())}/{T}; centroid v_x: min {vx.min():.6f}, max {vx.max():.6f}"
      f" -> distance in {(T - 1) * dt:.1f} s = {cx[-1] - cx[0]:.3f} (Coulomb mu=0.3 would stop at 0.417)")
for sd, (fx, fz, fmax) in zip(("released", 0, 1, 2), nexus_sum_fx(pos[10], (0.0, -G, 0.0))):
    print(f"  NEXUS weights {sd!s:>8}: mean F_x per particle {fx:+.2e}, F_z {fz:+.2e}  (largest single |F| {fmax:.1e})")

# ---------------------------------------------------------------- Test 4: incline via tilted gravity
print("\nTest 4: block on floor from rest, gravity tilted by theta (= a slope)")
for th in (2.0, 10.0, 30.0):
    r = np.radians(th)
    g = np.array([G * np.sin(r), -G * np.cos(r), 0.0], np.float32)
    pos = gt_run(blk, np.zeros_like(blk), oid, edges, rest, eoid, kv, g, args, T)
    cx = pos[:, :, 0].mean(1); t = np.arange(T) * dt
    a_fit = np.polyfit(t, cx, 2)[0] * 2
    fx = nexus_sum_fx(pos[10], g, seeds=(None, 0))
    stick = "stick" if np.tan(r) < 0.3 else f"slide a={G * (np.sin(r) - 0.3 * np.cos(r)):.3f}"
    print(f"  theta={th:4.1f}: g sin = {G * np.sin(r):.4f} | GT a_x = {a_fit:.4f} | NEXUS F_x/N = "
          + ", ".join(f"{f[0]:.4f}" for f in fx) + f" | Coulomb mu=0.3: {stick}")
