"""Test 1: direction of NEXUS's floor contact force (released code, flat floor y = 0).

Claim under test: the floor contact uses gap = (x_i - x_e) . n_e, so the force on every particle is
along n_e = +y, even though its 8 floor edges are angled. Known answer: tangential (x, z) force = 0.
Setup: 64 object particles all inside the contact margin (y < r_p), random velocities (sideways and
closing), gravity off, no structural edges -> the only forces are floor contact energy + floor damping.
"""
import numpy as np

from common import R_P, floor_grid, nexus_force, nexus_model, nexus_scene

rng = np.random.default_rng(0)
N = 64
obj = np.stack([rng.uniform(-0.6, 0.6, N), rng.uniform(0.0, 0.035, N), rng.uniform(-0.6, 0.6, N)], 1)
x, types, oid, env_n, n_dyn = nexus_scene([obj], floor_grid(32, 1.0))
v = np.zeros_like(x)
v[:n_dyn] = rng.normal(0, 1, (n_dyn, 3))
v[: n_dyn // 2, 1] = -np.abs(v[: n_dyn // 2, 1])  # half the particles closing on the floor
kw = dict(types=types, object_id=oid, x_init=x.copy(), edge_index_struct=np.zeros((2, 0), np.int64),
          rest_lengths=np.zeros(0), edge_coef_k1=None, edge_object_id=None, k_triplet=np.array([100.0]),
          particle_radius=R_P, env_normals=env_n, gravity=np.array([0.0, -4.0, 0.0]), gravity_on=0.0)

# geometry of the 8 floor edges per particle (same kNN as NEXUS _floor_contact_edges)
env = x[n_dyn:]
d = np.linalg.norm(obj[:, None] - env[None], axis=-1)
nn = np.argsort(d, 1)[:, :8]
dx = obj[:, None] - env[nn]                                    # (N, 8, 3) edge vectors floor -> particle
ang = np.degrees(np.arccos(np.clip(dx[..., 1] / np.linalg.norm(dx, axis=-1), -1, 1)))
print(f"floor edge angle from the normal: mean {ang.mean():.1f} deg, min {ang.min():.1f}, max {ang.max():.1f}")

print(f"{'weights':<22}{'max|F_tangential|':>20}{'max|F_normal|':>16}{'ratio':>12}")
for coef_detach in (True, False):
    for seed in (None, 0, 1, 2, 3, 4):
        if not coef_detach and seed is None:
            continue
        F, _, _ = nexus_force(nexus_model(1, seed, coef_detach), x, v, **kw)
        Ft = np.linalg.norm(F[:n_dyn][:, [0, 2]], axis=1).max()
        Fn = np.abs(F[:n_dyn, 1]).max()
        name = ("released-init" if seed is None else f"random seed {seed}") + ("" if coef_detach else " NO-detach")
        print(f"{name:<22}{Ft:>20.3e}{Fn:>16.3e}{Ft / Fn:>12.2e}")
