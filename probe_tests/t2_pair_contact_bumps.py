"""Test 2: object-object (radial, point-point) contact in NEXUS = a bumpy "egg-crate" surface.

Setup: object 1 = flat square lattice ("slab") of particles at y = 0, spacing s. Object 0 = one probe
particle at (px, h, pz). Gravity off, no structural edges, v = 0 -> only the conservative pair-contact
force (released init: k = 60000 per edge, mean-k normalised, bidirectional x0.5).
Known answers (geometry only, r_p = 0.04, contact when centre distance < 2 r_p = 0.08):
  - surface height above a lattice site = 0.08; lower between sites; a HOLE (no support at y >= 0)
    wherever the lateral distance to every site > 0.08 (e.g. cell centre when s / sqrt(2) > 0.08).
  - sliding along x at constant height: F_x is periodic with period s, zero at sites and midpoints,
    and the work over one period is 0 (conservative: the bump gives back what it takes).
"""
import numpy as np

from common import R_P, nexus_force, nexus_model, nexus_scene

model = nexus_model(2, None)


def probe_force(slab, p, vel=(0.0, 0.0, 0.0)):
    x, types, oid, env_n, n_dyn = nexus_scene([p[None], slab], None)
    v = np.zeros_like(x); v[0] = vel
    kw = dict(types=types, object_id=oid, x_init=x.copy(), edge_index_struct=np.zeros((2, 0), np.int64),
              rest_lengths=np.zeros(0), edge_coef_k1=None, edge_object_id=None, k_triplet=np.array([100.0, 100.0]),
              particle_radius=R_P, env_normals=None, gravity=np.array([0.0, -4.0, 0.0]), gravity_on=0.0)
    F, FU, FR = nexus_force(model, x, v, **kw)
    return F[0], FU[0], FR[0]


def slab_of(s, n=9):
    g = (np.arange(n) - n // 2) * s
    gx, gz = np.meshgrid(g, g, indexing="ij")
    return np.stack([gx.ravel(), np.zeros(n * n), gz.ravel()], 1)


def support_height(slab, px, pz):
    """Highest y at which the probe touches the slab (analytic, from the 2 r_p contact radius)."""
    dl2 = (slab[:, 0] - px) ** 2 + (slab[:, 2] - pz) ** 2
    ok = dl2 < (2 * R_P) ** 2
    return np.sqrt((2 * R_P) ** 2 - dl2[ok]).max() if ok.any() else np.nan


print("A) surface height of the slab as seen by a particle (site / edge-midpoint / cell-centre)")
for s in (0.06, 0.10, 0.15):
    slab = slab_of(s)
    hs = [support_height(slab, *p) for p in ((0, 0), (s / 2, 0), (s / 2, s / 2))]
    print(f"   s={s:.2f}: " + " / ".join("HOLE" if np.isnan(h) else f"{h:.4f}" for h in hs)
          + f"   bump = {hs[0] - np.nanmin(hs):.4f}" + ("  (falls through at cell centre)" if np.isnan(hs[2]) else ""))

print("\nB) probe pressed 5 mm into the s=0.06 slab, slid along x over one cell at constant height (v=0)")
s = 0.06; slab = slab_of(s); h = 0.08 - 0.005
pxs = np.linspace(0, s, 25)
F = np.array([probe_force(slab, np.array([px, h, 0.0]))[0] for px in pxs])
for i in range(0, 25, 3):
    print(f"   px/s={pxs[i] / s:4.2f}  F_x={F[i, 0]:9.2f}  F_y={F[i, 1]:9.2f}  F_x/F_y=" + (f"{F[i, 0] / F[i, 1]:+.3f}" if F[i, 1] > 1e-9 else "no contact"))
work = np.trapezoid(F[:, 0], pxs)
print(f"   work by F_x over one period = {work:.3e}  (vs max|F_x|*s = {np.abs(F[:, 0]).max() * s:.3e})")
c = F[:, 1] > 1e-9
print(f"   max |F_x|/F_y over contact points = {np.abs(F[c, 0] / F[c, 1]).max():.3f}  (a 'friction-like' ratio set by geometry, not by mu)")
