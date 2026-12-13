"""Test 5: what "friction" does object-object (radial) contact give? GT simulator, dynamic runs.

Scene: block B (40x2x6 lattice, long in x) on the frictionless floor, block A (3x2x3) on top of B near
its -x end, so A has ~34 lattice cells of B to slide over. Same spacing s
for both; A's bottom particles sit in B's pockets (offset s/2 in x and z). k = 500, gravity (0,-4,0).
Frames 0-11 settle, then:
  5a  s = 0.15 (the data's own spacing, test 2c): does A even stay on top of B?
  5b  push every A particle with f = rho * g in +x (frames 12-48). Coulomb: A locks to B while the
      needed ratio mu_req = rho * N_B / (N_A + N_B) is below mu, slides above it. Measure A's slip
      relative to B.
  5c  kick A sideways once (relative speed u0) at frame 12. Coulomb: the slip speed falls LINEARLY and
      stops; a slow kick stops sooner relative to its speed. Viscous drag: EXPONENTIAL decay, same
      fraction left for any u0.
"""
import numpy as np

from common import G, R_P, gt_args, gt_run, gt_springs, lattice

args = gt_args(2)
T, dt = 49, float(args.dt)
kv = np.array([500.0, 500.0], np.float32)


NBX, NBZ = 40, 6  # both even: B sites at half-integer multiples of s


def scene(s, nest=True):
    B = lattice(NBX, 2, NBZ, s, origin=(-(NBX - 1) * s / 2, R_P, -(NBZ - 1) * s / 2))
    y_top = R_P + s
    dl = s / np.sqrt(2)                                          # lateral distance pocket -> 4 sites
    h = np.sqrt(max((2 * R_P) ** 2 - dl ** 2, 0.0)) if nest else 0.0
    h = h if h > 0 else 0.02                                     # no support in pocket: start 2 cm above
    # B sites sit at (i - (n-1)/2) * s: half-integer multiples of s for even n. A's 3x3 sites at
    # integer multiples of s are then exactly over B's pockets (lateral distance s/sqrt(2) to 4 sites).
    A = lattice(3, 2, 3, s, origin=(-16 * s, y_top + h, -s))
    x = np.concatenate([A, B]); oid = np.r_[np.zeros(len(A), np.int64), np.ones(len(B), np.int64)]
    edges, rest, eoid = gt_springs([A, B], args)
    top = B[np.isclose(B[:, 1], y_top)]; bot = A[np.isclose(A[:, 1], A[:, 1].min())]
    lat = np.linalg.norm((bot[:, None] - top[None])[..., [0, 2]], axis=-1).min(1)
    assert np.allclose(lat, dl), f'A not over pockets: lateral {lat.min():.4f} vs {dl:.4f}'
    return x, oid, edges, rest, eoid, len(A), len(B)


def run(s, ext=None, kick=None):
    x, oid, edges, rest, eoid, nA, nB = scene(s)
    ext_fn = (lambda t: ext if t >= 12 else None) if ext is not None else None
    kick_fn = (lambda t, v: v + kick if t == 12 else v) if kick is not None else None
    pos = gt_run(x, np.zeros_like(x), oid, edges, rest, eoid, kv, np.array([0, -G, 0], np.float32), args, T,
                 ext_fn=ext_fn, kick_fn=kick_fn)
    rel = pos[:, :nA, 0].mean(1) - pos[:, nA:, 0].mean(1)       # A centroid x relative to B centroid x
    a_bot = pos[:, :nA, 1].min(1); b_top = pos[:, nA:, 1].max(1)
    # A still on B: not fallen below B's top (off/through) AND A's centroid still over B's x-extent
    a_cx = pos[:, :nA, 0].mean(1)
    on_b = (a_bot > b_top - s / 2) & (a_cx > pos[:, nA:, 0].min(1)) & (a_cx < pos[:, nA:, 0].max(1))
    return pos, rel, nA, nB, on_b


# ---------------------------------------------------------------- 5a
print("5a) s = 0.15: A placed over B's pockets, then released")
pos, rel, nA, nB, on_b = run(0.15)
dAB = np.array([np.linalg.norm(p[:nA, None] - p[None, nA:], axis=-1).min() for p in pos])
print(f"    A bottom y: start {pos[0, :nA, 1].min():.3f} -> end {pos[-1, :nA, 1].min():.3f} (floor contact at y<{R_P}); "
      f"B top layer y = {R_P + 0.15:.3f}; closest A-B centre distance ever = {dAB.min():.3f} (touch if < {2 * R_P})")

# ---------------------------------------------------------------- 5b
for s in (0.06, 0.10):
    print(f"\n5b) s = {s:.2f}: push A with rho*g per particle from frame 12; A's slip relative to B after 1.5 s")
    for rho in (0.05, 0.1, 0.2, 0.4, 0.8):
        x, *_ , nA, nB = scene(s)
        ext = np.zeros_like(x); ext[:nA, 0] = rho * G
        pos, rel, nA, nB, on_b = run(s, ext=ext)
        slip = rel[-1] - rel[12]
        off = "" if on_b.all() else f"  [A left B at t={(np.argmin(on_b) - 12) * dt:.2f}s]"
        print(f"    rho={rho:4.2f} (mu_req={rho * nB / (nA + nB):.3f}): slip = {slip:+.4f}  ({slip / s:+.2f} lattice cells)"
              f"  -> {'LOCKED' if abs(slip) < s / 2 else 'SLIDES'}{off}")

# ---------------------------------------------------------------- 5c
s = 0.06
print(f"\n5c) s = {s:.2f}: kick A sideways at frame 12; slip speed left (fraction of u0) vs time after kick")
for u0 in (0.25, 0.5, 1.0):
    x, *_ , nA, nB = scene(s)
    kick = np.zeros_like(x); kick[:nA, 0] = u0 * (nA + nB) / nB  # so the initial RELATIVE speed is u0 (momentum shared)
    pos, rel, nA, nB, on_b = run(s, kick=kick)
    u = np.diff(rel) / dt
    idx = [12, 14, 18, 24, 30, 36, 42, 47]
    print(f"    u0={u0:4.2f}: " + "  ".join(f"t={(i - 12) * dt:.2f}s:{u[i] / u0:+.2f}" + ("" if on_b[i + 1] else "(off B)")
                                         for i in idx))
