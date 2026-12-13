"""Stand-in geometry for the data builder (PhysCtrl .h5 files are not available locally).

Writes N_SHAPES h5 files, each with dataset "x": (8000, 3) float32 points sampled uniformly INSIDE a
primitive solid (volume sampling, like MPM particles). The builder then farthest-point samples 128 of
them and rescales the object to diameter 1, so absolute size here does not matter.
Shapes: box, ellipsoid, cylinder, capsule, cone, L-shape, wedge, thick ring; random proportions.
"""
import pathlib
import sys

import h5py
import numpy as np

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/media/raghav/HardDrive1/NEXUS_Friction/shapes_h5")
N_SHAPES, N_PTS = 120, 8000
rng = np.random.default_rng(2026)


def inside(kind, p, a):
    x, y, z = p[:, 0] / a[0], p[:, 1] / a[1], p[:, 2] / a[2]          # normalised coords in [-1, 1]
    if kind == "box":
        return np.ones(len(p), bool)
    if kind == "ellipsoid":
        return x ** 2 + y ** 2 + z ** 2 <= 1
    if kind == "cylinder":
        return x ** 2 + z ** 2 <= 1
    if kind == "capsule":
        yc = np.clip(y, -0.5, 0.5)
        return x ** 2 + (2 * (y - yc)) ** 2 + z ** 2 <= 1
    if kind == "cone":
        return np.sqrt(x ** 2 + z ** 2) <= (1 - y) / 2
    if kind == "lshape":
        return ~((x > 0) & (y > 0))
    if kind == "wedge":
        return y <= -x
    if kind == "ring":
        r = np.sqrt(x ** 2 + z ** 2)
        return (r >= 0.45) & (r <= 1)
    raise ValueError(kind)


kinds = ["box", "ellipsoid", "cylinder", "capsule", "cone", "lshape", "wedge", "ring"]
OUT.mkdir(parents=True, exist_ok=True)
for i in range(N_SHAPES):
    kind = kinds[i % len(kinds)]
    a = rng.uniform(0.25, 1.0, 3)                                       # half-extents
    pts = []
    while sum(len(q) for q in pts) < N_PTS:
        p = rng.uniform(-1, 1, (20000, 3)) * a
        pts.append(p[inside(kind, p, a)])
    x = np.concatenate(pts)[:N_PTS].astype(np.float32)
    with h5py.File(OUT / f"shape_{i:03d}_{kind}.h5", "w") as f:
        f.create_dataset("x", data=x)
print(f"wrote {N_SHAPES} shapes to {OUT}")
