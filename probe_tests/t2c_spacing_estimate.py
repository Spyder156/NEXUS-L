"""Test 2c: typical particle spacing in the multi-object data (128 particles/object, diameter 1,
farthest-point sampled by their builder), vs the 2 r_p = 0.08 contact diameter.
ASSUMPTION: PhysCtrl h5 points are either volume- or surface-sampled; both shown. Shapes: sphere, cube."""
import numpy as np
from common import gt, R_P

rng = np.random.default_rng(0)
def nn_spacing(p):
    q, _ = gt.farthest_point_sample(p.astype(np.float32), 128, 0)
    q, _, _ = gt.normalize_object(q, 1.0)
    d = np.linalg.norm(q[:, None] - q[None], axis=-1); np.fill_diagonal(d, np.inf)
    return np.median(d.min(1))
u = rng.normal(size=(20000, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
shapes = {
    "sphere volume": u * rng.uniform(0, 1, (20000, 1)) ** (1 / 3),
    "sphere surface": u,
    "cube volume": rng.uniform(-1, 1, (20000, 3)),
    "cube surface": (lambda c: (c.__setitem__((np.arange(20000), rng.integers(0, 3, 20000)), rng.choice([-1, 1], 20000)), c)[1])(rng.uniform(-1, 1, (20000, 3))),
}
for k, p in shapes.items():
    print(f"{k:<16} median NN spacing = {nn_spacing(p):.3f}   (contact diameter 2r_p = {2 * R_P:.2f})")
