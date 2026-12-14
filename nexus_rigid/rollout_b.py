"""Load MuJoCo episodes (mj_scenes.py / mujoco_truth.py format) into the batched engine and roll them out.

Frames are 1/24 s; `sub` engine steps per frame. A rollout starts from the TRUE state at frame t0 of each
episode (pose + velocities from MuJoCo) and runs H frames closed loop.
Markers: per object 7 body-frame points (centre, +-ext along each axis), ext = half extents (box),
r (sphere), (r, half_len + r, r) (capsule). Marker distance = combined position + rotation error, metres.
"""
import glob

import numpy as np
import torch

from engine_b import BOX, CAPSULE, SPHERE, Batch, step


def load(pattern, limit=None):
    eps = []
    for f in sorted(glob.glob(pattern))[: limit]:
        d = dict(np.load(f, allow_pickle=True))
        if "kind" not in d:                                    # mujoco_truth.py push episodes: boxes, no inertia saved
            d["kind"] = np.array([BOX, BOX]); d["size"] = d["half"]
            d["inertia"] = np.stack([m / 3.0 * np.array([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])
                                     for m, h in zip(d["mass"], d["half"])])
        d["path"] = f
        eps.append(d)
    return eps


def markers_local(B: Batch, dtype):
    """(n, 7, 3) body-frame marker points for every body (floor/finger rows unused)."""
    ext = B.size.clone()
    ext = torch.where((B.kind == SPHERE)[:, None], B.size[:, :1].expand(-1, 3), ext)
    cap = torch.stack([B.size[:, 0], B.size[:, 1] + B.size[:, 0], B.size[:, 0]], 1)
    ext = torch.where((B.kind == CAPSULE)[:, None], cap, ext)
    eye = torch.eye(3, dtype=dtype, device=B.device)
    pts = torch.cat([torch.zeros(1, 3, dtype=dtype, device=B.device), eye, -eye], 0)   # (7, 3)
    return pts[None] * ext[:, None, :]


def world_markers(x, q, M):
    from engine import quat_to_mat
    R = quat_to_mat(q)
    return x[:, None, :] + (R[:, None] @ M[..., None])[..., 0]


def obj_index(S, device):
    """Indices of objects A and B in the flattened body list: (S, 2)."""
    s = torch.arange(S, device=device)
    return torch.stack([4 * s + 1, 4 * s + 2], 1)


def init_state(B: Batch, eps, t0s):
    S, dev, dt = B.S, B.device, B.dtype
    x = torch.zeros(B.n, 3, dtype=dt, device=dev); q = torch.zeros(B.n, 4, dtype=dt, device=dev); q[:, 0] = 1
    v = torch.zeros_like(x); w = torch.zeros_like(x)
    for s, (ep, t0) in enumerate(zip(eps, t0s)):
        for j in range(2):
            i = 4 * s + 1 + j
            x[i] = torch.as_tensor(ep["x"][t0, j]); q[i] = torch.as_tensor(ep["q"][t0, j])
            v[i] = torch.as_tensor(ep["v"][t0, j]); w[i] = torch.as_tensor(ep["w"][t0, j])
        x[4 * s + 3] = torch.as_tensor(ep["finger_x"][t0])
    return {"x": x, "q": q, "v": v, "w": w}


def truth(eps, t0s, H, B: Batch):
    """True x, q of objects for frames t0..t0+H: (H+1, S, 2, 3/4)."""
    xs = np.stack([ep["x"][t0:t0 + H + 1] for ep, t0 in zip(eps, t0s)], 1)
    qs = np.stack([ep["q"][t0:t0 + H + 1] for ep, t0 in zip(eps, t0s)], 1)
    return torch.as_tensor(xs, dtype=B.dtype, device=B.device), torch.as_tensor(qs, dtype=B.dtype, device=B.device)


def rollout(B: Batch, eps, t0s, H, sub=4, params_fn=None, iters=20, grad=False):
    """Predicted object x, q for frames t0..t0+H: (H+1, S, 2, 3/4)."""
    fps = 24.0; h = 1.0 / fps / sub
    st = init_state(B, eps, t0s)
    fv = torch.as_tensor(np.stack([ep["finger_v"] for ep in eps]), dtype=B.dtype, device=B.device)
    tpush = torch.as_tensor([float(ep["push_time"]) for ep in eps], dtype=B.dtype, device=B.device)
    t_start = torch.as_tensor([t0 / fps for t0 in t0s], dtype=B.dtype, device=B.device)
    oi = obj_index(B.S, B.device)
    xs, qs, warm = [st["x"][oi]], [st["q"][oi]], None
    fing = 4 * torch.arange(B.S, device=B.device) + 3
    with torch.set_grad_enabled(grad):
        for k in range(H):
            for s_ in range(sub):
                t = t_start + (k * sub + s_) * h
                kin_v = torch.zeros(B.n, 3, dtype=B.dtype, device=B.device)
                kin_v = kin_v.index_put((fing,), torch.where((t < tpush)[:, None], fv, torch.zeros_like(fv)))
                st, warm = step(B, st, h, kin_v, warm=warm, params_fn=params_fn, iters=iters)
                warm = {"ln": warm["ln"].detach(), "lt": warm["lt"].detach()} if not grad else warm
            xs.append(st["x"][oi]); qs.append(st["q"][oi])
    return torch.stack(xs), torch.stack(qs)


def marker_err(B: Batch, xp, qp, xt, qt):
    """Mean marker distance per frame and object: (H+1, S, 2), metres."""
    M = markers_local(B, B.dtype)[obj_index(B.S, B.device)]               # (S, 2, 7, 3)
    T, S = xp.shape[:2]
    mp = world_markers(xp.reshape(-1, 3), qp.reshape(-1, 4), M[None].expand(T, -1, -1, -1, -1).reshape(-1, 7, 3))
    mt = world_markers(xt.reshape(-1, 3), qt.reshape(-1, 4), M[None].expand(T, -1, -1, -1, -1).reshape(-1, 7, 3))
    return (mp - mt).norm(dim=-1).mean(-1).reshape(T, S, 2)
