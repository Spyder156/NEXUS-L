"""Rebuild a MuJoCo push episode (mujoco_truth.py) in our rigid engine and roll it out.

Bodies: 0 floor (plane), 1 box A, 2 box B, 3 finger (kinematic sphere r = 1 cm, moves at finger_v until
push_time, then stops). All in our frame (+y up, SI). Returns box poses at the episode's 24 fps frames.
"""
import numpy as np
import torch

from engine import Shape, World, quat_to_mat, step


def build(ep, mu=None, n_per_edge=5, dtype=torch.float64):
    mu = float(ep["mu"]) if mu is None else mu
    w = World(gravity=9.81, dtype=dtype)
    w.add(Shape.plane(dtype), 0.0, [0, 0, 0], mu=mu)
    for b in range(2):
        hx, hy, hz = ep["half"][b]
        w.add(Shape.box(hx, hy, hz, n_per_edge, dtype), float(ep["mass"][b]), ep["x"][0, b], ep["q"][0, b], mu=mu)
    w.add(Shape.sphere(float(ep["finger_r"]), dtype), 0.0, ep["finger_x"][0], mu=mu)
    return w


def rollout(ep, sub=4, iters=40, contact_params=None, mu=None, frames=None):
    """Roll out with `sub` steps per 1/24 s frame. Returns x (T, 2, 3), q (T, 2, 4) for boxes A, B."""
    w = build(ep, mu)
    st = w.init_state()
    fps = int(ep["fps"]); h = 1.0 / fps / sub
    T = len(ep["x"]) if frames is None else frames + 1
    fv = torch.tensor(np.asarray(ep["finger_v"]), dtype=w.dtype)
    xs, qs, ct = [st["x"][1:3].clone()], [st["q"][1:3].clone()], None
    for k in range(T - 1):
        for s in range(sub):
            t = (k * sub + s) * h
            kv = torch.zeros(4, 3, dtype=w.dtype)
            if t < float(ep["push_time"]):
                kv[3] = fv
            st, ct = step(w, st, h, kin_v=kv, kin_w=torch.zeros(4, 3, dtype=w.dtype), iters=iters, warm=ct,
                          contact_params=contact_params)
        xs.append(st["x"][1:3].clone()); qs.append(st["q"][1:3].clone())
    return torch.stack(xs), torch.stack(qs)


def yaw_deg(q):
    """Rotation angle about world +y of unit quaternions (..., 4) wxyz, degrees, for near-upright boxes."""
    q = torch.as_tensor(q)
    R = quat_to_mat(q)
    return torch.rad2deg(torch.atan2(R[..., 0, 2], R[..., 0, 0]))


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def errors(ep, x, q):
    """Per-frame errors vs MuJoCo: position [mm] of A and B (floor plane), yaw [deg] of A and B."""
    xt = torch.as_tensor(ep["x"]); qt = torch.as_tensor(ep["q"])
    T = len(x)
    dpos = 1000 * (x[:, :, [0, 2]] - xt[:T, :, [0, 2]]).norm(dim=-1)      # (T, 2)
    dyaw = wrap(yaw_deg(q) - yaw_deg(qt[:T])).abs()                       # (T, 2)
    return dpos, dyaw
