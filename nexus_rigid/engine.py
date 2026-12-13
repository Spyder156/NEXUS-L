"""Rigid-body NEXUS core: Newton-Euler bodies + contact as velocity-level constraints (Moreau time-stepping).

Every object is a rigid body: pose (x, q) + twist (v, w). It cannot squash; rigidity is in the coordinates.
Each step:
  1. free motion: v* = v + h (g + F/m),  w* = w + h I_w^-1 (tau - w x I_w w)
  2. contact impulses lambda per contact point, solved by projected Jacobi iterations with mass splitting
     (Tonge et al. 2012): lambda_n >= 0 (push only), separating speed >= restitution target, and friction
     |lambda_t| <= mu lambda_n (Coulomb cone; sticks exactly when it can). Never adds energy except the small
     penetration-correction bias.
  3. integrate: x += h v,  q <- exp(h w) q   (q stays a unit quaternion -> R stays a rotation)

Conventions:
  world frame right-handed, +y up, gravity (0, -g, 0); SI units (m, kg, s).
  q = (w, x, y, z) unit quaternion, rotates body-frame vectors to world: p_world = x + R(q) p_body.
  w (omega) = angular velocity in WORLD frame, rad/s.
  contact normal n points from body b (whose surface is tested) towards body a (whose probe touches it);
  gap < 0 = penetration, metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

# ----------------------------------------------------------------------------- rotations


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product, (..., 4) wxyz."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) unit wxyz -> (..., 3, 3) rotation, body -> world."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Rotation vector (..., 3) [rad] -> unit quaternion (..., 4)."""
    ang = rotvec.norm(dim=-1, keepdim=True)
    half = 0.5 * ang
    k = torch.where(ang > 1e-12, torch.sin(half) / ang.clamp_min(1e-12), 0.5 - ang * ang / 48.0)
    return torch.cat([torch.cos(half), rotvec * k], -1)


def axis_angle_quat(axis, angle: float, dtype=torch.float64) -> torch.Tensor:
    a = torch.as_tensor(axis, dtype=dtype)
    return quat_exp(a / a.norm() * angle)


# ----------------------------------------------------------------------------- shapes


@dataclass
class Shape:
    """kind: 'sphere' (size = [r]), 'box' (size = half extents [hx, hy, hz]), 'plane' (y = 0 of the body
    frame, normal +y_body; static only). probes: (P, 4) body-frame contact probes (xyz, radius)."""
    kind: str
    size: torch.Tensor
    probes: torch.Tensor

    @staticmethod
    def sphere(r: float, dtype=torch.float64) -> "Shape":
        return Shape("sphere", torch.tensor([r], dtype=dtype), torch.tensor([[0.0, 0.0, 0.0, r]], dtype=dtype))

    @staticmethod
    def box(hx: float, hy: float, hz: float, n_per_edge: int = 5, dtype=torch.float64) -> "Shape":
        """Probes: an n x n grid on every face (corners and edges included), radius 0."""
        h = torch.tensor([hx, hy, hz], dtype=dtype)
        g = torch.linspace(-1.0, 1.0, n_per_edge, dtype=dtype)
        pts = []
        for ax in range(3):
            o = [i for i in range(3) if i != ax]
            u, w = torch.meshgrid(g, g, indexing="ij")
            for s in (-1.0, 1.0):
                p = torch.zeros(u.numel(), 3, dtype=dtype)
                p[:, ax] = s; p[:, o[0]] = u.reshape(-1); p[:, o[1]] = w.reshape(-1)
                pts.append(p)
        p = torch.unique(torch.cat(pts).mul(1e6).round().div(1e6), dim=0) * h
        return Shape("box", h, torch.cat([p, torch.zeros(len(p), 1, dtype=dtype)], 1))

    @staticmethod
    def plane(dtype=torch.float64) -> "Shape":
        return Shape("plane", torch.zeros(1, dtype=dtype), torch.zeros(0, 4, dtype=dtype))

    def sdf_local(self, p: torch.Tensor):
        """Signed distance (P,) and outward unit normal (P, 3) of body-frame points p (P, 3)."""
        if self.kind == "plane":
            n = torch.zeros_like(p); n[:, 1] = 1.0
            return p[:, 1], n
        if self.kind == "sphere":
            d = p.norm(dim=1)
            return d - self.size[0], p / d.clamp_min(1e-12)[:, None]
        if self.kind == "box":
            qd = p.abs() - self.size                                # per-axis distance outside the slab
            out = qd.clamp_min(0.0)
            outside = out.norm(dim=1)
            inside = qd.max(dim=1).values.clamp_max(0.0)
            d = outside + inside
            n_out = torch.sign(p) * out / outside.clamp_min(1e-12)[:, None]
            ax = qd.argmax(dim=1)
            n_in = torch.zeros_like(p)
            n_in[torch.arange(len(p)), ax] = torch.sign(p[torch.arange(len(p)), ax])
            n = torch.where((outside > 1e-12)[:, None], n_out, n_in)
            return d, n
        raise ValueError(self.kind)


def inertia_body(shape: Shape, mass: float) -> torch.Tensor:
    """Body-frame inertia tensor (3, 3), uniform density, about the centre."""
    if shape.kind == "sphere":
        i = 0.4 * mass * shape.size[0] ** 2
        return torch.eye(3, dtype=shape.size.dtype) * i
    if shape.kind == "box":
        a, b, c = (2 * shape.size).tolist()
        return torch.diag(torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b], dtype=shape.size.dtype)) * mass / 12.0
    return torch.zeros(3, 3, dtype=shape.size.dtype)
