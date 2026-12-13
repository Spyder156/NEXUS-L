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
