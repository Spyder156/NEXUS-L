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


# ----------------------------------------------------------------------------- world


@dataclass
class World:
    """Bodies and their state. mass = 0 marks a static or kinematic body (infinite mass; kinematic bodies
    keep the velocity you set). mu/e: friction and restitution per body; a contact uses the pair's
    geometric-mean mu and max e unless contact_params overrides them."""
    shapes: list = field(default_factory=list)
    mass: list = field(default_factory=list)
    mu: list = field(default_factory=list)
    e: list = field(default_factory=list)
    x0: list = field(default_factory=list)
    q0: list = field(default_factory=list)
    gravity: float = 9.81
    dtype: torch.dtype = torch.float64

    def add(self, shape: Shape, mass: float, x, q=None, mu: float = 0.5, e: float = 0.0) -> int:
        self.shapes.append(shape); self.mass.append(float(mass)); self.mu.append(float(mu)); self.e.append(float(e))
        self.x0.append(torch.as_tensor(x, dtype=self.dtype))
        self.q0.append(torch.tensor([1.0, 0, 0, 0], dtype=self.dtype) if q is None else torch.as_tensor(q, dtype=self.dtype))
        return len(self.shapes) - 1

    def init_state(self):
        n = len(self.shapes)
        return {"x": torch.stack(self.x0), "q": torch.stack(self.q0),
                "v": torch.zeros(n, 3, dtype=self.dtype), "w": torch.zeros(n, 3, dtype=self.dtype)}

    def tensors(self):
        m = torch.tensor(self.mass, dtype=self.dtype)
        inv_m = torch.where(m > 0, 1.0 / m.clamp_min(1e-30), torch.zeros_like(m))
        I_b = torch.stack([inertia_body(s, mm) for s, mm in zip(self.shapes, self.mass)])
        I_b_inv = torch.stack([torch.linalg.inv(I) if mm > 0 else torch.zeros_like(I) for I, mm in zip(I_b, self.mass)])
        return m, inv_m, I_b, I_b_inv


def cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def find_contacts(world: World, st, margin: float):
    """All probe-vs-surface contacts with gap < margin. Returns dict of (C, ...) tensors.
    Pair rule: a probe of body a is tested against the surface of body b. Sphere bodies use only their own
    centre probe (exact); box-box uses both directions; planes only receive probes."""
    R = quat_to_mat(st["q"])
    rows = {k: [] for k in ("ia", "ib", "pid", "p", "n", "gap")}
    n_b = len(world.shapes)
    for a in range(n_b):
        sa = world.shapes[a]
        if sa.kind == "plane" or len(sa.probes) == 0:
            continue
        pw = st["x"][a] + sa.probes[:, :3] @ R[a].T                      # probe centres, world
        ra = sa.probes[:, 3]
        for b in range(n_b):
            if b == a:
                continue
            sb = world.shapes[b]
            if world.mass[a] == 0 and world.mass[b] == 0:
                continue
            if sb.kind == "sphere" and sa.kind != "sphere":
                continue                                               # handled from the sphere's side
            if sa.kind == "sphere" and sb.kind == "sphere" and a > b:
                continue                                               # one direction is exact
            pl = (pw - st["x"][b]) @ R[b]                              # into b's frame
            d, nl = sb.sdf_local(pl)
            gap = d - ra
            keep = gap < margin
            if not bool(keep.any()):
                continue
            nw = nl[keep] @ R[b].T
            pc = pw[keep] - nw * (ra[keep] + 0.5 * gap[keep])[:, None]  # point between the two surfaces
            k = int(keep.sum())
            rows["ia"].append(torch.full((k,), a)); rows["ib"].append(torch.full((k,), b))
            rows["pid"].append(torch.nonzero(keep)[:, 0])
            rows["p"].append(pc); rows["n"].append(nw); rows["gap"].append(gap[keep])
    if not rows["ia"]:
        return None
    return {k: torch.cat(v) for k, v in rows.items()}


def tangents(n: torch.Tensor):
    """Two unit tangents orthogonal to unit normals n (C, 3)."""
    ref = torch.where((n[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], dtype=n.dtype).expand_as(n),
                      torch.tensor([0, 0, 1.0], dtype=n.dtype).expand_as(n))
    t1 = cross(n, ref); t1 = t1 / t1.norm(dim=1, keepdim=True)
    return t1, cross(n, t1)


def step(world: World, st, h: float, f_ext=None, tau_ext=None, kin_v=None, kin_w=None, iters: int = 40,
         margin: float = 0.01, beta: float = 0.2, slop: float = 5e-4, contact_params=None, warm=None,
         warm_factor: float = 0.95, max_push: float = 0.5):
    """One time step of length h [s]. f_ext, tau_ext: (n, 3) world force [N] / torque [N m] on each body.
    kin_v, kin_w: (n, 3) velocities imposed on kinematic (mass 0) bodies. contact_params(ct) -> (mu, e) per
    contact may override the per-body values (this is where a learned head plugs in).
    warm: the previous step's contact info (ct); impulses of contacts present in both steps (same bodies and
    probe) start from warm_factor x their previous value (warm start: fewer iterations, no drift at rest).
    Returns the new state and the contact info (with impulses), which is also the next step's warm start."""
    m, inv_m, _, I_b_inv = world.tensors()
    dyn = (m > 0)
    R = quat_to_mat(st["q"])
    I_w_inv = R @ I_b_inv @ R.transpose(1, 2)                          # world-frame inverse inertia
    I_w = R @ torch.stack([inertia_body(s, mm) for s, mm in zip(world.shapes, world.mass)]) @ R.transpose(1, 2)
    v, w = st["v"].clone(), st["w"].clone()
    g = torch.tensor([0.0, -world.gravity, 0.0], dtype=world.dtype)
    F = torch.zeros_like(v) if f_ext is None else f_ext
    T = torch.zeros_like(w) if tau_ext is None else tau_ext
    # 1) free motion (dynamic bodies); kinematic bodies take their imposed velocity
    v = torch.where(dyn[:, None], v + h * (g + F * inv_m[:, None]), v if kin_v is None else kin_v)
    gyro = cross(w, (I_w @ w[..., None])[..., 0])
    w = torch.where(dyn[:, None], w + h * (I_w_inv @ (T - gyro)[..., None])[..., 0], w if kin_w is None else kin_w)

    ct = find_contacts(world, st, margin)
    if ct is not None:
        ia, ib, n, gap = ct["ia"], ct["ib"], ct["n"], ct["gap"]
        ra, rb = ct["p"] - st["x"][ia], ct["p"] - st["x"][ib]
        t1, t2 = tangents(n)
        if contact_params is None:
            mu_b = torch.tensor(world.mu, dtype=world.dtype); e_b = torch.tensor(world.e, dtype=world.dtype)
            mu = torch.sqrt(mu_b[ia] * mu_b[ib]); e = torch.maximum(e_b[ia], e_b[ib])
        else:
            mu, e = contact_params(ct)
        # mass splitting: each body's inverse mass/inertia scaled by its number of contacts
        cnt = torch.zeros(len(m), dtype=world.dtype).index_add_(0, ia, torch.ones_like(gap)).index_add_(0, ib, torch.ones_like(gap))

        def k_eff(d):
            ja, jb = cross(ra, d), cross(rb, d)
            ka = inv_m[ia] + (ja * (I_w_inv[ia] @ ja[..., None])[..., 0]).sum(1)
            kb = inv_m[ib] + (jb * (I_w_inv[ib] @ jb[..., None])[..., 0]).sum(1)
            return (cnt[ia] * ka + cnt[ib] * kb).clamp_min(1e-12)

        Kn, Kt1, Kt2 = k_eff(n), k_eff(t1), k_eff(t2)

        def relvel(v_, w_):
            return (v_[ia] + cross(w_[ia], ra)) - (v_[ib] + cross(w_[ib], rb))

        un0 = (relvel(v, w) * n).sum(1)
        # normal velocity target, continuous in gap (speculative contacts): an open gap may close exactly
        # within this step (u_n >= -gap/h); overlap beyond the slop is pushed out at rate beta; a real impact
        # (fast approach that closes the gap this step) bounces back with e * approach speed.
        approach = (-un0).clamp_min(0.0)
        will_hit = approach * h > gap
        bounce_on = will_hit & (approach > 2 * world.gravity * h)
        push_out = (beta * (-gap - slop).clamp_min(0.0) / h).clamp_max(max_push)   # overlap push-out speed capped [m/s]
        base = torch.where(gap > 0, -gap / h, push_out)
        target = torch.where(bounce_on, torch.maximum(e * approach, base), base)
        ln = torch.zeros_like(gap); lt1 = torch.zeros_like(gap); lt2 = torch.zeros_like(gap)
        nb_ = len(world.shapes)
        key = (ia * nb_ + ib) * 1_000_000 + ct["pid"]
        if warm is not None and "key" in warm:
            order = torch.argsort(warm["key"]); ks = warm["key"][order]
            pos = torch.searchsorted(ks, key).clamp_max(len(ks) - 1)
            hitk = ks[pos] == key
            src = order[pos]
            ln = torch.where(hitk, warm_factor * warm["ln"][src], ln)
            Pt_old = warm_factor * warm["Pt"][src]
            lt1 = torch.where(hitk, (Pt_old * t1).sum(1), lt1); lt2 = torch.where(hitk, (Pt_old * t2).sum(1), lt2)
            cap = mu * ln; mag0 = torch.sqrt(lt1 * lt1 + lt2 * lt2 + 1e-30); s0 = torch.clamp(cap / mag0, max=1.0)
            lt1, lt2 = lt1 * s0, lt2 * s0
            P0 = ln[:, None] * n + lt1[:, None] * t1 + lt2[:, None] * t2
            dv = torch.zeros_like(v).index_add_(0, ia, P0).index_add_(0, ib, -P0) * inv_m[:, None]
            L = torch.zeros_like(w).index_add_(0, ia, cross(ra, P0)).index_add_(0, ib, -cross(rb, P0))
            v = v + torch.where(dyn[:, None], dv, torch.zeros_like(dv))
            w = w + torch.where(dyn[:, None], (I_w_inv @ L[..., None])[..., 0], torch.zeros_like(L))
        for _ in range(iters):
            u = relvel(v, w)
            ln_new = (ln + (target - (u * n).sum(1)) / Kn).clamp_min(0.0)
            a1 = lt1 - (u * t1).sum(1) / Kt1
            a2 = lt2 - (u * t2).sum(1) / Kt2
            mag = torch.sqrt(a1 * a1 + a2 * a2 + 1e-30)
            s = torch.clamp(mu * ln_new / mag, max=1.0)               # Coulomb cone projection
            a1, a2 = a1 * s, a2 * s
            P = (ln_new - ln)[:, None] * n + (a1 - lt1)[:, None] * t1 + (a2 - lt2)[:, None] * t2
            ln, lt1, lt2 = ln_new, a1, a2
            dv = torch.zeros_like(v).index_add_(0, ia, P).index_add_(0, ib, -P) * inv_m[:, None]
            L = torch.zeros_like(w).index_add_(0, ia, cross(ra, P)).index_add_(0, ib, -cross(rb, P))
            v = v + torch.where(dyn[:, None], dv, torch.zeros_like(dv))
            w = w + torch.where(dyn[:, None], (I_w_inv @ L[..., None])[..., 0], torch.zeros_like(L))
        ct.update({"ln": ln, "lt1": lt1, "lt2": lt2, "mu": mu, "e": e, "key": key,
                   "Pt": lt1[:, None] * t1 + lt2[:, None] * t2})
    # 3) integrate pose
    x = st["x"] + h * v
    q = quat_mul(quat_exp(h * w), st["q"])
    q = q / q.norm(dim=1, keepdim=True)
    return {"x": x, "q": q, "v": v, "w": w}, ct
