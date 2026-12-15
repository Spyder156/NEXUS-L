"""Batched rigid-body engine: many independent scenes stepped together (same physics as engine.py).

Each scene has 4 bodies: 0 floor (static plane), 1 object A, 2 object B, 3 finger (kinematic sphere).
All bodies of all scenes are flattened into one list; contacts are only ever looked for inside a scene.
Contact candidates are fixed per batch: a "row" = (probe p of body a, target body b). Each step computes
every row's gap against b's exact signed distance (plane / sphere / box / capsule), and the rows with
gap < margin are active contacts. Impulses live on rows, so the previous step's impulse on the same row
is the warm start.

Contact law per active row (velocity level, projected Jacobi with mass splitting, as engine.py):
  normal:   lambda_n >= 0,  u_n = target - gamma * lambda_n   (gamma = soft * K_n: learned softness; 0 = hard)
  target:   bounce e * approach on impact, -gap/h for open gaps, beta*(pen - slop)/h push-out
  friction: |lambda_t| <= mu * lambda_n   (Coulomb cone; sticks exactly when it can)
mu, e, soft come per row from `params_fn(features)` (the learned head) or default to (scene mu, 0, 0).

Conventions: +y up, SI, q = wxyz body->world, w = world angular velocity, normal n points from the
target body b towards the probe body a, gap < 0 = penetration.
Kinds: 0 plane, 1 sphere (size [r]), 2 box (half extents), 3 capsule (size [r, half_len], axis = body y).
"""
from __future__ import annotations

import torch

from engine import quat_exp, quat_mul, quat_to_mat

PLANE, SPHERE, BOX, CAPSULE = 0, 1, 2, 3


def cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def box_probes(h, n=3):
    g = torch.linspace(-1.0, 1.0, n, dtype=h.dtype)
    pts = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        u, w = torch.meshgrid(g, g, indexing="ij")
        for s in (-1.0, 1.0):
            p = torch.zeros(u.numel(), 3, dtype=h.dtype)
            p[:, ax] = s; p[:, o[0]] = u.reshape(-1); p[:, o[1]] = w.reshape(-1)
            pts.append(p)
    return torch.unique(torch.cat(pts).mul(1e6).round().div(1e6), dim=0) * h


def probes_of(kind, size, dtype, n_box=3, n_caps=5):
    """Body-frame probes (P, 3) and radii (P,)."""
    if kind == SPHERE:
        return torch.zeros(1, 3, dtype=dtype), size[:1].clone()
    if kind == BOX:
        p = box_probes(size, n_box); return p, torch.zeros(len(p), dtype=dtype)
    if kind == CAPSULE:
        y = torch.linspace(-float(size[1]), float(size[1]), n_caps, dtype=dtype)
        p = torch.zeros(n_caps, 3, dtype=dtype); p[:, 1] = y
        return p, torch.full((n_caps,), float(size[0]), dtype=dtype)
    return torch.zeros(0, 3, dtype=dtype), torch.zeros(0, dtype=dtype)


def sdf(kind, size, p):
    """Signed distance (R,) and outward unit normal (R, 3) of body-frame points p (R, 3) for per-row
    target kind (R,) and size (R, 3). All kinds evaluated, then selected."""
    one = torch.ones_like(p[:, 0])
    # plane
    d_pl, n_pl = p[:, 1], torch.stack([0 * one, one, 0 * one], 1)
    # sphere
    ns = p.norm(dim=1).clamp_min(1e-12)
    d_sp, n_sp = ns - size[:, 0], p / ns[:, None]
    # box
    qd = p.abs() - size
    out = qd.clamp_min(0.0); on = out.norm(dim=1)
    d_bx = on + qd.max(dim=1).values.clamp_max(0.0)
    n_out = torch.sign(p) * out / on.clamp_min(1e-12)[:, None]
    ax = qd.argmax(dim=1)
    n_in = torch.zeros_like(p).scatter_(1, ax[:, None], torch.sign(p.gather(1, ax[:, None])))
    n_bx = torch.where((on > 1e-12)[:, None], n_out, n_in)
    # capsule (axis y, half length size[1], radius size[0])
    c = torch.zeros_like(p); c[:, 1] = torch.maximum(torch.minimum(p[:, 1], size[:, 1]), -size[:, 1])
    dv = p - c; dn = dv.norm(dim=1).clamp_min(1e-12)
    d_cp, n_cp = dn - size[:, 0], dv / dn[:, None]
    d = torch.where(kind == PLANE, d_pl, torch.where(kind == SPHERE, d_sp, torch.where(kind == BOX, d_bx, d_cp)))
    kk = kind[:, None]
    n = torch.where(kk == PLANE, n_pl, torch.where(kk == SPHERE, n_sp, torch.where(kk == BOX, n_bx, n_cp)))
    return d, n


class Batch:
    """Static description of S scenes (bodies, shapes, probes, candidate rows) on one device."""

    def __init__(self, scenes, device="cpu", dtype=torch.float32, n_box=3):
        """scenes: list of dicts with kind (2,), size (2,3), mass (2,), inertia (2,3), mu, finger_r."""
        S = len(scenes); n = 4 * S
        kind = torch.zeros(n, dtype=torch.long); size = torch.zeros(n, 3, dtype=torch.float64)
        mass = torch.zeros(n, dtype=torch.float64); inert = torch.zeros(n, 3, dtype=torch.float64)
        mu = torch.zeros(S, dtype=torch.float64)
        for s, sc in enumerate(scenes):
            kind[4 * s] = PLANE
            for j in range(2):
                kind[4 * s + 1 + j] = int(sc["kind"][j]); size[4 * s + 1 + j] = torch.as_tensor(sc["size"][j])
                mass[4 * s + 1 + j] = float(sc["mass"][j]); inert[4 * s + 1 + j] = torch.as_tensor(sc["inertia"][j])
            kind[4 * s + 3] = SPHERE; size[4 * s + 3, 0] = float(sc["finger_r"])
            mu[s] = float(sc["mu"])
        self.S, self.n = S, n
        self.kind, self.size = kind.to(device), size.to(device=device, dtype=dtype)
        self.mass = mass.to(device=device, dtype=dtype)
        self.dyn = (mass > 0).to(device)
        self.inv_m = torch.where(mass > 0, 1.0 / mass.clamp_min(1e-30), 0.0).to(device=device, dtype=dtype)
        I_inv = torch.where(inert > 0, 1.0 / inert.clamp_min(1e-30), 0.0)
        self.I_b_inv = torch.diag_embed(I_inv).to(device=device, dtype=dtype)
        self.I_b = torch.diag_embed(inert).to(device=device, dtype=dtype)
        self.mu_scene = mu.to(device=device, dtype=dtype)
        self.scene_of = (torch.arange(n) // 4).to(device)
        # probes
        pb, pl, pr = [], [], []
        for b in range(n):
            p, r = probes_of(int(kind[b]), size[b], torch.float64, n_box)
            pb.append(torch.full((len(p),), b)); pl.append(p); pr.append(r)
        self.probe_body = torch.cat(pb).to(device)
        self.probe_local = torch.cat(pl).to(device=device, dtype=dtype)
        self.probe_rad = torch.cat(pr).to(device=device, dtype=dtype)
        # candidate rows (probe of a vs surface of b), within each scene
        rows_p, rows_b = [], []
        probe_idx = {b: torch.nonzero(self.probe_body.cpu() == b)[:, 0] for b in range(n)}
        for s in range(S):
            for a in (4 * s + 1, 4 * s + 2, 4 * s + 3):
                for b in (4 * s, 4 * s + 1, 4 * s + 2):
                    if a == b:
                        continue
                    ka, kb = int(kind[a]), int(kind[b])
                    if not (bool(self.dyn[a].item()) or bool(self.dyn[b].item())):
                        continue
                    if kb == SPHERE and ka != SPHERE:
                        continue                                       # the sphere's own probe covers it
                    if ka == SPHERE and kb == SPHERE and a > b and a != 4 * s + 3:
                        continue                                       # one direction is exact (the finger is
                                                                       # never a target, so it always keeps its own)
                    if a == 4 * s + 3 and b == 4 * s:
                        continue                                       # finger never touches the floor
                    rows_p.append(probe_idx[a]); rows_b.append(torch.full((len(probe_idx[a]),), b))
        self.row_p = torch.cat(rows_p).to(device)
        self.row_b = torch.cat(rows_b).to(device)
        self.row_a = self.probe_body[self.row_p]
        self.R = len(self.row_p)
        self.device, self.dtype = device, dtype


def contact_features(B: Batch, st, gap, n, un, ut_mag, active, mode="full"):
    """Per-row features for the learned contact head: (R, F). Local and scene-agnostic.
    mode "full": shape-type one-hots (23 features). mode "agnostic": no shape types; instead 'target is the floor'
    and the local curvature of both surfaces (1/r for round surfaces, 0 for flat), scaled by object size (18)."""
    a, b = B.row_a, B.row_b
    R = quat_to_mat(st["q"])
    p_local = B.probe_local[B.row_p]
    scale_a = B.size[a].abs().max(dim=1).values.clamp_min(1e-3)
    n_in_a = (R[a].transpose(1, 2) @ n[..., None])[..., 0]
    n_in_b = (R[b].transpose(1, 2) @ n[..., None])[..., 0]
    cnt = torch.zeros(B.n, dtype=B.dtype, device=B.device).index_add_(0, a, active.to(B.dtype))
    if mode == "agnostic":
        rad_a = B.probe_rad[B.row_p]
        curv_a = torch.where(rad_a > 0, 1.0 / rad_a.clamp_min(1e-6), torch.zeros_like(rad_a))
        round_b = (B.kind[b] == SPHERE) | (B.kind[b] == CAPSULE)
        curv_b = torch.where(round_b, 1.0 / B.size[b, 0].clamp_min(1e-6), torch.zeros_like(rad_a))
        return torch.cat([
            (gap / 0.01)[:, None], un[:, None], ut_mag[:, None], B.mu_scene[B.scene_of[a]][:, None],
            p_local / scale_a[:, None], n_in_a, n_in_b, (B.kind[b] == PLANE).to(B.dtype)[:, None],
            (curv_a * scale_a)[:, None], (curv_b * scale_a)[:, None],
            (rad_a / scale_a)[:, None], (cnt[a] / 10.0)[:, None]], 1)
    onehot_a = torch.nn.functional.one_hot(B.kind[a], 4).to(B.dtype)
    onehot_b = torch.nn.functional.one_hot(B.kind[b], 4).to(B.dtype)
    return torch.cat([
        (gap / 0.01)[:, None], un[:, None], ut_mag[:, None], B.mu_scene[B.scene_of[a]][:, None],
        p_local / scale_a[:, None], n_in_a, n_in_b, onehot_a, onehot_b,
        (B.probe_rad[B.row_p] / scale_a)[:, None], (cnt[a] / 10.0)[:, None]], 1)


N_FEAT = 1 + 1 + 1 + 1 + 3 + 3 + 3 + 4 + 4 + 1 + 1
N_FEAT_AGN = 1 + 1 + 1 + 1 + 3 + 3 + 3 + 1 + 1 + 1 + 1 + 1


def step(B: Batch, st, h: float, kin_v, warm=None, params_fn=None, iters: int = 20, margin: float = 0.01,
         beta: float = 0.2, slop: float = 5e-4, g: float = 9.81, warm_factor: float = 0.95, max_push: float = 0.5):
    """One step of length h for all scenes. st: dict x, q, v, w (n, ...). kin_v: (n, 3) imposed velocity of
    kinematic bodies (fingers). warm: previous step's row impulses (dict ln, lt (R, 3)) or None.
    Returns new state and row impulses (next warm start)."""
    dyn = B.dyn[:, None]
    R = quat_to_mat(st["q"])
    I_w_inv = R @ B.I_b_inv @ R.transpose(1, 2)
    I_w = R @ B.I_b @ R.transpose(1, 2)
    gvec = torch.tensor([0.0, -g, 0.0], dtype=B.dtype, device=B.device)
    v = torch.where(dyn, st["v"] + h * gvec, kin_v)
    w = st["w"]
    w = torch.where(dyn, w - h * (I_w_inv @ cross(w, (I_w @ w[..., None])[..., 0])[..., None])[..., 0], torch.zeros_like(w))

    a, b = B.row_a, B.row_b
    pw = st["x"][a] + (R[a] @ B.probe_local[B.row_p][..., None])[..., 0]
    pl = (R[b].transpose(1, 2) @ (pw - st["x"][b])[..., None])[..., 0]
    d, nl = sdf(B.kind[b], B.size[b], pl)
    rad = B.probe_rad[B.row_p]
    gap = d - rad
    n = (R[b] @ nl[..., None])[..., 0]
    active = gap < margin
    act = active.to(B.dtype)
    pc = pw - n * (rad + 0.5 * gap)[:, None]
    ra, rb = pc - st["x"][a], pc - st["x"][b]
    ref = torch.where((n[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], dtype=B.dtype, device=B.device).expand_as(n),
                      torch.tensor([0, 0, 1.0], dtype=B.dtype, device=B.device).expand_as(n))
    t1 = cross(n, ref); t1 = t1 / t1.norm(dim=1, keepdim=True); t2 = cross(n, t1)

    def relvel(v_, w_):
        return (v_[a] + cross(w_[a], ra)) - (v_[b] + cross(w_[b], rb))

    u0 = relvel(v, w)
    un0 = (u0 * n).sum(1)
    ut0 = u0 - un0[:, None] * n
    if params_fn is None:
        mu = B.mu_scene[B.scene_of[a]]; e = torch.zeros_like(gap); soft = torch.zeros_like(gap); soft_t = torch.zeros_like(gap)
        corr = None
    else:
        out = params_fn(contact_features(B, st, gap, n, un0, ut0.norm(dim=1), active, getattr(params_fn, "feat_mode", "full")), B, a)
        mu, e, soft = out[:3]
        soft_t = out[3] if len(out) > 3 else torch.zeros_like(gap)    # optional sideways softness (friction gives a little)
        corr = out[4] if len(out) > 4 else None                         # optional correction (R, 3): fractions of lambda_n
    cnt = torch.zeros(B.n, dtype=B.dtype, device=B.device).index_add_(0, a, act).index_add_(0, b, act)

    def k_eff(dvec):
        ja, jb = cross(ra, dvec), cross(rb, dvec)
        ka = B.inv_m[a] + (ja * (I_w_inv[a] @ ja[..., None])[..., 0]).sum(1)
        kb = B.inv_m[b] + (jb * (I_w_inv[b] @ jb[..., None])[..., 0]).sum(1)
        return (cnt[a] * ka + cnt[b] * kb).clamp_min(1e-9)

    Kn, Kt1, Kt2 = k_eff(n), k_eff(t1), k_eff(t2)
    gam = soft * Kn
    gt1, gt2 = soft_t * Kt1, soft_t * Kt2                               # sideways regularisation (0 = hard Coulomb)
    approach = (-un0).clamp_min(0.0)
    bounce_on = (approach * h > gap) & (approach > 2 * g * h)
    base = torch.where(gap > 0, -gap / h, (beta * (-gap - slop).clamp_min(0.0) / h).clamp_max(max_push))   # overlap push-out capped
    target = torch.where(bounce_on, torch.maximum(e * approach, base), base)

    def apply(P, v_, w_):
        P = P * act[:, None]
        dv = torch.zeros_like(v_).index_add(0, a, P).index_add(0, b, -P) * B.inv_m[:, None]
        L = torch.zeros_like(w_).index_add(0, a, cross(ra, P)).index_add(0, b, -cross(rb, P))
        return v_ + torch.where(dyn, dv, torch.zeros_like(dv)), w_ + torch.where(dyn, (I_w_inv @ L[..., None])[..., 0], torch.zeros_like(L))

    if warm is not None:
        ln = warm_factor * warm["ln"] * act
        Pt = warm_factor * warm["lt"]
        lt1, lt2 = (Pt * t1).sum(1) * act, (Pt * t2).sum(1) * act
        s0 = torch.clamp(mu * ln / torch.sqrt(lt1 * lt1 + lt2 * lt2 + 1e-20), max=1.0)
        lt1, lt2 = lt1 * s0, lt2 * s0
        v, w = apply(ln[:, None] * n + lt1[:, None] * t1 + lt2[:, None] * t2, v, w)
    else:
        ln = torch.zeros_like(gap); lt1 = torch.zeros_like(gap); lt2 = torch.zeros_like(gap)
    for _ in range(iters):
        u = relvel(v, w)
        ln_new = ((ln + (target - (u * n).sum(1) - gam * ln) / (Kn + gam)).clamp_min(0.0)) * act
        a1 = lt1 - ((u * t1).sum(1) + gt1 * lt1) / (Kt1 + gt1)
        a2 = lt2 - ((u * t2).sum(1) + gt2 * lt2) / (Kt2 + gt2)
        s = torch.clamp(mu * ln_new / torch.sqrt(a1 * a1 + a2 * a2 + 1e-20), max=1.0)
        a1, a2 = a1 * s * act, a2 * s * act
        P = (ln_new - ln)[:, None] * n + (a1 - lt1)[:, None] * t1 + (a2 - lt2)[:, None] * t2
        ln, lt1, lt2 = ln_new, a1, a2
        v, w = apply(P, v, w)
    if corr is not None:
        # learned contact correction: extra impulse = lambda_n * (c_n n + c_t u_hat + c_b (n x u_hat)), u_hat = sliding
        # direction before the solve (t1 if not sliding). Zero without contact; equal and opposite on the two bodies.
        sl = ut0.norm(dim=1, keepdim=True)
        u_hat = torch.where(sl > 1e-4, ut0 / sl.clamp_min(1e-12), t1)
        dP = ln[:, None] * (corr[:, 0:1] * n + corr[:, 1:2] * u_hat + corr[:, 2:3] * cross(n, u_hat))
        v, w = apply(dP, v, w)
    x = st["x"] + h * v
    q = quat_mul(quat_exp(h * w), st["q"]); q = q / q.norm(dim=1, keepdim=True)
    return {"x": x, "q": q, "v": v, "w": w}, {"ln": ln, "lt": lt1[:, None] * t1 + lt2[:, None] * t2, "gap": gap, "active": active}
