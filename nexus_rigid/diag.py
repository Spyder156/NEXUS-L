"""Three diagnostics for why the learned contact head improves so little (test_same, 150 MuJoCo clips).

ceiling : best possible dials PER CLIP, fit on that clip's own first second (in-sample upper bound)
          a) random search: 49 settings of (mu scale, bounce e, softness) shared by all contacts of the clip
          b) gradient fit: 9 dials per clip (3 dials x contact type floor / object-object / finger), Adam
step    : physics alone at 4, 16 and 32 engine steps per frame (1/96 s -> 1/768 s)
oneframe: error after ONE frame from the true state at every frame of every clip (no compounding)
Error = marker distance (position + rotation), mm, mean over both objects (rollout_b.marker_err).
Usage: python diag.py ceiling|step|oneframe
"""
import sys

import numpy as np
import torch

import rollout_b as RB
from engine_b import Batch
from train_rigid import ContactHead

import os
DATA = os.environ.get("MJ_DATA", "/media/raghav/HardDrive1/NEXUS_Friction/mj_scenes")
dev = torch.device("cuda")
torch.manual_seed(0)
eps = RB.load(f"{DATA}/test_same/ep_*.npz")
which = sys.argv[1]


def dials_fn(B, raw):
    """params_fn using per-scene dials raw (S, 3 types, 3) or (S, 3): type 0 floor, 1 object-object, 2 finger."""
    a, b = B.row_a, B.row_b
    s = B.scene_of[a]
    typ = torch.where(B.kind[b] == 0, 0, torch.where(a % 4 == 3, 2, 1))
    r = raw[s, typ] if raw.dim() == 3 else raw[s]
    def fn(feat, B_, a_):
        mu = B.mu_scene[s] * torch.exp(0.7 * torch.tanh(r[:, 0]))
        return mu, torch.sigmoid(r[:, 1] - 3.0), 0.1 * torch.nn.functional.softplus(r[:, 2])
    return fn


def err_at(B, chunk, H, params_fn=None, sub=4, iters=20, t0s=None):
    t0s = t0s or [0] * len(chunk)
    xp, qp = RB.rollout(B, chunk, t0s, H, sub=sub, params_fn=params_fn, iters=iters)
    xt, qt = RB.truth(chunk, t0s, H, B)
    return 1000 * RB.marker_err(B, xp, qp, xt, qt)            # (H+1, S, 2) mm


if which == "ceiling":
    H = 24
    # zero-shot and the trained head, for reference
    B = Batch(eps, device=dev)
    e_zero = err_at(B, eps, H)[H].mean(-1)
    head = ContactHead().to(dev)
    head.load_state_dict(torch.load("/media/raghav/HardDrive1/NEXUS_Friction/rigid_runs/pod2_20261215/runs/seed1/best.pt", map_location=dev)["head"])
    e_head = err_at(B, eps, H, head)[H].mean(-1)
    # a) random search over 3 shared dials per clip (raw-space values), 49 candidates incl. "plain physics"-like
    K = 49
    gen = torch.Generator().manual_seed(0)
    cand = torch.stack([torch.empty(K).uniform_(-2.5, 2.5, generator=gen),             # mu scale 0.52x .. 1.9x
                        torch.empty(K).uniform_(-3.0, 4.0, generator=gen),             # bounce 0.002 .. 0.73
                        torch.empty(K).uniform_(-8.0, 2.0, generator=gen)], 1)         # softness 0 .. 0.21
    cand[0] = torch.tensor([0.0, -9.0, -12.0])                                         # ~ plain physics
    best = torch.full((len(eps),), float("inf"))
    for k in range(K):
        e = err_at(B, eps, H, dials_fn(B, cand[k].to(dev)[None].expand(len(eps), 3)))[H].mean(-1).cpu()
        best = torch.minimum(best, e)
    # b) gradient fit, 9 dials per clip
    raw = torch.zeros(len(eps), 3, 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    for it in range(80):
        xp, qp = RB.rollout(B, eps, [0] * len(eps), H, params_fn=dials_fn(B, raw), grad=True)
        xt, qt = RB.truth(eps, [0] * len(eps), H, B)
        loss = RB.marker_err(B, xp[1:], qp[1:], xt[1:], qt[1:]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 20 == 0:
            print(f"  gradient fit step {it}: mean error over the first second {1000 * loss.item():.2f} mm", flush=True)
    with torch.no_grad():
        e_fit = err_at(B, eps, H, dials_fn(B, raw.detach()))[H].mean(-1)
    print(f"error after 1 s, mean of 150 clips (median):")
    for lab, e in (("plain physics", e_zero), ("trained head (one network for all clips)", e_head),
                   ("best of 49 dial settings per clip", best), ("9 dials fit per clip by gradient", e_fit)):
        e = e.cpu()
        print(f"  {lab:<44} {e.mean():6.2f} mm  ({e.median():.2f})")

if which == "step":
    for sub, iters in ((4, 20), (16, 20), (32, 20)):
        errs = []
        for i in range(0, len(eps), 50):
            ch = eps[i:i + 50]; B = Batch(ch, device=dev)
            errs.append(err_at(B, ch, 48, sub=sub, iters=iters).mean(-1).cpu())
        e = torch.cat(errs, 1)
        print(f"plain physics, {sub:2d} steps per frame (step {1000 / 24 / sub:5.2f} ms): error @0.5/1/2 s {e[12].mean():6.2f} {e[24].mean():6.2f} {e[48].mean():6.2f} mm", flush=True)

if which == "oneframe":
    head = ContactHead().to(dev)
    head.load_state_dict(torch.load("/media/raghav/HardDrive1/NEXUS_Friction/rigid_runs/pod2_20261215/runs/seed1/best.pt", map_location=dev)["head"])
    pairs = [(ep, t) for ep in eps for t in range(48)]
    res = {"plain": [], "head": []}; move = []; scene = []
    for i in range(0, len(pairs), 1200):
        ch = pairs[i:i + 1200]; ce = [p[0] for p in ch]; ts = [p[1] for p in ch]
        B = Batch(ce, device=dev)
        for key, fn in (("plain", None), ("head", head)):
            res[key].append(err_at(B, ce, 1, fn, t0s=ts)[1].cpu())                    # (S, 2) mm
        xt, qt = RB.truth(ce, ts, 1, B)
        move.append(1000 * RB.marker_err(B, xt[:1].expand(2, -1, -1, -1), qt[:1].expand(2, -1, -1, -1), xt, qt)[1].cpu())
        scene += [str(p[0]["scene"]) for p in ch]
    P, Hd, M = torch.cat(res["plain"]), torch.cat(res["head"]), torch.cat(move)        # (N, 2)
    moving = M > 1.0                                                                   # object moved > 1 mm this frame
    print(f"one frame (1/24 s) from the true state, {P.shape[0]} starts x 2 objects")
    print(f"  how far objects actually move in one frame: mean {M.mean():.2f} mm (moving ones: {M[moving].mean():.2f} mm)")
    for lab, E in (("plain physics", P), ("trained head", Hd)):
        print(f"  {lab:<14} error: all {E.mean():.3f} mm | moving objects {E[moving].mean():.3f} mm (90th pct {E[moving].quantile(0.9):.3f}) | resting {E[~moving].mean():.3f} mm")
    sc = np.array(scene)
    for s_ in ("push", "collide", "stack"):
        m = torch.as_tensor(sc == s_)
        print(f"  {s_:<8} moving objects: plain {P[m][moving[m]].mean():.3f} mm, head {Hd[m][moving[m]].mean():.3f} mm, true motion {M[m][moving[m]].mean():.2f} mm")
