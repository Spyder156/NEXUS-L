"""Train the learned contact head of the rigid engine on MuJoCo episodes (option 2: per-contact mu, e, softness).

Head: MLP on local contact features (engine_b.contact_features) -> 3 numbers per contact row:
  mu   = scene_mu * exp(0.7 * tanh(o0))        (scales the given mu by 0.5x .. 2x)
  e    = sigmoid(o1 - 3)                        (restitution, 0.05 at init)
  soft = 0.1 * softplus(o2)                     (softness, 0.069 at init; 0 = hard contact)
Last layer starts at zero, so training starts from these values. Everything else is fixed physics.

Loss: mean marker distance (metres; position + rotation, rollout_b.marker_err) over H frames of closed-loop
rollouts from the TRUE state at a random start frame. H follows a curriculum (H_SCHED).
Usage: python train_rigid.py --data ROOT --out DIR [--device cuda]
"""
import argparse
import json
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn as nn

import rollout_b as RB
from engine_b import N_FEAT, N_FEAT_AGN, Batch


class ContactHead(nn.Module):
    """mode 'dials': (mu, e, soft). mode 'corr': + sideways softness + correction impulse (3 numbers, each a
    fraction of the contact's normal impulse, bounded to +-c_max), all starting at zero."""
    def __init__(self, hidden=64, mode="dials", c_max=0.3, feat_mode="full"):
        super().__init__()
        self.mode, self.c_max, self.feat_mode = mode, c_max, feat_mode
        n_out = 3 if mode == "dials" else 7
        self.net = nn.Sequential(nn.Linear(N_FEAT_AGN if feat_mode == "agnostic" else N_FEAT, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat, B, a):
        o = self.net(feat)
        mu = B.mu_scene[B.scene_of[a]] * torch.exp(0.7 * torch.tanh(o[:, 0]))
        e = torch.sigmoid(o[:, 1] - 3.0)
        soft = 0.1 * nn.functional.softplus(o[:, 2])
        if self.mode == "dials":
            return mu, e, soft
        soft_t = 0.1 * nn.functional.softplus(o[:, 3] - 4.0)          # ~0.002 at start
        corr = self.c_max * torch.tanh(o[:, 4:7])                       # 0 at start
        return mu, e, soft, soft_t, corr


def evaluate(eps, head, device, dtype, sub, iters, H=48, bs=50, n_box=3):
    """Mean marker error [mm] per frame (H+1,) over all objects of all episodes, plus per-object (A, B)."""
    errs = []
    for i in range(0, len(eps), bs):
        chunk = eps[i:i + bs]
        B = Batch(chunk, device=device, dtype=dtype, n_box=n_box)
        xp, qp = RB.rollout(B, chunk, [0] * len(chunk), H, sub=sub, params_fn=head, iters=iters)
        xt, qt = RB.truth(chunk, [0] * len(chunk), H, B)
        errs.append(RB.marker_err(B, xp, qp, xt, qt).cpu())
    e = torch.cat(errs, 1) * 1000.0                                          # (H+1, N, 2) mm
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/media/raghav/HardDrive1/NEXUS_Friction/mj_scenes_v2")
    ap.add_argument("--mode", default="dials", choices=["dials", "corr"])
    ap.add_argument("--val_split", default="val")
    ap.add_argument("--feat", default="full", choices=["full", "agnostic"])
    ap.add_argument("--out", default="/media/raghav/HardDrive1/NEXUS_Friction/rigid_runs/run")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_sched", default="const", choices=["const", "cosine"])   # cosine: decays to 5% of lr at the last step
    ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--h_sched", default="0:6,800:12,1800:24")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev, dt = torch.device(args.device), torch.float32
    train = RB.load(f"{args.data}/train/ep_*.npz", args.limit)
    val = RB.load(f"{args.data}/{args.val_split}/ep_*.npz", args.n_eval)
    sched = sorted((int(a), int(b)) for a, b in (p.split(":") for p in args.h_sched.split(",")))
    head = ContactHead(mode=args.mode, feat_mode=args.feat).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    lr_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.05 * args.lr) if args.lr_sched == "cosine" else None
    log = []
    e0 = evaluate(val, None, dev, dt, args.sub, args.iters)
    print(f"[zero-shot] val marker error mm @12/24/48: {e0[12].mean():.2f} {e0[24].mean():.2f} {e0[48].mean():.2f}", flush=True)
    best = float("inf"); t0 = time.time()
    for it in range(1, args.steps + 1):
        H = [h for s, h in sched if it >= s][-1]
        eps = random.sample(train, args.batch)
        t0s = [random.randint(0, 48 - H) for _ in eps]
        B = Batch(eps, device=dev, dtype=dt)
        xp, qp = RB.rollout(B, eps, t0s, H, sub=args.sub, params_fn=head, iters=args.iters, grad=True)
        xt, qt = RB.truth(eps, t0s, H, B)
        loss = RB.marker_err(B, xp[1:], qp[1:], xt[1:], qt[1:]).mean()
        opt.zero_grad(); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        opt.step()
        if lr_s is not None:
            lr_s.step()
        if it % 25 == 0:
            print(f"[it {it}] H={H} loss {1000 * loss.item():.2f} mm grad {gn:.3f} ({time.time() - t0:.0f} s)", flush=True)
        if it % args.eval_every == 0 or it == args.steps:
            e = evaluate(val, head, dev, dt, args.sub, args.iters)
            m = {"it": it, "H": H, "train_mm": 1000 * loss.item(), "val12": float(e[12].mean()), "val24": float(e[24].mean()),
                 "val48": float(e[48].mean()), "time_s": time.time() - t0}
            log.append(m); print("[eval]", json.dumps(m), flush=True)
            torch.save({"head": head.state_dict(), "args": vars(args), "it": it}, out / "last.pt")
            if m["val24"] < best:
                best = m["val24"]; torch.save({"head": head.state_dict(), "args": vars(args), "it": it}, out / "best.pt")
            (out / "log.json").write_text(json.dumps({"zero_shot": {"val12": float(e0[12].mean()), "val24": float(e0[24].mean()),
                                                                     "val48": float(e0[48].mean())}, "evals": log}, indent=1))


if __name__ == "__main__":
    main()
