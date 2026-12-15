"""Ceiling for candidate extra knobs: per-clip gradient fit of contact dials (same as diag.py ceiling b) under
variants. Base = 3 dials (mu scale, bounce, softness) x 3 contact types. Variants: + sideways softness (4th dial),
5x5 box probes, 16 substeps. test_same (clean data mj_scenes_v2), error after 1 s, mm.
Usage: python diag2.py base|soft_t|probes5|sub16"""
import sys
import torch
import rollout_b as RB
from engine_b import Batch

dev = torch.device("cuda"); torch.manual_seed(0)
eps = RB.load("/media/raghav/HardDrive1/NEXUS_Friction/mj_scenes_v2/test_same/ep_*.npz")
var = sys.argv[1]
n_box = 5 if var == "probes5" else 3
sub = 16 if var == "sub16" else 4
nd = 4 if var == "soft_t" else 3
B = Batch(eps, device=dev, n_box=n_box)
a, b = B.row_a, B.row_b
s = B.scene_of[a]
typ = torch.where(B.kind[b] == 0, 0, torch.where(a % 4 == 3, 2, 1))


def fn_of(raw):
    r = raw[s, typ]
    def fn(feat, B_, a_):
        out = (B.mu_scene[s] * torch.exp(0.7 * torch.tanh(r[:, 0])), torch.sigmoid(r[:, 1] - 3.0), 0.1 * torch.nn.functional.softplus(r[:, 2]))
        return out + ((0.1 * torch.nn.functional.softplus(r[:, 3]),) if nd == 4 else ())
    return fn


def err(fn):
    with torch.no_grad():
        xp, qp = RB.rollout(B, eps, [0] * len(eps), 24, sub=sub, params_fn=fn)
        xt, qt = RB.truth(eps, [0] * len(eps), 24, B)
        return 1000 * RB.marker_err(B, xp, qp, xt, qt)[24].mean(-1).cpu()


e0 = err(None)
raw = torch.zeros(len(eps), 3, nd, device=dev, requires_grad=True)
opt = torch.optim.Adam([raw], lr=0.05)
for it in range(80):
    xp, qp = RB.rollout(B, eps, [0] * len(eps), 24, sub=sub, params_fn=fn_of(raw), grad=True)
    xt, qt = RB.truth(eps, [0] * len(eps), 24, B)
    loss = RB.marker_err(B, xp[1:], qp[1:], xt[1:], qt[1:]).mean()
    opt.zero_grad(); loss.backward(); opt.step()
e1 = err(fn_of(raw.detach()))
print(f"{var:<8} plain physics {e0.mean():6.2f} mm (median {e0.median():.2f}) -> per-clip fit {e1.mean():6.2f} mm (median {e1.median():.2f})", flush=True)
