"""F3: why the trained friction NEXUS stops boxes at nearly the same distance for every mu.

Hypothesis: the floor contact chatters at 4 substeps (the floor push comes in spikes instead of a steady
weight), so a spike zeroes the slide in one substep for any mu, and between spikes there is no grip.
Checks on the trained prox model (epoch 12) with the flat-box probe episodes (make_probe_episodes.py):
 1) total floor push on the box, sampled at every frame start, vs the box weight (n_particles * m * g)
 2) box slide distance vs mu at 4 and at 16 substeps per frame (truth = simulator, ~Coulomb)
Sim units of their data: g = 4, mass 1 per particle, objects ~1 across.
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "NEXUS_fric"))
from nexus.dataset_multi_object import MultiObjectDataset, resolve_inferred_graph_config  # noqa: E402
from nexus.eval_multi_object_rollout import load_model  # noqa: E402
from nexus.train_multi_object import model_kwargs_for_step, to_device  # noqa: E402

CK = sorted(pathlib.Path(__file__).resolve().parents[1].glob("NEXUS_fric/nexus/checkpoints_multi_object/nexus2_prox_*/epoch_0012.pth"))[0]
dev = torch.device("cuda")
model, cfg = load_model(str(CK), dev)
ds = MultiObjectDataset(data="/media/raghav/HardDrive1/NEXUS_Friction/probe_slide/*.npz", mode="all", split=1.0, split_by="episode",
                        n_objects=2, rollout_steps=48, min_stored_states=49, worker_cache_size=1, **resolve_inferred_graph_config(cfg))


def floor_push(b, x, v, kw):
    """Total floor normal force on the box (object 0) at state (x, v), as the friction step sees it."""
    xr = x.detach().clone().requires_grad_(True); vr = v.detach().clone().requires_grad_(True)
    kk = {k: val for k, val in kw.items() if k != "floor_mu"}
    _, _, diag = model._energy_and_dissipation(xr, vr, types=b["types"], edge_index_struct=b["edge_index_struct"],
                                               rest_lengths=b["rest_lengths"], **kk)
    F = torch.zeros_like(xr)
    if diag["U_floor_contact_tensor"].requires_grad:
        F = F - torch.autograd.grad(diag["U_floor_contact_tensor"], xr, retain_graph=True)[0]
    if diag["R_floor_contact_tensor"].requires_grad:
        g = torch.autograd.grad(diag["R_floor_contact_tensor"], vr, allow_unused=True)[0]
        F = F - (g if g is not None else 0)
    box = (b["object_id"] == 0) & (b["types"] == 0)
    lam = F[box].norm(dim=1)
    return float(lam.sum()), int((lam > 0).sum()), int(box.sum())


for idx, (_, ep, t) in enumerate(ds.windows.tolist()):
    if t != 0:
        continue
    b = to_device(ds[idx], dev)
    mu = float(b["floor_mu"])
    box = (b["object_id"] == 0) & (b["types"] == 0)
    gt = [b["x"][box, 0].mean().item()] + [b["rollout_x_next"][s][box, 0].mean().item() for s in range(48)]
    out = {}
    for nsub in (4, 16):
        x, v = b["x"], b["v"]; cx = [x[box, 0].mean().item()]; pushes = []
        for s in range(48):
            kw = model_kwargs_for_step(b, s)
            if nsub == 4 and mu == 0.3:
                pushes.append(floor_push(b, x, v, kw))
            with torch.no_grad():
                x, v = model(x, v, b["types"], b["dt"], b["edge_index_struct"], b["rest_lengths"], n_substeps=nsub, force_clip=0.0, acc_clip=100.0, **kw)
            cx.append(x[box, 0].mean().item())
        out[nsub] = cx[-1] - cx[0]
        if pushes:
            w = pushes[0][2] * 1.0 * 4.0
            sp = np.array([p[0] for p in pushes]); nc = np.array([p[1] for p in pushes])
            print(f"mu=0.3, 4 substeps: floor push / box weight per frame (weight {w:.0f}):")
            print("   " + " ".join(f"{p / w:4.2f}" for p in sp[:24]))
            print(f"   frames with push > 1.5x weight: {(sp > 1.5 * w).sum()}/48, with push < 0.5x weight: {(sp < 0.5 * w).sum()}/48;"
                  f" particles touching per frame: median {int(np.median(nc))} of {pushes[0][2]}, min {nc.min()}, max {nc.max()}")
    print(f"mu={mu:.2f}: slide distance truth {gt[-1] - gt[0]:.3f} | 4 substeps {out[4]:.3f} | 16 substeps {out[16]:.3f}"
          f" | Coulomb {1 / (2 * mu * 4) if mu > 0 else 2.0:.3f}", flush=True)
