"""Shared helpers for the NEXUS friction probe tests.

Conventions (same as NEXUS_upstream, checked in its code):
    x, v      : (N, 3) world frame, +y up. Floor is the plane y = 0 with normal (0, 1, 0).
                Sim units: objects ~1 unit across, gravity (0, -4, 0), dt = 1/24 s.
    types     : 0 = dynamic object particle, 1 = static environment (floor) point.
    object_id : 0..n_objects-1 for object particles, -1 for environment points.
    mass      : 1 per particle (GT sim hard-codes ones; NEXUS uses vol=None -> ones).
    force     : F = -dU/dx - dR/dv, per particle, BEFORE NEXUS's acc_clip (training default 100).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1] / "NEXUS_upstream"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_multi_object_springmass_from_physctrl_h5 as gt  # noqa: E402  (their ground-truth simulator)
from nexus.model_multi_object import make_model  # noqa: E402  (their released model)

R_P = 0.04  # particle contact radius, default in both GT sim and NEXUS
G = 4.0     # |gravity|, both GT sim and NEXUS default


# ----------------------------------------------------------------------------- NEXUS side
def nexus_model(n_objects: int, seed: int | None = None, coef_detach: bool = True) -> torch.nn.Module:
    """NEXUS built with the defaults of scripts/train_multiobj_base.sh.

    seed=None keeps the released init: last MLP layers are zero, so every learned coefficient
    equals its scale (contact k = 80000 floor / 60000 pair, damping = 150).
    seed=int re-initialises every Linear layer randomly: a stand-in for "any trained weights".
    """
    m = make_model(
        "nexus", n_objects=n_objects, hidden=128, mlp_depth=2, encoder_type="simple",
        k_knn=12, k_pair_contact=4, k_floor_contact=8, struct_mode="learned_times_k",
        struct_scale=100.0, pair_contact_scale=60000.0, floor_contact_scale=80000.0,
        pair_contact_damping_scale=150.0, floor_contact_damping_scale=150.0,
        default_particle_radius=R_P, gravity=(0.0, -G, 0.0), coef_detach=coef_detach,
    )
    if seed is not None:
        torch.manual_seed(seed)
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.reset_parameters()
    return m.double().eval()


def nexus_force(model, x: np.ndarray, v: np.ndarray, **kw):
    """Per-particle force exactly as NEXUSDynamics._single_step computes it (model_multi_object.py
    lines 818-840): F = -dU/dx - dR/dv via autograd, before acc_clip. Returns (F, F_U, F_R) as
    float64 numpy (N, 3)."""
    xr = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    vr = torch.tensor(v, dtype=torch.float64, requires_grad=True)
    kw = {k: (torch.tensor(val, dtype=torch.float64) if isinstance(val, np.ndarray) and val.dtype.kind == "f"
              else torch.tensor(val) if isinstance(val, np.ndarray) else val) for k, val in kw.items()}
    U, R, _ = model._energy_and_dissipation(xr, vr, **kw)
    FU = -torch.autograd.grad(U, xr, retain_graph=True)[0]
    FR = -torch.autograd.grad(R, vr, allow_unused=True)[0] if R.requires_grad else None
    FR = torch.zeros_like(vr) if FR is None else FR
    return (FU + FR).detach().numpy(), FU.detach().numpy(), FR.detach().numpy()


def floor_grid(n: int = 32, half: float = 1.0):
    """Floor point cloud: n x n grid on [-half, half]^2 at y = 0, normals (0, 1, 0)."""
    g = np.linspace(-half, half, n)
    gx, gz = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([gx.ravel(), np.zeros(n * n), gz.ravel()], axis=1)
    nrm = np.tile([0.0, 1.0, 0.0], (n * n, 1))
    return pts, nrm


def nexus_scene(obj_x: list[np.ndarray], floor: tuple[np.ndarray, np.ndarray] | None):
    """Stack objects (+ optional floor) into NEXUS inputs. Returns x (N,3), types, object_id,
    env_normals (N,3, zero rows for object particles), n_dyn."""
    xs = list(obj_x)
    types = [np.zeros(len(o), np.int64) for o in obj_x]
    oid = [np.full(len(o), i, np.int64) for i, o in enumerate(obj_x)]
    nrm = [np.zeros((len(o), 3)) for o in obj_x]
    if floor is not None:
        xs.append(floor[0]); types.append(np.ones(len(floor[0]), np.int64))
        oid.append(np.full(len(floor[0]), -1, np.int64)); nrm.append(floor[1])
    return (np.concatenate(xs), np.concatenate(types), np.concatenate(oid), np.concatenate(nrm),
            sum(len(o) for o in obj_x))


# ----------------------------------------------------------------------------- GT simulator side
def gt_args(n_objects: int) -> argparse.Namespace:
    """Their simulator's default arguments (build_argparser), n_objects overridden."""
    a = gt.build_argparser().parse_args(["--src_h5_dir", "_", "--dst_dir", "_"])
    a.n_objects = n_objects  # bypasses argparse choices [2,3,5]; compute_forces only loops over it
    return a


def lattice(nx: int, ny: int, nz: int, s: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Regular block of particles, spacing s, min corner at origin. (nx*ny*nz, 3) float64."""
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    return np.stack([i.ravel(), j.ravel(), k.ravel()], 1) * s + np.asarray(origin, float)


def gt_springs(blocks: list[np.ndarray], args: argparse.Namespace, seed: int = 0):
    """Their spring graph (solid preset: kNN 18 + MST + long edges) per block, concatenated."""
    rng = np.random.RandomState(seed)
    edges, rest, eoid, off = [], [], [], 0
    for oid, b in enumerate(blocks):
        e, r = gt.build_spring_graph(b.astype(np.float32), args, rng)
        edges.append(e + off); rest.append(r); eoid.append(np.full(len(r), oid, np.int64))
        off += len(b)
    return np.concatenate(edges), np.concatenate(rest), np.concatenate(eoid)


def gt_run(x, v, object_id, edges, rest, edge_oid, k_values, gravity, args, T: int,
           ext_fn=None, kick_fn=None) -> np.ndarray:
    """Same loop as gt.simulate (semi-implicit Euler, mass 1, args.substeps per frame) calling
    their compute_forces, plus two hooks: ext_fn(t) -> (N,3) external force for frame t,
    kick_fn(t, v) -> v applied at the start of frame t. Returns positions (T, N, 3)."""
    x = x.astype(np.float64).copy(); v = v.astype(np.float64).copy()
    h = float(args.dt) / int(args.substeps)
    pos = [x.copy()]
    for t in range(T - 1):
        if kick_fn is not None:
            v = kick_fn(t, v)
        ext = ext_fn(t) if ext_fn is not None else None
        for _ in range(int(args.substeps)):
            F, _ = gt.compute_forces(x, v, t, object_id, edges, rest, edge_oid, k_values, ext, gravity, args)
            v = v + h * F
            x = x + h * v
        pos.append(x.copy())
    return np.stack(pos)
