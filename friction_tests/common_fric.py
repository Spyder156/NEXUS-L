"""Shared helpers for the friction implementation tests (NEXUS_fric = our patched copy of NEXUS).

Conventions (same as NEXUS):
    x, v   : (N, 3) world frame, +y up, floor = plane y = 0 with normal (0, 1, 0). Sim units: objects ~1
             across, gravity |g| = 4, dt = 1/24 s per stored frame, mass 1 per particle.
    floor_mu: object-floor Coulomb coefficient, scalar per episode.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FRIC = ROOT / "NEXUS_fric"
UP = ROOT / "NEXUS_upstream"
sys.path.insert(0, str(FRIC))


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses in the module look themselves up here
    spec.loader.exec_module(mod)
    return mod


gt = _load("gt_fric", FRIC / "scripts" / "build_multi_object_springmass_from_physctrl_h5.py")      # patched simulator
gt_up = _load("gt_up", UP / "scripts" / "build_multi_object_springmass_from_physctrl_h5.py")       # original simulator

R_P = 0.04
G = 4.0


def gt_args(n_objects: int, T: int = 49):
    a = gt.build_argparser().parse_args(["--src_h5_dir", "_", "--dst_dir", "_"])
    a.n_objects = n_objects  # compute_forces only loops over it; bypasses argparse choices [2,3,5]
    a.T = T
    return a


def lattice(nx, ny, nz, s, origin=(0.0, 0.0, 0.0)):
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    return (np.stack([i.ravel(), j.ravel(), k.ravel()], 1) * s + np.asarray(origin, float)).astype(np.float32)


def block_scene(args, seed: int = 0):
    """4x3x4 block, spacing 0.1, k = 500, bottom layer at y = r_p (just touching the floor)."""
    blk = lattice(4, 3, 4, 0.1, origin=(-0.15, R_P, -0.15))
    edges, rest = gt.build_spring_graph(blk, args, np.random.RandomState(seed))
    return blk, np.zeros(len(blk), np.int64), edges, rest, np.zeros(len(rest), np.int64), np.array([500.0], np.float32)


def run_sim(mod, x0, v0, oid, edges, rest, eoid, kv, gravity, args, T, ext=None, floor_mu=0.0):
    """Their simulate() for T stored frames. ext: (N, 3) constant external force per particle or None."""
    args.T = T
    extra = np.zeros((T, len(x0), 3), np.float32)
    if ext is not None:
        extra[:] = ext
    g = np.asarray(gravity, np.float32)
    if mod is gt_up:
        return mod.simulate(x0, v0, oid, edges, rest, eoid, kv, extra, g, args)
    return mod.simulate(x0, v0, oid, edges, rest, eoid, kv, extra, g, args, floor_mu=floor_mu)


def settle(args, frames: int = 24):
    """Block resting on the floor under vertical gravity, frictionless settle. Returns (scene, x_rest)."""
    sc = block_scene(args)
    blk, oid, edges, rest, eoid, kv = sc
    pos, _, _ = run_sim(gt, blk, np.zeros_like(blk), oid, edges, rest, eoid, kv, (0, -G, 0), args, frames)
    return sc, pos[-1].copy()


# ----------------------------------------------------------------------------- NEXUS side
import torch  # noqa: E402

from nexus.model_multi_object import make_model as make_model_fric  # noqa: E402  (NEXUS_fric, on sys.path)

nexus_up = _load("nexus_up_model", UP / "nexus" / "model_multi_object.py")  # original model, for identity checks


def nexus(mode: str = "none", seed=None, eps: float = 0.14, original: bool = False, device="cpu", dtype=torch.float64):
    """NEXUS with the training-script defaults. mode = floor_friction (none | prox | smooth).
    seed=None: released init (all learned coefficients = their scales); seed=int: random weights.
    original=True builds the unpatched upstream model instead."""
    kw = dict(n_objects=1, hidden=128, mlp_depth=2, encoder_type="simple", k_knn=12, k_pair_contact=4,
              k_floor_contact=8, struct_mode="learned_times_k", struct_scale=100.0, pair_contact_scale=60000.0,
              floor_contact_scale=80000.0, pair_contact_damping_scale=150.0, floor_contact_damping_scale=150.0,
              default_particle_radius=R_P, gravity=(0.0, -G, 0.0))
    if original:
        m = nexus_up.make_model("nexus", **kw)
    else:
        m = make_model_fric("nexus", floor_friction=mode, friction_eps=eps, **kw)
    if seed is not None:
        torch.manual_seed(seed)
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.reset_parameters()
    return m.to(device=device, dtype=dtype).eval()


def floor_pts(x0=-0.8, x1=2.2, z0=-0.8, z1=0.8, step=0.08):
    """Floor point cloud on y = 0 with normals (0, 1, 0)."""
    gx, gz = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(z0, z1 + 1e-9, step), indexing="ij")
    p = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], 1)
    return p, np.tile([0.0, 1.0, 0.0], (len(p), 1))


class NexusBlock:
    """Block (same 48-particle lattice as the simulator tests) on a point-cloud floor, rolled out with a
    NEXUS model frame by frame. dt = 1/24 s per frame; n_sub substeps; acc_clip 0 unless given."""

    def __init__(self, model, n_sub=64, acc_clip=0.0, device="cpu", dtype=torch.float64):
        args = gt_args(1)
        blk, _, edges, rest, eoid, _ = block_scene(args)
        fp, fn = floor_pts()
        self.nb = len(blk)
        x = np.concatenate([blk, fp]).astype(np.float64)
        self.types = torch.tensor(np.r_[np.zeros(self.nb), np.ones(len(fp))], dtype=torch.long, device=device)
        self.kw = dict(
            object_id=torch.tensor(np.r_[np.zeros(self.nb), -np.ones(len(fp))], dtype=torch.long, device=device),
            x_init=torch.tensor(x, dtype=dtype, device=device),
            edge_coef_k1=torch.tensor(1.0 / rest, dtype=dtype, device=device),
            edge_object_id=torch.tensor(eoid, dtype=torch.long, device=device),
            k_triplet=torch.tensor([500.0], dtype=dtype, device=device),
            particle_radius=R_P, gravity_on=1.0,
            env_normals=torch.tensor(np.concatenate([np.zeros((self.nb, 3)), fn]), dtype=dtype, device=device))
        self.edges = torch.tensor(edges.T.copy(), dtype=torch.long, device=device)
        self.rest = torch.tensor(rest, dtype=dtype, device=device)
        self.x0 = torch.tensor(x, dtype=dtype, device=device)
        self.m, self.n_sub, self.acc_clip, self.dev, self.dt_ = model, n_sub, acc_clip, device, dtype

    def run(self, x, v, frames, gravity=(0.0, -G, 0.0), mu=0.0, ext=None):
        """Roll out `frames` frames. x, v: (N,3) tensors (block + floor). ext: (3,) force per block particle.
        Returns positions (frames+1, nb, 3) numpy and final (x, v)."""
        out = [x[: self.nb].cpu().numpy()]
        g = torch.tensor(gravity, dtype=self.dt_, device=self.dev)
        extra = None
        if ext is not None:
            extra = torch.zeros_like(x); extra[: self.nb] = torch.tensor(ext, dtype=self.dt_, device=self.dev)
        for _ in range(frames):
            x, v = self.m(x, v, self.types, 1 / 24, self.edges, self.rest, n_substeps=self.n_sub, acc_clip=self.acc_clip,
                          gravity=g, floor_mu=mu, extra_force=extra,
                          extra_mask=None if extra is None else torch.ones(len(x), 1, dtype=self.dt_, device=self.dev),
                          **self.kw)
            x, v = x.detach(), v.detach()
            out.append(x[: self.nb].cpu().numpy())
        return np.stack(out), x, v

    def settled(self, frames=24):
        """Block resting on the floor after `frames` frames (no friction needed: nothing pushes sideways)."""
        _, x, v = self.run(self.x0.clone(), torch.zeros_like(self.x0), frames)
        return x, torch.zeros_like(v)
