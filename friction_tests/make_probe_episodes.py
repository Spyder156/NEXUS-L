"""Probe episodes for TRAINED models: one box kicked across the floor, one per mu, in the builder's own
npz format (so the trained models run through their own dataset loader + rollout code).

Scene (n_objects = 2, like training): object 0 = flat box shape_088 (W/H = 3.1, cannot tip for mu < 3; FPS 128 pts, diameter 1) resting on the floor
with initial velocity v0 = (V0, 0, 0); object 1 = an ellipsoid parked far away (x = +4.5, z = +2.5), at
rest, never touched. No external force. Simulator = patched builder, 64 substeps, k = (500, 500).
Known answer for object 0 (Coulomb): stops after v0^2 / (2 mu g), g = 4; mu = 0 slides V0 * 2 s.
Output: /media/raghav/HardDrive1/NEXUS_Friction/probe_slide/dataset_multiobj2_chunk_0000.npz
"""
import os
import sys

import numpy as np

from common_fric import gt

OUT = "/media/raghav/HardDrive1/NEXUS_Friction/probe_slide"
SHAPES = "/media/raghav/HardDrive1/NEXUS_Friction/shapes_h5"
V0 = 1.0
MUS = [0.0, 0.15, 0.3, 0.5, 0.8]

args = gt.build_argparser().parse_args(["--src_h5_dir", SHAPES, "--dst_dir", OUT, "--n_objects", "2"])
args.T = 49
if os.path.exists(OUT) and os.listdir(OUT):
    sys.exit(f"refusing to overwrite {OUT}")


def shape(name, seed):
    x, _ = gt.read_h5_geometry(os.path.join(SHAPES, name))
    xf, _ = gt.farthest_point_sample(x, 128, seed=seed)
    xn, _, _ = gt.normalize_object(xf, 1.0)
    return xn


rest_list = [shape("shape_088_box.h5", 1), shape("shape_001_ellipsoid.h5", 2)]
kvals = np.array([500.0, 500.0], np.float32)
xA = rest_list[0] - np.array([0.0, rest_list[0][:, 1].min() - args.particle_radius, 0.0], np.float32)
xB = rest_list[1] - np.array([-4.5, rest_list[1][:, 1].min() - args.particle_radius, -2.5], np.float32)
x0 = np.concatenate([xA, xB]).astype(np.float32)
oid = np.r_[np.zeros(len(xA), np.int64), np.ones(len(xB), np.int64)]
v0 = np.zeros_like(x0); v0[: len(xA), 0] = V0
floor_pts, floor_nrm = gt.make_floor_point_cloud(x0, 0.0, 1024, 0.8)
edges, rest, coef_k1, edge_oid = gt.build_global_springs(rest_list, kvals, args, np.random.RandomState(0))
T, n_obj = args.T, len(x0)
episodes = []
for i, mu in enumerate(MUS):
    zero_f = np.zeros((T, n_obj, 3), np.float32)
    pos_dyn, vel_dyn, diag = gt.simulate(x0, v0, oid, edges, rest, edge_oid, kvals, zero_f, np.float32([0, -4, 0]), args, floor_mu=mu)
    pos, vel, x_init, types, env_normals = gt.append_floor(pos_dyn, vel_dyn, x0, floor_pts, floor_nrm)
    n_total = pos.shape[1]
    object_id = np.concatenate([oid, -np.ones(len(floor_pts), np.int64)])
    ef = np.zeros((T, n_total, 3), np.float32); em = np.zeros((T, n_total), np.float32)
    gf = np.zeros_like(ef); gf[:, :n_obj] = np.float32([0, -4, 0]); gm = np.zeros_like(em); gm[:, :n_obj] = 1.0
    episodes.append({
        "pos": pos.astype(np.float32), "vel": vel.astype(np.float32), "vel_inst": diag["vel_inst"], "types": types, "object_id": object_id,
        "x_init": x_init.astype(np.float32), "k_values": kvals, "k_triplet": kvals, "k": kvals, "E": kvals,
        "extra_force": ef, "extra_mask": em, "gravity_force": gf, "gravity_mask": gm, "total_force": ef + gf, "total_mask": gm,
        "ext_force": ef, "ext_mask": em, "floor_height": np.float32(0.0), "env_normals": env_normals.astype(np.float32),
        "floor_mu": np.float32(mu), "has_floor": np.int64(1), "has_gravity": np.int64(1), "has_external_force": np.int64(0),
        "n_obj": np.int64(n_obj), "n_env": np.int64(n_total - n_obj), "n_obj_each": np.int64(128),
        "group_index": np.int64(900000 + i), "multi_index": np.int64(900000 + i), "repeat_index": np.int64(0), "k_tuple_index": np.int64(0),
        "first_obj_obj_contact_frame": np.int64(-1), "first_floor_contact_frame": np.int64(diag["first_floor"]),
        "first_any_contact_frame": np.int64(diag["first_floor"]),
    })
    cA = pos_dyn[:, : len(xA), 0].mean(1)
    print(f"mu={mu:.2f}: simulator box travel {cA[-1] - cA[0]:.4f} (Coulomb {V0 ** 2 / (2 * mu * 4) if mu > 0 else V0 * 2:.4f})")
args.n_objects = 2
gt.save_chunk(OUT, 0, episodes, args)
