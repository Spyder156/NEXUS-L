"""Varied MuJoCo ground truth for training / testing the rigid engine's learned contact part.

Scene types (each 2 s at 24 fps -> 49 recorded states, MuJoCo step 2 ms):
  push    : a 1 cm finger (kinematic) pushes object A along the floor for 1.5 s; B may sit in the way
  collide : A slides (0.5-1.5 m/s, random spin) into B
  stack   : A placed 1 cm above B (B on the floor), released, small sideways offset
  drop    : A dropped from 0.1-0.4 m with random orientation and spin onto the floor (B elsewhere)
Shapes: box, sphere, capsule (sizes 3-10 cm, masses 0.2-1.0 kg). One mu per episode for all contacts.

Splits (see SPLITS): train / test_same (same mix, new seeds) / test_scene (drop only) /
test_shape (capsule-only objects) / test_mu (mu 0.7-0.9).

Conventions of the saved npz (our frame: +y up, SI): MuJoCo is z-up; v_ours = C v_mj with
C = [[1,0,0],[0,0,1],[0,-1,0]], i.e. (x, y, z)_ours = (x, z, -y)_mj. Quaternions wxyz, body -> world.
Per body b (0 = A, 1 = B): kind (1 sphere, 2 box, 3 capsule), size in OUR body axes
(sphere: [r,0,0]; box: half extents [hx, hy(up), hz]; capsule: [r, half_len (axis = body y), 0]),
mass, inertia diag in our body axes (taken from MuJoCo), x (T,2,3), q (T,2,4), v, w (T,2,3) world.
Finger: finger_x (T,3), finger_v (3,) until push_time (push scenes only; else parked far away).
"""
import json
import pathlib
import sys

import mujoco
import numpy as np

C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
FPS, T_REC = 24, 2.0
KIND = {"sphere": 1, "box": 2, "capsule": 3}

SPLITS = {   # name: (n episodes, scene types, shapes, mu range, seed offset)
    "train":      (1500, ["push", "collide", "stack"], ["box", "sphere"], (0.2, 0.7), 0),
    "test_same":  (150, ["push", "collide", "stack"], ["box", "sphere"], (0.2, 0.7), 100000),
    "test_scene": (150, ["drop"], ["box", "sphere"], (0.2, 0.7), 200000),
    "test_shape": (150, ["push", "collide", "stack"], ["capsule"], (0.2, 0.7), 300000),
    "test_mu":    (150, ["push", "collide", "stack"], ["box", "sphere"], (0.7, 0.9), 400000),
    "val":        (150, ["push", "collide", "stack"], ["box", "sphere"], (0.2, 0.7), 500000),   # checkpoint selection only
}


def rand_shape(rng, shapes):
    s = shapes[rng.integers(len(shapes))]
    if s == "box":
        return s, rng.uniform(0.03, 0.10, 3)                           # MuJoCo half sizes (x, y, z-up)
    if s == "sphere":
        return s, np.array([rng.uniform(0.03, 0.08), 0, 0])
    return s, np.array([rng.uniform(0.02, 0.05), rng.uniform(0.02, 0.07), 0])  # capsule r, half length


def geom_xml(kind, size, mass):
    if kind == "box":
        return f'<geom type="box" size="{size[0]} {size[1]} {size[2]}" mass="{mass}"/>'
    if kind == "sphere":
        return f'<geom type="sphere" size="{size[0]}" mass="{mass}"/>'
    return f'<geom type="capsule" size="{size[0]} {size[1]}" mass="{mass}"/>'


def rest_height(kind, size, quat_mj):
    """Lowest point below the centre for a body with MuJoCo orientation quat_mj (z-up)."""
    R = np.zeros(9); mujoco.mju_quat2Mat(R, quat_mj); R = R.reshape(3, 3)
    if kind == "box":
        return float(np.abs(R[2]) @ size)                             # sum |R_zj| h_j
    if kind == "sphere":
        return float(size[0])
    return float(size[0] + abs(R[2, 2]) * size[1])                    # capsule axis = local z


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def random_quat(rng):
    q = rng.normal(size=4); return q / np.linalg.norm(q)


def lying_quat(kind, rng, yaw):
    """Resting orientation: boxes/spheres upright with a yaw; capsules lying on their side."""
    q = yaw_quat(yaw)
    if kind == "capsule":
        qx = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])  # axis z -> horizontal
        out = np.zeros(4); mujoco.mju_mulQuat(out, q, qx); return out
    return q


def episode(seed, scene, shapes, mu_rng):
    rng = np.random.default_rng(seed)
    mu = float(rng.uniform(*mu_rng))
    kA, sA = rand_shape(rng, shapes); kB, sB = rand_shape(rng, shapes)
    mA, mB = rng.uniform(0.2, 1.0, 2)
    yaw = rng.uniform(-np.pi, np.pi); d = np.array([np.cos(yaw), np.sin(yaw)]); side = np.array([-d[1], d[0]])
    qA, qB = lying_quat(kA, rng, rng.uniform(-np.pi, np.pi)), lying_quat(kB, rng, rng.uniform(-np.pi, np.pi))
    pA, pB = np.zeros(3), np.array([3.0, 3.0, rest_height(kB, sB, qB)])   # unused B parked far away, resting on the floor
    vA, wA = np.zeros(3), np.zeros(3)
    finger0, vf, push_time = np.array([5.0, 5.0, 0.5]), np.zeros(3), 0.0
    if scene == "push":
        speed = rng.uniform(0.15, 0.4); push_time = 1.5
        hA = rest_height(kA, sA, qA)
        reach = 0.11 if kA == "box" else (sA[0] + (sA[1] if kA == "capsule" else 0))
        off = rng.uniform(-0.5, 0.5) * 0.05
        f2 = -d * (reach + 0.04) + side * off
        finger0 = np.array([f2[0], f2[1], rng.uniform(0.3, 0.7) * 2 * hA])
        vf = np.array([d[0], d[1], 0]) * speed
        pA = np.array([0, 0, hA])
        if rng.random() < 0.5:
            b2 = d * rng.uniform(0.22, 0.32) + side * rng.uniform(-0.05, 0.05)
            pB = np.array([b2[0], b2[1], rest_height(kB, sB, qB)])
    elif scene == "collide":
        pA = np.array([0, 0, rest_height(kA, sA, qA)])
        b2 = d * rng.uniform(0.3, 0.45) + side * rng.uniform(-0.04, 0.04)
        pB = np.array([b2[0], b2[1], rest_height(kB, sB, qB)])
        vA = np.array([d[0], d[1], 0]) * rng.uniform(0.5, 1.5); wA = np.array([0, 0, rng.uniform(-6, 6)])
    elif scene == "stack":
        hB = rest_height(kB, sB, qB); pB = np.array([0, 0, hB])
        topB = 2 * hB
        off = side * rng.uniform(-0.02, 0.02) + d * rng.uniform(-0.02, 0.02)
        pA = np.array([off[0], off[1], topB + rest_height(kA, sA, qA) + 0.01])
    elif scene == "drop":
        qA = random_quat(rng)
        pA = np.array([0, 0, rest_height(kA, sA, qA) + rng.uniform(0.1, 0.4)])
        vA = np.array([*(rng.uniform(-0.5, 0.5, 2)), 0]); wA = rng.uniform(-8, 8, 3)
    xml = f"""
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic"/>
  <default><geom condim="3" friction="{mu} 0.005 0.0001"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="A" pos="{pA[0]} {pA[1]} {pA[2]}" quat="{qA[0]} {qA[1]} {qA[2]} {qA[3]}"><freejoint/>{geom_xml(kA, sA, mA)}</body>
    <body name="B" pos="{pB[0]} {pB[1]} {pB[2]}" quat="{qB[0]} {qB[1]} {qB[2]} {qB[3]}"><freejoint/>{geom_xml(kB, sB, mB)}</body>
    <body name="finger" mocap="true" pos="{finger0[0]} {finger0[1]} {finger0[2]}"><geom type="sphere" size="0.01"/></body>
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(m)
    # initial velocity of A: free joint qvel = [linear (world), angular (body frame)]
    jA = m.body("A").jntadr[0]; dofA = m.jnt_dofadr[jA]
    RA = np.zeros(9); mujoco.mju_quat2Mat(RA, qA); RA = RA.reshape(3, 3)
    data.qvel[dofA:dofA + 3] = vA; data.qvel[dofA + 3:dofA + 6] = RA.T @ wA
    mujoco.mj_forward(m, data)
    n_sub = int(round(1.0 / FPS / m.opt.timestep))
    rec = {k: [] for k in ("x", "q", "v", "w", "fx")}
    for k in range(int(T_REC * FPS) + 1):
        for name in ("A", "B"):
            bid = m.body(name).id
            rec["x"].append(C @ data.xpos[bid])
            qq = np.zeros(4); mujoco.mju_mat2Quat(qq, (C @ data.xmat[bid].reshape(3, 3) @ C.T).reshape(-1)); rec["q"].append(qq)
            vel = np.zeros(6); mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)
            rec["w"].append(C @ vel[:3]); rec["v"].append(C @ vel[3:])
        rec["fx"].append(C @ data.mocap_pos[0].copy())
        if k == int(T_REC * FPS):
            break
        for _ in range(n_sub):
            if data.time < push_time:
                data.mocap_pos[0] += vf * m.opt.timestep
            mujoco.mj_step(m, data)
    T = len(rec["fx"])
    kinds, sizes, inert = [], [], []
    for name, k_, s_ in (("A", kA, sA), ("B", kB, sB)):
        bid = m.body(name).id
        assert np.allclose(np.abs(m.body_iquat[bid]), [1, 0, 0, 0], atol=1e-6) or k_ == "sphere", "inertia frame not aligned"
        I = m.body_inertia[bid]                                        # MuJoCo body axes (x, y, z-up)
        inert.append([I[0], I[2], I[1]])                               # ours: (x, y-up, z)
        kinds.append(KIND[k_])
        sizes.append([s_[0], s_[2], s_[1]] if k_ == "box" else [s_[0], s_[1], 0.0])
    return {"x": np.array(rec["x"]).reshape(T, 2, 3), "q": np.array(rec["q"]).reshape(T, 2, 4),
            "v": np.array(rec["v"]).reshape(T, 2, 3), "w": np.array(rec["w"]).reshape(T, 2, 3),
            "finger_x": np.array(rec["fx"]), "finger_v": C @ vf, "push_time": push_time, "finger_r": 0.01,
            "kind": np.array(kinds), "size": np.array(sizes), "mass": np.array([m.body_mass[m.body("A").id], m.body_mass[m.body("B").id]]),
            "inertia": np.array(inert), "mu": mu, "scene": scene, "fps": FPS, "seed": seed}


def make_split(root, name):
    n, scenes, shapes, mu_rng, off = SPLITS[name]
    out = pathlib.Path(root) / name; out.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(n):
        seed = off + i
        scene = scenes[i % len(scenes)]
        ep = episode(seed, scene, shapes, mu_rng)
        np.savez(out / f"ep_{seed:06d}.npz", **ep)
        meta.append({"seed": seed, "scene": scene, "mu": ep["mu"], "kinds": ep["kind"].tolist()})
    (out / "meta.json").write_text(json.dumps(meta))
    return n


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "/media/raghav/HardDrive1/NEXUS_Friction/mj_scenes"
    names = sys.argv[2:] or list(SPLITS)
    for nm in names:
        print(nm, make_split(root, nm))
