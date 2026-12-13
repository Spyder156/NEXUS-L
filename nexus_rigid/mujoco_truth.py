"""Independent ground truth from MuJoCo: a finger pushes box A along the floor; A may run into box B.

Per episode (seeded): box sizes (half extents 4-10 cm), masses (0.2-1.0 kg), object-floor friction mu
(0.2-0.8, same for box-box), finger = kinematic sphere (r = 1 cm, mocap) at 30-70% of A's height,
lateral offset up to 60% of A's half width (-> A turns), speed 0.15-0.4 m/s, pushing for the first 1.5 s.
B sits in A's path in about half the episodes. Recorded at 24 fps for 2 s (49 states).

Saved per episode (npz): box pose x (T, 2, 3) [m, world, +y up], q (T, 2, 4) wxyz body->world,
v (T, 2, 3) [m/s], w (T, 2, 3) [rad/s, world], finger x (T, 3), finger_v (3,), half extents (2, 3), mass (2,), mu.
MuJoCo uses +z up; everything is converted to +y up here: (x, y, z)_ours = (x_mj, z_mj, -y_mj).
"""
import json
import pathlib
import sys

import mujoco
import numpy as np

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/media/raghav/HardDrive1/NEXUS_Friction/mj_push")
N_EP = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
FPS, T_REC, T_PUSH = 24, 2.0, 1.5

# z-up (MuJoCo) -> y-up (ours): rotation taking v_mj to v_ours = (x, z, -y)
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)


def mat_to_quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def episode(seed):
    rng = np.random.default_rng(seed)
    hA = rng.uniform(0.04, 0.10, 3); hB = rng.uniform(0.04, 0.10, 3)
    mA, mB = rng.uniform(0.2, 1.0, 2)
    mu = float(rng.uniform(0.2, 0.8))
    yaw = rng.uniform(-np.pi, np.pi)                                  # push direction in the floor plane
    d = np.array([np.cos(yaw), np.sin(yaw)])                          # MuJoCo xy
    speed = float(rng.uniform(0.15, 0.4))
    height = float(rng.uniform(0.3, 0.7)) * 2 * hA[2]
    off = float(rng.uniform(-0.6, 0.6)) * min(hA[0], hA[1])
    with_b = bool(rng.random() < 0.5)
    yawA = yaw + rng.uniform(-0.3, 0.3); yawB = rng.uniform(-np.pi, np.pi)
    # A at origin; finger starts 3 cm behind A's back face along -d, offset sideways
    reachA = abs(hA[0] * np.cos(yawA - yaw)) + abs(hA[1] * np.sin(yawA - yaw))
    side = np.array([-d[1], d[0]])
    f0 = -d * (reachA + 0.03 + 0.01) + side * off
    posB = d * rng.uniform(0.18, 0.30) + side * rng.uniform(-0.06, 0.06) if with_b else np.array([3.0, 3.0])
    xml = f"""
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic"/>
  <default><geom condim="3" friction="{mu} 0.005 0.0001"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="A" pos="0 0 {hA[2]}" euler="0 0 {np.degrees(yawA)}">
      <freejoint/><geom type="box" size="{hA[0]} {hA[1]} {hA[2]}" mass="{mA}"/>
    </body>
    <body name="B" pos="{posB[0]} {posB[1]} {hB[2]}" euler="0 0 {np.degrees(yawB)}">
      <freejoint/><geom type="box" size="{hB[0]} {hB[1]} {hB[2]}" mass="{mB}"/>
    </body>
    <body name="finger" mocap="true" pos="{f0[0]} {f0[1]} {height}">
      <geom type="sphere" size="0.01" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    n_sub = int(round(1.0 / FPS / m.opt.timestep))
    vf = np.array([d[0], d[1], 0.0]) * speed
    rec = {k: [] for k in ("x", "q", "v", "w", "fx")}
    for k in range(int(T_REC * FPS) + 1):
        for b, name in enumerate(("A", "B")):
            bid = m.body(name).id
            rec["x"].append(C @ data.xpos[bid]); rec["q"].append(mat_to_quat(C @ data.xmat[bid].reshape(3, 3) @ C.T))
            vel = np.zeros(6); mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)  # world frame: [ang, lin]
            rec["w"].append(C @ vel[:3]); rec["v"].append(C @ vel[3:])
        rec["fx"].append(C @ data.mocap_pos[0].copy())
        if k == int(T_REC * FPS):
            break
        for _ in range(n_sub):
            t = data.time
            if t < T_PUSH:
                data.mocap_pos[0] += vf * m.opt.timestep
            mujoco.mj_step(m, data)
    T = len(rec["fx"])
    out = {"x": np.array(rec["x"]).reshape(T, 2, 3), "q": np.array(rec["q"]).reshape(T, 2, 4),
           "v": np.array(rec["v"]).reshape(T, 2, 3), "w": np.array(rec["w"]).reshape(T, 2, 3),
           "finger_x": np.array(rec["fx"]), "finger_v": C @ vf, "push_time": T_PUSH, "fps": FPS,
           "half": np.stack([hA[[0, 2, 1]], hB[[0, 2, 1]]]),           # box half extents in OUR body axes (x, y-up, z)
           "mass": np.array([mA, mB]), "mu": mu, "with_b": with_b, "finger_r": 0.01, "seed": seed}
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(N_EP):
        ep = episode(SEED0 + i)
        np.savez(OUT / f"ep_{SEED0 + i:05d}.npz", **ep)
        meta.append({"seed": SEED0 + i, "mu": ep["mu"], "with_b": ep["with_b"]})
    (OUT / f"meta_{SEED0}.json").write_text(json.dumps(meta))
    print(f"wrote {N_EP} episodes to {OUT}")
