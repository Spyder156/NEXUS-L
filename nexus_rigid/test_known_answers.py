"""Known-answer tests for the rigid-body core (engine.py). SI units, g = 9.81, float64, CPU.
Usage: python test_known_answers.py [t1 t2 ...]   (default: all)
"""
import math
import sys
import time

import torch

from engine import Shape, World, axis_angle_quat, quat_to_mat, step

G = 9.81
which = sys.argv[1:] or ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"]
torch.set_num_threads(4)


def run(world, st, T, h, **kw):
    """Roll out T seconds; returns list of (state, contacts) per step."""
    out = []
    for _ in range(int(round(T / h))):
        st, ct = step(world, st, h, **kw)
        out.append((st, ct))
    return out


def tilt_deg(q):
    """Angle between the body's y axis and world up, degrees."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(quat_to_mat(q)[1, 1])))))


def floor_pen(world, st, i):
    """Deepest probe of body i below y = 0 [m] (0 if none)."""
    R = quat_to_mat(st["q"][i])
    y = st["x"][i, 1] + (world.shapes[i].probes[:, :3] @ R.T)[:, 1] - world.shapes[i].probes[:, 3]
    return float((-y).clamp_min(0).max())


# ------------------------------------------------------------------ T1 ball off a big sphere
if "t1" in which:
    print("T1  ball (r=0.1) released near the top of a fixed sphere (R=1), theta0 = 0.05 rad")
    R0, r, th0, h = 1.0, 0.1, 0.05, 1 / 480
    for lab, mu, want in (("frictionless (slides)", 0.0, 2 / 3), ("rolling, mu=100", 100.0, 10 / 17)):
        w = World(gravity=G)
        w.add(Shape.sphere(R0), 0.0, [0, 0, 0], mu=mu)
        b = w.add(Shape.sphere(r), 1.0, [(R0 + r) * math.sin(th0), (R0 + r) * math.cos(th0), 0.0], mu=mu)
        st = w.init_state()
        cos_leave, slip = None, 0.0
        for k in range(int(3 / h)):
            st, ct = step(w, st, h, iters=30)
            N = 0.0 if ct is None else float(ct["ln"].sum()) / h
            c = float(st["x"][b, 1] / st["x"][b].norm())
            if c < 0.95 and N <= 1e-9 and cos_leave is None:
                cos_leave = c
                break
            if mu > 0 and c > 0.65:                                   # rolling check: |v| vs |w| r
                slip = max(slip, abs(float(st["v"][b].norm() - st["w"][b].norm() * r)) / max(float(st["v"][b].norm()), 1e-9))
        exp = want * math.cos(th0)
        print(f"    {lab:<22} leaves at cos(theta) = {cos_leave:.4f} vs {exp:.4f} ({100 * (cos_leave / exp - 1):+.2f}%)"
              + (f" | max slip (|v| - w r)/|v| before leaving: {slip:.1e}" if mu > 0 else ""))

# ------------------------------------------------------------------ T2 kicked box stops at v^2 / (2 mu g)
if "t2" in which:
    print("\nT2  box 0.4 x 0.2 x 0.3 m, 2 kg, kicked to 2 m/s on the floor")
    for mu in (0.2, 0.5):
        for h in (1 / 240, 1 / 96):
            w = World(gravity=G)
            w.add(Shape.plane(), 0.0, [0, 0, 0], mu=mu)
            b = w.add(Shape.box(0.2, 0.1, 0.15), 2.0, [0, 0.1, 0], mu=mu)
            st = w.init_state(); st["v"][b, 0] = 2.0
            traj = run(w, st, 2.0, h)
            xs = torch.stack([s["x"][b, 0] for s, _ in traj])
            vx = torch.stack([s["v"][b, 0] for s, _ in traj])
            t_stop = (int((vx.abs() < 1e-6).nonzero()[0]) + 1) * h if bool((vx.abs() < 1e-6).any()) else float("nan")
            pen = max(floor_pen(w, s, b) for s, _ in traj)
            tilt = max(tilt_deg(s["q"][b]) for s, _ in traj)
            d_want, t_want = 4 / (2 * mu * G), 2 / (mu * G)
            print(f"    mu={mu}, h=1/{round(1 / h)}: stops at {float(xs[-1]):.4f} m vs {d_want:.4f} ({100 * (float(xs[-1]) / d_want - 1):+.2f}%),"
                  f" t {t_stop:.3f} vs {t_want:.3f} s | max sink {1000 * pen:.2f} mm | max tilt {tilt:.3f} deg")

# ------------------------------------------------------------------ T3 tipping threshold mu > w/h
if "t3" in which:
    print("\nT3  tall box 0.2 x 0.6 x 0.2 m (w/h = 1/3) kicked to 3 m/s: tips only if mu > 1/3")
    for mu in (0.25, 0.30, 0.37, 0.45):
        w = World(gravity=G)
        w.add(Shape.plane(), 0.0, [0, 0, 0], mu=mu)
        b = w.add(Shape.box(0.1, 0.3, 0.1), 1.0, [0, 0.3, 0], mu=mu)
        st = w.init_state(); st["v"][b, 0] = 3.0
        traj = run(w, st, 1.5, 1 / 240)
        tilt = max(tilt_deg(s["q"][b]) for s, _ in traj)
        print(f"    mu={mu:.2f} ({'above' if mu > 1 / 3 else 'below'} 1/3): max tilt {tilt:7.3f} deg -> {'TIPS' if tilt > 1 else 'no tip'}")

# ------------------------------------------------------------------ T4 torque: spin-up and spin-down
if "t4" in which:
    print("\nT4a frictionless floor, F = 4 N along x applied 0.1 m off-centre (in z): w_y = F d t / I_yy")
    w = World(gravity=G)
    w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.0)
    b = w.add(Shape.box(0.2, 0.1, 0.15), 2.0, [0, 0.1, 0], mu=0.0)
    st = w.init_state()
    F = torch.zeros(2, 3, dtype=torch.float64); F[b, 0] = 4.0
    Tq = torch.zeros(2, 3, dtype=torch.float64); Tq[b] = torch.linalg.cross(torch.tensor([0, 0, 0.1], dtype=torch.float64), F[b], dim=0)
    traj = run(w, st, 0.5, 1 / 240, f_ext=F, tau_ext=Tq)
    I_yy = 2.0 * (0.4 ** 2 + 0.3 ** 2) / 12
    print(f"    at 0.5 s: w_y = {float(traj[-1][0]['w'][b, 1]):.5f} vs {-4 * 0.1 * 0.5 / I_yy:.5f} rad/s | "
          f"v_x = {float(traj[-1][0]['v'][b, 0]):.5f} vs {4 / 2 * 0.5:.5f} m/s")
    print("T4b same box spinning at 6 rad/s about y on the floor, mu = 0.3 (pure spin, uniform pressure)")
    w = World(gravity=G)
    w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.3)
    b = w.add(Shape.box(0.2, 0.1, 0.15), 2.0, [0, 0.1, 0], mu=0.3)
    st = w.init_state(); st["w"][b, 1] = 6.0
    traj = run(w, st, 2.0, 1 / 240)
    wy = torch.stack([s["w"][b, 1] for s, _ in traj])
    t_stop = (int((wy.abs() < 1e-6).nonzero()[0]) + 1) / 240 if bool((wy.abs() < 1e-6).any()) else float("nan")
    base = w.shapes[b].probes[:, :3][w.shapes[b].probes[:, 1] < -0.099]       # bottom-face probes
    r_mean = float(base[:, [0, 2]].norm(dim=1).mean())
    t_want = 6.0 / (0.3 * 2.0 * G * r_mean / I_yy)
    # continuum value for a 0.4 x 0.3 rectangle: mean distance from centre by fine sampling
    gx, gz = torch.meshgrid(torch.linspace(-0.2, 0.2, 801, dtype=torch.float64), torch.linspace(-0.15, 0.15, 601, dtype=torch.float64), indexing="ij")
    r_cont = float(torch.sqrt(gx ** 2 + gz ** 2).mean())
    print(f"    stops spinning at {t_stop:.3f} s vs {t_want:.3f} s for equal load on the {len(base)} base probes "
          f"({100 * (t_stop / t_want - 1):+.2f}%); continuum base would give {6.0 / (0.3 * 2.0 * G * r_cont / I_yy):.3f} s | "
          f"drift of centre {1000 * float(traj[-1][0]['x'][b, [0, 2]].norm()):.3f} mm")

# ------------------------------------------------------------------ T5 stacking at rest
if "t5" in which:
    print("\nT5  box on box on the floor, 3 s at rest")
    for h in (1 / 240, 1 / 96):
        w = World(gravity=G)
        w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.5)
        b1 = w.add(Shape.box(0.25, 0.1, 0.25), 3.0, [0, 0.1, 0], mu=0.5)
        b2 = w.add(Shape.box(0.15, 0.1, 0.15), 1.0, [0.03, 0.3, 0.02], mu=0.5)
        st = w.init_state(); x20 = st["x"][b2].clone()
        t0 = time.time(); traj = run(w, st, 3.0, h)
        fin = traj[-1][0]
        ke = float(0.5 * 3 * fin["v"][b1].pow(2).sum() + 0.5 * 1 * fin["v"][b2].pow(2).sum())
        d2 = 1000 * float((fin["x"][b2] - x20)[[0, 2]].norm())
        sink2 = 1000 * float((0.3 - fin["x"][b2, 1]))
        print(f"    h=1/{round(1 / h)}: top box drift {d2:.4f} mm sideways, {sink2:.3f} mm down | bottom box sink {1000 * floor_pen(w, fin, b1):.3f} mm"
              f" | KE at end {ke:.2e} J | {time.time() - t0:.1f} s wall")

# ------------------------------------------------------------------ T6 bounce height e^2
if "t6" in which:
    print("\nT6  ball (r=0.1) dropped from 1.0 m (bottom height) onto the floor, mu = 0")
    for e in (0.0, 0.5, 1.0):
        w = World(gravity=G)
        w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.0, e=e)
        b = w.add(Shape.sphere(0.1), 1.0, [0, 1.1, 0], mu=0.0, e=e)
        st = w.init_state()
        traj = run(w, st, 1.6, 1 / 960, iters=10)
        y = torch.stack([s["x"][b, 1] for s, _ in traj]) - 0.1
        vy = torch.stack([s["v"][b, 1] for s, _ in traj])
        hit = int((vy > 0).nonzero()[0]) if bool((vy > 0).any()) else None
        apex = float(y[hit:].max()) if hit is not None else 0.0
        print(f"    e={e}: rebound apex {apex:.4f} m vs e^2 * 1.0 = {e * e:.4f} m")

# ------------------------------------------------------------------ T7 two-box collision, momentum
if "t7" in which:
    print("\nT7  box A (1 kg, 1 m/s) slides into box B (1 kg, at rest), frictionless floor")
    for e in (0.0, 1.0):
        w = World(gravity=G)
        w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.0, e=0.0)
        a = w.add(Shape.box(0.1, 0.1, 0.1), 1.0, [0, 0.1, 0], mu=0.0, e=e)
        b = w.add(Shape.box(0.1, 0.1, 0.1), 1.0, [0.3, 0.1, 0], mu=0.0, e=e)
        st = w.init_state(); st["v"][a, 0] = 1.0
        traj = run(w, st, 0.6, 1 / 240)
        fin = traj[-1][0]
        p = float(fin["v"][a, 0] + fin["v"][b, 0])
        want = (0.5, 0.5) if e == 0 else (0.0, 1.0)
        pen = 0.0
        for s, ct in traj:
            if ct is not None:
                m = ((ct["ia"] > 0) & (ct["ib"] > 0))
                if bool(m.any()):
                    pen = max(pen, float((-ct["gap"][m]).clamp_min(0).max()))
        print(f"    e={e}: final v_A {float(fin['v'][a, 0]):+.4f}, v_B {float(fin['v'][b, 0]):+.4f} (want {want[0]:+.1f}, {want[1]:+.1f})"
              f" | total momentum {p:.6f} (want 1) | max box-box overlap {1000 * pen:.2f} mm")

# ------------------------------------------------------------------ T8 video-rate step: pushed box with a kinematic pusher
if "t8" in which:
    print("\nT8  kinematic finger (sphere r=0.02) pushes a box at 0.3 m/s for 1 s, mu = 0.4, at h = 1/240 and h = 1/96")
    for h in (1 / 240, 1 / 96):
        w = World(gravity=G)
        w.add(Shape.plane(), 0.0, [0, 0, 0], mu=0.4)
        b = w.add(Shape.box(0.1, 0.05, 0.1), 0.5, [0, 0.05, 0], mu=0.4)
        f = w.add(Shape.sphere(0.02), 0.0, [-0.125, 0.05, 0.04], mu=0.4)  # 4 cm off-centre -> box turns
        st = w.init_state()
        kv = torch.zeros(3, 3, dtype=torch.float64); kv[f, 0] = 0.3
        traj = run(w, st, 1.0, h, kin_v=kv, kin_w=torch.zeros(3, 3, dtype=torch.float64))
        fin = traj[-1][0]
        R = quat_to_mat(fin["q"][b])
        yaw = math.degrees(math.atan2(float(R[0, 2]), float(R[0, 0])))
        pen = max(floor_pen(w, s, b) for s, _ in traj)
        print(f"    h=1/{round(1 / h)}: box moved {1000 * float(fin['x'][b, 0]):.1f} mm, turned {yaw:+.2f} deg, max tilt {max(tilt_deg(s['q'][b]) for s, _ in traj):.3f} deg,"
              f" max sink {1000 * pen:.2f} mm, finger-box gap at end {1000 * float((fin['x'][f] - fin['x'][b]).norm() - 0.02):.1f} mm from centre")
