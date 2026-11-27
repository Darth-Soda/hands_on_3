#!/usr/bin/env python
"""
Plan a complex shape (letter R, star, heart, infinity, or your own points) for the
end-effector and convert it to joints with the TRAINED IK network (Option B).

The shape is drawn in a VERTICAL plane facing a camera placed in front of the arm
(the plane y = y0, letter width along x, letter height along z). Put the phone on a
tripod on the -y side, beyond the gripper, looking back at the arm.

  python make_shape_trajectory.py --shape R
  python make_shape_trajectory.py --shape star --height 70
  python make_shape_trajectory.py --shape custom --points my_shape.csv   (x_mm,z_mm per line, drawn in order)

Output: outputs/shape_<name>_trajectory.csv   (same format as B_joint_trajectory.csv -> run_on_robot.py)
        outputs/shape_<name>_preview.png
Nothing is written if any point fails the joint-limit, region or step checks.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlp import MLP
from kinematics import fk, ik_analytic, in_region
from robot_config import dh_to_servo, deg_to_enc, check_servo_limits

MAX_STEP_ENC = 80


# ---------------- shapes, in a unit box: u = horizontal (0..1), v = vertical (0..1) ----------------
def arc(cx, cy, r, a0, a1, n=40):
    a = np.radians(np.linspace(a0, a1, n))
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def shape_R():
    """Letter R as ONE continuous stroke: up the stem, round the bowl, back to the stem, down the leg."""
    w, mid = 0.62, 0.5
    r = (1 - mid) / 2                                   # bowl radius
    stem = np.array([[0, 0], [0, 1]])
    top = np.array([[0, 1], [w - r, 1]])
    bowl = arc(w - r, mid + r, r, 90, -90)
    back = np.array([[w - r, mid], [0, mid]])
    leg = np.array([[0.18, mid], [w + 0.05, 0]])          # leg starts a little right of the stem
    return [stem, top, bowl, back, np.array([[0, mid], [0.18, mid]]), leg]


def shape_star():
    a = np.radians(90 + 144 * np.arange(6))
    return [np.column_stack([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)])]


def shape_heart():
    t = np.linspace(0, 2 * np.pi, 200)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    P = np.column_stack([x, y]); P = (P - P.min(0)) / (P.max(0) - P.min(0)).max()
    return [P]


def shape_infinity():
    t = np.linspace(0, 2 * np.pi, 200)
    x = np.cos(t) / (1 + np.sin(t) ** 2); y = np.sin(t) * np.cos(t) / (1 + np.sin(t) ** 2)
    P = np.column_stack([x, y]); P = (P - P.min(0)) / (P.max(0) - P.min(0)).max()
    return [P]


SHAPES = {"R": shape_R, "star": shape_star, "heart": shape_heart, "infinity": shape_infinity}


def build_path(strokes, speed, dt, dwell):
    """Join strokes, resample at constant speed, and pause `dwell` s at every corner."""
    pts = [strokes[0][0]]
    corners = []
    for s in strokes:
        for p in s[1:] if np.allclose(s[0], pts[-1]) else s:
            pts.append(p)
        corners.append(len(pts) - 1)
    P = np.array(pts, float)
    # corners = stroke ends + sharp turns inside a stroke
    for i in range(1, len(P) - 1):
        a, b = P[i] - P[i - 1], P[i + 1] - P[i]
        if np.linalg.norm(a) > 1e-9 and np.linalg.norm(b) > 1e-9:
            if np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) < np.cos(np.radians(35)):
                corners.append(i)
    corners = set(corners)
    out = [P[0]] * int(dwell / dt)
    step = speed * dt
    for i in range(1, len(P)):
        seg = np.linalg.norm(P[i] - P[i - 1])
        n = max(1, int(np.ceil(seg / step)))
        out += [P[i - 1] + (P[i] - P[i - 1]) * k / n for k in range(1, n + 1)]
        if i in corners:
            out += [P[i]] * int(dwell / dt)
    out += [P[-1]] * int(dwell / dt)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="R", choices=list(SHAPES) + ["custom"])
    ap.add_argument("--points", help="CSV of x_mm,z_mm for --shape custom (drawn in order, relative to the shape centre)")
    ap.add_argument("--height", type=float, default=80.0, help="shape height in mm")
    ap.add_argument("--center", type=float, nargs=3, default=[0.0, -250.0, 110.0], help="shape centre x y z (mm)")
    ap.add_argument("--speed", type=float, default=20.0, help="tip speed along the path, mm/s")
    ap.add_argument("--dwell", type=float, default=0.3, help="pause at corners, s")
    ap.add_argument("--mirror", action="store_true", help="flip left-right (if the camera sees it mirrored)")
    ap.add_argument("--weights", default=None, help="default: matlab/B_ik_net_weights_matlab.mat, else outputs/B_ik_net_weights.mat")
    a = ap.parse_args()
    dt = 0.05

    # ---- shape in mm in the vertical plane ----
    if a.shape == "custom":
        uv = np.loadtxt(a.points, delimiter=",", ndmin=2)
        uv = (uv - uv.min(0)) / (uv.max(0) - uv.min(0)).max()
        strokes = [uv]
    else:
        strokes = SHAPES[a.shape]()
    allp = np.vstack(strokes); lo = allp.min(0); span = allp.max(0) - lo
    scale = a.height / span[1] if span[1] > 1e-9 else a.height / span[0]
    strokes_mm = [(s - lo - span / 2) * scale for s in strokes]          # centred, in mm
    if a.mirror:
        strokes_mm = [s * [-1, 1] for s in strokes_mm]
    uv = build_path(strokes_mm, a.speed, dt, a.dwell)
    cx, cy, cz = a.center
    P = np.column_stack([cx + uv[:, 0], np.full(len(uv), cy), cz + uv[:, 1]])

    # ---- trained network -> joints ----
    w = a.weights or next((p for p in ["matlab/B_ik_net_weights_matlab.mat", "outputs/B_ik_net_weights.mat"]
                           if os.path.exists(p) and os.path.getsize(p) > 0), None)
    if w is None:
        sys.exit("No IK weights found. Put B_ik_net_weights_matlab.mat in the matlab/ folder.")
    net = MLP.load_mat(w)
    q = net.predict(P)
    servo = dh_to_servo(q); enc = deg_to_enc(servo)

    # ---- checks ----
    q_exact = ik_analytic(P)
    inside = in_region(q_exact, P)
    lim = check_servo_limits(enc)
    step = np.abs(np.diff(enc, axis=0)).max()
    err = np.linalg.norm(fk(q) - P, axis=1)
    print(f"weights: {w}")
    print(f"shape {a.shape}: {len(P)} points, {len(P) * dt:.1f} s, path in x {P[:,0].min():.0f}..{P[:,0].max():.0f}, "
          f"z {P[:,2].min():.0f}..{P[:,2].max():.0f} mm at y = {cy:.0f}")
    print(f"inside training region: {inside.mean() * 100:.0f}%   within joint limits: {lim.mean() * 100:.0f}%   max step: {step} counts")
    print(f"tip error |FK_DH(q_NN) - desired|: mean {err.mean():.3f} mm, max {err.max():.3f} mm")
    if not inside.all():
        sys.exit("ABORT: part of the shape is outside the training region. Use a smaller --height or move --center "
                 "(e.g. y between -230 and -290, z between 70 and 140).")
    if not lim.all() or step > MAX_STEP_ENC:
        sys.exit("ABORT: joint-limit or step check failed - nothing written.")

    os.makedirs("outputs", exist_ok=True)
    name = f"outputs/shape_{a.shape}"
    t = np.arange(len(P)) * dt
    np.savetxt(f"{name}_trajectory.csv", np.column_stack([t, q, servo, enc, P]), delimiter=",", fmt="%.4f",
               header="t_s,theta1,theta2,theta3,servo1_deg,servo2_deg,servo3_deg,enc1,enc2,enc3,px_des,py_des,pz_des", comments="")

    pa = fk(q)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    ax[0].plot(P[:, 0], P[:, 2], "k-", lw=3, alpha=0.3, label="desired")
    ax[0].plot(pa[:, 0], pa[:, 2], "r-", lw=1, label="FK_DH(NN joints)")
    ax[0].plot(P[0, 0], P[0, 2], "go", label="start"); ax[0].set_aspect("equal"); ax[0].legend(fontsize=7)
    ax[0].set_xlabel("x (mm)"); ax[0].set_ylabel("z (mm)"); ax[0].set_title(f"'{a.shape}' as the camera sees it")
    ax[1].plot(t, err); ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("mm"); ax[1].set_title("Planned tip error")
    for k, c in enumerate("rgb"):
        ax[2].plot(t, servo[:, k], c, label=f"servo {k + 1}")
    ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("servo angle (deg)"); ax[2].legend(fontsize=7); ax[2].set_title("Joint commands")
    for x in ax: x.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{name}_preview.png", dpi=130)
    print(f"written: {name}_trajectory.csv and {name}_preview.png")


if __name__ == "__main__":
    main()
