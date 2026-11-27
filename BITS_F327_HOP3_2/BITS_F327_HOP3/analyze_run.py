#!/usr/bin/env python
"""
Compare desired vs NN-predicted vs actually-traced trajectory from a recorded encoder log.

  python analyze_run.py --option B --traj outputs/B_joint_trajectory.csv --log logs/B_joint_trajectory_....csv
  python analyze_run.py --option A --traj outputs/A_joint_trajectory.csv --log logs/A_joint_trajectory_....csv

desired   : the pre-selected task-space circle (px_des..pz_des in the trajectory CSV)
predicted : Option A -> f_NN(theta_cmd)      (what the FK network believes the arm reaches)
            Option B -> FK_DH(theta_NN)      (where the NN's joint outputs really put the arm)
actual    : FK_DH(theta measured by the servo encoders)

Two errors are reported for the actual path:
  * time-synchronous error : actual(t) vs desired(t) (includes servo lag)
  * path (contour) error   : distance from each actual point to the nearest point of the desired
                             circle (shape error, independent of timing)
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

from kinematics import fk
from mlp import MLP
from robot_config import servo_to_dh, enc_to_deg


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0]}


def stats(e):
    e = e[~np.isnan(e)]
    return dict(mean=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), max=float(e.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--option", choices=["A", "B"], required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--weights", default=None, help="default outputs/A_fk_net_weights.mat or outputs/B_ik_net_weights.mat")
    ap.add_argument("--time-scale", type=float, default=1.0, help="same value used in run_on_robot.py")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    T = read_csv(a.traj); L = read_csv(a.log)
    t_cmd = T["t_s"] * a.time_scale
    P_des = np.column_stack([T["px_des"], T["py_des"], T["pz_des"]])
    q_cmd = np.column_stack([T["theta1"], T["theta2"], T["theta3"]])
    if a.option == "A":
        net = MLP.load_mat(a.weights or "outputs/A_fk_net_weights.mat")
        P_pred = net.predict(q_cmd)
    else:
        P_pred = fk(q_cmd)

    enc_meas = np.column_stack([L["pos1"], L["pos2"], L["pos3"]])
    good = ~np.isnan(enc_meas).any(1)
    t_log = L["t_s"][good]; q_meas = servo_to_dh(enc_to_deg(enc_meas[good]))
    P_act = fk(q_meas)

    # time-synchronous: actual position interpolated at each command time
    P_act_sync = np.column_stack([np.interp(t_cmd, t_log, P_act[:, k]) for k in range(3)])
    q_meas_sync = np.column_stack([np.interp(t_cmd, t_log, q_meas[:, k]) for k in range(3)])
    e_sync = np.linalg.norm(P_act_sync - P_des, axis=1)
    # contour error against a densely resampled desired path
    dense = np.vstack([np.linspace(P_des[i], P_des[i + 1], 10, endpoint=False) for i in range(len(P_des) - 1)])
    in_run = (t_log >= t_cmd[0]) & (t_log <= t_cmd[-1])
    e_path = np.array([np.min(np.linalg.norm(dense - p, axis=1)) for p in P_act[in_run]])

    R = dict(option=a.option,
             predicted_vs_desired_mm=stats(np.linalg.norm(P_pred - P_des, axis=1)),
             actual_vs_desired_sync_mm=stats(e_sync),
             actual_path_contour_error_mm=stats(e_path),
             actual_vs_predicted_sync_mm=stats(np.linalg.norm(P_act_sync - P_pred, axis=1)),
             joint_tracking_err_deg_mean=np.nanmean(np.abs(q_meas_sync - q_cmd), axis=0).tolist(),
             joint_tracking_err_deg_max=np.nanmax(np.abs(q_meas_sync - q_cmd), axis=0).tolist())
    tag = os.path.splitext(os.path.basename(a.log))[0]
    json.dump(R, open(f"{a.out}/run_{tag}_errors.json", "w"), indent=2)
    print(json.dumps(R, indent=1))

    fig = plt.figure(figsize=(12, 3.8))
    ax = fig.add_subplot(141, projection="3d")
    ax.plot(*P_des.T, "k-", lw=2, label="desired"); ax.plot(*P_pred.T, "b--", label="NN predicted")
    ax.plot(*P_act[in_run].T, "r-", lw=1, label="actual (encoders)"); ax.legend(fontsize=7); ax.view_init(elev=55, azim=-70)
    ax = fig.add_subplot(142)
    ax.plot(P_des[:, 0], P_des[:, 1], "k-", lw=2); ax.plot(P_pred[:, 0], P_pred[:, 1], "b--"); ax.plot(P_act[in_run, 0], P_act[in_run, 1], "r-", lw=1)
    ax.set_aspect("equal"); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("Top view")
    ax = fig.add_subplot(143)
    ax.plot(t_cmd, np.linalg.norm(P_pred - P_des, axis=1), "b", label="|predicted − desired|")
    ax.plot(t_cmd, e_sync, "r", label="|actual − desired| (sync)")
    ax.plot(t_log[in_run], e_path, "m", lw=0.8, label="contour error")
    ax.set_xlabel("t (s)"); ax.set_ylabel("mm"); ax.legend(fontsize=7)
    ax = fig.add_subplot(144)
    for k, c in enumerate("rgb"):
        ax.plot(t_cmd, q_cmd[:, k], c + "--", label=f"θ{k + 1} cmd"); ax.plot(t_log, q_meas[:, k], c + "-", lw=0.8, label=f"θ{k + 1} enc")
    ax.set_xlabel("t (s)"); ax.set_ylabel("deg"); ax.legend(fontsize=6, ncol=2)
    fig.suptitle(f"Option {a.option}: run {tag}")
    fig.tight_layout(); fig.savefig(f"{a.out}/run_{tag}_comparison.png", dpi=130); plt.close(fig)
    print("figure:", f"{a.out}/run_{tag}_comparison.png")


if __name__ == "__main__":
    main()
