"""
OPTION A - neural network as the FORWARD kinematic model  (theta -> p)
Run:  python option_a.py      (writes figures, CSVs, .mat weights and a metrics JSON to outputs/)
"""
import json
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa
from common import *
from mlp import MLP
from kinematics import fk, ik_analytic, in_region
from robot_config import REGION_DH, dh_limits_deg, dh_to_servo, deg_to_enc, check_servo_limits, servo_to_dh, enc_to_deg

np.set_printoptions(precision=3, suppress=True)
M = {}


def err_mm(a, b):
    return np.linalg.norm(a - b, axis=1)


def stats(e):
    return dict(mean=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), p95=float(np.percentile(e, 95)), max=float(e.max()))


# ======================= (a) dataset + region =======================
N = 20000
th, p = generate_dataset(N, seed=0)
(th_tr, p_tr), (th_va, p_va), (th_te, p_te) = split(th, p)
np.savetxt(f"{OUT}/A_dataset.csv", np.hstack([th, p]), delimiter=",",
           header="theta1_deg,theta2_deg,theta3_deg,px_mm,py_mm,pz_mm", comments="")

th_full, p_full = generate_dataset(15000, seed=5, region=False)
fig = plt.figure(figsize=(11, 3.6))
ax = fig.add_subplot(131, projection="3d")
ax.scatter(*p_full[::3].T, s=0.3, c="lightgray", alpha=0.3, label="full reachable")
ax.scatter(*p[::4].T, s=0.4, c="tab:blue", alpha=0.5, label="selected region")
tr = traj_main(); ax.plot(*tr.T, "r", lw=2, label="planned circle")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("Workspace (mm)"); ax.legend(fontsize=6, markerscale=10)
ax = fig.add_subplot(132)
ax.scatter(p_full[:, 0], p_full[:, 1], s=0.2, c="lightgray"); ax.scatter(p[:, 0], p[:, 1], s=0.2, c="tab:blue")
ax.plot(tr[:, 0], tr[:, 1], "r"); ax.set_aspect("equal"); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("Top view")
ax = fig.add_subplot(133)
r_full = np.hypot(p_full[:, 0], p_full[:, 1]); r = np.hypot(p[:, 0], p[:, 1])
ax.scatter(r_full, p_full[:, 2], s=0.2, c="lightgray"); ax.scatter(r, p[:, 2], s=0.2, c="tab:blue")
ax.plot(np.hypot(tr[:, 0], tr[:, 1]), tr[:, 2], "r"); ax.set_aspect("equal")
ax.set_xlabel("r = sqrt(x²+y²) (mm)"); ax.set_ylabel("z (mm)"); ax.set_title("Side view (arm plane)")
savefig(fig, "A1_workspace_region.png")
M["dataset"] = dict(N=N, train=len(th_tr), val=len(th_va), test=len(th_te),
                    region_dh_deg=REGION_DH.tolist(), xyz_min=p.min(0).tolist(), xyz_max=p.max(0).tolist())

# ======================= (b) train FK network =======================
HID = [64, 64]
net = MLP(3, HID, 3, seed=0)
hist = net.fit(th_tr, p_tr, th_va, p_va, epochs=600, batch=256, lr=3e-3, patience=80)
net.save_mat(f"{OUT}/A_fk_net_weights.mat", extra={"input": "theta1..3 (deg, DH)", "output": "px,py,pz (mm)"})
e_te = err_mm(net.predict(th_te), p_te)
M["fk_net"] = dict(arch=f"3-{'-'.join(map(str, HID))}-3", activation="tanh hidden / linear output",
                   loss="MSE on z-scored outputs", optimiser="Adam lr 3e-3 cosine decay, batch 256",
                   epochs_run=len(hist["val"]), params=net.n_params(), test_err_mm=stats(e_te))

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].semilogy(hist["train"], label="train"); ax[0].semilogy(hist["val"], label="validation")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE (normalised)"); ax[0].legend(); ax[0].set_title("Training curve")
ax[1].hist(e_te, bins=60, color="tab:blue"); ax[1].set_xlabel("|p_NN - p_DH| (mm)"); ax[1].set_title("Test-set position error")
r_te = np.hypot(p_te[:, 0], p_te[:, 1])
sc = ax[2].scatter(r_te, p_te[:, 2], c=e_te, s=3, cmap="viridis", vmax=np.percentile(e_te, 99))
fig.colorbar(sc, ax=ax[2], label="error (mm)"); ax[2].set_xlabel("r (mm)"); ax[2].set_ylabel("z (mm)")
ax[2].set_title("Where is the error largest?"); ax[2].set_aspect("equal")
savefig(fig, "A2_fk_training_and_error.png")

# error vs distance to the region boundary (in joint space)
dist_b = np.min(np.minimum(th_te - REGION_DH[:, 0], REGION_DH[:, 1] - th_te), axis=1)
bins = [0, 2, 5, 10, 20, 60]
M["fk_err_vs_boundary"] = {f"{bins[i]}-{bins[i + 1]} deg": float(e_te[(dist_b >= bins[i]) & (dist_b < bins[i + 1])].mean()) for i in range(len(bins) - 1)}
reach = np.linalg.norm(p_te - [0, 0, 65.7], axis=1)
q = np.quantile(reach, [0, .25, .5, .75, 1])
M["fk_err_vs_reach"] = {f"{q[i]:.0f}-{q[i + 1]:.0f} mm": float(e_te[(reach >= q[i]) & (reach <= q[i + 1])].mean()) for i in range(4)}
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for k in range(3):
    ax[k].scatter(th_te[:, k], e_te, s=1, alpha=0.4); ax[k].set_xlabel(f"theta{k + 1} (deg)"); ax[k].set_ylabel("error (mm)")
savefig(fig, "A3_fk_error_vs_joints.png")


# ======================= (c) NN inversion for the trajectory =======================
def invert_nn(net, P, q0, box, iters=60, lam=1e-2):
    """For each target p, solve  min_q ||f_NN(q) - p||^2  by damped least squares
    (Levenberg-Marquardt) using the analytic Jacobian of the network,
    warm-started from the solution of the previous trajectory point,
    and projected onto the joint-limit box after every step."""
    Q = []; q = np.array(q0, float)
    for pt in P:
        for _ in range(iters):
            r = net.predict(q)[0] - pt
            if np.linalg.norm(r) < 1e-3:
                break
            J = net.jacobian(q)[0]
            dq = np.linalg.solve(J.T @ J + lam * np.eye(3), -J.T @ r)
            q = np.clip(q + dq, box[:, 0], box[:, 1])
        Q.append(q.copy())
    return np.array(Q)


def start_guess(net, p0, n=4000, seed=3):
    """Initial guess for the first point: best of a coarse random search in the region."""
    th0, _ = generate_dataset(n, seed=seed)
    return th0[np.argmin(err_mm(net.predict(th0), p0[None]))]


HW = dh_limits_deg()
P_des = traj_main(200)
q_nn = invert_nn(net, P_des, start_guess(net, P_des[0]), REGION_DH)
p_nn = net.predict(q_nn)            # what the network believes the arm does
p_dh = fk(q_nn)                     # what an ideal arm actually does with those joints
q_true = ik_analytic(P_des)
servo = dh_to_servo(q_nn); enc = deg_to_enc(servo)
assert check_servo_limits(enc).all(), "joint limit violation - do not send!"
t = np.arange(len(q_nn)) * 0.05
np.savetxt(f"{OUT}/A_joint_trajectory.csv",
           np.column_stack([t, q_nn, servo, enc, P_des]), delimiter=",", fmt="%.4f",
           header="t_s,theta1,theta2,theta3,servo1_deg,servo2_deg,servo3_deg,enc1,enc2,enc3,px_des,py_des,pz_des", comments="")
M["traj_main"] = dict(points=len(P_des), dt_s=0.05,
                      nn_residual_mm=stats(err_mm(p_nn, P_des)),
                      desired_vs_DH_of_NN_joints_mm=stats(err_mm(p_dh, P_des)),
                      joint_err_vs_analytic_deg=float(np.abs(q_nn - q_true).max()),
                      enc_min=enc.min(0).tolist(), enc_max=enc.max(0).tolist())

# ======================= (e) desired vs NN vs (simulated) robot =======================
q_meas = simulate_servo(q_nn)          # <-- REPLACE with servo_to_dh(enc_to_deg(logged encoders))
p_robot = fk(q_meas)
M["traj_main"]["SIMULATED_robot_vs_desired_mm"] = stats(err_mm(p_robot, P_des))

fig = plt.figure(figsize=(11, 3.6))
ax = fig.add_subplot(131, projection="3d")
ax.plot(*P_des.T, "k-", lw=2, label="desired"); ax.plot(*p_nn.T, "b--", label="NN prediction")
ax.plot(*p_robot.T, "r:", lw=1.5, label="robot (SIMULATED)"); ax.legend(fontsize=7); ax.set_title("End-effector path (mm)"); ax.view_init(elev=55, azim=-70)
ax = fig.add_subplot(132)
ax.plot(t, err_mm(p_nn, P_des), label="|NN − desired|"); ax.plot(t, err_mm(p_dh, P_des), label="|DH(q_NN) − desired|")
ax.plot(t, err_mm(p_robot, P_des), label="|robot − desired| (SIM)"); ax.set_xlabel("t (s)"); ax.set_ylabel("mm"); ax.legend(fontsize=7)
ax.set_title("Position error along trajectory")
ax = fig.add_subplot(133)
for k, c in enumerate("rgb"):
    ax.plot(t, q_nn[:, k], c + "-", label=f"θ{k + 1} NN"); ax.plot(t, q_true[:, k], c + ":", lw=2, label=f"θ{k + 1} exact IK")
ax.set_xlabel("t (s)"); ax.set_ylabel("deg"); ax.legend(fontsize=6, ncol=2); ax.set_title("Joint trajectory")
savefig(fig, "A4_trajectory_comparison.png")

# ======================= (f) dataset size / network size study =======================
rows = []
th_big, p_big = generate_dataset(60000, seed=11)
(_, _), (thv, pv), (tht, pt_) = split(th_big[40000:], p_big[40000:])
configs = [(n, [64, 64]) for n in [500, 2000, 8000, 32000]] + [(20000, h) for h in [[8], [32], [32, 32], [128, 128]]]
for n, h in configs:
    nt = MLP(3, h, 3, seed=1)
    nt.fit(th_big[:n], p_big[:n], thv, pv, epochs=600 if n < 10000 else 300, batch=min(256, n // 4), lr=3e-3, patience=60)
    e = err_mm(nt.predict(tht), pt_)
    qq = invert_nn(nt, P_des, start_guess(nt, P_des[0]), REGION_DH)
    et = err_mm(fk(qq), P_des)
    rows.append(dict(N=n, hidden=str(h), params=nt.n_params(), test_mean_mm=float(e.mean()), test_max_mm=float(e.max()),
                     traj_mean_mm=float(et.mean()), traj_max_mm=float(et.max())))
    print(rows[-1])
M["size_study"] = rows

# trajectory partly outside the training region
P_out = traj_out(200)
q_o = invert_nn(net, P_out, start_guess(net, P_out[0]), HW)   # allow the full hardware range here
p_o = fk(q_o)
inside = in_region(ik_analytic(P_out), P_out)
e_o = err_mm(p_o, P_out)
M["traj_out"] = dict(frac_inside=float(inside.mean()), err_inside_mm=stats(e_o[inside]), err_outside_mm=stats(e_o[~inside]),
                     nn_believed_err_outside_mm=float(err_mm(net.predict(q_o), P_out)[~inside].mean()))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].plot(P_out[:, 0], P_out[:, 1], "k", lw=2, label="desired")
ax[0].plot(p_o[:, 0], p_o[:, 1], "r--", label="DH(q from NN)")
ax[0].scatter(P_out[~inside, 0], P_out[~inside, 1], s=6, c="orange", label="outside region", zorder=3)
xx = np.linspace(-300, 0, 10); ax[0].plot(xx, np.tan(np.radians(20)) * xx, "g:", label="θ1 = 20° boundary")
ax[0].set_aspect("equal"); ax[0].legend(fontsize=7); ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].set_title("Top view")
ax[1].plot(e_o, label="true error |DH(q) − desired|"); ax[1].plot(err_mm(net.predict(q_o), P_out), label="error the NN believes")
ax[1].fill_between(range(len(e_o)), 0, e_o.max(), where=~inside, color="orange", alpha=0.2, label="outside region")
ax[1].set_xlabel("trajectory point"); ax[1].set_ylabel("mm"); ax[1].legend(fontsize=7)
savefig(fig, "A5_outside_region.png")

enc_o = deg_to_enc(dh_to_servo(q_o))
if check_servo_limits(enc_o).all():
    np.savetxt(f"{OUT}/A_joint_trajectory_outside.csv",
               np.column_stack([np.arange(len(q_o)) * 0.05, q_o, dh_to_servo(q_o), enc_o, P_out]), delimiter=",", fmt="%.4f",
               header="t_s,theta1,theta2,theta3,servo1_deg,servo2_deg,servo3_deg,enc1,enc2,enc3,px_des,py_des,pz_des", comments="")

json.dump(M, open(f"{OUT}/A_metrics.json", "w"), indent=2)
print(json.dumps({k: v for k, v in M.items() if k != "size_study"}, indent=1))
