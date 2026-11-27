"""
OPTION B - neural network as the INVERSE kinematic model  (p -> theta)
Run:  python option_b.py      (writes figures, CSVs, .mat weights and a metrics JSON to outputs/)
"""
import json
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa
from common import *
from mlp import MLP
from kinematics import fk, ik_analytic, in_region, signed_reach
from robot_config import REGION_DH, dh_limits_deg, dh_to_servo, deg_to_enc, check_servo_limits

M = {}
err_mm = lambda a, b: np.linalg.norm(a - b, axis=1)


def stats(e):
    return dict(mean=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), p95=float(np.percentile(e, 95)), max=float(e.max()))


# ======================= (a) dataset (same generator / region as Option A) =======================
N = 20000
th, p = generate_dataset(N, seed=0)
(th_tr, p_tr), (th_va, p_va), (th_te, p_te) = split(th, p)
M["dataset"] = dict(N=N, train=len(th_tr), val=len(th_va), test=len(th_te), region_dh_deg=REGION_DH.tolist())

# ======================= (c) uniqueness: naive dataset over the full joint range =======================
HW = dh_limits_deg()
th_n, p_n = generate_dataset(N, seed=0, region=False)
p_n_ok = p_n[:, 2] >= 0                       # only drop points below the table
th_n, p_n = th_n[p_n_ok], p_n[p_n_ok]
(a1, b1), (a2, b2), (a3, b3) = split(th_n, p_n)
naive = MLP(3, [64, 64], 3, seed=0)
naive.fit(b1, a1, b2, a2, epochs=400, batch=256, lr=3e-3, patience=60)
q_naive = naive.predict(b3)
M["naive_full_range"] = dict(N=len(th_n), joint_err_deg_mean=np.abs(q_naive - a3).mean(0).tolist(),
                             task_err_mm=stats(err_mm(fk(q_naive), b3)))
# explicit example of one point with two valid joint solutions
p_ex = fk(np.array([[90.0, 120.0, 40.0]]))
sol_up = ik_analytic(p_ex, back=True, elbow_up=True)[0]
sol_dn = ik_analytic(p_ex, back=True, elbow_up=False)[0]
M["two_solution_example"] = dict(p_mm=p_ex[0].tolist(), elbow_up=sol_up.tolist(), elbow_down=sol_dn.tolist(),
                                 both_in_hw_limits=bool(np.all((sol_dn >= HW[:, 0]) & (sol_dn <= HW[:, 1]))),
                                 fk_check_mm=float(err_mm(fk(sol_dn[None]), p_ex)[0]))
# fraction of naive samples whose "other" elbow solution is also inside the hardware limits
t3r = np.radians(th_n[:, 2])
beta = np.degrees(np.arctan2(196.4 * np.sin(t3r), 136.5 + 196.4 * np.cos(t3r)))
alt = np.column_stack([th_n[:, 0], th_n[:, 1] + 2 * beta, -th_n[:, 2]])     # mirrored-elbow solution
assert np.allclose(fk(alt), p_n, atol=1e-6)
alt_ok = np.all((alt >= HW[:, 0]) & (alt <= HW[:, 1]), axis=1) & (np.abs(alt - th_n).max(1) > 1)
M["naive_frac_with_second_solution"] = float(alt_ok.mean())

# ======================= (b) train IK network on the restricted (unique) region =======================
HID = [64, 64]
net = MLP(3, HID, 3, seed=0)
hist = net.fit(p_tr, th_tr, p_va, th_va, epochs=600, batch=256, lr=3e-3, patience=80)
net.save_mat(f"{OUT}/B_ik_net_weights.mat", extra={"input": "px,py,pz (mm)", "output": "theta1..3 (deg, DH)"})
M["ik_net"] = dict(arch=f"3-{'-'.join(map(str, HID))}-3", activation="tanh hidden / linear output",
                   loss="MSE on z-scored outputs", optimiser="Adam lr 3e-3 cosine decay, batch 256",
                   epochs_run=len(hist["val"]), params=net.n_params())

# ======================= (d) evaluation on unseen data =======================
q_te = net.predict(p_te)
ej = np.abs(q_te - th_te)                      # deg, per joint
ej_norm = np.linalg.norm(q_te - th_te, axis=1)
et = err_mm(fk(q_te), p_te)                    # mm, after DH FK
ratio = et / np.maximum(ej_norm, 1e-6)          # mm per degree
M["test"] = dict(joint_err_deg_mean=ej.mean(0).tolist(), joint_err_deg_max=ej.max(0).tolist(),
                 joint_err_norm_deg=stats(ej_norm), task_err_mm=stats(et),
                 corr_joint_task=float(np.corrcoef(ej_norm, et)[0, 1]),
                 ratio_mm_per_deg=dict(p5=float(np.percentile(ratio, 5)), median=float(np.median(ratio)), p95=float(np.percentile(ratio, 95))))
dist_b = np.min(np.minimum(th_te - REGION_DH[:, 0], REGION_DH[:, 1] - th_te), axis=1)
bins = [0, 2, 5, 10, 20, 60]
M["test_err_vs_boundary"] = {f"{bins[i]}-{bins[i + 1]} deg": dict(
    joint_deg=float(ej_norm[(dist_b >= bins[i]) & (dist_b < bins[i + 1])].mean()),
    task_mm=float(et[(dist_b >= bins[i]) & (dist_b < bins[i + 1])].mean())) for i in range(len(bins) - 1)}
# error in theta1 near the base axis (small reach)
reach = -signed_reach(th_te)
M["theta1_err_vs_reach"] = {f"{lo}-{hi} mm": float(ej[(reach >= lo) & (reach < hi), 0].mean()) for lo, hi in [(80, 150), (150, 220), (220, 340)]}

fig, ax = plt.subplots(1, 4, figsize=(13, 3.1))
ax[0].semilogy(hist["train"], label="train"); ax[0].semilogy(hist["val"], label="validation"); ax[0].legend()
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE (normalised)"); ax[0].set_title("Training curve")
ax[1].hist(ej, bins=50, label=["θ1", "θ2", "θ3"], histtype="step", lw=1.5); ax[1].legend(); ax[1].set_xlabel("|joint error| (deg)")
ax[1].set_title("Joint-space error (test)")
ax[2].scatter(ej_norm, et, s=2, c=reach, cmap="plasma"); ax[2].set_xlabel("‖Δθ‖ (deg)"); ax[2].set_ylabel("task error (mm)")
ax[2].set_title("Joint vs task error\n(colour = horizontal reach)")
rr = np.hypot(p_te[:, 0], p_te[:, 1])
sc = ax[3].scatter(rr, p_te[:, 2], c=ratio, s=3, cmap="viridis", vmin=np.percentile(ratio, 2), vmax=np.percentile(ratio, 98))
fig.colorbar(sc, ax=ax[3], label="mm per deg"); ax[3].set_aspect("equal"); ax[3].set_xlabel("r (mm)"); ax[3].set_ylabel("z (mm)")
ax[3].set_title("Task/joint error ratio")
savefig(fig, "B2_ik_training_and_error.png")

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
ax[0].bar(["θ1", "θ2", "θ3"], np.abs(q_naive - a3).mean(0), alpha=0.7, label="naive: full joint range")
ax[0].bar(["θ1", "θ2", "θ3"], ej.mean(0), alpha=0.9, label="restricted unique region")
ax[0].set_ylabel("mean |joint error| (deg)"); ax[0].set_yscale("log"); ax[0].legend(fontsize=7); ax[0].set_title("Effect of multiple IK solutions")
for s, c, lab in [(sol_up, "tab:blue", "elbow-up (kept)"), (sol_dn, "tab:red", "elbow-down (removed)")]:
    t1, t2, t3 = np.radians(s); x1 = 136.5 * np.cos(t2); z1 = 65.7 + 136.5 * np.sin(t2)
    x2 = x1 + 196.4 * np.cos(t2 + t3); z2 = z1 + 196.4 * np.sin(t2 + t3)
    ax[1].plot([0, 0, x1, x2], [0, 65.7, z1, z2], "o-", c=c, label=lab)
ax[1].set_aspect("equal"); ax[1].legend(fontsize=7); ax[1].set_xlabel("signed reach along X1 (mm)"); ax[1].set_ylabel("z (mm)")
ax[1].set_title("Same end-effector point, two joint solutions")
savefig(fig, "B3_uniqueness.png")

# ======================= (e) trajectory -> joint space with the trained network =======================
P_des = traj_main(200)
q_nn = net.predict(P_des)
q_true = ik_analytic(P_des)
p_dh = fk(q_nn)
servo = dh_to_servo(q_nn); enc = deg_to_enc(servo)
assert check_servo_limits(enc).all(), "joint limit violation - do not send!"
t = np.arange(len(q_nn)) * 0.05
np.savetxt(f"{OUT}/B_joint_trajectory.csv", np.column_stack([t, q_nn, servo, enc, P_des]), delimiter=",", fmt="%.4f",
           header="t_s,theta1,theta2,theta3,servo1_deg,servo2_deg,servo3_deg,enc1,enc2,enc3,px_des,py_des,pz_des", comments="")

# ======================= (f) desired vs NN vs (simulated) robot; outside region =======================
q_meas = simulate_servo(q_nn)            # <-- REPLACE with servo_to_dh(enc_to_deg(logged encoders))
p_robot = fk(q_meas)
M["traj_main"] = dict(points=len(P_des), dt_s=0.05, joint_err_vs_exact_deg=np.abs(q_nn - q_true).max(0).tolist(),
                      desired_vs_DH_of_NN_joints_mm=stats(err_mm(p_dh, P_des)),
                      SIMULATED_robot_vs_desired_mm=stats(err_mm(p_robot, P_des)),
                      enc_min=enc.min(0).tolist(), enc_max=enc.max(0).tolist())

fig = plt.figure(figsize=(11, 3.6))
ax = fig.add_subplot(131, projection="3d")
ax.plot(*P_des.T, "k-", lw=2, label="desired"); ax.plot(*p_dh.T, "b--", label="DH(NN joints)")
ax.plot(*p_robot.T, "r:", lw=1.5, label="robot (SIMULATED)"); ax.legend(fontsize=7); ax.view_init(elev=55, azim=-70)
ax.set_title("End-effector path (mm)")
ax = fig.add_subplot(132)
ax.plot(t, err_mm(p_dh, P_des), label="|DH(q_NN) − desired|"); ax.plot(t, err_mm(p_robot, P_des), label="|robot − desired| (SIM)")
ax.set_xlabel("t (s)"); ax.set_ylabel("mm"); ax.legend(fontsize=7); ax.set_title("Position error along trajectory")
ax = fig.add_subplot(133)
for k, c in enumerate("rgb"):
    ax.plot(t, q_nn[:, k], c + "-", label=f"θ{k + 1} NN"); ax.plot(t, q_true[:, k], c + ":", lw=2, label=f"θ{k + 1} exact")
    ax.plot(t, q_meas[:, k], c + "-", alpha=0.3)
ax.set_xlabel("t (s)"); ax.set_ylabel("deg"); ax.legend(fontsize=6, ncol=2); ax.set_title("Joint trajectory (faint = SIM encoders)")
savefig(fig, "B4_trajectory_comparison.png")

P_out = traj_out(200)
q_o = net.predict(P_out)
inside = in_region(ik_analytic(P_out), P_out)
safe = check_servo_limits(deg_to_enc(dh_to_servo(q_o)))
e_o = err_mm(fk(q_o), P_out)
M["traj_out"] = dict(frac_inside=float(inside.mean()), err_inside_mm=stats(e_o[inside]), err_outside_mm=stats(e_o[~inside]),
                     joint_err_outside_deg_max=np.abs(q_o - ik_analytic(P_out))[~inside].max(0).tolist(),
                     commands_within_hw_limits=float(safe.mean()))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].plot(P_out[:, 0], P_out[:, 1], "k", lw=2, label="desired"); ax[0].plot(*fk(q_o)[:, :2].T, "r--", label="DH(NN joints)")
ax[0].scatter(P_out[~inside, 0], P_out[~inside, 1], s=6, c="orange", label="outside region", zorder=3)
xx = np.linspace(-300, 0, 10); ax[0].plot(xx, np.tan(np.radians(20)) * xx, "g:", label="θ1 = 20° boundary")
ax[0].set_aspect("equal"); ax[0].legend(fontsize=7); ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].set_title("Top view")
ax[1].plot(e_o, label="|DH(q_NN) − desired|")
ax[1].fill_between(range(len(e_o)), 0, e_o.max(), where=~inside, color="orange", alpha=0.2, label="outside region")
ax[1].set_xlabel("trajectory point"); ax[1].set_ylabel("mm"); ax[1].legend(fontsize=7)
savefig(fig, "B5_outside_region.png")

enc_o = deg_to_enc(dh_to_servo(q_o))
if check_servo_limits(enc_o).all():
    np.savetxt(f"{OUT}/B_joint_trajectory_outside.csv",
               np.column_stack([np.arange(len(q_o)) * 0.05, q_o, dh_to_servo(q_o), enc_o, P_out]), delimiter=",", fmt="%.4f",
               header="t_s,theta1,theta2,theta3,servo1_deg,servo2_deg,servo3_deg,enc1,enc2,enc3,px_des,py_des,pz_des", comments="")

json.dump(M, open(f"{OUT}/B_metrics.json", "w"), indent=2)
print(json.dumps(M, indent=1))
