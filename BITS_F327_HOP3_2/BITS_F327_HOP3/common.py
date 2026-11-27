"""Shared: dataset generation, trajectories, plotting style, simulated servo."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kinematics import fk, in_region, ik_analytic
from robot_config import REGION_DH, dh_limits_deg

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
OUT = "outputs"


def generate_dataset(n, seed=0, region=True):
    """Uniform samples in joint space (inside joint limits), FK via DH -> task space.
    region=True keeps only samples in the selected workspace region."""
    rng = np.random.default_rng(seed)
    box = REGION_DH if region else dh_limits_deg()
    th_all, p_all = [], []
    while sum(len(t) for t in th_all) < n:
        th = rng.uniform(box[:, 0], box[:, 1], (2 * n, 3))
        p = fk(th)
        if region:
            keep = in_region(th, p)
            th, p = th[keep], p[keep]
        th_all.append(th); p_all.append(p)
    th = np.concatenate(th_all)[:n]; p = np.concatenate(p_all)[:n]
    return th, p


def split(th, p, seed=0, frac=(0.7, 0.15, 0.15)):
    idx = np.random.default_rng(seed + 99).permutation(len(th))
    a = int(frac[0] * len(th)); b = int((frac[0] + frac[1]) * len(th))
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    return (th[tr], p[tr]), (th[va], p[va]), (th[te], p[te])


# ---------------- trajectories ----------------
def circle_3d(center, radius, normal, n=200):
    """Circle of given radius in the plane with the given normal."""
    c = np.asarray(center, float); nrm = np.asarray(normal, float); nrm /= np.linalg.norm(nrm)
    a = np.cross(nrm, [1.0, 0, 0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(nrm, [0, 1.0, 0])
    a /= np.linalg.norm(a); b = np.cross(nrm, a)
    s = np.linspace(0, 2 * np.pi, n)
    return c + radius * (np.outer(np.cos(s), a) + np.outer(np.sin(s), b))


# Main demo trajectory: 50 mm circle in a plane tilted 30 deg from horizontal,
# centred on the -y axis (middle of the selected region)
TRAJ_MAIN = dict(center=[0.0, -260.0, 80.0], radius=50.0,
                 normal=[0.0, np.sin(np.radians(30)), np.cos(np.radians(30))])
# Partly-outside trajectory: circle that leaves the region through theta1 < 20 deg
# (theta1 stays >= 7 deg, inside the hardware limit theta1 >= 0, so it is safe to run)
TRAJ_OUT = dict(center=[-230.0, -90.0, 110.0], radius=60.0, normal=[0.0, 0.0, 1.0])


def traj_main(n=200):
    return circle_3d(**TRAJ_MAIN, n=n)


def traj_out(n=200):
    return circle_3d(**TRAJ_OUT, n=n)


# ---------------- simulated servo (ONLY a stand-in until real encoder logs exist) ----------------
def simulate_servo(th_cmd_deg, dt=0.05, tau=0.06, sag_deg=(0.0, 1.2, 0.6), seed=0):
    """Very rough stand-in for the real arm: first-order lag, 4096-count encoder
    quantisation, +/-1 count noise and a gravity-like steady offset on joints 2,3.
    Used only to exercise the analysis pipeline. REPLACE with your recorded encoder log."""
    rng = np.random.default_rng(seed)
    q = th_cmd_deg[0].copy(); out = []
    a = dt / (tau + dt)
    for c in th_cmd_deg:
        q = q + a * (c - q)
        meas = q - np.asarray(sag_deg)
        meas = np.round(meas * 4096 / 360 + rng.integers(-1, 2, 3)) * 360 / 4096
        out.append(meas)
    return np.array(out)


def savefig(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}", bbox_inches="tight"); plt.close(fig)
