"""DH forward kinematics (matrix chain + closed form) and analytic IK for reference."""
import numpy as np
from robot_config import D1, L2, L34, REGION_DH, REGION_Z_MIN, REGION_R_MIN


def dh_matrix(theta, d, a, alpha):
    """Standard DH: Trans(z,d) Rot(z,theta) Trans(x,a) Rot(x,alpha). Angles in rad."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -ca * st, sa * st, a * ct],
                     [st, ca * ct, -sa * ct, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def fk_matrix(th_deg, L3=97.6, L4=98.8):
    """0T4 = 0T1 1T2 2T3 3T4 using exactly the DH table of the PDF
    (a3 = L3, alpha3 = 90 deg, a4 = L4 = f(theta4), alpha4 = 0). Angles in deg."""
    t1, t2, t3 = np.radians(th_deg)
    return (dh_matrix(t1, D1, 0.0, np.pi / 2) @ dh_matrix(t2, 0.0, L2, 0.0) @
            dh_matrix(t3, 0.0, L3, np.pi / 2) @ dh_matrix(0.0, 0.0, L4, 0.0))


def fk(th_deg):
    """Vectorised closed-form FK (from the PDF). th_deg [...,3] -> p [...,3] in mm."""
    th = np.radians(np.asarray(th_deg, float))
    t1, t2, t3 = th[..., 0], th[..., 1], th[..., 2]
    r = L2 * np.cos(t2) + L34 * np.cos(t2 + t3)
    return np.stack([np.cos(t1) * r,
                     np.sin(t1) * r,
                     D1 + L2 * np.sin(t2) + L34 * np.sin(t2 + t3)], axis=-1)


def ik_analytic(p, back=True, elbow_up=True):
    """Closed-form IK, used only as ground truth / for checking. p [...,3] mm -> DH deg.
    back=True : the arm leans to the -X1 side (theta2 > 90), as in the selected region.
    elbow_up  : elbow above the wrist (theta3 > 0 on the back side)."""
    p = np.asarray(p, float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    sgn = -1.0 if back else 1.0
    t1 = np.arctan2(sgn * y, sgn * x)
    rs = sgn * np.hypot(x, y)                 # signed horizontal reach along X1
    h = z - D1
    c3 = np.clip((rs ** 2 + h ** 2 - L2 ** 2 - L34 ** 2) / (2 * L2 * L34), -1, 1)
    t3 = np.arccos(c3) * (1 if elbow_up == back else -1)
    t2 = np.arctan2(h, rs) - np.arctan2(L34 * np.sin(t3), L2 + L34 * np.cos(t3))
    t2 = (t2 + np.pi / 2) % (2 * np.pi) - np.pi / 2          # wrap to [-90, 270) deg
    return np.degrees(np.stack([t1, t2, t3], axis=-1))


def signed_reach(th_deg):
    th = np.radians(np.asarray(th_deg, float))
    return L2 * np.cos(th[..., 1]) + L34 * np.cos(th[..., 1] + th[..., 2])


def in_region(th_deg=None, p=None):
    """Membership test for the selected training region (joint box + z and reach filters)."""
    if th_deg is None:
        th_deg = ik_analytic(p)
        if not np.allclose(fk(th_deg), p, atol=1e-6):
            bad = np.linalg.norm(fk(th_deg) - p, axis=1) > 1e-6
        else:
            bad = np.zeros(len(p), bool)
    else:
        bad = np.zeros(len(th_deg), bool)
    th_deg = np.asarray(th_deg)
    if p is None:
        p = fk(th_deg)
    p = np.asarray(p)
    ok = np.all((th_deg >= REGION_DH[:, 0]) & (th_deg <= REGION_DH[:, 1]), axis=1)
    ok &= p[:, 2] >= REGION_Z_MIN
    ok &= signed_reach(th_deg) <= -REGION_R_MIN
    return ok & ~bad
