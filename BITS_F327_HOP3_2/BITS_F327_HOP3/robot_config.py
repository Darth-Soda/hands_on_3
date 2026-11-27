"""
Robot constants, joint limits and the servo <-> DH angle mapping
for the BITS F327 3-DOF arm (Waveshare ST3215 servos).

Mapping derived from "Getting to know your Robot", slides 9 and 12:
  * Neutral pose (slide 12) = arm pointing straight up, every servo at 180 deg (encoder 2048).
  * Slide 9: Z1, Z2 point out of the page, X1 horizontal -> theta2 is measured
    counter-clockwise from the horizontal X1 axis, theta3 from the line of link 2.
  * Slide 12: joint 2 at 180 deg = vertical, 270 deg = horizontal, 135 deg = 45 deg tilt
    the other way; joint 3 at 180 deg = in line with link 2, 90 deg = bent 90 deg one way,
    315 deg = bent 135 deg the other way. Both servos increase in the same sense.

    theta1 = s1            ->  [  0, 180] deg   (X0 taken along the base-servo 0 deg direction)
    theta2 = s2 -  90      ->  [ 45, 180] deg   (90 = vertical, 180 = horizontal on the long-reach side)
    theta3 = s3 - 180      ->  [-90, 135] deg   (0 = in line with link 2)

Checks to do once on the real arm (see README): send the neutral pose, then
move joint 2 by +10 deg and confirm the arm tilts toward the 270-deg side.
If anything differs, change ONLY SIGN / OFFSET below.
"""
import numpy as np

# ---------------- link lengths (mm) ----------------
D1 = 65.7
L2 = 136.5
L3 = 97.6
L4 = 98.8            # gripper length f(theta4) at the fixed gripper position
L34 = L3 + L4        # gripper held fixed -> constant effective last link

# ---------------- servo <-> DH mapping:  theta_i = SIGN_i * s_i + OFFSET_i  (deg) ----------------
SIGN = np.array([1.0, 1.0, 1.0])
OFFSET = np.array([0.0, -90.0, -180.0])

# ---------------- hardware joint limits (servo degrees / encoder counts, slide 12) ----------------
SERVO_LIM_DEG = np.array([[0.0, 180.0],     # joint 1 (base)
                          [135.0, 270.0],   # joint 2
                          [90.0, 315.0]])   # joint 3
SERVO_LIM_ENC = np.array([[0, 2048], [1536, 3072], [1024, 3584]])
GRIPPER_LIM_ENC = (1254, 2048)
GRIPPER_FIXED_ENC = 2048          # gripper (joint 4) held at 180 deg (neutral) for the whole project

ENC_PER_REV = 4096
SERVO_IDS = [1, 2, 3, 4]          # as in servo_move.py (IDs 1..4)
BAUDRATE = 1_000_000


def servo_to_dh(s_deg):
    return SIGN * np.asarray(s_deg, float) + OFFSET


def dh_to_servo(th_deg):
    return (np.asarray(th_deg, float) - OFFSET) * SIGN


def deg_to_enc(s_deg):
    return np.rint(np.asarray(s_deg, float) * ENC_PER_REV / 360.0).astype(int)


def enc_to_deg(enc):
    return np.asarray(enc, float) * 360.0 / ENC_PER_REV


def dh_limits_deg():
    a = servo_to_dh(SERVO_LIM_DEG[:, 0]); b = servo_to_dh(SERVO_LIM_DEG[:, 1])
    return np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)


def check_servo_limits(enc, margin=0):
    """enc: [N,3] encoder commands for joints 1-3 -> boolean mask of rows inside the limits."""
    enc = np.atleast_2d(enc)
    return np.all((enc >= SERVO_LIM_ENC[:, 0] + margin) & (enc <= SERVO_LIM_ENC[:, 1] - margin), axis=1)


# ---------------- selected workspace region ----------------
# Long-reach side of the shoulder (theta2 > 90, i.e. servo 2 between 185 and 260 deg),
# elbow-up branch (theta3 > 0), base servo kept 20 deg away from its end stops.
# Because theta2 > 90 the arm leans to the -X1 side, so the end-effector lies in the
# half-space y < 0 (quadrants III and IV of the xy-plane).
REGION_DH = np.array([[20.0, 160.0],     # theta1  (servo1  20..160)
                      [95.0, 170.0],     # theta2  (servo2 185..260)
                      [10.0, 125.0]])    # theta3  (servo3 190..305)
REGION_Z_MIN = 30.0     # mm above the base plate - do not hit the table / base
REGION_R_MIN = 80.0     # mm horizontal distance from the base axis (theta1 singularity)
