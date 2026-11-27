#!/usr/bin/env python
"""
Execute a planned joint trajectory on the arm and log the servo encoders.
Built on the course example servo_move.py (scservo_sdk, sms_sts, SyncWritePosEx, GroupSyncRead).

Usage
  python run_on_robot.py outputs/B_joint_trajectory.csv --port COM9            # Windows
  python run_on_robot.py outputs/B_joint_trajectory.csv --port /dev/ttyUSB0    # Linux
  python run_on_robot.py outputs/B_joint_trajectory.csv --dry-run              # no hardware: checks + simulated log

Safety (as required by the project PDF):
  * EVERY command (joints 1-3 and the fixed gripper) is checked against the encoder limits
    of slide 12 before anything is sent; the run aborts if a single point is outside.
  * The step between consecutive points is checked so the arm cannot be asked to jump.
  * The arm is first moved slowly to the first trajectory point, then the trajectory is streamed.
Put scservo_sdk (from the course material) next to this file or on PYTHONPATH.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from robot_config import SERVO_LIM_ENC, GRIPPER_LIM_ENC, GRIPPER_FIXED_ENC, SERVO_IDS, BAUDRATE

MAX_STEP_ENC = 80          # max change of any joint between two consecutive points (~7 deg)


def load_traj(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in rows])
    enc = np.array([[int(float(r[f"enc{k}"])) for k in (1, 2, 3)] for r in rows])
    return t, enc


def safety_check(enc):
    lo, hi = SERVO_LIM_ENC[:, 0], SERVO_LIM_ENC[:, 1]
    bad = np.where(~np.all((enc >= lo) & (enc <= hi), axis=1))[0]
    if len(bad):
        raise SystemExit(f"ABORT: {len(bad)} points outside joint limits, first at row {bad[0]}: {enc[bad[0]]}")
    if not (GRIPPER_LIM_ENC[0] <= GRIPPER_FIXED_ENC <= GRIPPER_LIM_ENC[1]):
        raise SystemExit("ABORT: fixed gripper position outside its limits")
    step = np.abs(np.diff(enc, axis=0)).max() if len(enc) > 1 else 0
    if step > MAX_STEP_ENC:
        raise SystemExit(f"ABORT: step of {step} counts between consecutive points (> {MAX_STEP_ENC}); resample the trajectory")
    print(f"Safety check passed: {len(enc)} points, enc min {enc.min(0)}, max {enc.max(0)}, max step {step} counts")


class Arm:
    def __init__(self, port, speed, acc):
        sys.path.append("..")
        from scservo_sdk import (PortHandler, sms_sts, GroupSyncRead, COMM_SUCCESS,
                                 SMS_STS_PRESENT_POSITION_L, SMS_STS_PRESENT_SPEED_L, SMS_STS_PRESENT_LOAD_L)
        self.COMM_SUCCESS = COMM_SUCCESS
        self.A_POS, self.A_SPD, self.A_LOAD = SMS_STS_PRESENT_POSITION_L, SMS_STS_PRESENT_SPEED_L, SMS_STS_PRESENT_LOAD_L
        self.port = PortHandler(port)
        self.pkt = sms_sts(self.port)
        if not self.port.openPort():
            raise SystemExit("Failed to open the port")
        if not self.port.setBaudRate(BAUDRATE):
            raise SystemExit("Failed to change the baudrate")
        self.sync_read = GroupSyncRead(self.pkt, SMS_STS_PRESENT_POSITION_L, 11)
        self.speed, self.acc = speed, acc

    def write(self, goal4, speed=None, acc=None):
        for sid, g in zip(SERVO_IDS, goal4):
            if not self.pkt.SyncWritePosEx(sid, int(g), speed or self.speed, acc or self.acc):
                print(f"[ID:{sid:03d}] groupSyncWrite addparam failed")
        res = self.pkt.groupSyncWrite.txPacket()
        if res != self.COMM_SUCCESS:
            print(self.pkt.getTxRxResult(res))
        self.pkt.groupSyncWrite.clearParam()

    def read(self):
        """returns (positions[4], speeds[4], loads[4]); NaN when a servo did not answer"""
        for sid in SERVO_IDS:
            self.sync_read.addParam(sid)
        res = self.sync_read.txRxPacket()
        if res != self.COMM_SUCCESS:
            print(self.pkt.getTxRxResult(res))
        pos, spd, load = [], [], []
        for sid in SERVO_IDS:
            ok, _ = self.sync_read.isAvailable(sid, self.A_POS, 11)
            if ok:
                pos.append(self.sync_read.getData(sid, self.A_POS, 2))
                spd.append(self.pkt.scs_tohost(self.sync_read.getData(sid, self.A_SPD, 2), 15))
                load.append(self.pkt.scs_tohost(self.sync_read.getData(sid, self.A_LOAD, 2), 10) / 10.0)
            else:
                pos.append(np.nan); spd.append(np.nan); load.append(np.nan)
        self.sync_read.clearParam()
        return pos, spd, load

    def close(self):
        self.port.closePort()


class FakeArm:
    """--dry-run stand-in: first-order lag + quantisation. NOT real data."""
    def __init__(self, *_):
        self.q = np.array([1024, 2048, 2048, GRIPPER_FIXED_ENC], float); self.goal = self.q.copy()
        self.t = time.perf_counter()

    def write(self, goal4, **_):
        self.goal = np.array(goal4, float)

    def read(self):
        now = time.perf_counter(); a = min(1.0, (now - self.t) / 0.08); self.t = now
        self.q += a * (self.goal - self.q)
        return list(np.round(self.q + np.random.randint(-1, 2, 4))), [0] * 4, [0] * 4

    def close(self):
        pass


def wait_until_reached(arm, goal4, tol=15, timeout=8.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        pos, _, _ = arm.read()
        if np.all(np.abs(np.array(pos[:3]) - goal4[:3]) <= tol):
            return True
        time.sleep(0.05)
    print("warning: start pose not reached within timeout"); return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory_csv")
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--speed", type=int, default=1500, help="servo speed used while streaming")
    ap.add_argument("--acc", type=int, default=50)
    ap.add_argument("--time-scale", type=float, default=1.0, help=">1 runs the trajectory slower")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t_plan, enc = load_traj(args.trajectory_csv)
    safety_check(enc)
    t_plan = t_plan * args.time_scale
    goals = np.column_stack([enc, np.full(len(enc), GRIPPER_FIXED_ENC)])

    arm = FakeArm() if args.dry_run else Arm(args.port, args.speed, args.acc)
    os.makedirs("logs", exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.trajectory_csv))[0]
    log_name = os.path.join("logs", f"{tag}_{'DRYRUN_' if args.dry_run else ''}{time.strftime('%Y%m%d_%H%M%S')}.csv")
    try:
        print("Moving slowly to the first point ...")
        arm.write(goals[0], speed=300, acc=20)
        wait_until_reached(arm, goals[0])
        time.sleep(0.5)
        if not args.dry_run:
            input("At start pose. Press Enter to run the trajectory (Ctrl+C to abort) ...")
        with open(log_name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "k", "goal1", "goal2", "goal3", "goal4", "pos1", "pos2", "pos3", "pos4",
                        "spd1", "spd2", "spd3", "spd4", "load1", "load2", "load3", "load4"])
            t0 = time.perf_counter(); k = 0; sent = -1
            t_end = t_plan[-1] + 1.0          # keep logging 1 s after the last command
            while True:
                now = time.perf_counter() - t0
                if now > t_end:
                    break
                while k + 1 < len(t_plan) and t_plan[k + 1] <= now:
                    k += 1
                if k != sent:                  # send each trajectory point once, at its time
                    arm.write(goals[k]); sent = k
                pos, spd, load = arm.read()
                w.writerow([f"{now:.4f}", k, *goals[k], *pos, *spd, *load])
                time.sleep(0.005)
        print("Log written to", log_name)
    except KeyboardInterrupt:
        print("Aborted by user - holding current position.")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
