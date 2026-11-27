# BITS F327 – Hands-On Project 03: NN-based trajectory planning of the 3-DOF arm

Code for **both** options of Problem 1. Your team only needs to submit **one**.

| Option | Network | How the circle becomes joint angles |
|---|---|---|
| **A** – NN as forward kinematics | θ → p (3-64-64-3, tanh) | Each point is solved for θ by Levenberg–Marquardt on ‖f_NN(θ) − p‖², using the network's analytic Jacobian, warm-started from the previous point |
| **B** – NN as inverse kinematics | p → θ (3-64-64-3, tanh) | Pass each point straight through the network |

## Folder layout
```
robot_config.py     link lengths, joint limits, servo<->DH mapping, selected region   <- the only place to edit constants
kinematics.py       DH matrices, FK (matrix chain + closed form), analytic IK (ground truth only)
mlp.py              small NumPy neural network (Adam, early stopping, Jacobian, .mat export)
common.py           dataset generator, circle trajectories, servo simulator (pipeline test only)
option_a.py         Option A parts (a), (b), (c), (e)*, (f)      -> outputs/A_*
option_b.py         Option B parts (a), (b), (c), (d), (e), (f)* -> outputs/B_*
run_on_robot.py     executes a trajectory CSV on the arm (limit checks, encoder logging)
analyze_run.py      desired vs NN-predicted vs actual (from encoder log) + error report
matlab/             MATLAB version (fitnet), produces the compulsory MATLAB weight files
reference/          course PDFs (project sheet, Getting to know your Robot, servo_move.py)
outputs/            results already generated (figures, metrics JSON, trajectories, weights)
```
`*` The "robot" curves in A4/B4 come from a **simulated servo**, not the real arm, and are labelled SIMULATED.
Replace them with your own encoder logs (see below) before you submit.

## Requirements
Python 3.9+, `numpy scipy matplotlib`, and `pyserial` plus the course's `scservo_sdk` for the real robot.
```
pip install numpy scipy matplotlib pyserial
python option_a.py      # ~3 min on a laptop
python option_b.py      # ~1 min
```

## Servo ↔ DH mapping (from slides 9 & 12)
Neutral pose: arm vertical, every servo at 180° (encoder 2048).

| Joint | DH angle | DH range | Region used for training |
|---|---|---|---|
| 1 | θ1 = s1 | 0…180° | 20…160° |
| 2 | θ2 = s2 − 90° | 45…180° | 95…170° (long-reach side) |
| 3 | θ3 = s3 − 180° | −90…135° | 10…125° (elbow-up) |

Filters: z ≥ 30 mm, horizontal reach ≥ 80 mm. The gripper (joint 4) is fixed at encoder 2048, so L4 = 98.8 mm.

**Verify this on the arm first (5 min, at low speed):** send the neutral pose `[1024, 2048, 2048, 2048]`.
Then raise joint 2 to ~2150 and check it tilts toward the 270° side shown on slide 12.
If the direction or zero point differs, change only `SIGN`/`OFFSET` in `robot_config.py` (and `robot_params.m`) and rerun.
Also measure the real gripper length at your fixed gripper position. If it isn't 98.8 mm, update `L4`.

## Robot day – step by step
1. Copy `scservo_sdk` next to these files and find the port (`COM9` in servo_move.py; `/dev/ttyUSB0` on Linux).
2. Dry run (no hardware): `python run_on_robot.py outputs/B_joint_trajectory.csv --dry-run`
3. Real run: `python run_on_robot.py outputs/B_joint_trajectory.csv --port COM9`.
   For the first try, add `--time-scale 2` to run it twice as slowly.
   The script refuses to send anything if one point is outside the slide-12 limits or two consecutive points jump by more than 80 counts.
   It moves slowly to the first point, waits for Enter, streams 200 points at 20 Hz (10 s) and logs encoder position, speed and load to `logs/`.
4. Record the video (part d / e).
5. Analyse: `python analyze_run.py --option B --traj outputs/B_joint_trajectory.csv --log logs/<file>.csv`
   This writes `outputs/run_<file>_comparison.png` and `_errors.json`: desired vs predicted vs actual, time-synchronous error and path (contour) error.
6. Out-of-region demo for (f): run `outputs/B_joint_trajectory_outside.csv` (or `A_...`), a circle that is about 47% outside the training region.
   It stays inside the hardware limits (θ1 ≥ 7°).

## MATLAB (weights for the compre exam are compulsory)
In MATLAB, run `matlab/optionA_main.m` or `matlab/optionB_main.m`. This needs the Deep Learning Toolbox for `fitnet`.
They save `A_fk_net_matlab.mat` / `B_ik_net_matlab.mat` (the `net` object), plus the plain weight matrices in `*_weights_matlab.mat`.
`nn_forward.m` evaluates either the MATLAB- or the Python-trained weights (`outputs/*_weights.mat`, same format).
Set `USE_PYTHON_WEIGHTS = true` before running a main script to use the Python weights instead of training.
The MATLAB scripts were checked in Octave with the Python weights: they reproduce the Python trajectories exactly.
The `fitnet` training call itself needs MATLAB and was not run here.

## Your MATLAB results (already in `matlab/`)
- `B_ik_net_matlab.mat` (network object) and `B_ik_net_weights_matlab.mat` (weights): keep both for the compre exam.
- `B_joint_trajectory_matlab.csv`: the circle, planned with the MATLAB network.
- `B_joint_trajectory_outside_matlab.csv`: the part (f) circle that partly leaves the region, planned the same way.

## Drawing shapes (letter R, star, heart, infinity, custom)
`make_shape_trajectory.py` plans a shape in a vertical plane facing a camera in front of the arm.
It converts the shape to joints with the trained IK network and runs the same limit checks.
```
python make_shape_trajectory.py --shape R                 # also: star, heart, infinity
python make_shape_trajectory.py --shape R --mirror        # if the camera sees it mirrored
python make_shape_trajectory.py --shape custom --points myshape.csv   # x,z in mm per line
python run_on_robot.py outputs/shape_R_trajectory.csv --port COM9
```
Ready-made trajectories are in `outputs/shape_*_trajectory.csv`, with previews in `outputs/shape_*_preview.png`.
