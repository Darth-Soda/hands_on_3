function P = robot_params()
% Constants, joint limits, servo<->DH mapping and selected region (see robot_config.py).
% Mapping from "Getting to know your Robot" slides 9 & 12 (neutral = arm vertical, all servos 180 deg):
%   theta1 = s1,  theta2 = s2 - 90,  theta3 = s3 - 180      (degrees)
P.d1 = 65.7; P.L2 = 136.5; P.L3 = 97.6; P.L4 = 98.8;  P.L34 = P.L3 + P.L4;
P.sign   = [1 1 1];
P.offset = [0 -90 -180];
P.servo_lim_enc = [0 2048; 1536 3072; 1024 3584];   % joints 1..3
P.gripper_fixed_enc = 2048;                          % joint 4 held fixed (limits 1254..2048)
P.region_dh = [20 160; 95 170; 10 125];              % theta1..3 (deg): long-reach side, elbow-up
P.region_zmin = 30;  P.region_rmin = 80;             % mm
end
