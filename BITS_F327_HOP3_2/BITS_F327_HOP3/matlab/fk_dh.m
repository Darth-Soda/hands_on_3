function [p, T] = fk_dh(th_deg)
% Forward kinematics via the DH table and homogeneous transforms.
% th_deg: N x 3 DH joint angles (deg)  ->  p: N x 3 end-effector position (mm); T: 4x4 of the last row
P = robot_params();
dh = @(t,d,a,al) [cos(t) -cos(al)*sin(t)  sin(al)*sin(t) a*cos(t);
                  sin(t)  cos(al)*cos(t) -sin(al)*cos(t) a*sin(t);
                  0       sin(al)         cos(al)        d;
                  0 0 0 1];
th = deg2rad(th_deg);  p = zeros(size(th,1),3);
for i = 1:size(th,1)
    T = dh(th(i,1),P.d1,0,pi/2) * dh(th(i,2),0,P.L2,0) * dh(th(i,3),0,P.L3,pi/2) * dh(0,0,P.L4,0);
    p(i,:) = T(1:3,4)';
end
end
