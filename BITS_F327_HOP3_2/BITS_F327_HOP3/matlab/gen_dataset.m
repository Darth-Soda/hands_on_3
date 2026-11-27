function [th, p] = gen_dataset(N, seed)
% Uniform joint samples in the selected region, task-space via DH FK, filtered by z and reach.
if nargin < 2, seed = 0; end
rand('seed', seed); P = robot_params(); B = P.region_dh;
th = zeros(0,3); p = zeros(0,3);
while size(th,1) < N
    t = B(:,1)' + rand(2*N,3) .* (B(:,2)-B(:,1))';
    q = fk_closed(t); tr = deg2rad(t);
    rs = P.L2*cos(tr(:,2)) + P.L34*cos(tr(:,2)+tr(:,3));       % signed reach along X1
    keep = q(:,3) >= P.region_zmin & rs <= -P.region_rmin;
    th = [th; t(keep,:)]; p = [p; q(keep,:)];
end
th = th(1:N,:); p = p(1:N,:);
end
