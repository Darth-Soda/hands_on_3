function p = fk_closed(th_deg)
% Vectorised closed-form FK from the project PDF (same result as fk_dh).
P = robot_params(); t = deg2rad(th_deg);
r = P.L2*cos(t(:,2)) + P.L34*cos(t(:,2)+t(:,3));
p = [cos(t(:,1)).*r, sin(t(:,1)).*r, P.d1 + P.L2*sin(t(:,2)) + P.L34*sin(t(:,2)+t(:,3))];
end
