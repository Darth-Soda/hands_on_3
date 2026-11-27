function ok = check_limits(enc)
% enc: N x 3 encoder commands (joints 1..3). ok(i) true if row i is inside the hardware limits.
P = robot_params(); lo = P.servo_lim_enc(:,1)'; hi = P.servo_lim_enc(:,2)';
ok = all(enc >= lo & enc <= hi, 2);
end
