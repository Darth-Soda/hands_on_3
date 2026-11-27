function write_traj_csv(fname, th, Pdes, dt)
% Same CSV format as the Python code, so run_on_robot.py can execute MATLAB-planned trajectories.
s = servo_dh(th,'to_servo'); e = servo_dh(th,'to_enc'); t = (0:size(th,1)-1)'*dt;
assert(all(check_limits(e)), 'Joint limit violation - trajectory NOT written');
fid = fopen(fname,'w');
fprintf(fid,'t_s,theta1,theta2,theta3,servo1_deg,servo2_deg,servo3_deg,enc1,enc2,enc3,px_des,py_des,pz_des\n');
fprintf(fid,'%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%.4f,%.4f,%.4f\n',[t th s e Pdes]');
fclose(fid);
end
