% Sanity test run in Octave (no fitnet there): uses the Python-trained weights.
pkg list;
th = [90 120 40; 30 150 100]; d = fk_dh(th) - fk_closed(th); fprintf('fk_dh vs closed: %.2e\n', max(abs(d(:))));
fprintf('neutral pose enc: %s\n', mat2str(servo_dh([90 90 0],'to_enc')));
USE_PYTHON_WEIGHTS = true; optionA_main; USE_PYTHON_WEIGHTS = true; optionB_main;
