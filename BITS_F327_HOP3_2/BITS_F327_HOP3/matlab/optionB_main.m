% OPTION B (MATLAB): neural network as the inverse kinematic model, p -> theta.
% Set USE_PYTHON_WEIGHTS = true to skip training and use ../outputs/B_ik_net_weights.mat.
clearvars -except USE_PYTHON_WEIGHTS; clc;
if ~exist('USE_PYTHON_WEIGHTS','var'), USE_PYTHON_WEIGHTS = false; end
P = robot_params();

% (a) dataset: region restricted to ONE IK branch (theta2>90, elbow-up) -> unique mapping
[th, p] = gen_dataset(20000, 0);

% (b) train the IK network
if USE_PYTHON_WEIGHTS
    W = load('../outputs/B_ik_net_weights.mat');
else
    nrm.mu_x = mean(p); nrm.sd_x = std(p); nrm.mu_y = mean(th); nrm.sd_y = std(th);
    X = ((p - nrm.mu_x) ./ nrm.sd_x)';   Y = ((th - nrm.mu_y) ./ nrm.sd_y)';
    net = fitnet([32 32], 'trainlm');
    net.inputs{1}.processFcns = {}; net.outputs{end}.processFcns = {};
    net.divideParam.trainRatio = 0.70; net.divideParam.valRatio = 0.15; net.divideParam.testRatio = 0.15;
    net.trainParam.epochs = 1000; net.trainParam.max_fail = 20;
    [net, tr] = train(net, X, Y);
    save('B_ik_net_matlab.mat', 'net', 'tr', 'nrm');                     % <-- keep for the compre exam
    save_net_weights(net, nrm, 'B_ik_net_weights_matlab.mat', 'Option B IK net: p(mm) -> theta(deg)');
    W = load('B_ik_net_weights_matlab.mat');
end

% (d) unseen data: joint-space and task-space error
[th_t, p_t] = gen_dataset(3000, 7);
q_t = nn_forward(W, p_t);
ej = abs(q_t - th_t);  et = vecnorm(fk_closed(q_t) - p_t, 2, 2);
fprintf('Joint error mean [%.3f %.3f %.3f] deg; task error mean %.3f mm, max %.3f mm\n', mean(ej), mean(et), max(et));
figure; scatter(vecnorm(q_t-th_t,2,2), et, 4, 'filled'); xlabel('||\Delta\theta|| (deg)'); ylabel('task error (mm)'); grid on

% (e) trajectory
Pdes = circle_traj([0 -260 80], 50, [0 sind(30) cosd(30)], 200);
Q = nn_forward(W, Pdes);
fprintf('Trajectory: |FK_DH(q_NN) - desired| mean %.3f mm, max %.3f mm\n', ...
        mean(vecnorm(fk_closed(Q)-Pdes,2,2)), max(vecnorm(fk_closed(Q)-Pdes,2,2)));
write_traj_csv('B_joint_trajectory_matlab.csv', Q, Pdes, 0.05);   % checks joint limits before writing
Pa = fk_closed(Q); figure; plot3(Pdes(:,1),Pdes(:,2),Pdes(:,3),'k', Pa(:,1),Pa(:,2),Pa(:,3),'r--'); grid on; axis equal
legend('desired','FK_{DH}(q_{NN})');
