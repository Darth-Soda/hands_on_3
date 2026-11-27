% OPTION A (MATLAB): neural network as the forward kinematic model, theta -> p.
% Set USE_PYTHON_WEIGHTS = true to skip training and use ../outputs/A_fk_net_weights.mat.
clearvars -except USE_PYTHON_WEIGHTS; clc;
if ~exist('USE_PYTHON_WEIGHTS','var'), USE_PYTHON_WEIGHTS = false; end
P = robot_params();

% (a) dataset in the selected region
[th, p] = gen_dataset(20000, 0);
figure; scatter3(p(1:4:end,1), p(1:4:end,2), p(1:4:end,3), 1, '.'); axis equal; grid on
xlabel('x (mm)'); ylabel('y (mm)'); zlabel('z (mm)'); title('Selected workspace region');

% (b) train the FK network
if USE_PYTHON_WEIGHTS
    W = load('../outputs/A_fk_net_weights.mat');
else
    nrm.mu_x = mean(th); nrm.sd_x = std(th); nrm.mu_y = mean(p); nrm.sd_y = std(p);
    X = ((th - nrm.mu_x) ./ nrm.sd_x)';   Y = ((p - nrm.mu_y) ./ nrm.sd_y)';
    net = fitnet([32 32], 'trainlm');               % tansig hidden layers, purelin output, MSE loss
    net.inputs{1}.processFcns = {}; net.outputs{end}.processFcns = {};   % we normalise ourselves
    net.divideParam.trainRatio = 0.70; net.divideParam.valRatio = 0.15; net.divideParam.testRatio = 0.15;
    net.trainParam.epochs = 1000; net.trainParam.max_fail = 20;
    [net, tr] = train(net, X, Y);
    save('A_fk_net_matlab.mat', 'net', 'tr', 'nrm');                     % <-- keep for the compre exam
    save_net_weights(net, nrm, 'A_fk_net_weights_matlab.mat', 'Option A FK net: theta(deg) -> p(mm)');
    W = load('A_fk_net_weights_matlab.mat');
end
[th_t, p_t] = gen_dataset(3000, 7);                  % unseen data
e = vecnorm(nn_forward(W, th_t) - p_t, 2, 2);
fprintf('Test error: mean %.3f mm, max %.3f mm\n', mean(e), max(e));
figure; scatter(hypot(p_t(:,1),p_t(:,2)), p_t(:,3), 6, e, 'filled'); colorbar; axis equal
xlabel('r (mm)'); ylabel('z (mm)'); title('FK network error (mm)');

% (c) trajectory: invert the network point by point (Levenberg-Marquardt, warm start)
Pdes = circle_traj([0 -260 80], 50, [0 sind(30) cosd(30)], 200);

[~, i0] = min(vecnorm(nn_forward(W, th_t) - Pdes(1,:), 2, 2)); q = th_t(i0,:);
B = P.region_dh; Q = zeros(size(Pdes)); h = 1e-4;
for k = 1:size(Pdes,1)
    for it = 1:60
        r = (nn_forward(W, q) - Pdes(k,:))';
        if norm(r) < 1e-3, break; end
        J = zeros(3,3);
        for j = 1:3, dq = zeros(1,3); dq(j) = h; J(:,j) = (nn_forward(W,q+dq) - nn_forward(W,q-dq))'/(2*h); end
        q = q + ((J'*J + 1e-2*eye(3)) \ (-J'*r))';
        q = min(max(q, B(:,1)'), B(:,2)');
    end
    Q(k,:) = q;
end
fprintf('Trajectory: |FK_DH(q_NN) - desired| mean %.3f mm, max %.3f mm\n', ...
        mean(vecnorm(fk_closed(Q)-Pdes,2,2)), max(vecnorm(fk_closed(Q)-Pdes,2,2)));
write_traj_csv('A_joint_trajectory_matlab.csv', Q, Pdes, 0.05);   % checks joint limits before writing
Pa = fk_closed(Q); figure; plot3(Pdes(:,1),Pdes(:,2),Pdes(:,3),'k', Pa(:,1),Pa(:,2),Pa(:,3),'r--'); grid on; axis equal
legend('desired','FK_{DH}(q_{NN})');
