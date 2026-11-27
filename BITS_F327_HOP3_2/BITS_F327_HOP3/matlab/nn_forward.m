function y = nn_forward(W, x)
% Forward pass of a saved network (tanh hidden layers, linear output, z-score normalisation).
% W: struct loaded from *_weights.mat (Python- or MATLAB-trained, same format); x: N x n_in
xn = (x - W.mu_x(:)') ./ W.sd_x(:)';
h = xn';
for i = 1:double(W.n_layers)
    h = W.(sprintf('W%d',i)) * h + W.(sprintf('b%d',i));
    if i < double(W.n_layers), h = tanh(h); end
end
y = h' .* W.sd_y(:)' + W.mu_y(:)';
end
