function save_net_weights(net, norm, fname, note)
% Export a trained fitnet (processFcns removed, z-scored data) to the shared weight format.
S.n_layers = net.numLayers;  S.W1 = net.IW{1,1};  S.b1 = net.b{1};
for i = 2:net.numLayers
    S.(sprintf('W%d',i)) = net.LW{i,i-1};  S.(sprintf('b%d',i)) = net.b{i};
end
S.mu_x = norm.mu_x; S.sd_x = norm.sd_x; S.mu_y = norm.mu_y; S.sd_y = norm.sd_y; S.note = note;
save(fname, '-struct', 'S');
end
