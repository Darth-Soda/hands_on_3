"""
Minimal fully-connected network in NumPy (no deep-learning framework needed),
so every number is easy to reproduce and the weights export cleanly to MATLAB.

  y = W_L * tanh( ... tanh(W_1 * xn + b_1) ... ) + b_L,   xn = (x - mu_x)/sd_x,
  output de-normalised: y_phys = y * sd_y + mu_y

Loss: mean squared error on normalised outputs. Optimiser: Adam, mini-batch,
cosine learning-rate decay, early stopping on a validation set.
"""
import numpy as np
from scipy.io import savemat, loadmat


class MLP:
    def __init__(self, n_in, hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [n_in] + list(hidden) + [n_out]
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.hidden = list(hidden)
        self.mu_x = np.zeros(n_in); self.sd_x = np.ones(n_in)
        self.mu_y = np.zeros(n_out); self.sd_y = np.ones(n_out)

    # ---------- forward ----------
    def _forward(self, xn):
        acts = [xn]
        h = xn
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.W) - 1 else z
            acts.append(h)
        return acts

    def predict(self, x):
        xn = (np.atleast_2d(x) - self.mu_x) / self.sd_x
        return self._forward(xn)[-1] * self.sd_y + self.mu_y

    def jacobian(self, x):
        """d y_phys / d x for each row of x -> [N, n_out, n_in] (used by Option A inversion)."""
        xn = (np.atleast_2d(x) - self.mu_x) / self.sd_x
        acts = self._forward(xn)
        N = xn.shape[0]
        J = np.broadcast_to(np.eye(xn.shape[1]), (N, xn.shape[1], xn.shape[1])).copy()
        for i, W in enumerate(self.W):
            J = J @ W                                   # [N, n_in, units]
            if i < len(self.W) - 1:
                J = J * (1 - acts[i + 1] ** 2)[:, None, :]
        # J is [N, n_in, n_out] wrt normalised in/out
        J = J.transpose(0, 2, 1) * self.sd_y[None, :, None] / self.sd_x[None, None, :]
        return J

    # ---------- training ----------
    def fit(self, X, Y, Xv, Yv, epochs=400, batch=256, lr=3e-3, patience=60, seed=0, verbose=False):
        self.mu_x, self.sd_x = X.mean(0), X.std(0)
        self.mu_y, self.sd_y = Y.mean(0), Y.std(0)
        Xn = (X - self.mu_x) / self.sd_x; Yn = (Y - self.mu_y) / self.sd_y
        Xvn = (Xv - self.mu_x) / self.sd_x; Yvn = (Yv - self.mu_y) / self.sd_y
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        rng = np.random.default_rng(seed)
        best, best_state, wait = np.inf, None, 0
        hist = {"train": [], "val": []}
        nL = len(self.W)
        for ep in range(epochs):
            lr_ep = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs)) + 1e-5
            idx = rng.permutation(len(Xn))
            for s in range(0, len(idx), batch):
                bi = idx[s:s + batch]
                acts = self._forward(Xn[bi])
                d = 2 * (acts[-1] - Yn[bi]) / (len(bi) * Yn.shape[1])
                gW, gb = [None] * nL, [None] * nL
                for i in range(nL - 1, -1, -1):
                    gW[i] = acts[i].T @ d; gb[i] = d.sum(0)
                    if i > 0:
                        d = (d @ self.W[i].T) * (1 - acts[i] ** 2)
                t += 1
                grads = gW + gb
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = b1 * m[k] + (1 - b1) * g
                    v[k] = b2 * v[k] + (1 - b2) * g * g
                    p -= lr_ep * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
            tr = np.mean((self._forward(Xn)[-1] - Yn) ** 2)
            va = np.mean((self._forward(Xvn)[-1] - Yvn) ** 2)
            hist["train"].append(tr); hist["val"].append(va)
            if va < best:
                best, wait = va, 0
                best_state = ([w.copy() for w in self.W], [c.copy() for c in self.b])
            else:
                wait += 1
                if wait > patience:
                    break
            if verbose and ep % 50 == 0:
                print(f"  epoch {ep:4d}  train {tr:.2e}  val {va:.2e}")
        self.W, self.b = best_state
        return hist

    def n_params(self):
        return int(sum(w.size for w in self.W) + sum(c.size for c in self.b))

    # ---------- save / load ----------
    def save_mat(self, path, extra=None):
        """MATLAB-friendly: W1..WL are [out x in] like MATLAB's net.IW/LW, b1..bL column vectors."""
        d = {"n_layers": len(self.W), "activation": "tansig (tanh) hidden, purelin output",
             "mu_x": self.mu_x, "sd_x": self.sd_x, "mu_y": self.mu_y, "sd_y": self.sd_y}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            d[f"W{i + 1}"] = W.T
            d[f"b{i + 1}"] = b.reshape(-1, 1)
        if extra:
            d.update(extra)
        savemat(path, d)

    @classmethod
    def load_mat(cls, path):
        d = loadmat(path)
        n = int(d["n_layers"].squeeze())
        Ws = [d[f"W{i + 1}"].T for i in range(n)]
        net = cls(Ws[0].shape[0], [w.shape[1] for w in Ws[:-1]], Ws[-1].shape[1])
        net.W = Ws; net.b = [d[f"b{i + 1}"].ravel() for i in range(n)]
        for k in ["mu_x", "sd_x", "mu_y", "sd_y"]:
            setattr(net, k, d[k].ravel())
        return net
