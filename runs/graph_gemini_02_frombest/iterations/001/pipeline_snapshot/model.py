"""Model definitions.

FM is the official baseline model (copied verbatim from the starter kit).
FMDeepFM is the manual phase's VALIDATED BEST: a small nonlinear
interaction head over the concatenated field embeddings, added on top
of FM's logits.
FMDLRM implements Meta's DLRM interaction layer: explicit upper-triangle
pairwise dot products between field embeddings concatenated with raw embeddings,
fed into a 2-layer MLP head alongside the baseline FM logit.
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class FM:
    """Factorization Machine — official baseline. k=16, lr=0.001, Adam,
    pointwise logloss. dim = total vocab size across all fields (from
    pipeline/data.py's encode())."""

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        rng = np.random.default_rng(seed)
        self.V = rng.normal(0, 0.01, (dim, k)).astype(np.float32)
        self.W = np.zeros(dim, dtype=np.float32)
        self.b = np.float32(0.0)
        self.lr, self.l2 = lr, l2
        self.mV = np.zeros_like(self.V); self.vV = np.zeros_like(self.V)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.t = 0

    def logits(self, X):
        E = self.V[X]                                   # (B,F,k)
        S = E.sum(1)                                     # (B,k)
        inter = 0.5 * ((S ** 2).sum(1) - (E ** 2).sum((1, 2)))
        return self.b + self.W[X].sum(1) + inter, E, S

    def step(self, X, y):
        B = len(y)
        z, E, S = self.logits(X)
        g = ((sigmoid(z) - y) / B).astype(np.float32)
        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, g[:, None])
        np.add.at(gV, X, g[:, None, None] * (S[:, None, :] - E))
        self._adam_update(gV, gW, bias_grad=g.sum())
        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def step_bpr(self, Xpos, Xneg):
        B = len(Xpos)
        zp, Ep, Sp = self.logits(Xpos)
        zn, En, Sn = self.logits(Xneg)
        s = sigmoid(zp - zn)
        coefp = ((s - 1) / B).astype(np.float32)
        coefn = ((1 - s) / B).astype(np.float32)
        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, Xpos, coefp[:, None])
        np.add.at(gW, Xneg, coefn[:, None])
        np.add.at(gV, Xpos, coefp[:, None, None] * (Sp[:, None, :] - Ep))
        np.add.at(gV, Xneg, coefn[:, None, None] * (Sn[:, None, :] - En))
        self._adam_update(gV, gW, bias_grad=0.0)
        return float(-np.mean(np.log(s + 1e-9)))

    def _adam_update(self, gV, gW, bias_grad):
        gV = gV + self.l2 * self.V; gW = gW + self.l2 * self.W
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for P, G, M, Vv in ((self.V, gV, self.mV, self.vV), (self.W, gW, self.mW, self.vW)):
            M *= b1; M += (1 - b1) * G
            Vv *= b2; Vv += (1 - b2) * (G * G)
            P -= self.lr * (M / (1 - b1 ** self.t)) / (np.sqrt(Vv / (1 - b2 ** self.t)) + eps)
        self.b -= self.lr * bias_grad

    def step_listwise(self, X, y, group_id, n_groups):
        z, E, S = self.logits(X)
        gmax = np.full(n_groups, -np.inf, dtype=np.float32)
        np.maximum.at(gmax, group_id, z)
        expz = np.exp((z - gmax[group_id]).astype(np.float32))
        denom = np.zeros(n_groups, dtype=np.float32)
        np.add.at(denom, group_id, expz)
        softmax = expz / (denom[group_id] + 1e-9)
        npos = np.zeros(n_groups, dtype=np.float32)
        np.add.at(npos, group_id, y)
        target = y / (npos[group_id] + 1e-9)
        coef = ((softmax - target) / n_groups).astype(np.float32)
        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, coef[:, None])
        np.add.at(gV, X, coef[:, None, None] * (S[:, None, :] - E))
        self._adam_update(gV, gW, bias_grad=coef.sum())
        ce = -np.sum(target * np.log(softmax + 1e-9)) / n_groups
        return float(ce)

    def predict(self, X, bs=200_000):
        return np.concatenate([self.logits(X[i:i + bs])[0] for i in range(0, len(X), bs)])

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b))

    def load_state(self, state):
        self.V, self.W, self.b = state


class FMDeepFM(FM):
    """FM + a small nonlinear interaction head (organizer's #5-ranked
    direction, DeepFM-style)."""

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, n_fields=5, hidden=32):
        super().__init__(dim, k=k, lr=lr, l2=l2, seed=seed)
        self.n_fields, self.hidden = n_fields, hidden
        rng2 = np.random.default_rng(seed + 1000)
        in_dim = n_fields * k
        self.W1 = (rng2.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng2.standard_normal((hidden, 1)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.float32(0.0)
        self.mW1 = np.zeros_like(self.W1); self.vW1 = np.zeros_like(self.W1)
        self.mb1 = np.zeros_like(self.b1); self.vb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2); self.vW2 = np.zeros_like(self.W2)
        self.mb2 = np.float32(0.0); self.vb2 = np.float32(0.0)
        self.t_dnn = 0

    def _dnn_forward(self, E):
        B = E.shape[0]
        concat = E.reshape(B, -1)
        pre1 = concat @ self.W1 + self.b1
        Z1 = np.maximum(pre1, 0.0)
        z_dnn = (Z1 @ self.W2).ravel() + self.b2
        return z_dnn, concat, pre1, Z1

    def step(self, X, y):
        B = len(y)
        z_fm, E, S = self.logits(X)
        z_dnn, concat, pre1, Z1 = self._dnn_forward(E)
        z = z_fm + z_dnn
        g = ((sigmoid(z) - y) / B).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, g[:, None])
        np.add.at(gV, X, g[:, None, None] * (S[:, None, :] - E))

        gW2 = (Z1.T @ g[:, None]).astype(np.float32)
        gb2 = np.float32(g.sum())
        dZ1 = g[:, None] * self.W2.reshape(1, -1)
        dpre1 = (dZ1 * (pre1 > 0)).astype(np.float32)
        gW1 = (concat.T @ dpre1).astype(np.float32)
        gb1 = dpre1.sum(0).astype(np.float32)
        dconcat = dpre1 @ self.W1.T
        dE = dconcat.reshape(B, self.n_fields, self.V.shape[1]).astype(np.float32)
        np.add.at(gV, X, dE)

        self._adam_update(gV, gW, bias_grad=g.sum())

        gW1 = gW1 + self.l2 * self.W1
        gW2 = gW2 + self.l2 * self.W2
        self.t_dnn += 1
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        bc1 = 1 - b1c ** self.t_dnn; bc2 = 1 - b2c ** self.t_dnn
        for P, G, M, Vv in ((self.W1, gW1, self.mW1, self.vW1), (self.b1, gb1, self.mb1, self.vb1),
                            (self.W2, gW2, self.mW2, self.vW2)):
            M *= b1c; M += (1 - b1c) * G
            Vv *= b2c; Vv += (1 - b2c) * (G * G)
            P -= self.lr * (M / bc1) / (np.sqrt(Vv / bc2) + eps)
        self.mb2 = b1c * self.mb2 + (1 - b1c) * gb2
        self.vb2 = b2c * self.vb2 + (1 - b2c) * (gb2 * gb2)
        self.b2 -= self.lr * (self.mb2 / bc1) / (np.sqrt(self.vb2 / bc2) + eps)

        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def predict(self, X, bs=200_000):
        out = []
        for i in range(0, len(X), bs):
            Xb = X[i:i + bs]
            z_fm, E, _ = self.logits(Xb)
            z_dnn, *_ = self._dnn_forward(E)
            out.append(z_fm + z_dnn)
        return np.concatenate(out)

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), np.float32(self.b2))

    def load_state(self, state):
        self.V, self.W, self.b, self.W1, self.b1, self.W2, self.b2 = state


class FMDLRM(FM):
    """DLRM architecture: explicit upper-triangle pairwise dot products among field
    embeddings concatenated with raw field embeddings, fed into a 2-layer MLP top network,
    added on top of base FM logits."""

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, n_fields=5, hidden=32):
        super().__init__(dim, k=k, lr=lr, l2=l2, seed=seed)
        self.n_fields, self.hidden = n_fields, hidden
        self.pairs = [(i, j) for i in range(n_fields) for j in range(i + 1, n_fields)]
        in_dim = n_fields * k + len(self.pairs)
        
        rng2 = np.random.default_rng(seed + 1000)
        self.W1 = (rng2.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng2.standard_normal((hidden, 1)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.float32(0.0)
        
        self.mW1 = np.zeros_like(self.W1); self.vW1 = np.zeros_like(self.W1)
        self.mb1 = np.zeros_like(self.b1); self.vb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2); self.vW2 = np.zeros_like(self.W2)
        self.mb2 = np.float32(0.0); self.vb2 = np.float32(0.0)
        self.t_dnn = 0

    def _dnn_forward(self, E):
        B = E.shape[0]
        E_flat = E.reshape(B, -1)
        dots = np.empty((B, len(self.pairs)), dtype=np.float32)
        for idx, (i, j) in enumerate(self.pairs):
            dots[:, idx] = (E[:, i, :] * E[:, j, :]).sum(axis=-1)
        concat = np.hstack([E_flat, dots])
        pre1 = concat @ self.W1 + self.b1
        Z1 = np.maximum(pre1, 0.0)
        z_dnn = (Z1 @ self.W2).ravel() + self.b2
        return z_dnn, concat, pre1, Z1, dots

    def step(self, X, y):
        B = len(y)
        z_fm, E, S = self.logits(X)
        z_dnn, concat, pre1, Z1, dots = self._dnn_forward(E)
        z = z_fm + z_dnn
        g = ((sigmoid(z) - y) / B).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, g[:, None])
        np.add.at(gV, X, g[:, None, None] * (S[:, None, :] - E))

        gW2 = (Z1.T @ g[:, None]).astype(np.float32)
        gb2 = np.float32(g.sum())
        dZ1 = g[:, None] * self.W2.reshape(1, -1)
        dpre1 = (dZ1 * (pre1 > 0)).astype(np.float32)
        gW1 = (concat.T @ dpre1).astype(np.float32)
        gb1 = dpre1.sum(0).astype(np.float32)
        dconcat = dpre1 @ self.W1.T
        
        n_flat = self.n_fields * self.V.shape[1]
        dE_flat = dconcat[:, :n_flat]
        ddots = dconcat[:, n_flat:]
        
        dE = dE_flat.reshape(B, self.n_fields, self.V.shape[1]).astype(np.float32)
        for idx, (i, j) in enumerate(self.pairs):
            g_dot = ddots[:, idx, None]
            dE[:, i, :] += g_dot * E[:, j, :]
            dE[:, j, :] += g_dot * E[:, i, :]
            
        np.add.at(gV, X, dE)

        self._adam_update(gV, gW, bias_grad=g.sum())

        gW1 = gW1 + self.l2 * self.W1
        gW2 = gW2 + self.l2 * self.W2
        self.t_dnn += 1
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        bc1 = 1 - b1c ** self.t_dnn; bc2 = 1 - b2c ** self.t_dnn
        for P, G, M, Vv in ((self.W1, gW1, self.mW1, self.vW1), (self.b1, gb1, self.mb1, self.vb1),
                            (self.W2, gW2, self.mW2, self.vW2)):
            M *= b1c; M += (1 - b1c) * G
            Vv *= b2c; Vv += (1 - b2c) * (G * G)
            P -= self.lr * (M / bc1) / (np.sqrt(Vv / bc2) + eps)
        self.mb2 = b1c * self.mb2 + (1 - b1c) * gb2
        self.vb2 = b2c * self.vb2 + (1 - b2c) * (gb2 * gb2)
        self.b2 -= self.lr * (self.mb2 / bc1) / (np.sqrt(self.vb2 / bc2) + eps)

        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def predict(self, X, bs=200_000):
        out = []
        for i in range(0, len(X), bs):
            Xb = X[i:i + bs]
            z_fm, E, _ = self.logits(Xb)
            z_dnn, *_ = self._dnn_forward(E)
            out.append(z_fm + z_dnn)
        return np.concatenate(out)

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), np.float32(self.b2))

    def load_state(self, state):
        self.V, self.W, self.b, self.W1, self.b1, self.W2, self.b2 = state


MODEL_REGISTRY = {"fm": FM, "fm_deep": FMDeepFM, "fm_dlrm": FMDLRM}
