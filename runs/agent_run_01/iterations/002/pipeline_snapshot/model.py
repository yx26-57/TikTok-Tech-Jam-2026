"""Model definitions.

FM is the official baseline model (copied verbatim from the starter kit).
The agent adds/edits model classes here for architecture and loss changes.

Contract: every class registered in MODEL_REGISTRY must implement
    step(X, y) -> float loss           # one gradient step on a batch
    predict(X, bs=200_000) -> ndarray  # scores for a batch of rows
    state() / load_state(state)        # for checkpointing the best epoch
so pipeline/train.py's generic training loop works unmodified for any
pointwise model. A genuinely different training paradigm (pairwise/
listwise loss, which needs per-user grouped batches rather than i.i.d.
rows) will also need train.py's loop edited — that's expected and fine,
train.py is agent-editable too.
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
        """One pairwise (BPR) gradient step: for each row i, Xpos[i] and
        Xneg[i] are a positive and a negative impression sampled from the
        SAME user, and the loss is -log(sigmoid(score(pos) - score(neg))).
        This directly targets within-user ranking, which is what GAUC and
        nDCG@5 actually measure — unlike step()'s pointwise logloss, which
        only targets calibrated per-row probability.

        Derivation: let s = sigmoid(z_pos - z_neg), loss = -log(s).
        d(loss)/d(z_pos) = s - 1, d(loss)/d(z_neg) = 1 - s (equal and
        opposite, so the bias term b cancels exactly in the pairwise
        difference and gets no gradient here — expected, not a bug).
        Everything else reuses the same per-row gradient shape as step().
        """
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
        self._adam_update(gV, gW, bias_grad=0.0)  # bias cancels in the pairwise difference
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

    def predict(self, X, bs=200_000):
        return np.concatenate([self.logits(X[i:i + bs])[0] for i in range(0, len(X), bs)])

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b))

    def load_state(self, state):
        self.V, self.W, self.b = state


MODEL_REGISTRY = {"fm": FM}
