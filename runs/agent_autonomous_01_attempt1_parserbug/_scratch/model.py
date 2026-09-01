"""Model definitions.

FM is the official baseline model (copied verbatim from the starter kit).
FMDeepFM extends FM with a 2-layer MLP head taking both concatenated field
embeddings and 2nd-order interaction vectors.
FMxDeepFM extends FMDeepFM with explicit matrix vector cross layers (xDeepFM style).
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
        gV += self.l2 * self.V; gW += self.l2 * self.W
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for P, G, M, Vv in ((self.V, gV, self.mV, self.vV), (self.W, gW, self.mW, self.vW)):
            M *= b1; M += (1 - b1) * G
            Vv *= b2; Vv += (1 - b2) * (G * G)
            P -= self.lr * (M / (1 - b1 ** self.t)) / (np.sqrt(Vv / (1 - b2 ** self.t)) + eps)
        self.b -= self.lr * g.sum()
        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def predict(self, X, bs=200_000):
        return np.concatenate([self.logits(X[i:i + bs])[0] for i in range(0, len(X), bs)])

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b))

    def load_state(self, state):
        self.V, self.W, self.b = state


class FMDeepFM:
    """DeepFM combining 1st-order linear, 2nd-order FM, and MLP deep head
    fed with concatenated embeddings + interaction vectors."""

    def __init__(self, dim, k=16, h1=64, h2=32, lr=0.001, l2=1e-6, seed=0):
        rng = np.random.default_rng(seed)
        self.V = rng.normal(0, 0.01, (dim, k)).astype(np.float32)
        self.W = np.zeros(dim, dtype=np.float32)
        self.b = np.float32(0.0)
        self.lr, self.l2 = lr, l2
        self.k = k

        # Deep MLP layers (He normal init)
        # Inputs to MLP: concatenated embeddings (5 * k) + interaction vector (k) = 6 * k
        in_dim = 6 * k
        self.W1 = (rng.normal(0, np.sqrt(2.0 / in_dim), (in_dim, h1))).astype(np.float32)
        self.b1 = np.zeros(h1, dtype=np.float32)
        self.W2 = (rng.normal(0, np.sqrt(2.0 / h1), (h1, h2))).astype(np.float32)
        self.b2 = np.zeros(h2, dtype=np.float32)
        self.W3 = (rng.normal(0, np.sqrt(2.0 / h2), (h2, 1))).astype(np.float32)
        self.b3 = np.float32(0.0)

        # Adam moment trackers for all parameters
        self.params = [self.V, self.W, self.W1, self.b1, self.W2, self.b2, self.W3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):
        B, F = X.shape
        E = self.V[X]                                   # (B, F, k)
        E_flat = E.reshape(B, F * self.k)                # (B, F*k)
        S = E.sum(1)                                     # (B, k)
        S_sq = (E ** 2).sum(1)                           # (B, k)
        P = 0.5 * (S ** 2 - S_sq)                        # (B, k) interaction vector
        L_fm = P.sum(1)                                  # (B,) scalar FM interaction
        L_lin = self.b + self.W[X].sum(1)                # (B,) linear component

        # Deep MLP forward pass
        H0 = np.concatenate([E_flat, P], axis=1)         # (B, (F+1)*k)
        Z1 = H0 @ self.W1 + self.b1                      # (B, h1)
        H1 = np.maximum(0, Z1)                           # ReLU
        Z2 = H1 @ self.W2 + self.b2                      # (B, h2)
        H2 = np.maximum(0, Z2)                           # ReLU
        L_deep = (H2 @ self.W3).ravel() + self.b3        # (B,)

        z = L_lin + L_fm + L_deep
        cache = (X, E, S, H0, Z1, H1, Z2, H2)
        return z, cache

    def step(self, X, y):
        B = len(y)
        z, cache = self.forward(X)
        X_idx, E, S, H0, Z1, H1, Z2, H2 = cache

        p = sigmoid(z)
        g = ((p - y) / B).astype(np.float32)            # (B,)

        # Backpropagation through Deep MLP
        g_W3 = H2.T @ g[:, None]                          # (h2, 1)
        g_b3 = g.sum()
        dH2 = g[:, None] @ self.W3.T                     # (B, h2)
        dZ2 = dH2 * (Z2 > 0)                             # (B, h2)
        g_W2 = H1.T @ dZ2                                # (h1, h2)
        g_b2 = dZ2.sum(0)                                # (h2,)
        dH1 = dZ2 @ self.W2.T                            # (B, h1)
        dZ1 = dH1 * (Z1 > 0)                             # (B, h1)
        g_W1 = H0.T @ dZ1                                # (in_dim, h1)
        g_b1 = dZ1.sum(0)                                # (h1,)
        dH0 = dZ1 @ self.W1.T                            # (B, in_dim)

        # Split dH0 back to E_flat and P components
        Fk = E.shape[1] * self.k
        dE_deep = dH0[:, :Fk].reshape(E.shape)           # (B, F, k)
        dP_deep = dH0[:, Fk:]                            # (B, k)

        # Gradients for FM 2nd-order component + P input from Deep
        dP_total = g[:, None] + dP_deep                  # (B, k)
        dE_fm = dP_total[:, None, :] * (S[:, None, :] - E) # (B, F, k)
        dE_total = dE_fm + dE_deep                       # (B, F, k)

        # Accumulate sparse gradients for V and W
        gV = np.zeros_like(self.V)
        gW = np.zeros_like(self.W)
        np.add.at(gW, X_idx, g[:, None])
        np.add.at(gV, X_idx, dE_total)

        # L2 Regularization
        gV += self.l2 * self.V
        gW += self.l2 * self.W
        g_W1 += self.l2 * self.W1
        g_W2 += self.l2 * self.W2
        g_W3 += self.l2 * self.W3

        # Adam Optimizer Update
        grads = [gV, gW, g_W1, g_b1, g_W2, g_b2, g_W3]
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.params)):
            self.m[i] *= b1; self.m[i] += (1 - b1) * grads[i]
            self.v[i] *= b2; self.v[i] += (1 - b2) * (grads[i] ** 2)
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            self.params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        self.b -= self.lr * g_b3

        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        return float(loss)

    def predict(self, X, bs=200_000):
        preds = []
        for i in range(0, len(X), bs):
            z, _ = self.forward(X[i:i + bs])
            preds.append(z)
        return np.concatenate(preds)

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy(),
                self.W3.copy(), np.float32(self.b3))

    def load_state(self, state):
        self.V, self.W, self.b, self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = state


class FMxDeepFM(FMDeepFM):
    """DeepFM extended with an additional explicit matrix-cross interaction
    layer (xDeepFM Compressed Interaction Network element-wise vector cross layer)."""

    def __init__(self, dim, k=16, h1=64, h2=32, cin_dim=16, lr=0.001, l2=1e-6, seed=0):
        super().__init__(dim=dim, k=k, h1=h1, h2=h2, lr=lr, l2=l2, seed=seed)
        rng = np.random.default_rng(seed)
        self.cin_dim = cin_dim
        # CIN layer weight (F, F, cin_dim) -> maps 2nd-order vector outer products to cin_dim feature maps
        F = 5
        self.W_cin = rng.normal(0, np.sqrt(2.0 / (F * F)), (F, F, cin_dim)).astype(np.float32)
        self.W_cin_out = rng.normal(0, np.sqrt(2.0 / (cin_dim * k)), (cin_dim * k, 1)).astype(np.float32)

        self.params = [self.V, self.W, self.W1, self.b1, self.W2, self.b2, self.W3, self.W_cin, self.W_cin_out]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def forward(self, X):
        B, F = X.shape
        E = self.V[X]                                   # (B, F, k)
        E_flat = E.reshape(B, F * self.k)                # (B, F*k)
        S = E.sum(1)                                     # (B, k)
        S_sq = (E ** 2).sum(1)                           # (B, k)
        P = 0.5 * (S ** 2 - S_sq)                        # (B, k) interaction vector
        L_fm = P.sum(1)                                  # (B,) scalar FM interaction
        L_lin = self.b + self.W[X].sum(1)                # (B,) linear component

        # Deep MLP forward pass
        H0 = np.concatenate([E_flat, P], axis=1)         # (B, (F+1)*k)
        Z1 = H0 @ self.W1 + self.b1                      # (B, h1)
        H1 = np.maximum(0, Z1)                           # ReLU
        Z2 = H1 @ self.W2 + self.b2                      # (B, h2)
        H2 = np.maximum(0, Z2)                           # ReLU
        L_deep = (H2 @ self.W3).ravel() + self.b3        # (B,)

        # CIN 1-layer Vector Cross pass: Z_cin[b, i, j, :] = E[b, i, :] * E[b, j, :]
        # Vectorized CIN layer: tensor product of E with E along field dim (B, F, F, k)
        Z_outer = E[:, :, None, :] * E[:, None, :, :]    # (B, F, F, k)
        # Contract over F, F dimensions with W_cin (F, F, cin_dim) -> H_cin (B, cin_dim, k)
        H_cin = np.einsum('bfik,fjc->bck', Z_outer, self.W_cin) # (B, cin_dim, k)
        L_cin = (H_cin.reshape(B, self.cin_dim * self.k) @ self.W_cin_out).ravel()

        z = L_lin + L_fm + L_deep + L_cin
        cache = (X, E, S, H0, Z1, H1, Z2, H2, Z_outer, H_cin)
        return z, cache

    def step(self, X, y):
        B = len(y)
        z, cache = self.forward(X)
        X_idx, E, S, H0, Z1, H1, Z2, H2, Z_outer, H_cin = cache

        p = sigmoid(z)
        g = ((p - y) / B).astype(np.float32)            # (B,)

        # Backpropagation through Deep MLP
        g_W3 = H2.T @ g[:, None]                          # (h2, 1)
        g_b3 = g.sum()
        dH2 = g[:, None] @ self.W3.T                     # (B, h2)
        dZ2 = dH2 * (Z2 > 0)                             # (B, h2)
        g_W2 = H1.T @ dZ2                                # (h1, h2)
        g_b2 = dZ2.sum(0)                                # (h2,)
        dH1 = dZ2 @ self.W2.T                            # (B, h1)
        dZ1 = dH1 * (Z1 > 0)                             # (B, h1)
        g_W1 = H0.T @ dZ1                                # (in_dim, h1)
        g_b1 = dZ1.sum(0)                                # (h1,)
        dH0 = dZ1 @ self.W1.T                            # (B, in_dim)

        # Backprop through CIN layer
        g_cin_flat = g[:, None] @ self.W_cin_out.T        # (B, cin_dim * k)
        g_cin_out = H_cin.reshape(B, self.cin_dim * self.k).T @ g[:, None] # (cin_dim * k, 1)
        dH_cin = g_cin_flat.reshape(B, self.cin_dim, self.k) # (B, cin_dim, k)

        # g_W_cin: derivative wrt W_cin (F, F, cin_dim)
        g_W_cin = np.einsum('bfik,bck->fic', Z_outer, dH_cin) # (F, F, cin_dim)
        # dZ_outer: (B, F, F, k)
        dZ_outer = np.einsum('bck,fic->bfik', dH_cin, self.W_cin) # (B, F, F, k)
        # dE_cin: from Z_outer = E[:, i] * E[:, j]
        dE_cin = (dZ_outer * E[:, None, :, :]).sum(2) + (dZ_outer * E[:, :, None, :]).sum(1) # (B, F, k)

        # Split dH0 back to E_flat and P components
        Fk = E.shape[1] * self.k
        dE_deep = dH0[:, :Fk].reshape(E.shape)           # (B, F, k)
        dP_deep = dH0[:, Fk:]                            # (B, k)

        # Gradients for FM 2nd-order component + P input from Deep
        dP_total = g[:, None] + dP_deep                  # (B, k)
        dE_fm = dP_total[:, None, :] * (S[:, None, :] - E) # (B, F, k)
        dE_total = dE_fm + dE_deep + dE_cin              # (B, F, k)

        # Accumulate sparse gradients for V and W
        gV = np.zeros_like(self.V)
        gW = np.zeros_like(self.W)
        np.add.at(gW, X_idx, g[:, None])
        np.add.at(gV, X_idx, dE_total)

        # L2 Regularization
        gV += self.l2 * self.V
        gW += self.l2 * self.W
        g_W1 += self.l2 * self.W1
        g_W2 += self.l2 * self.W2
        g_W3 += self.l2 * self.W3
        g_W_cin += self.l2 * self.W_cin
        g_cin_out += self.l2 * self.W_cin_out

        # Adam Optimizer Update
        grads = [gV, gW, g_W1, g_b1, g_W2, g_b2, g_W3, g_W_cin, g_cin_out]
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.params)):
            self.m[i] *= b1; self.m[i] += (1 - b1) * grads[i]
            self.v[i] *= b2; self.v[i] += (1 - b2) * (grads[i] ** 2)
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            self.params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        self.b -= self.lr * g_b3

        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        return float(loss)

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy(),
                self.W3.copy(), np.float32(self.b3),
                self.W_cin.copy(), self.W_cin_out.copy())

    def load_state(self, state):
        self.V, self.W, self.b, self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.W_cin, self.W_cin_out = state


MODEL_REGISTRY = {
    "fm": FM,
    "fm_deep": FMDeepFM,
    "fm_xdeep": FMxDeepFM,
}
