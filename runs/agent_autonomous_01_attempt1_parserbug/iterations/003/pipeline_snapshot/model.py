import numpy as np


class FactorizationMachine:
    """Fast, pure-NumPy Factorization Machine (FM) with explicit 2-way interactions.

    Model:
        y_hat = sigmoid(w0 + x @ w + 0.5 * sum_k ( (x @ V_k)^2 - (x^2 @ V_k^2) ))
    """

    def __init__(self, num_features: int, k: int = 16, lr: float = 0.01, l2: float = 1e-4):
        self.num_features = num_features
        self.k = k
        self.lr = lr
        self.l2 = l2

        self.w0 = 0.0
        self.w = np.zeros(num_features, dtype=np.float32)
        # Initialize V with small normal random values
        self.V = np.random.normal(0.0, 0.01, size=(num_features, k)).astype(np.float32)

    def _forward(self, X):
        """Compute logits and intermediate representations for sparse/dense 2D array or tuple X.

        X: array of shape (batch_size, num_fields) containing feature indices per sample.
        """
        if isinstance(X, tuple):
            X = X[0]
        # Linear term
        # Sum w across fields for each sample
        linear = self.w0 + np.sum(self.w[X], axis=1)

        # FM interaction term: sum_f V[x_f]
        # E shape: (batch_size, num_fields, k)
        E = self.V[X]
        # S shape: (batch_size, k)
        S = np.sum(E, axis=1)
        # S_sq shape: (batch_size, k)
        S_sq = S ** 2
        # Sq_S shape: (batch_size, k)
        Sq_S = np.sum(E ** 2, axis=1)

        interaction = 0.5 * np.sum(S_sq - Sq_S, axis=1)

        logits = linear + interaction
        return logits, X, E, S

    def predict_proba(self, X):
        logits, _, _, _ = self._forward(X)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))

    def step(self, X, y):
        logits, X_idx, E, S = self._forward(X)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))

        # Binary cross entropy loss
        y = y.astype(np.float32)
        eps = 1e-7
        loss = -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))

        # Gradient w.r.t logits
        batch_size = len(y)
        g = (probs - y) / batch_size  # (batch_size,)

        # Gradients for w0 and w
        dw0 = np.sum(g)
        
        # Accumulate gradients for w
        dw = np.zeros_like(self.w)
        np.add.at(dw, X_idx, g[:, None])

        # Gradient w.r.t embeddings V
        # d / d E_if = g_i * (S_i - E_if)
        dE_fm = g[:, None, None] * (S[:, None, :] - E)  # shape (batch_size, num_fields, k)

        dV = np.zeros_like(self.V)
        np.add.at(dV, X_idx, dE_fm)

        # Apply gradients with SGD + L2 regularization
        self.w0 -= self.lr * dw0
        self.w -= self.lr * (dw + self.l2 * self.w)
        self.V -= self.lr * (dV + self.l2 * self.V)

        return float(loss)


class MultiTaskModel:
    def __init__(self, num_features, k=16, lr=0.01, l2=1e-4):
        self.model_click = FactorizationMachine(num_features, k=k, lr=lr, l2=l2)

    def predict_proba(self, X):
        return self.model_click.predict_proba(X)

    def step(self, X, y):
        return self.model_click.step(X, y)
