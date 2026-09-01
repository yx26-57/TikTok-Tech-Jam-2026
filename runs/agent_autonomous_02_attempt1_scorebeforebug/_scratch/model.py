"""Model definitions.

FM is the official baseline model (copied verbatim from the starter kit).
FMDeepFM adds a non-linear deep MLP interaction head over concatenated embeddings with LayerNorm and SiLU.
FMDCN implements Deep & Cross Network (DCN), combining explicit cross layers with a deep MLP.

Contract: every class registered in MODEL_REGISTRY must implement
    step(X, y) -> float loss           # one gradient step on a batch
    predict(X, bs=200_000) -> ndarray  # scores for a batch of rows
    state() / load_state(state)        # for checkpointing the best epoch
"""
import numpy as np
import torch
import torch.nn as nn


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


class DeepFMModule(nn.Module):
    def __init__(self, dim, num_fields=5, k=16, hidden_dims=(128, 64, 32), dropout=0.1):
        super().__init__()
        self.num_fields = num_fields
        self.k = k
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        in_dim = num_fields * k
        self.emb_norm = nn.LayerNorm(in_dim)

        layers = []
        curr_dim = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, F)
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x)  # (B, F, k)
        sum_emb = emb.sum(dim=1)
        sum_sq_emb = (emb ** 2).sum(dim=1)
        sq_sum_emb = sum_emb ** 2
        fm_out = 0.5 * (sq_sum_emb - sum_sq_emb).sum(dim=1)

        deep_in = emb.view(x.size(0), -1)
        deep_in = self.emb_norm(deep_in)
        deep_out = self.deep(deep_in).squeeze(-1)

        return linear_out + fm_out + deep_out


class FMDeepFM:
    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = DeepFMModule(dim, num_fields=5, k=k)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=l2)
        self.criterion = nn.BCEWithLogitsLoss()

    def step(self, X, y):
        self.net.train()
        X_t = torch.tensor(X, dtype=torch.long)
        y_t = torch.tensor(y, dtype=torch.float32)

        self.optimizer.zero_grad()
        logits = self.net(X_t)
        loss = self.criterion(logits, y_t)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def predict(self, X, bs=200_000):
        self.net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                X_t = torch.tensor(X[i:i + bs], dtype=torch.long)
                logits = self.net(X_t)
                preds.append(logits.cpu().numpy())
        return np.concatenate(preds)

    def state(self):
        return {k: v.cpu().clone() for k, v in self.net.state_dict().items()}

    def load_state(self, state):
        self.net.load_state_dict(state)


class CrossNetwork(nn.Module):
    def __init__(self, in_dim, num_layers=3):
        super().__init__()
        self.num_layers = num_layers
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(in_dim, 1) * 0.01) for _ in range(num_layers)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(in_dim)) for _ in range(num_layers)])

    def forward(self, x0):
        xl = x0
        for i in range(self.num_layers):
            xl_w = torch.matmul(xl, self.weights[i])
            xl = x0 * xl_w + self.biases[i] + xl
        return xl


class DCNModule(nn.Module):
    def __init__(self, dim, num_fields=5, k=16, cross_layers=3, hidden_dims=(64, 32), dropout=0.1):
        super().__init__()
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        in_dim = num_fields * k
        self.cross_net = CrossNetwork(in_dim, num_layers=cross_layers)

        layers = []
        curr_dim = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            curr_dim = h
        self.deep = nn.Sequential(*layers)

        self.out_layer = nn.Linear(in_dim + curr_dim, 1)

    def forward(self, x):
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x).view(x.size(0), -1)

        cross_out = self.cross_net(emb)
        deep_out = self.deep(emb)

        combined = torch.cat([cross_out, deep_out], dim=1)
        out = self.out_layer(combined).squeeze(-1)

        return linear_out + out


class FMDCN:
    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = DCNModule(dim, num_fields=5, k=k)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=l2)
        self.criterion = nn.BCEWithLogitsLoss()

    def step(self, X, y):
        self.net.train()
        X_t = torch.tensor(X, dtype=torch.long)
        y_t = torch.tensor(y, dtype=torch.float32)

        self.optimizer.zero_grad()
        logits = self.net(X_t)
        loss = self.criterion(logits, y_t)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def predict(self, X, bs=200_000):
        self.net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                X_t = torch.tensor(X[i:i + bs], dtype=torch.long)
                logits = self.net(X_t)
                preds.append(logits.cpu().numpy())
        return np.concatenate(preds)

    def state(self):
        return {k: v.cpu().clone() for k, v in self.net.state_dict().items()}

    def load_state(self, state):
        self.net.load_state_dict(state)


MODEL_REGISTRY = {
    "fm": FM,
    "fm_deep": FMDeepFM,
    "fm_dcn": FMDCN,
}
