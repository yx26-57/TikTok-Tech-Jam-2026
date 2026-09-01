"""Model definitions.

FM is the official baseline model (copied verbatim from the starter kit).
FMDeepFM adds a non-linear deep MLP interaction head over concatenated embeddings.
FMXDeepFM adds explicit pairwise dot-product interaction features into the deep MLP head.
FMDCN adds a DCN-v2 vector-level cross network running in parallel with the deep MLP head.
FMDLRM implements Meta's DLRM with explicit pairwise dot-product interaction layer feeding a top MLP.
FMFiBiNet implements FiBiNET with SENET dynamic field reweighting and bilinear pairwise feature interactions.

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
    def __init__(self, dim, num_fields=5, k=16, hidden_dims=(64, 32), dropout=0.1):
        super().__init__()
        self.num_fields = num_fields
        self.k = k
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        in_dim = num_fields * k
        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x)  # (B, F, k)
        sum_emb = emb.sum(dim=1)
        sum_sq_emb = (emb ** 2).sum(dim=1)
        sq_sum_emb = sum_emb ** 2
        fm_out = 0.5 * (sq_sum_emb - sum_sq_emb).sum(dim=1)

        deep_in = emb.view(x.size(0), -1)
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


class ExplicitCrossDeepFMModule(nn.Module):
    def __init__(self, dim, num_fields=5, k=16, hidden_dims=(64, 32), dropout=0.1):
        super().__init__()
        self.num_fields = num_fields
        self.k = k
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        num_pairs = (num_fields * (num_fields - 1)) // 2
        in_dim = num_fields * k + num_pairs

        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

        r, c = torch.triu_indices(num_fields, num_fields, offset=1)
        self.register_buffer("row_idx", r)
        self.register_buffer("col_idx", c)

    def forward(self, x):
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x)  # (B, F, k)
        sum_emb = emb.sum(dim=1)
        sum_sq_emb = (emb ** 2).sum(dim=1)
        sq_sum_emb = sum_emb ** 2
        fm_out = 0.5 * (sq_sum_emb - sum_sq_emb).sum(dim=1)

        v_i = emb[:, self.row_idx, :]
        v_j = emb[:, self.col_idx, :]
        pairwise_dots = (v_i * v_j).sum(dim=-1)

        deep_in = torch.cat([emb.view(x.size(0), -1), pairwise_dots], dim=-1)
        deep_out = self.deep(deep_in).squeeze(-1)

        return linear_out + fm_out + deep_out


class FMXDeepFM:
    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = ExplicitCrossDeepFMModule(dim, num_fields=5, k=k)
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


class CrossNetworkV2(nn.Module):
    def __init__(self, in_dim, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([nn.Linear(in_dim, in_dim, bias=True) for _ in range(num_layers)])

    def forward(self, x0):
        xl = x0
        for layer in self.layers:
            xl = x0 * layer(xl) + xl
        return xl


class DCNv2Module(nn.Module):
    def __init__(self, dim, num_fields=5, k=16, cross_layers=2, hidden_dims=(64, 32), dropout=0.1):
        super().__init__()
        self.num_fields = num_fields
        self.k = k
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        in_dim = num_fields * k
        self.cross_net = CrossNetworkV2(in_dim, num_layers=cross_layers)

        deep_layers = []
        curr_dim = in_dim
        for h in hidden_dims:
            deep_layers.append(nn.Linear(curr_dim, h))
            deep_layers.append(nn.ReLU())
            if dropout > 0:
                deep_layers.append(nn.Dropout(dropout))
            curr_dim = h
        self.deep_net = nn.Sequential(*deep_layers)

        self.head = nn.Linear(in_dim + curr_dim, 1)

    def forward(self, x):
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x)  # (B, F, k)
        x0 = emb.view(x.size(0), -1)

        cross_out = self.cross_net(x0)
        deep_out = self.deep_net(x0)

        out = self.head(torch.cat([cross_out, deep_out], dim=-1)).squeeze(-1)
        return linear_out + out


class FMDCN:
    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = DCNv2Module(dim, num_fields=5, k=k)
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


class DLRMModule(nn.Module):
    def __init__(self, dim, num_fields=5, k=16, hidden_dims=(64, 32), dropout=0.1):
        super().__init__()
        self.num_fields = num_fields
        self.k = k
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        num_pairs = (num_fields * (num_fields - 1)) // 2
        in_dim = num_fields * k + num_pairs

        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.top_mlp = nn.Sequential(*layers)

        r, c = torch.triu_indices(num_fields, num_fields, offset=1)
        self.register_buffer("row_idx", r)
        self.register_buffer("col_idx", c)

    def forward(self, x):
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x)  # (B, F, k)

        v_i = emb[:, self.row_idx, :]
        v_j = emb[:, self.col_idx, :]
        pairwise_dots = (v_i * v_j).sum(dim=-1)  # (B, num_pairs)

        deep_in = torch.cat([emb.view(x.size(0), -1), pairwise_dots], dim=-1)
        top_out = self.top_mlp(deep_in).squeeze(-1)

        return linear_out + top_out


class FMDLRM:
    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = DLRMModule(dim, num_fields=5, k=k)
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


class FiBiNetModule(nn.Module):
    def __init__(self, dim, num_fields=5, k=16, hidden_dims=(64, 32), dropout=0.1, reduction_ratio=2):
        super().__init__()
        self.num_fields = num_fields
        self.k = k
        self.w_0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.v = nn.Embedding(dim, k)

        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)

        # SENET Squeeze-and-Excitation Layer
        reduced_dim = max(1, num_fields // reduction_ratio)
        self.senet_mlp = nn.Sequential(
            nn.Linear(num_fields, reduced_dim),
            nn.ReLU(),
            nn.Linear(reduced_dim, num_fields),
            nn.Sigmoid()
        )

        num_pairs = (num_fields * (num_fields - 1)) // 2
        # Bilinear interaction matrices for each field pair
        self.W_bilinear = nn.Parameter(torch.empty(num_pairs, k, k))
        nn.init.normal_(self.W_bilinear, std=0.01)

        in_dim = num_fields * k + num_pairs

        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.top_mlp = nn.Sequential(*layers)

        r, c = torch.triu_indices(num_fields, num_fields, offset=1)
        self.register_buffer("row_idx", r)
        self.register_buffer("col_idx", c)

    def forward(self, x):
        linear_out = self.w_0 + self.w(x).squeeze(-1).sum(dim=1)
        emb = self.v(x)  # (B, F, k)

        # SENET field reweighting
        squeeze = emb.mean(dim=-1)  # (B, F)
        excitation = self.senet_mlp(squeeze)  # (B, F)
        emb_senet = emb * excitation.unsqueeze(-1)  # (B, F, k)

        # Pairwise bilinear interactions on SENET embeddings
        v_i = emb_senet[:, self.row_idx, :]  # (B, num_pairs, k)
        v_j = emb_senet[:, self.col_idx, :]  # (B, num_pairs, k)

        # v_i W_ij v_j^T
        v_i_W = torch.matmul(v_i.unsqueeze(2), self.W_bilinear).squeeze(2)  # (B, num_pairs, k)
        pairwise_bilinear = (v_i_W * v_j).sum(dim=-1)  # (B, num_pairs)

        deep_in = torch.cat([emb_senet.reshape(x.size(0), -1), pairwise_bilinear], dim=-1)
        top_out = self.top_mlp(deep_in).squeeze(-1)

        return linear_out + top_out


class FMFiBiNet:
    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = FiBiNetModule(dim, num_fields=5, k=k)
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
    "fm_xdeep": FMXDeepFM,
    "fm_dcn": FMDCN,
    "fm_dlrm": FMDLRM,
    "fm_fibinet": FMFiBiNet,
}
