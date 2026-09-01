"""Deep & Cross Network (Wang et al. 2017) — vector-form cross layers
(x_{l+1} = x_0 * (x_l . w_l) + b_l + x_l) run in parallel with a deep MLP,
concatenated before the output layer. This is the "most-recommended
untried direction" flagged in agent/prompts.py's history (explicit
bounded-degree feature crosses instead of hoping a plain MLP's ReLU
layers find them implicitly) — tried here by hand as part of mapping out
what different architectures can reach."""
import time

import torch
import torch.nn as nn

from _common import load_data, summarize_and_save
from _torch_common import train_and_eval


class DCN(nn.Module):
    def __init__(self, dim, n_fields, k=32, cross_layers=3, hidden=(128, 64), dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(dim, k)
        nn.init.normal_(self.emb.weight, 0, 0.01)
        in_dim = n_fields * k
        self.cross_w = nn.ParameterList([nn.Parameter(torch.randn(in_dim) * 0.01) for _ in range(cross_layers)])
        self.cross_b = nn.ParameterList([nn.Parameter(torch.zeros(in_dim)) for _ in range(cross_layers)])
        deep_layers, d = [], in_dim
        for h in hidden:
            deep_layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.deep = nn.Sequential(*deep_layers)
        self.out = nn.Linear(in_dim + hidden[-1], 1)

    def forward(self, x):
        e = self.emb(x).reshape(x.shape[0], -1)   # (B, in_dim)
        x0 = e
        xl = e
        for w, b in zip(self.cross_w, self.cross_b):
            xw = (xl * w).sum(1, keepdim=True)     # (B,1)  = x_l^T w_l
            xl = x0 * xw + b + xl
        deep_out = self.deep(e)
        combined = torch.cat([xl, deep_out], dim=1)
        return self.out(combined).squeeze(-1)


def main():
    X_train, y_train, X_valid, y_valid, users_valid, dim = load_data()
    n_fields = X_train.shape[1]
    t0 = time.time()
    primaries, gaucs, ndcgs = train_and_eval(
        lambda: DCN(dim, n_fields), X_train, y_train, X_valid, y_valid, users_valid, epochs=6,
    )
    summarize_and_save(
        "Deep & Cross Network (torch, emb=32, 3 cross layers + [128,64] deep, 6 epochs)",
        primaries, gaucs, ndcgs, time.time() - t0,
        note="best epoch per seed by valid primary (exploratory probe only)",
    )


if __name__ == "__main__":
    main()
