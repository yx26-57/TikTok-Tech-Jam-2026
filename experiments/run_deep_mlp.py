"""Plain embedding + MLP deep learning baseline (torch). See
_torch_common.py and _common.py module docstrings for conventions."""
import time

import torch.nn as nn

from _common import load_data, summarize_and_save
from _torch_common import train_and_eval


class EmbedMLP(nn.Module):
    def __init__(self, dim, n_fields, k=32, hidden=(256, 128, 64), dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(dim, k)
        nn.init.normal_(self.emb.weight, 0, 0.01)
        layers, d = [], n_fields * k
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        e = self.emb(x).reshape(x.shape[0], -1)
        return self.mlp(e).squeeze(-1)


def main():
    X_train, y_train, X_valid, y_valid, users_valid, dim = load_data()
    n_fields = X_train.shape[1]
    t0 = time.time()
    primaries, gaucs, ndcgs = train_and_eval(
        lambda: EmbedMLP(dim, n_fields), X_train, y_train, X_valid, y_valid, users_valid, epochs=6,
    )
    summarize_and_save(
        "Deep MLP (torch, emb=32, [256,128,64], 6 epochs, best-epoch)",
        primaries, gaucs, ndcgs, time.time() - t0,
        note="best epoch per seed by valid primary (exploratory probe only)",
    )


if __name__ == "__main__":
    main()
