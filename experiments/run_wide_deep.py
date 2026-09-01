"""Wide & Deep (Cheng et al. 2016) — a linear "wide" term (one learned
scalar weight per category, summed across fields — equivalent to a
one-hot linear model / FM's own linear term) trained jointly with a
"deep" embedding+MLP tower, logits added at the end."""
import time

import torch.nn as nn

from _common import load_data, summarize_and_save
from _torch_common import train_and_eval


class WideDeep(nn.Module):
    def __init__(self, dim, n_fields, k=32, hidden=(256, 128, 64), dropout=0.2):
        super().__init__()
        self.wide = nn.Embedding(dim, 1)
        nn.init.zeros_(self.wide.weight)
        self.emb = nn.Embedding(dim, k)
        nn.init.normal_(self.emb.weight, 0, 0.01)
        layers, d = [], n_fields * k
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        wide_out = self.wide(x).squeeze(-1).sum(1)          # (B,)
        e = self.emb(x).reshape(x.shape[0], -1)
        deep_out = self.deep(e).squeeze(-1)
        return wide_out + deep_out


def main():
    X_train, y_train, X_valid, y_valid, users_valid, dim = load_data()
    n_fields = X_train.shape[1]
    t0 = time.time()
    primaries, gaucs, ndcgs = train_and_eval(
        lambda: WideDeep(dim, n_fields), X_train, y_train, X_valid, y_valid, users_valid, epochs=6,
    )
    summarize_and_save(
        "Wide & Deep (torch, emb=32, [256,128,64], 6 epochs)",
        primaries, gaucs, ndcgs, time.time() - t0,
        note="best epoch per seed by valid primary (exploratory probe only)",
    )


if __name__ == "__main__":
    main()
