"""Shared torch training loop for the run_deep_mlp / run_dcn / run_wide_deep
scripts — same embedding table convention as the project's own numpy
FM/FMDeepFM (a single nn.Embedding(dim, k) indexed by the combined
per-field codes from pipeline/data.py's encode()), same best-epoch-by-
valid-primary selection (this is an exploratory ceiling probe, not the
competition submission pipeline — peeking at valid during training is
fine here, and test is never touched)."""
import time

import numpy as np
import torch

from _common import evaluate, SEEDS


def train_and_eval(model_fn, X_train, y_train, X_valid, y_valid, users_valid,
                    epochs=6, batch_size=4096, lr=1e-3, weight_decay=1e-6):
    Xtr_t = torch.from_numpy(X_train.astype(np.int64))
    ytr_t = torch.from_numpy(y_train.astype(np.float32))
    Xva_t = torch.from_numpy(X_valid.astype(np.int64))
    n = len(ytr_t)

    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = model_fn()
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        lossfn = torch.nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(seed)
        best_primary, best = -1.0, None
        for epoch in range(epochs):
            model.train()
            perm = rng.permutation(n)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                xb, yb = Xtr_t[idx], ytr_t[idx]
                opt.zero_grad()
                loss = lossfn(model(xb), yb)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                chunks = [model(Xva_t[i:i + 200_000]) for i in range(0, len(Xva_t), 200_000)]
                scores = torch.cat(chunks).numpy()
            m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
            print(f"    seed {seed} epoch {epoch}: valid primary={m['primary']:.5f}", flush=True)
            if m["primary"] > best_primary:
                best_primary, best = m["primary"], (m["GAUC"], m["nDCG@5"], m["primary"])
        primaries.append(best[2]); gaucs.append(best[0]); ndcgs.append(best[1])
        del model
    return primaries, gaucs, ndcgs
