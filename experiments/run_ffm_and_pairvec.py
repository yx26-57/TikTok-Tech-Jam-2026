"""The two remaining untested PDF proposals, both architectural.

A) FFM — field-aware embeddings. Each feature gets a SEPARATE embedding per
   interacting field, so video_id's vector when meeting user_id differs from
   its vector when meeting author_id. The PDF's point is fair and is NOT
   answered by the organizer's capacity sweep: k=8/16/32 made the shared
   embedding BIGGER, it never split it by interaction partner. Different
   lever, different shape of capacity.

B) PAIRVEC — DeepFM whose MLP is fed FM's full per-field-pair interaction
   VECTOR (10 pairs x k = 160 floats) rather than the raw concatenated
   embeddings. The PDF ranks this #1. It is subtly but genuinely different
   from what this project already tried: fm_xdeep fed the MLP SCALAR dot
   products (one number per pair), and DLRM likewise. Keeping the full
   elementwise product vector hands the MLP strictly more structure.

Both use torch (available, and an experiment is the right place for
autodiff — hand-deriving gradients for these in numpy is exactly the
error-prone step the PDF itself flags). The comparison target is FMDeepFM's
validated 0.60419 on the same 5 fields, same split, same frozen scorer.

Run: python3 experiments/run_ffm_and_pairvec.py [ffm|pairvec ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline_manual_best"))

from data import encode, load  # noqa: E402
from evaluate import evaluate  # noqa: E402

DATA_DIR = ROOT / "starter_kit" / "KuaiRand-Pure" / "data"
SEEDS = (0, 1, 2)
BASELINE = 0.60419
MIN_IMPROVEMENT = 0.001
F = 5  # fields


class FFM(nn.Module):
    """Field-aware FM: V has shape (dim, F, k) — one embedding per
    (feature, target-field) pair. Interaction over the 10 field pairs uses
    each side's embedding SPECIFIC to the other's field."""

    def __init__(self, dim, k=8):     # k smaller than FM's 16: FFM already
        super().__init__()            # holds F x more parameters per feature
        self.w0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.V = nn.Embedding(dim, F * k)
        self.k = k
        nn.init.zeros_(self.w.weight)
        nn.init.normal_(self.V.weight, std=0.01)

    def forward(self, x):                       # x: (B, F)
        lin = self.w0 + self.w(x).squeeze(-1).sum(1)
        V = self.V(x).view(x.size(0), F, F, self.k)   # (B, feat, target_field, k)
        inter = 0.0
        for i in range(F):
            for j in range(i + 1, F):
                # feature i's embedding FOR field j, dotted with
                # feature j's embedding FOR field i — the FFM definition.
                inter = inter + (V[:, i, j, :] * V[:, j, i, :]).sum(1)
        return lin + inter


class PairVecDeep(nn.Module):
    """FM logit + an MLP fed the FULL per-pair interaction vector.

    The distinction from what this project already tested: fm_xdeep and DLRM
    collapsed each pair to a SCALAR dot product before the MLP. Here the MLP
    receives the elementwise product vector for each of the 10 pairs
    (10 x k floats), so it can weight individual latent dimensions of each
    cross rather than only the summed magnitude."""

    def __init__(self, dim, k=16, hidden=(128, 64), dropout=0.1):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(dim, 1)
        self.V = nn.Embedding(dim, k)
        nn.init.zeros_(self.w.weight)
        nn.init.normal_(self.V.weight, std=0.01)
        self.pairs = [(i, j) for i in range(F) for j in range(i + 1, F)]
        layers, d = [], len(self.pairs) * k
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        E = self.V(x)                                    # (B, F, k)
        lin = self.w0 + self.w(x).squeeze(-1).sum(1)
        S = E.sum(1)
        fm = 0.5 * ((S ** 2).sum(1) - (E ** 2).sum((1, 2)))
        pv = torch.cat([E[:, i, :] * E[:, j, :] for i, j in self.pairs], dim=1)
        return lin + fm + self.mlp(pv).squeeze(-1)


def train_eval(make, Xtr, ytr, Xva, yva, uva, seed, epochs=8, bs=4096, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = make()
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-6)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(Xtr.astype(np.int64))
    yt = torch.from_numpy(ytr.astype(np.float32))
    Xv = torch.from_numpy(Xva.astype(np.int64))
    best = -1.0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(yt))
        for b in range(0, len(perm), bs):
            sl = perm[b:b + bs]
            opt.zero_grad()
            lossf(m(Xt[sl]), yt[sl]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pred = torch.cat([m(Xv[i:i + 200_000]) for i in range(0, len(Xv), 200_000)])
        p = evaluate(uva, yva, pred.numpy())["primary"]
        print(f"    seed {seed} ep {ep}: {p:.5f}", flush=True)
        best = max(best, p)
    return best


def main():
    which = sys.argv[1:] or ["pairvec", "ffm"]
    print("loading ...", flush=True)
    enc, dim = encode(load(str(DATA_DIR)))
    Xtr, ytr, _ = enc["train"]
    Xva, yva, uva = enc["valid"]
    print(f"  train={len(ytr):,} valid={len(yva):,} dim={dim}", flush=True)

    makers = {
        "ffm": ("FFM (field-aware, k=8)", lambda: FFM(dim, k=8)),
        "pairvec": ("DeepFM fed the full per-pair interaction VECTOR",
                    lambda: PairVecDeep(dim, k=16)),
    }
    out = []
    for name in which:
        label, make = makers[name]
        print(f"\n=== {name}: {label} ===", flush=True)
        t0 = time.time()
        scores = [train_eval(make, Xtr, ytr, Xva, yva, uva, s) for s in SEEDS]
        mean, std = float(np.mean(scores)), float(np.std(scores, ddof=1))
        d = mean - BASELINE
        verdict = ("REAL IMPROVEMENT" if d > MIN_IMPROVEMENT
                   else "REGRESSION" if d < -MIN_IMPROVEMENT else "within noise")
        print(f"  MEAN {mean:.5f} (std {std:.5f}) vs {BASELINE:.5f} -> {d:+.5f} "
              f"[{verdict}]  [{time.time()-t0:.0f}s]", flush=True)
        out.append({"name": name, "label": label, "mean": mean, "std": std,
                    "delta": d, "verdict": verdict, "seeds": scores})

    print("\n" + "=" * 72)
    for r in out:
        print(f"{r['name']:9s} {r['mean']:9.5f}  {r['delta']:+.5f}  {r['verdict']}")
    import json
    (ROOT / "experiments" / "ffm_pairvec_results.json").write_text(
        json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
