"""Manual (non-agent) diagnostic experiment — NOT part of the autonomous
pipeline, never touched by agent/orchestrator.py. Companion to
lightgbm_check.py: sweeps a broader set of common ML/recsys model
families over the SAME 5 fields (user_id, video_id, author_id, tab,
dur_bucket) to map out what validation score different model classes
can actually reach, in response to "run other models (deep learning,
decision tree, random forest, xgboost, ...) to see what's the best
possible score".

Every model is scored through pipeline/evaluate.py's evaluate() UNMODIFIED
(frozen scoring code) on the official valid split from pipeline/data.py's
load()+encode() — same data, same split, same metric as every other
number in this project, so results are directly comparable to
results/results_table.md.

Feature representation per model family (documented here for honesty,
since it materially affects results):
  - LightGBM / XGBoost: native unordered-categorical splitting on the raw
    per-field codes (no encoding needed) — same approach as
    lightgbm_check.py.
  - Decision Tree / Random Forest: sklearn's trees have no native
    categorical-split support, and raw integer id codes as "ordinal"
    features perform very poorly for high-cardinality id fields (the
    numeric order is meaningless). Standard practice for this case is
    target encoding — replace each category with its (train-only,
    Bayesian-smoothed) mean label rate — so that's what's used here.
  - Logistic Regression: one-hot (sparse) over all 5 fields — this is
    also a meaningful ablation on its own: it's exactly FM's linear term
    with no learned interactions at all.
  - Deep MLP (torch): a single shared embedding table (k=32) indexed by
    the combined per-field codes exactly like the project's own FM/DeepFM
    (nn.Embedding(dim, k)), feeding a wider/deeper MLP with BatchNorm +
    Dropout than the hand-rolled numpy DeepFM, trained with real autograd
    + Adam, best-epoch-by-valid-primary checkpointing (this script is an
    exploratory ceiling probe, not the competition submission pipeline,
    so watching valid during training here is fine — pipeline/train.py's
    "never look at test" rule still holds, and this script never touches
    test).

Run with: python3 experiments/model_zoo_check.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import data as data_mod
from evaluate import evaluate

DATA_DIR = str(Path(__file__).resolve().parent.parent / "starter_kit" / "KuaiRand-Pure" / "data")
SEEDS = (0, 1, 2)
BASELINE_VALID_PRIMARY = 0.60144
DEEPFM_VALID_PRIMARY = 0.60419
ORACLE_VALID_PRIMARY = 0.8484

RESULTS_PATH = Path(__file__).resolve().parent / "model_zoo_results.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def target_encode(X_train_col, y_train, X_valid_col, alpha=20.0):
    """Bayesian-smoothed mean-target encoding, fit on train only.
    enc(cat) = (sum(y | cat) + alpha * global_mean) / (count(cat) + alpha)
    Unseen categories in valid fall back to the global mean."""
    global_mean = float(y_train.mean())
    sums = np.bincount(X_train_col, weights=y_train, minlength=X_train_col.max() + 1)
    counts = np.bincount(X_train_col, minlength=X_train_col.max() + 1)
    enc_table = (sums + alpha * global_mean) / (counts + alpha)

    def apply(col):
        out = np.full(len(col), global_mean, dtype=np.float64)
        valid_mask = col < len(enc_table)
        out[valid_mask] = enc_table[col[valid_mask]]
        return out

    return apply(X_train_col), apply(X_valid_col)


def build_target_encoded(X_train, y_train, X_valid):
    cols_tr, cols_va = [], []
    for i in range(X_train.shape[1]):
        tr, va = target_encode(X_train[:, i], y_train, X_valid[:, i])
        cols_tr.append(tr)
        cols_va.append(va)
    return np.stack(cols_tr, axis=1), np.stack(cols_va, axis=1)


def run_and_score(predict_fn, users_valid, y_valid, seed):
    scores = predict_fn(seed)
    return evaluate(users_valid, y_valid.tolist(), scores.tolist() if hasattr(scores, "tolist") else list(scores))


def summarize(name, primaries, gaucs, ndcgs, elapsed, note=""):
    mean = float(np.mean(primaries))
    std = float(np.std(primaries))
    delta = mean - BASELINE_VALID_PRIMARY
    frac = delta / (ORACLE_VALID_PRIMARY - BASELINE_VALID_PRIMARY)
    log(f"=> {name}: primary={mean:.5f} (std {std:.5f}) GAUC={np.mean(gaucs):.4f} "
        f"nDCG@5={np.mean(ndcgs):.4f}  delta_vs_FM={delta:+.5f} "
        f"({frac*100:+.1f}% of headroom)  [{elapsed:.0f}s]{(' — ' + note) if note else ''}")
    return {
        "model": name, "valid_primary_mean": mean, "valid_primary_std": std,
        "valid_GAUC_mean": float(np.mean(gaucs)), "valid_nDCG5_mean": float(np.mean(ndcgs)),
        "delta_vs_fm_baseline": delta, "frac_of_headroom_pct": frac * 100,
        "elapsed_seconds": elapsed, "seeds": list(SEEDS), "note": note,
    }


def main():
    log("Loading + encoding data...")
    splits = data_mod.load(DATA_DIR)
    enc, dim = data_mod.encode(splits)
    X_train, y_train, _ = enc["train"]
    X_valid, y_valid, users_valid = enc["valid"]
    log(f"train={len(y_train)} valid={len(y_valid)} fields={data_mod.FIELDS} dim={dim}")

    all_results = []

    # ---------------- Logistic Regression (one-hot, linear, no interactions) ----------------
    log("Running Logistic Regression (one-hot, linear-only ablation)...")
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import csr_matrix
    t0 = time.time()

    def onehot(X):
        n, f = X.shape
        rows = np.repeat(np.arange(n), f)
        cols = X.ravel()
        data_ = np.ones(n * f, dtype=np.float32)
        return csr_matrix((data_, (rows, cols)), shape=(n, dim))

    Xtr_oh, Xva_oh = onehot(X_train), onehot(X_valid)
    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        clf = LogisticRegression(max_iter=200, solver="liblinear", C=1.0, random_state=seed)
        clf.fit(Xtr_oh, y_train)
        scores = clf.predict_proba(Xva_oh)[:, 1]
        m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
        primaries.append(m["primary"]); gaucs.append(m["GAUC"]); ndcgs.append(m["nDCG@5"])
    all_results.append(summarize("Logistic Regression (one-hot, linear)", primaries, gaucs, ndcgs,
                                  time.time() - t0, note="no feature interactions — FM's linear term alone"))
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))

    # ---------------- Decision Tree (target-encoded) ----------------
    log("Running Decision Tree (target-encoded)...")
    from sklearn.tree import DecisionTreeClassifier
    t0 = time.time()
    Xtr_te, Xva_te = build_target_encoded(X_train, y_train, X_valid)
    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        clf = DecisionTreeClassifier(max_depth=10, min_samples_leaf=100, random_state=seed)
        clf.fit(Xtr_te, y_train)
        scores = clf.predict_proba(Xva_te)[:, 1]
        m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
        primaries.append(m["primary"]); gaucs.append(m["GAUC"]); ndcgs.append(m["nDCG@5"])
    all_results.append(summarize("Decision Tree (target-encoded, depth=10)", primaries, gaucs, ndcgs,
                                  time.time() - t0))
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))

    # ---------------- Random Forest (target-encoded) ----------------
    log("Running Random Forest (target-encoded)...")
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time()
    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        clf = RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=50,
                                      n_jobs=-1, random_state=seed)
        clf.fit(Xtr_te, y_train)
        scores = clf.predict_proba(Xva_te)[:, 1]
        m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
        primaries.append(m["primary"]); gaucs.append(m["GAUC"]); ndcgs.append(m["nDCG@5"])
    all_results.append(summarize("Random Forest (target-encoded, 200 trees)", primaries, gaucs, ndcgs,
                                  time.time() - t0))
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))

    # ---------------- XGBoost (native categorical) ----------------
    log("Running XGBoost (native categorical)...")
    import xgboost as xgb
    t0 = time.time()
    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_types=["c"] * X_train.shape[1],
                              enable_categorical=True)
        dvalid = xgb.DMatrix(X_valid, feature_types=["c"] * X_valid.shape[1], enable_categorical=True)
        params = dict(objective="binary:logistic", eval_metric="logloss", max_depth=8,
                      eta=0.05, subsample=0.9, colsample_bytree=0.9, seed=seed,
                      tree_method="hist")
        booster = xgb.train(params, dtrain, num_boost_round=300)
        scores = booster.predict(dvalid)
        m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
        primaries.append(m["primary"]); gaucs.append(m["GAUC"]); ndcgs.append(m["nDCG@5"])
    all_results.append(summarize("XGBoost (native categorical, 300 trees)", primaries, gaucs, ndcgs,
                                  time.time() - t0))
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))

    # ---------------- Deep MLP (torch, embeddings + wide/deep net) ----------------
    log("Running Deep MLP (torch, embeddings + BatchNorm/Dropout MLP)...")
    import torch
    import torch.nn as nn

    class EmbedMLP(nn.Module):
        def __init__(self, dim, n_fields, k=32, hidden=(256, 128, 64), dropout=0.2):
            super().__init__()
            self.emb = nn.Embedding(dim, k)
            nn.init.normal_(self.emb.weight, 0, 0.01)
            layers, in_dim = [], n_fields * k
            for h in hidden:
                layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
                in_dim = h
            layers += [nn.Linear(in_dim, 1)]
            self.mlp = nn.Sequential(*layers)

        def forward(self, x):
            e = self.emb(x)                       # (B, F, k)
            return self.mlp(e.reshape(e.shape[0], -1)).squeeze(-1)

    t0 = time.time()
    device = "cpu"
    Xtr_t = torch.from_numpy(X_train.astype(np.int64))
    ytr_t = torch.from_numpy(y_train.astype(np.float32))
    Xva_t = torch.from_numpy(X_valid.astype(np.int64))
    n_fields = X_train.shape[1]
    EPOCHS, BATCH = 6, 4096

    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = EmbedMLP(dim, n_fields).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
        lossfn = nn.BCEWithLogitsLoss()
        n = len(ytr_t)
        best_primary, best_scores = -1.0, None
        rng = np.random.default_rng(seed)
        for epoch in range(EPOCHS):
            model.train()
            perm = rng.permutation(n)
            for i in range(0, n, BATCH):
                idx = perm[i:i + BATCH]
                xb, yb = Xtr_t[idx].to(device), ytr_t[idx].to(device)
                opt.zero_grad()
                loss = lossfn(model(xb), yb)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_logits = []
                for i in range(0, len(Xva_t), 200_000):
                    val_logits.append(model(Xva_t[i:i + 200_000].to(device)))
                scores = torch.cat(val_logits).numpy()
            m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
            log(f"    seed {seed} epoch {epoch}: valid primary={m['primary']:.5f}")
            if m["primary"] > best_primary:
                best_primary, best_scores = m["primary"], (m["GAUC"], m["nDCG@5"], m["primary"])
        primaries.append(best_scores[2]); gaucs.append(best_scores[0]); ndcgs.append(best_scores[1])
    all_results.append(summarize(f"Deep MLP (torch, emb=32, {EPOCHS} epochs, best-epoch)", primaries, gaucs, ndcgs,
                                  time.time() - t0, note="best epoch per seed by valid primary (exploratory probe only)"))
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))

    # ---------------- Final table ----------------
    log("\n=== SUMMARY (valid primary, 3-seed mean) ===")
    log(f"{'model':45s} {'primary':>9s} {'std':>8s} {'delta':>9s} {'%headroom':>10s}")
    log(f"{'random (published)':45s} {0.4834:>9.5f}")
    log(f"{'FM baseline (published/repro)':45s} {BASELINE_VALID_PRIMARY:>9.5f}")
    for r in all_results:
        log(f"{r['model']:45s} {r['valid_primary_mean']:>9.5f} {r['valid_primary_std']:>8.5f} "
            f"{r['delta_vs_fm_baseline']:>+9.5f} {r['frac_of_headroom_pct']:>+9.1f}%")
    log(f"{'FMDeepFM (this project, hand-rolled numpy)':45s} {DEEPFM_VALID_PRIMARY:>9.5f}")
    log(f"{'oracle ceiling (published)':45s} {ORACLE_VALID_PRIMARY:>9.5f}")

    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))
    log(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
