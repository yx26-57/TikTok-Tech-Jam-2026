"""Ensemble ACROSS ARCHITECTURES, not just across seeds.

THE ONE UNTRIED LEVER. Every experiment so far asked "can a different model
or a different feature find more signal?" — and the answer, across 12
architectures and 4 feature families, was consistently no: everything lands
in 0.6018-0.6045. This asks a different question, and it is the only
remaining one that does NOT depend on finding new signal:

    given several models that score the SAME but make DIFFERENT mistakes,
    does averaging them beat any of them individually?

Seed-averaging (already used for the final submission) removes VARIANCE —
the same model's jitter from a different random init. Architecture-averaging
additionally removes CORRELATED ERROR — the systematic mistakes one model's
inductive bias makes and another's does not. The second effect is usually
larger, and it has never been measured on this project's validation split.

WHY IT IS PLAUSIBLE HERE SPECIFICALLY. The candidates are not variations of
one idea. FM's bilinear term, DeepFM's MLP head, and the video-metadata
variant's extra fields fail on different rows for different reasons. When
several near-equal models disagree, the average is usually better than any
of them; when they agree, the average costs nothing.

RANK-AVERAGING, NOT SCORE-AVERAGING. GAUC and nDCG@5 care only about the
ORDER of items within each user, and the models produce differently-scaled
logits — one model's +2.0 is not another's. Averaging raw logits would let
the widest-scaled model dominate. So each model's predictions are converted
to within-user ranks first, then averaged. That is scale-free and is what
the metric actually responds to. Plain probability-averaging is reported
alongside it for comparison.

Run: python3 experiments/run_ensemble.py
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline_manual_best"))
sys.path.insert(0, str(ROOT / "experiments"))

from evaluate import evaluate  # noqa: E402

SEEDS = (0, 1, 2)
BASELINE = 0.60419
MIN_IMPROVEMENT = 0.001


def to_within_user_ranks(users, scores):
    """Convert raw scores to per-user ranks in [0,1].

    Within-user because the metric is within-user: a global rank would let
    heavy-users dominate the averaging. Ties get their average rank."""
    by_user = defaultdict(list)
    for i, u in enumerate(users):
        by_user[u].append(i)
    out = np.zeros(len(scores), dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    for u, idx in by_user.items():
        if len(idx) == 1:
            out[idx[0]] = 0.5
            continue
        sub = s[idx]
        order = np.argsort(np.argsort(sub))          # 0..n-1, ties broken by order
        out[idx] = order / (len(idx) - 1)            # normalise to [0,1]
    return out


def train_one(variant, seed, rows, splits, pos):
    """Train FMDeepFM on one feature variant and return its validation
    predictions (not just its score — the predictions are the point)."""
    from run_feature_variants import build
    from model import FMDeepFM

    enc, dim, n_fields = build(rows, splits, variant, pos)
    Xtr, ytr, _ = enc["train"]
    Xva, yva, uva = enc["valid"]
    m = FMDeepFM(dim, seed=seed, n_fields=n_fields)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, 41):
        order = rng.permutation(len(ytr))
        for b in range(0, len(order), 8192):
            sl = order[b:b + 8192]
            m.step(Xtr[sl], ytr[sl])
        p = evaluate(uva, yva, m.predict(Xva))["primary"]
        if p > best + 1e-5:
            best, best_state, bad = p, m.state(), 0
        else:
            bad += 1
            if bad >= 4:
                break
    m.load_state(best_state)
    return m.predict(Xva), best, (yva, uva)


def main():
    t0 = time.time()
    from run_feature_variants import load_rows, split_rows, session_position

    print("loading ...", flush=True)
    rows = load_rows()
    splits = split_rows(rows)
    pos = session_position(rows)

    # Deliberately DIFFERENT feature sets, not seeds of one model: that is the
    # whole hypothesis. 'baseline' is the validated best; the others each add
    # a distinct signal that individually did not clear the bar.
    # 'ctr' is dropped: at 0.60354 it is the weakest member by a clear margin
    # and a weak member drags a rank-average down. Three genuinely different
    # feature sets is enough to test the hypothesis.
    variants = ["baseline", "videometa", "session"]
    preds, singles, meta = {}, {}, None

    # CHECKPOINT EVERY VARIANT TO DISK.
    # The first attempt at this experiment died ~20 minutes in with three of
    # four variants trained and NOTHING saved, so all of it was lost. On a
    # 2-core box where each variant is ~5 minutes, losing partial work is the
    # expensive failure mode — not the compute itself. Predictions are cached
    # per (variant, seed) and reloaded on a rerun.
    cache = ROOT / "experiments" / ".ensemble_cache"
    cache.mkdir(exist_ok=True)

    for v in variants:
        vp, vs = [], []
        for seed in SEEDS:
            f = cache / f"{v}_seed{seed}.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True)
                vp.append(z["pred"])
                vs.append(float(z["score"]))
                meta = (z["yva"], list(z["uva"]))
                print(f"  {v:10s} seed {seed}: {float(z['score']):.5f} (cached)", flush=True)
                continue
            pr, sc, meta = train_one(v, seed, rows, splits, pos)
            pr = np.asarray(pr, dtype=np.float64)
            np.savez_compressed(f, pred=pr, score=sc,
                                yva=np.asarray(meta[0]), uva=np.asarray(meta[1]))
            vp.append(pr)
            vs.append(sc)
            print(f"  {v:10s} seed {seed}: {sc:.5f}", flush=True)
        preds[v] = vp
        singles[v] = float(np.mean(vs))
        print(f"  {v:10s} 3-seed mean {singles[v]:.5f}", flush=True)

    yva, uva = meta

    def score(p):
        return evaluate(uva, yva, p)["primary"]

    print("\n--- ensembles ---", flush=True)
    results = {}

    # 1. seeds of the baseline only (the already-known lever, as a control)
    seed_only = np.mean(preds["baseline"], axis=0)
    results["seed-ensemble (baseline only)"] = score(seed_only)

    # 2. all architectures x all seeds, rank-averaged
    all_ranks = [to_within_user_ranks(uva, p) for v in variants for p in preds[v]]
    results["rank-avg (all variants x seeds)"] = score(np.mean(all_ranks, axis=0))

    # 3. all architectures x all seeds, raw score average (for comparison)
    all_raw = [p for v in variants for p in preds[v]]
    results["score-avg (all variants x seeds)"] = score(np.mean(all_raw, axis=0))

    # 4. the two strongest variants only — adding weak members can hurt
    strong = ["baseline", "videometa"]  # the two highest-scoring members
    sr = [to_within_user_ranks(uva, p) for v in strong for p in preds[v]]
    results["rank-avg (baseline + videometa)"] = score(np.mean(sr, axis=0))

    print(f"\n{'ensemble':38s} {'primary':>9s} {'vs 0.60419':>11s}  verdict")
    print("-" * 78)
    best_name, best_val = None, -1
    for k, val in results.items():
        d = val - BASELINE
        verdict = ("REAL IMPROVEMENT" if d > MIN_IMPROVEMENT
                   else "REGRESSION" if d < -MIN_IMPROVEMENT else "within noise")
        print(f"{k:38s} {val:9.5f} {d:+11.5f}  {verdict}")
        if val > best_val:
            best_name, best_val = k, val
    print(f"\nbest single model: {max(singles.values()):.5f}"
          f"  ({max(singles, key=singles.get)})")
    print(f"best ensemble:     {best_val:.5f}  ({best_name})")
    print(f"ensemble gain over best single: "
          f"{best_val - max(singles.values()):+.5f}")
    print(f"[{time.time()-t0:.0f}s]")

    import json
    (ROOT / "experiments" / "ensemble_results.json").write_text(
        json.dumps({"singles": singles, "ensembles": results}, indent=2, default=float))


if __name__ == "__main__":
    main()
