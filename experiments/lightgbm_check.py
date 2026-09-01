"""Manual (non-agent) diagnostic experiment — NOT part of the autonomous
pipeline, never touched by agent/orchestrator.py.

Question being checked: is a +0.10 validation-primary improvement over the
FM baseline (0.6014) remotely plausible? The published oracle ceiling for
this benchmark is 0.8484 valid primary, so +0.10 would mean capturing
~40% of the ENTIRE remaining headroom to a perfect model — about 35-40x
bigger than the best real, validated improvement found so far (DeepFM
head, +0.0028). That's a huge ask for an architecture change alone, so
this script tests it empirically with a structurally different model
class (gradient-boosted trees over the same 5 categorical fields) rather
than just arguing it from the ceiling math.

pipeline/evaluate.py is imported and called UNMODIFIED (frozen scoring
code, per the harness's own rule) — this script only builds features and
predictions, same contract every model in this project follows.
"""
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import data as data_mod          # pipeline/data.py — load() + encode(), unmodified
from evaluate import evaluate    # pipeline/evaluate.py — frozen scoring code

DATA_DIR = str(Path(__file__).resolve().parent.parent / "starter_kit" / "KuaiRand-Pure" / "data")
SEEDS = (0, 1, 2)
BASELINE_VALID_PRIMARY = 0.60144   # our 3-seed FM reproduction (results/results_table.md)
ORACLE_VALID_PRIMARY = 0.8484      # organizer-published oracle ceiling


def main():
    print("Loading + encoding data (same pipeline/data.py used by the real harness)...")
    t0 = time.time()
    splits = data_mod.load(DATA_DIR)
    enc, dim = data_mod.encode(splits)
    X_train, y_train, _ = enc["train"]
    X_valid, y_valid, users_valid = enc["valid"]
    print(f"  train rows={len(y_train)}, valid rows={len(y_valid)}, "
          f"fields={data_mod.FIELDS}, encoded dim (combined vocab)={dim}, "
          f"loaded in {time.time()-t0:.1f}s")

    cat_idx = list(range(X_train.shape[1]))  # all 5 fields are categorical
    results = []
    for seed in SEEDS:
        t1 = time.time()
        train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_idx, free_raw_data=False)
        params = dict(
            objective="binary",
            metric="binary_logloss",
            num_leaves=63,
            learning_rate=0.05,
            min_data_in_leaf=50,
            feature_fraction=0.9,
            bagging_fraction=0.9,
            bagging_freq=1,
            seed=seed,
            verbose=-1,
        )
        booster = lgb.train(params, train_set, num_boost_round=300)
        scores = booster.predict(X_valid)
        metrics = evaluate(users_valid, y_valid.tolist(), scores.tolist())
        results.append(metrics["primary"])
        print(f"  seed {seed}: primary={metrics['primary']:.4f} "
              f"GAUC={metrics['GAUC']:.4f} nDCG@5={metrics['nDCG@5']:.4f} "
              f"({time.time()-t1:.1f}s)")

    mean = float(np.mean(results))
    std = float(np.std(results))
    delta_vs_baseline = mean - BASELINE_VALID_PRIMARY
    frac_of_headroom = delta_vs_baseline / (ORACLE_VALID_PRIMARY - BASELINE_VALID_PRIMARY)

    print()
    print(f"LightGBM (GBDT, same 5 fields, native categorical splits):")
    print(f"  mean valid primary = {mean:.5f} (std {std:.5f}) across seeds {SEEDS}")
    print(f"  vs FM baseline ({BASELINE_VALID_PRIMARY:.5f}): delta = {delta_vs_baseline:+.5f}")
    print(f"  that is {frac_of_headroom*100:.1f}% of the total remaining headroom to the "
          f"oracle ceiling ({ORACLE_VALID_PRIMARY})")
    print(f"  a +0.10 target would need delta={0.10:+.5f} "
          f"({0.10/(ORACLE_VALID_PRIMARY-BASELINE_VALID_PRIMARY)*100:.1f}% of headroom)")


if __name__ == "__main__":
    main()
