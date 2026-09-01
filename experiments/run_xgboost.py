"""Isolated-process rerun of the XGBoost check (the combined-process sweep
was OOM-killed partway through this model — see _common.py docstring)."""
import time
import xgboost as xgb
from _common import load_data, evaluate, summarize_and_save, SEEDS


def main():
    X_train, y_train, X_valid, y_valid, users_valid, dim = load_data()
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
        del dtrain, dvalid, booster
    summarize_and_save("XGBoost (native categorical, 300 trees)", primaries, gaucs, ndcgs, time.time() - t0)


if __name__ == "__main__":
    main()
