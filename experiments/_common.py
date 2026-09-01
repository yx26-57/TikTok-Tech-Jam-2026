"""Shared helpers for the experiments/ diagnostic scripts. Each run_*.py
script is invoked as its OWN subprocess (see run_all.py) specifically so
memory from one model (e.g. a 200-tree Random Forest) is fully released
by the OS before the next model starts — the first combined-process
attempt at this sweep (model_zoo_check.py) was OOM-killed by the
container's cgroup mid-run once several models' intermediate arrays had
accumulated in one long-lived process. Splitting into isolated
subprocesses trades ~13s of repeated data loading per model for reliably
not crashing.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import data as data_mod          # noqa: E402
from evaluate import evaluate    # noqa: E402

DATA_DIR = str(ROOT / "starter_kit" / "KuaiRand-Pure" / "data")
SEEDS = (0, 1, 2)
BASELINE_VALID_PRIMARY = 0.60144
DEEPFM_VALID_PRIMARY = 0.60419
ORACLE_VALID_PRIMARY = 0.8484
RESULTS_PATH = Path(__file__).resolve().parent / "model_zoo_results.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data():
    log("Loading + encoding data...")
    splits = data_mod.load(DATA_DIR)
    enc, dim = data_mod.encode(splits)
    X_train, y_train, _ = enc["train"]
    X_valid, y_valid, users_valid = enc["valid"]
    log(f"train={len(y_train)} valid={len(y_valid)} fields={data_mod.FIELDS} dim={dim}")
    return X_train, y_train, X_valid, y_valid, users_valid, dim


def target_encode(X_train_col, y_train, X_valid_col, alpha=20.0):
    global_mean = float(y_train.mean())
    sums = np.bincount(X_train_col, weights=y_train, minlength=X_train_col.max() + 1)
    counts = np.bincount(X_train_col, minlength=X_train_col.max() + 1)
    enc_table = (sums + alpha * global_mean) / (counts + alpha)

    def apply(col):
        out = np.full(len(col), global_mean, dtype=np.float64)
        mask = col < len(enc_table)
        out[mask] = enc_table[col[mask]]
        return out

    return apply(X_train_col), apply(X_valid_col)


def build_target_encoded(X_train, y_train, X_valid):
    cols_tr, cols_va = [], []
    for i in range(X_train.shape[1]):
        tr, va = target_encode(X_train[:, i], y_train, X_valid[:, i])
        cols_tr.append(tr)
        cols_va.append(va)
    return np.stack(cols_tr, axis=1), np.stack(cols_va, axis=1)


def summarize_and_save(name, primaries, gaucs, ndcgs, elapsed, note=""):
    mean = float(np.mean(primaries))
    std = float(np.std(primaries))
    delta = mean - BASELINE_VALID_PRIMARY
    frac = delta / (ORACLE_VALID_PRIMARY - BASELINE_VALID_PRIMARY)
    log(f"=> {name}: primary={mean:.5f} (std {std:.5f}) GAUC={np.mean(gaucs):.4f} "
        f"nDCG@5={np.mean(ndcgs):.4f}  delta_vs_FM={delta:+.5f} "
        f"({frac*100:+.1f}% of headroom)  [{elapsed:.0f}s]{(' — ' + note) if note else ''}")
    result = {
        "model": name, "valid_primary_mean": mean, "valid_primary_std": std,
        "valid_GAUC_mean": float(np.mean(gaucs)), "valid_nDCG5_mean": float(np.mean(ndcgs)),
        "delta_vs_fm_baseline": delta, "frac_of_headroom_pct": frac * 100,
        "elapsed_seconds": elapsed, "seeds": list(SEEDS), "note": note,
    }
    existing = []
    if RESULTS_PATH.exists():
        try:
            existing = json.loads(RESULTS_PATH.read_text())
        except Exception:
            existing = []
    existing = [r for r in existing if r["model"] != name]  # replace if re-run
    existing.append(result)
    RESULTS_PATH.write_text(json.dumps(existing, indent=2))
    return result
