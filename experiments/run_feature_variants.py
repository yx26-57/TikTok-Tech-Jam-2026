"""Test the PDF's engineered-feature proposals: popularity/CTR buckets and
session position.

Both are data.py-only changes — no new model, no hand-derived gradients —
so they are the cheapest of the five proposals and they test a distinct
hypothesis from every architecture tried so far: that the missing thing is
INFORMATION, not interaction machinery.

WHY THESE ARE NOT ALREADY ANSWERED BY THE ORGANIZER'S NULL RESULT. The
organizers added 8 more raw CWM feature DOMAINS (identity categoricals) and
got nothing. These are different in kind: they are STATISTICS derived from
the training labels (how often does this video get long-viewed) and from row
order (where in the user's day does this impression sit). The PDF makes this
distinction and it is a fair one.

THE WITHIN-USER CONSTRAINT decides which variants are even worth running.
Scoring ranks impressions WITHIN a user, so a feature constant across one
user's candidate items cannot change that user's ranking at all. That rules
out a user-level CTR feature outright. Video- and author-level CTR DO vary
across a user's impressions, so they can help. Session position varies
within a user by construction.

LEAKAGE GUARD: every statistic is computed from the TRAIN split only and
applied unchanged to valid, exactly as dur_bucket's quantile edges are. A
CTR computed over all splits would leak the validation labels and score
spectacularly for no reason.

Run: python3 experiments/run_feature_variants.py [variant ...]
     variants: baseline ctr session both
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline_manual_best"))

from data import SPLITS, _bucket_edges  # noqa: E402
from evaluate import evaluate  # noqa: E402

DATA_DIR = ROOT / "starter_kit" / "KuaiRand-Pure" / "data"
SEEDS = (0, 1, 2)
BASELINE = 0.60419          # FMDeepFM on the current 5 fields
NOISE = 0.0008              # seed-to-seed std on this benchmark
MIN_IMPROVEMENT = 0.001


# The video-side metadata columns that are SAFE to use.
#
# Safe means two things here. (1) They vary ACROSS the items a user is shown,
# so unlike user-side columns they can actually change a within-user ranking.
# (2) They carry no leakage: they are properties of the video itself, not
# aggregates over the log. That second point rules out
# video_features_statistic_pure.csv entirely — its ~40 engagement counts have
# NO date column, so they are period-wide averages that include the validation
# and test windows. Using them would leak, and would score spectacularly for
# no legitimate reason.
VIDEO_META = ["video_type", "upload_type", "music_type", "tag"]


def load_rows():
    import csv
    import os

    vid2author = {}
    vid2meta = {}
    with open(os.path.join(DATA_DIR, "video_features_basic_pure.csv")) as fh:
        for r in csv.DictReader(fh):
            vid2author[r["video_id"]] = r["author_id"]
            vid2meta[r["video_id"]] = [str(r.get(c) or "UNK") for c in VIDEO_META]
    globals()["VID2META"] = vid2meta
    rows = []
    for f in ("log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"):
        with open(os.path.join(DATA_DIR, f)) as fh:
            for r in csv.DictReader(fh):
                rows.append((int(r["date"]), r["user_id"], r["video_id"],
                             vid2author.get(r["video_id"], "UNK"), r["tab"],
                             float(r["duration_ms"]),
                             1 if r["long_view"] != "0" else 0))
    return rows


def split_rows(rows):
    out = {name: [] for name in SPLITS}
    for i, r in enumerate(rows):
        for name, (lo, hi) in SPLITS.items():
            if lo <= r[0] <= hi:
                out[name].append((i, r))
                break
    return out


def smoothed_ctr(train_pairs, key_idx, prior, alpha=20.0):
    """Bayesian-smoothed long_view rate per key, TRAIN SPLIT ONLY.

    Smoothing matters: a video seen twice with two long_views has an
    unsmoothed CTR of 1.0, which is noise dressed as signal. alpha=20 pulls
    low-count keys toward the global rate."""
    n = defaultdict(int)
    pos = defaultdict(int)
    for _, r in train_pairs:
        n[r[key_idx]] += 1
        pos[r[key_idx]] += r[6]
    return {k: (pos[k] + alpha * prior) / (n[k] + alpha) for k in n}, n


def session_position(rows):
    """Rank of each impression within (user, date), from row order.

    KuaiRand-Pure's log is date-level, not a single continuous scroll, so
    this is 'position within the user's day', which is the closest proxy the
    data supports. Whether that carries the fatigue signal a true session
    would is exactly what this measures."""
    pos = np.zeros(len(rows), dtype=np.int32)
    seen = defaultdict(int)
    for i, r in enumerate(rows):
        key = (r[1], r[0])
        pos[i] = seen[key]
        seen[key] += 1
    return pos


def build(rows, splits, variant, pos):
    tr = [r for _, r in splits["train"]]
    edges = _bucket_edges([x[5] for x in tr])
    prior = float(np.mean([x[6] for x in tr]))

    vid_ctr, vid_n = smoothed_ctr(splits["train"], 2, prior)
    aut_ctr, aut_n = smoothed_ctr(splits["train"], 3, prior)
    ctr_edges = np.quantile(np.array(list(vid_ctr.values())), np.linspace(0, 1, 11)[1:-1])
    pos_edges = np.quantile(pos[[i for i, _ in splits["train"]]].astype(float),
                            np.linspace(0, 1, 11)[1:-1])

    def raw(i, r):
        # 'baseline' = the 5 original fields with nothing added; every other
        # variant appends to this list.
        f = [r[1], r[2], r[3], r[4], str(int(np.searchsorted(edges, r[5])))]
        if variant in ("ctr", "both"):
            f.append("v" + str(int(np.searchsorted(ctr_edges, vid_ctr.get(r[2], prior)))))
            f.append("a" + str(int(np.searchsorted(ctr_edges, aut_ctr.get(r[3], prior)))))
        if variant in ("session", "both"):
            f.append("p" + str(int(np.searchsorted(pos_edges, float(pos[i])))))
        if variant in ("videometa", "all"):
            f.extend(VID2META.get(r[2], ["UNK"] * len(VIDEO_META)))
        if variant == "all":
            f.append("v" + str(int(np.searchsorted(ctr_edges, vid_ctr.get(r[2], prior)))))
            f.append("p" + str(int(np.searchsorted(pos_edges, float(pos[i])))))
        return f

    n_fields = len(raw(*splits["train"][0]))
    vocabs = [dict() for _ in range(n_fields)]
    for i, r in splits["train"]:
        for f, v in enumerate(raw(i, r)):
            if v not in vocabs[f]:
                vocabs[f][v] = len(vocabs[f])
    unk = [len(v) for v in vocabs]
    dims = [len(v) + 1 for v in vocabs]
    offs = np.cumsum([0] + dims[:-1]).astype(np.int32)

    enc = {}
    for name in SPLITS:
        prs = splits[name]
        X = np.empty((len(prs), n_fields), dtype=np.int32)
        y = np.empty(len(prs), dtype=np.float32)
        users = []
        for n, (i, r) in enumerate(prs):
            for f, v in enumerate(raw(i, r)):
                X[n, f] = vocabs[f].get(v, unk[f]) + offs[f]
            y[n] = r[6]
            users.append(r[1])
        enc[name] = (X, y, users)
    return enc, int(sum(dims)), n_fields


def run(variant, rows, splits, pos):
    from model import FMDeepFM

    print(f"\n=== variant: {variant} ===", flush=True)
    t0 = time.time()
    enc, dim, n_fields = build(rows, splits, variant, pos)
    Xtr, ytr, _ = enc["train"]
    Xva, yva, uva = enc["valid"]
    print(f"  fields={n_fields} dim={dim}", flush=True)

    scores = []
    for seed in SEEDS:
        m = FMDeepFM(dim, seed=seed, n_fields=n_fields)
        rng = np.random.default_rng(seed)
        best, bad = -1.0, 0
        for ep in range(1, 41):
            order = rng.permutation(len(ytr))
            for b in range(0, len(order), 8192):
                sl = order[b:b + 8192]
                m.step(Xtr[sl], ytr[sl])
            p = evaluate(uva, yva, m.predict(Xva))["primary"]
            if p > best + 1e-5:
                best, bad = p, 0
            else:
                bad += 1
                if bad >= 4:
                    break
        scores.append(best)
        print(f"  seed {seed}: {best:.5f}", flush=True)

    mean, std = float(np.mean(scores)), float(np.std(scores, ddof=1))
    d = mean - BASELINE
    verdict = ("REAL IMPROVEMENT" if d > MIN_IMPROVEMENT
               else "REGRESSION" if d < -MIN_IMPROVEMENT
               else "within noise")
    print(f"  MEAN {mean:.5f} (std {std:.5f})  vs {BASELINE:.5f} -> {d:+.5f}  [{verdict}]"
          f"  [{time.time()-t0:.0f}s]", flush=True)
    return {"variant": variant, "mean": mean, "std": std, "delta": d,
            "verdict": verdict, "seeds": scores, "n_fields": n_fields}


def main():
    variants = sys.argv[1:] or ["ctr", "session", "both"]
    print("loading ...", flush=True)
    rows = load_rows()
    splits = split_rows(rows)
    pos = session_position(rows)
    print(f"  {len(rows):,} rows; session position max={pos.max()}, "
          f"mean={pos.mean():.1f}, frac with pos>0 = {(pos>0).mean():.1%}", flush=True)

    results = [run(v, rows, splits, pos) for v in variants]
    print("\n" + "=" * 72)
    print(f"{'variant':10s} {'mean':>9s} {'std':>9s} {'vs 0.60419':>11s}  verdict")
    for r in results:
        print(f"{r['variant']:10s} {r['mean']:9.5f} {r['std']:9.5f} "
              f"{r['delta']:+11.5f}  {r['verdict']}")
    import json
    (ROOT / "experiments" / "feature_variant_results.json").write_text(
        json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
