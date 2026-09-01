"""Does CAUSAL user-author interaction history improve the score?

THE QUESTION. Twelve models across six frameworks all land in
0.5918-0.6042, and four structurally different architectures cluster at
0.6041-0.6042. Every one of them re-models INTERACTIONS among the same
five fields. This experiment tests the other hypothesis: that the ceiling
is an INFORMATION limit, and the way past it is to feed the model
something it currently cannot see.

WHAT IS CURRENTLY UNUSED. pipeline/data.py reads each row's `date` and
uses it only to split train/valid/test — it is never a feature, and no
model in this project has ever seen a user's own interaction history.
That is the one substantial signal in this dataset nobody has touched.

WHY USER x AUTHOR SPECIFICALLY. The metric ranks impressions WITHIN each
user, so any feature that is constant across a user's candidate items
cannot change that user's ranking at all — it shifts every score by the
same amount and the ordering is untouched. That rules out the obvious
"user's overall long_view rate". What CAN help is a feature that varies
across the items being ranked for one user: how often this user has
engaged with THIS candidate's author before. That is the DIN-style
signal, reduced to something testable in one file.

CAUSALITY IS THE WHOLE GAME. An earlier attempt at history in this
project (runs/agent_run_01 iteration 6) was noise-level AND had a known
leakage bug: a training row's own item could appear in its own history.
So here, a row dated d only ever sees rows strictly EARLIER than d. The
guard is asserted in verify_causality() below, not just intended — a
leaked version of this feature would score spectacularly and mean
nothing.

Run: python3 experiments/run_user_author_history.py
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline_manual_best"))  # stable copy; the live
# pipeline/ may be mid-edit by a running agent, and this experiment must not
# depend on (or disturb) whatever state that is in.

from data import SPLITS, _bucket_edges  # noqa: E402
from evaluate import evaluate  # noqa: E402

DATA_DIR = ROOT / "starter_kit" / "KuaiRand-Pure" / "data"
SEEDS = (0, 1, 2)
BASELINE = 0.60419  # FMDeepFM, the current validated best


def load_rows():
    """Same as pipeline/data.py's load(), but KEEPS the date."""
    import csv
    import os

    vid2author = {}
    with open(os.path.join(DATA_DIR, "video_features_basic_pure.csv")) as fh:
        for r in csv.DictReader(fh):
            vid2author[r["video_id"]] = r["author_id"]

    rows = []
    for f in ("log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"):
        with open(os.path.join(DATA_DIR, f)) as fh:
            for r in csv.DictReader(fh):
                rows.append((int(r["date"]), r["user_id"], r["video_id"],
                             vid2author.get(r["video_id"], "UNK"), r["tab"],
                             float(r["duration_ms"]),
                             1 if r["long_view"] != "0" else 0))
    rows.sort(key=lambda x: x[0])          # chronological
    return rows


def causal_user_author_history(rows):
    """For every row, how many times this user saw this author BEFORE today,
    and how many of those were long_views.

    Strictly earlier: all rows sharing a date are processed as one block and
    only counts accumulated from STRICTLY smaller dates are visible to them.
    Same-day rows cannot see each other, which is the conservative choice —
    at prediction time you would not have today's outcomes."""
    n_prior = np.zeros(len(rows), dtype=np.int32)
    n_prior_pos = np.zeros(len(rows), dtype=np.int32)
    seen = defaultdict(int)       # (user, author) -> impressions so far
    seen_pos = defaultdict(int)   # (user, author) -> long_views so far

    i = 0
    while i < len(rows):
        j = i
        d = rows[i][0]
        while j < len(rows) and rows[j][0] == d:      # one whole day
            j += 1
        for k in range(i, j):                          # read today's rows...
            key = (rows[k][1], rows[k][3])
            n_prior[k] = seen[key]
            n_prior_pos[k] = seen_pos[key]
        for k in range(i, j):                          # ...then commit them
            key = (rows[k][1], rows[k][3])
            seen[key] += 1
            seen_pos[key] += rows[k][6]
        i = j
    return n_prior, n_prior_pos


def verify_causality(rows, n_prior):
    """A leaked history feature scores brilliantly and means nothing, so
    prove the guard holds rather than trusting it."""
    first_day = rows[0][0]
    firsts = [i for i, r in enumerate(rows) if r[0] == first_day]
    assert all(n_prior[i] == 0 for i in firsts), \
        "rows on the first day must have zero history"
    # A (user, author) pair's count must never exceed the number of that
    # pair's strictly-earlier rows.
    counts = defaultdict(list)
    for i, r in enumerate(rows):
        counts[(r[1], r[3])].append((r[0], n_prior[i]))
    checked = 0
    for key, vals in counts.items():
        if len(vals) < 2:
            continue
        vals.sort()
        for pos, (d, c) in enumerate(vals):
            earlier = sum(1 for dd, _ in vals if dd < d)
            assert c == earlier, f"leak at {key}: saw {c}, only {earlier} strictly earlier"
        checked += 1
        if checked > 4000:
            break
    print(f"  causality verified on {checked} user-author pairs", flush=True)


def build(rows, n_prior, n_prior_pos):
    """Encode the original 5 fields plus 2 new history fields."""
    out = {name: [] for name in SPLITS}
    idx = {name: [] for name in SPLITS}
    for i, r in enumerate(rows):
        for name, (lo, hi) in SPLITS.items():
            if lo <= r[0] <= hi:
                out[name].append(r)
                idx[name].append(i)
                break

    tr = out["train"]
    edges = _bucket_edges([x[5] for x in tr])

    def bucket_count(c):
        # coarse buckets: the exact count matters far less than "never seen /
        # seen once / seen a few / seen many", and fine buckets would just
        # create sparse categories that cannot be learned.
        if c == 0: return "0"
        if c == 1: return "1"
        if c <= 3: return "2-3"
        if c <= 9: return "4-9"
        return "10+"

    def raw(r, i):
        return [r[1], r[2], r[3], r[4],
                str(int(np.searchsorted(edges, r[5]))),
                bucket_count(n_prior[i]),
                bucket_count(n_prior_pos[i])]

    n_fields = 7
    vocabs = [dict() for _ in range(n_fields)]
    for r, i in zip(out["train"], idx["train"]):
        for f, v in enumerate(raw(r, i)):
            if v not in vocabs[f]:
                vocabs[f][v] = len(vocabs[f])
    unk = [len(v) for v in vocabs]
    dims = [len(v) + 1 for v in vocabs]
    offs = np.cumsum([0] + dims[:-1]).astype(np.int32)

    enc = {}
    for name in SPLITS:
        rws, ids = out[name], idx[name]
        X = np.empty((len(rws), n_fields), dtype=np.int32)
        y = np.empty(len(rws), dtype=np.float32)
        users = []
        for n, (r, i) in enumerate(zip(rws, ids)):
            for f, v in enumerate(raw(r, i)):
                X[n, f] = vocabs[f].get(v, unk[f]) + offs[f]
            y[n] = r[6]
            users.append(r[1])
        enc[name] = (X, y, users)
    return enc, int(sum(dims)), n_fields


def main():
    t0 = time.time()
    print("loading rows (keeping dates) ...", flush=True)
    rows = load_rows()
    print(f"  {len(rows):,} rows, dates {rows[0][0]}..{rows[-1][0]}", flush=True)

    print("building causal user-author history ...", flush=True)
    n_prior, n_prior_pos = causal_user_author_history(rows)
    verify_causality(rows, n_prior)
    nz = (n_prior > 0).mean()
    print(f"  rows with any prior user-author history: {nz:.1%}", flush=True)
    print(f"  mean prior impressions: {n_prior.mean():.2f}, "
          f"mean prior long_views: {n_prior_pos.mean():.2f}", flush=True)

    enc, dim, n_fields = build(rows, n_prior, n_prior_pos)
    Xtr, ytr, _ = enc["train"]
    Xva, yva, uva = enc["valid"]
    print(f"  train={len(ytr):,} valid={len(yva):,} dim={dim} fields={n_fields}", flush=True)

    from model import FMDeepFM  # the validated best architecture

    primaries = []
    for seed in SEEDS:
        m = FMDeepFM(dim, seed=seed, n_fields=n_fields)
        rng = np.random.default_rng(seed)
        best, best_state, bad = -1.0, None, 0
        for ep in range(1, 41):
            order = rng.permutation(len(ytr))
            for b in range(0, len(order), 8192):
                sl = order[b:b + 8192]
                m.step(Xtr[sl], ytr[sl])
            va = evaluate(uva, yva, m.predict(Xva))
            if va["primary"] > best + 1e-5:
                best, best_state, bad = va["primary"], m.state(), 0
            else:
                bad += 1
                if bad >= 4:
                    break
        primaries.append(best)
        print(f"  seed {seed}: valid primary = {best:.5f}", flush=True)

    mean = float(np.mean(primaries))
    std = float(np.std(primaries, ddof=1))
    print()
    print(f"RESULT  mean {mean:.5f} (std {std:.5f}) over seeds {SEEDS}")
    print(f"        vs FMDeepFM baseline {BASELINE:.5f} -> delta {mean - BASELINE:+.5f}")
    verdict = ("REAL IMPROVEMENT" if mean - BASELINE > 0.001
               else "within noise — no real effect" if mean - BASELINE > -0.001
               else "REGRESSION")
    print(f"        verdict: {verdict}")
    print(f"        [{time.time() - t0:.0f}s total]")


if __name__ == "__main__":
    main()
