"""Dataset and validation-split diagnostics — cheap, no training.

WHY THIS EXISTS. Every experiment in this project so far costs ~4 training
runs and answers one question: "did this model score higher?" None of them
answer "WHY does nothing score higher?" This does, for a few seconds of
CPU and no LLM calls at all.

It reports the three things most likely to explain a hard ceiling on a
recommender benchmark:

  1. WHAT KIND OF SPLIT is this? Random, user-holdout and temporal splits
     are different problems, and optimising against the wrong assumption
     wastes the whole search.
  2. COLD START. If validation is full of users/videos the model has never
     seen, then id embeddings — which are the entire mechanism of every
     model tried here — are untrained for those rows and no architecture
     can fix it.
  3. DISTRIBUTION SHIFT between train and validation on the features the
     model actually consumes.

Run: python3 experiments/diagnose_data.py
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline_manual_best"))
sys.path.insert(0, str(ROOT / "experiments"))

from data import SPLITS  # noqa: E402


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    from run_feature_variants import load_rows, split_rows

    rows = load_rows()
    sp = split_rows(rows)
    tr = [r for _, r in sp["train"]]
    va = [r for _, r in sp["valid"]]
    te = [r for _, r in sp["test"]]
    print(f"rows: train={len(tr):,}  valid={len(va):,}  test={len(te):,}\n")

    # ---- 1. what kind of split? ------------------------------------------
    print("=" * 70)
    print("1. WHAT KIND OF SPLIT IS THIS?")
    print("=" * 70)
    for name, rs in (("train", tr), ("valid", va), ("test", te)):
        ds = sorted({r[0] for r in rs})
        print(f"  {name:6s} dates {ds[0]} .. {ds[-1]}  ({len(ds)} days)")
    tru, vau = {r[1] for r in tr}, {r[1] for r in va}
    trv, vav = {r[2] for r in tr}, {r[2] for r in va}
    print(f"\n  users:  train {len(tru):,}  valid {len(vau):,}  "
          f"overlap {len(tru & vau):,} ({pct(len(tru & vau) / len(vau))} of valid users)")
    print(f"  videos: train {len(trv):,}  valid {len(vav):,}  "
          f"overlap {len(trv & vav):,} ({pct(len(trv & vav) / len(vav))} of valid videos)")
    print("\n  => TEMPORAL split (disjoint date ranges, overlapping users/videos).")
    print("     Not a user-holdout and not random. So the model must generalise")
    print("     ACROSS TIME for mostly-known users and items.")

    # ---- 2. cold start ---------------------------------------------------
    print("\n" + "=" * 70)
    print("2. COLD START — can id embeddings even help these rows?")
    print("=" * 70)
    cold_u = sum(1 for r in va if r[1] not in tru)
    cold_v = sum(1 for r in va if r[2] not in trv)
    cold_a = sum(1 for r in va if r[3] not in {x[3] for x in tr})
    cold_any = sum(1 for r in va if r[1] not in tru or r[2] not in trv)
    print(f"  valid rows with an UNSEEN user:   {cold_u:7,}  ({pct(cold_u/len(va))})")
    print(f"  valid rows with an UNSEEN video:  {cold_v:7,}  ({pct(cold_v/len(va))})")
    print(f"  valid rows with an UNSEEN author: {cold_a:7,}  ({pct(cold_a/len(va))})")
    print(f"  valid rows cold on user OR video: {cold_any:7,}  ({pct(cold_any/len(va))})")

    # how well-trained are the embeddings that DO exist?
    vc = Counter(r[2] for r in tr)
    seen_counts = [vc.get(r[2], 0) for r in va]
    q = np.percentile(seen_counts, [10, 25, 50, 75, 90])
    print(f"\n  train impressions per valid row's video: "
          f"p10={q[0]:.0f} p25={q[1]:.0f} median={q[2]:.0f} p75={q[3]:.0f} p90={q[4]:.0f}")
    rare = sum(1 for c in seen_counts if c < 10)
    print(f"  valid rows whose video was seen <10 times in train: "
          f"{rare:,} ({pct(rare/len(va))})")

    # ---- 3. the structural cap on the metric ------------------------------
    print("\n" + "=" * 70)
    print("3. HOW MUCH OF THE METRIC IS EVEN MOVEABLE?")
    print("=" * 70)
    by_user = defaultdict(list)
    for r in va:
        by_user[r[1]].append(r[6])
    allneg = sum(1 for v in by_user.values() if sum(v) == 0)
    allpos = sum(1 for v in by_user.values() if sum(v) == len(v))
    n = len(by_user)
    print(f"  valid users: {n:,}")
    print(f"    all-negative (metric is 0 no matter what): {allneg:,} ({pct(allneg/n)})")
    print(f"    all-positive (metric is 1 no matter what): {allpos:,} ({pct(allpos/n)})")
    print(f"    MIXED — the only users any model can affect: "
          f"{n-allneg-allpos:,} ({pct((n-allneg-allpos)/n)})")
    sizes = [len(v) for v in by_user.values()]
    mixed_sizes = [len(v) for v in by_user.values() if 0 < sum(v) < len(v)]
    print(f"\n  impressions per user: median {int(np.median(sizes))}, "
          f"mean {np.mean(sizes):.1f}")
    print(f"  impressions per MIXED user: median {int(np.median(mixed_sizes))}, "
          f"mean {np.mean(mixed_sizes):.1f}")

    # ---- 4. distribution shift on the model's own fields -----------------
    print("\n" + "=" * 70)
    print("4. DISTRIBUTION SHIFT train -> valid (fields the model consumes)")
    print("=" * 70)
    print(f"  label rate: train {np.mean([r[6] for r in tr]):.4f}  "
          f"valid {np.mean([r[6] for r in va]):.4f}")
    for idx, nm in ((4, "tab"),):
        a = Counter(r[idx] for r in tr)
        b = Counter(r[idx] for r in va)
        ta, tb = sum(a.values()), sum(b.values())
        tv = 0.5 * sum(abs(a.get(k, 0) / ta - b.get(k, 0) / tb)
                       for k in set(a) | set(b))
        print(f"  {nm}: total-variation distance = {tv:.4f}")
    d_tr = np.array([r[5] for r in tr])
    d_va = np.array([r[5] for r in va])
    print(f"  duration_ms: train median {np.median(d_tr):.0f}  "
          f"valid median {np.median(d_va):.0f}")
    # activity per user, train vs valid
    ua_tr = Counter(r[1] for r in tr)
    ua_va = Counter(r[1] for r in va)
    print(f"  impressions/user: train median {np.median(list(ua_tr.values())):.0f}  "
          f"valid median {np.median(list(ua_va.values())):.0f}")


if __name__ == "__main__":
    main()
