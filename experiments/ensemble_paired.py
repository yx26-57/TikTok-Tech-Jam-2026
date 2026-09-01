"""Paired test on the ensemble result — no training, cache only.

WHY. The rank-average of 3 variants x 3 seeds scored 0.60510 vs the
baseline's 0.60419: +0.00091, which sits just under the MIN_IMPROVEMENT
bar of 0.001 and is therefore "within noise" by the mean rule. But that
rule is the WRONG instrument here. It compares two means each carrying
their own seed jitter. The ensemble and the baseline can instead be built
from THE SAME seeds, which cancels the seed's own effect:

    for each seed s: rank-average the 3 variants trained at seed s,
                     and compare to the baseline trained at seed s.

Three paired differences. If every one is positive, the seed is not what
produced the gain. That is exactly the paired-acceptance rule the agent
itself uses (PAIRED_MIN_IMPROVEMENT=0.0003 + unanimity), applied here.

It also answers a second question the pooled number cannot: is the gain
from averaging ACROSS ARCHITECTURES, or just from averaging 9 models
instead of 3? The per-seed ensemble uses only 3 models, one per variant,
so any gain it shows is architecture diversity alone.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline_manual_best"))
sys.path.insert(0, str(ROOT / "experiments"))
from evaluate import evaluate                       # noqa: E402
from run_ensemble import to_within_user_ranks       # noqa: E402

CACHE = ROOT / "experiments" / ".ensemble_cache"
VARIANTS = ["baseline", "videometa", "session"]
SEEDS = (0, 1, 2)
PAIRED_MIN = 0.0003

P, S = {}, {}
yva = uva = None
for v in VARIANTS:
    for s in SEEDS:
        z = np.load(CACHE / f"{v}_seed{s}.npz", allow_pickle=True)
        P[(v, s)] = np.asarray(z["pred"], dtype=np.float64)
        S[(v, s)] = float(z["score"])
        yva, uva = z["yva"], list(z["uva"])

print(f"{'seed':>5s} {'baseline':>9s} {'ens(3 arch)':>12s} {'paired delta':>13s}")
print("-" * 44)
diffs = []
for s in SEEDS:
    ranks = [to_within_user_ranks(uva, P[(v, s)]) for v in VARIANTS]
    e = evaluate(uva, yva, np.mean(ranks, axis=0))["primary"]
    b = S[("baseline", s)]
    diffs.append(e - b)
    print(f"{s:5d} {b:9.5f} {e:12.5f} {e-b:+13.5f}")

md = float(np.mean(diffs))
unan = all(d > 0 for d in diffs)
print("-" * 44)
print(f"mean paired delta: {md:+.5f}   unanimous: {unan}")
print(f"paired rule (unanimous and mean >= {PAIRED_MIN}): "
      f"{'ACCEPT' if unan and md >= PAIRED_MIN else 'REJECT'}")

# control: does averaging 3 SEEDS of the baseline give the same gain?
# if it does, the win is variance reduction, not architecture diversity.
sb = evaluate(uva, yva, np.mean([P[("baseline", s)] for s in SEEDS], axis=0))["primary"]
print(f"\ncontrol - 3 seeds of baseline alone: {sb:.5f} "
      f"({sb - np.mean([S[('baseline',s)] for s in SEEDS]):+.5f} over its own mean)")
print(f"per-seed 3-architecture ensemble:    {np.mean([S[('baseline',s)]+d for s,d in zip(SEEDS,diffs)]):.5f}")
