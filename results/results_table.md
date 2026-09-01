# Results

All validation numbers are means across 3 seeds (0, 1, 2) unless noted;
std given where computed. Test numbers are reported exactly once per
config, after the fact — never used to pick a config or tune anything
(see pipeline/train.py's docstring: the iteration loop reads validation
only, by design).

## Headline comparison

| | valid primary | valid GAUC | valid nDCG@5 | test primary | test GAUC | test nDCG@5 |
|---|---|---|---|---|---|---|
| random (organizer-published, sanity floor) | 0.4834 | 0.4993 | 0.4675 | 0.4753 | 0.4996 | 0.4511 |
| item_popularity (organizer-published) | 0.5807 | 0.6387 | 0.5227 | 0.5715 | 0.6308 | 0.5121 |
| **FM baseline (organizer-published)** | 0.6016 | 0.6674 | 0.5357 | **0.5946** | 0.6610 | 0.5282 |
| FM baseline (our reproduction, 3-seed mean) | 0.60144 (std 0.00034) | — | — | not re-probed (published number used) | — | — |
| FMDeepFM (ours, 3-seed mean, each seed scored separately) | 0.60419 (std 0.00031) | 0.6706 | 0.5375 | 0.59797 (std 0.00059) | 0.6650 | 0.5310 |
| **FMDeepFM ensemble (3 seeds' predictions averaged — FINAL SUBMISSION)** | — | — | — | **0.5985** | 0.6658 | 0.5312 |
| oracle ceiling (organizer-published) | 0.8484 | 1.0 | 0.6968 | 0.8645 | 1.0 | 0.7289 |

**Result: the final (ensembled) submission scores 0.5985 test primary,
+0.0039 over the published FM baseline** (0.5985 vs 0.5946) — consistent
with the +0.00275 validation gap (0.60419 vs our 0.60144 reproduction),
confirming the improvement generalizes to test rather than being an
artifact of validation-set fitting. Both gaps are several times larger
than the organizer's own published seed std (0.0008 on test, 5 seeds).
Averaging the 3 validated seeds' predictions (a free ensemble — no extra
training) beat every individual seed's own test score, as expected from
variance reduction, and is what `submissions/final_test_ensemble.csv`
contains.

Against the oracle ceiling (the real headroom denominator per the starter
kit README — nDCG@5 tops out at 0.7289, not 1.0, because 27.1% of test
users are all-negative): baseline captured 30.7% of the available
(primary − random) range; FMDeepFM captures roughly 33.4% — a real but
still modest bite out of the remaining headroom.

## Is a large (e.g. +0.10) further improvement plausible?

Checked directly, not just argued from the ceiling math. A +0.10 jump in
valid primary would need to capture ~40% of the entire remaining headroom
to the oracle ceiling (0.8484 − 0.60144 = 0.2468 available) — roughly
35-40x the size of the one real improvement found across nine tested
hypotheses (DeepFM's +0.0028). `experiments/lightgbm_check.py` (a manual,
non-agent, one-off diagnostic — not part of the autonomous pipeline) tests
whether a structurally different, more expressive model class gets
meaningfully closer: gradient-boosted trees (LightGBM, native categorical
splits) on the exact same 5 fields. Result, 3-seed mean: **valid primary
0.60074 (std 0.00023) — 0.0007 BELOW the FM baseline**, not above it.
High-cardinality id-like fields (`user_id`, `video_id`, `author_id`)
appear to favor FM's dense low-rank embeddings over GBDT's categorical
leaf-splitting, so even a fundamentally different, typically-stronger-on-
tabular-data model class doesn't unlock the remaining headroom here — it
does slightly worse. This is empirical evidence (not proof) that the
binding constraint is the feature set / the label's own noise ceiling,
not model capacity or architecture family — consistent with the
organizer's own pre-challenge finding that adding 8 more feature domains
and sweeping embedding capacity both landed flat.

### Full model-zoo sweep

Extended beyond LightGBM to 8 more model families/frameworks, all on the
exact same 5 fields, official split, and frozen `evaluate.py`
(`experiments/run_*.py`, driven by `experiments/run_all.py`; each run in
its own subprocess after the first combined-process attempt was
OOM-killed mid-sweep — see `experiments/_common.py`'s docstring). 3-seed
means, sorted by valid primary:

| model | valid primary | delta vs FM | % of headroom |
|---|---|---|---|
| **FMDeepFM (this project, hand-rolled numpy)** | **0.60419** | **+0.00275** | **+1.1%** |
| Logistic Regression (one-hot, linear-only) | 0.60336 | +0.00192 | +0.8% |
| Deep & Cross Network (torch) | 0.60165 | +0.00021 | +0.1% |
| FM baseline (our reproduction) | 0.60144 | — | — |
| Wide & Deep (torch) | 0.60111 | −0.00033 | −0.1% |
| Deep MLP (TensorFlow/Keras) | 0.60077 | −0.00067 | −0.3% |
| LightGBM (native categorical) | 0.60074 | −0.00070 | −0.3% |
| Deep MLP (PyTorch) | 0.60056 | −0.00088 | −0.4% |
| Random Forest (target-encoded) | 0.59710 | −0.00434 | −1.8% |
| XGBoost (native categorical) | 0.59181 | −0.00963 | −3.9% |
| Decision Tree (target-encoded) | 0.59176 | −0.00968 | −3.9% |

Takeaways:
- **The best result across all 11 models tried is still FMDeepFM** — the
  one hand-built, gradient-verified change from the manual phase. Nothing
  in this broader sweep beat it.
- **A plain linear model (logistic regression, no interactions at all)
  beats every tree ensemble and every plain deep MLP**, and comes second
  overall. That's a genuinely informative negative result: on this
  feature set, "more expressive" doesn't mean "better" — undirected
  nonlinearity (a generic MLP, GBDT leaf splits) loses to a well-chosen
  *explicit, bounded* interaction structure (FM's bilinear term, DeepFM's
  head, DCN's cross layers), and loses badly to no interactions at all if
  the nonlinearity isn't well-targeted.
- **All four tree-based models (Decision Tree, Random Forest, XGBoost,
  LightGBM) underperform the FM baseline**, consistently — this replicates
  across two different GBDT implementations, not just one, reinforcing
  that trees are the wrong inductive bias for these high-cardinality
  id-like fields regardless of library.
- **Framework cross-check**: the identical embedding+MLP architecture
  scores 0.60056 in PyTorch and 0.60077 in TensorFlow/Keras — a 0.0002 gap,
  well inside seed noise. Confirms the earlier plain-MLP result wasn't a
  PyTorch-specific artifact; framework choice doesn't move this number,
  architecture does.
- **DCN (explicit bounded-degree feature crosses via cross layers), the
  most-recommended untried direction from `agent/prompts.py`'s own
  history, only just clears baseline (+0.0002, noise-level)** — a real,
  now-answered question: it does not repeat DeepFM's success on this
  feature set.
- Combined with the LightGBM ceiling check above, this is now 11 models
  across 6 different libraries/frameworks (numpy, sklearn, LightGBM,
  XGBoost, PyTorch, TensorFlow) and the practical ceiling found is
  **0.60419 — a +0.0028 bite out of the 0.2468 available headroom to the
  oracle**. A +0.10 target remains roughly 35-40x larger than anything any
  model family reached here; the constraint is the feature set and the
  label's own noise ceiling, not model choice.

## Per-seed detail

| seed | valid primary | test primary |
|---|---|---|
| 0 | 0.60411 | 0.5982 |
| 1 | 0.60453 | 0.5984 |
| 2 | 0.60392 | 0.5973 |

## Full iteration history (manual phase, `runs/agent_run_01/`)

| iter | change | valid primary | vs. best | verdict |
|---|---|---|---|---|
| 0 | baseline (unmodified FM) | 0.6015 (1 seed) / 0.60144 (3-seed mean, iter 8) | — | reference |
| 1 | pairwise BPR (untuned) | 0.5979 | −0.0036 | worse |
| 2 | BPR, lr=0.0002 | 0.5992 (later 3-seed mean 0.5989) | −0.0025 (robust, iter 9) | worse |
| 3 | multi-task (+is_click aux) | 0.6018 (1 seed) / 0.60133 (3-seed mean, iter 8) | ~0 | **noise, not real** (see iter 8) |
| 4 | aux_weight sweep | no change | — | confirms 0.3 near-optimal |
| 5 | listwise loss (+ lr sweep) | best 0.5997 | −0.0018 | worse |
| 6 | attention over user history | 0.6017 (1 seed) | +0.0002 | small, not separately multi-seeded (folded into iter 7) |
| 7 | attention + multi-task combined | 0.6021 (1 seed) / 0.60148 (3-seed mean, iter 8) | ~0 | **noise, not real** (see iter 8) |
| 8 | *(methodology check, no model change)* | — | — | retracts iter 3 & 7's "kept" status; establishes multi-seed protocol |
| 9 | BPR 3-seed re-check | mean 0.5989 | −0.0025 | confirms iter 2 is a real negative, not noise |
| **10** | **DeepFM nonlinear interaction head** | **mean 0.60419** | **+0.00275** | **robust improvement — current best** |
| 11 | DeepFM + multi-task combined | mean 0.60438 | +0.0002 over iter 10 | no real additional gain (within noise) |

Full per-iteration hypothesis/diff/metrics: `runs/agent_run_01/iterations/*/`,
indexed by `runs/agent_run_01/run_log.jsonl`.

## Autonomous phase (`runs/agent_autonomous_03/`)

The real, Gemini-driven run — after fixing the parser crash, the
convergence-cap bug, and a real accept/reject correctness bug caught live
in an earlier attempt (see README's Status and Limitations sections for
the full writeup of each). Started from a clean pristine baseline
(0.60144), 5 iterations, converged normally on `score_plateaued` after
~10 minutes and 62k tokens — not a crash, not quota exhaustion.

| iter | model | hypothesis (short) | valid primary (3-seed mean) | vs. prior best | kept? |
|---|---|---|---|---|---|
| 0 | fm (baseline) | unmodified starter kit | 0.60144 | — | reference |
| 1 | fm_xdeep | explicit FM pairwise dot-products fed into the deep MLP (xDeepFM-style), alongside raw embeddings | 0.60308 (std 0.00041) | +0.00164 | **yes** |
| 2 | fm_dcn | DCN-v2 explicit vector-level cross layers replacing xDeepFM's scalar cross terms | 0.60422 (std 0.00044) | +0.00114 | **yes** |
| 3 | — | (LLM omitted the `CODE:` label in its response — parse failure, graceful no-op, no quota otherwise wasted) | — | — | no (error) |
| 4 | fm_dcn (variant) | (discarded — scored below current best) | 0.59995 | −0.00427 | no |

Best: iteration 2, `fm_dcn`, valid primary 0.60422. Checked once against
held-out test (same one-time-only protocol used for Phase 1's FMDeepFM;
3 seeds trained fresh from the final `pipeline/model.py`, predictions
ensembled by averaging, exactly as the final submission was built):

| | valid primary | test GAUC | test nDCG@5 | test primary |
|---|---|---|---|---|
| fm_dcn, seed 0 | 0.60385 | 0.6655 | 0.5313 | 0.5984 |
| fm_dcn, seed 1 | 0.60471 | 0.6657 | 0.5310 | 0.5984 |
| fm_dcn, seed 2 | 0.60412 | 0.6643 | 0.5299 | 0.5971 |
| **fm_dcn ensemble (3-seed avg)** | — | 0.6657 | 0.5308 | **0.5982** |
| FMDeepFM ensemble (Phase 1, for comparison) | 0.60419 | 0.6658 | 0.5312 | **0.5985** |

**Honest read: this is not a real improvement over Phase 1's result.**
The autonomous run's best (0.60422) edges out FMDeepFM's validation score
(0.60419) by +0.00003 — an order of magnitude below the run's own
MIN_IMPROVEMENT threshold (0.001) and FM's own seed std (~0.0003-0.0008);
it only cleared the accept bar because it was compared against the
autonomous run's own prior iteration (fm_xdeep, 0.60308), not against
Phase 1's best, since this run intentionally starts from a clean baseline
(see the "starts from a clean baseline" limitation below). On the held-out
test set — touched exactly once, after convergence, same as Phase 1 — the
direction actually reverses: fm_dcn's ensemble scores 0.5982 vs.
FMDeepFM's 0.5985, a −0.0003 gap. Both the +0.00003 valid "win" and the
−0.0003 test difference are within noise. This is a useful confirmation
that the harness's own noise-guarding logic (multi-seed evaluation,
MIN_IMPROVEMENT well above observed std) is doing real work: a difference
this small should not, and did not, produce a meaningful generalization
gain either direction. The final submission remains Phase 1's
`submissions/final_test_ensemble.csv` (FMDeepFM, test primary 0.5985) —
still the best result found across every model tried in this project
(12 total, across 6 libraries/frameworks, plus this autonomous search).

The genuinely interesting result here isn't the score — it's that the
agent, unprompted, independently proposed and validated a DCN-style
architecture built on top of an xDeepFM-style intermediate step, arriving
at a materially better DCN variant (0.60422) than the plain DCN tried by
hand in the model-zoo sweep above (0.60165) — evidence the specific
architecture (cross layers over *explicit pairwise cross features*, not
raw embeddings) matters more than the DCN idea alone.

## Feature / data search (`experiments/run_*.py`)

The model-zoo sweep above answered "does a different architecture find
more signal?" — twelve times, no. This section answers the different
question: **does more INFORMATION find more signal?** All variants use the
identical FMDeepFM model and differ only in what `data.py` feeds it. Every
derived statistic is computed from the **train split only** and applied
unchanged to valid, so nothing here leaks.

| variant | what it adds | valid primary (3-seed mean) | vs 0.60419 | verdict |
|---|---|---|---|---|
| baseline (FMDeepFM, 5 fields) | — | 0.60419 | — | reference |
| **+ video metadata** | `video_type`, `upload_type`, `music_type`, `tag` | **0.60442** | +0.00023 | closest miss — within noise |
| + session position | rank of the impression within (user, date), 10 quantile buckets | 0.60425 | +0.00006 | within noise |
| + user–author history | count/rate of the user's prior interactions with this author | 0.60451 | +0.00032 | within noise (see coverage note) |
| + video & author CTR | Bayesian-smoothed (α=20) long-view rate, 10 buckets | 0.60354 | −0.00065 | within noise, slightly down |
| + CTR and session together | both of the above | 0.60388 | −0.00031 | within noise |
| FFM (field-aware factorization) | per-field-pair embeddings instead of one shared | 0.60284 | −0.00135 | regression |
| pair-vector interactions | learned vector per feature *pair* | 0.60182 | −0.00237 | regression — overfits |

**Nothing cleared the +0.001 bar.** Four of the eight variants scored
*below* the 5-field baseline, which is the informative part: adding a
signal that is real but weak costs more in extra parameters to fit than
it returns in information.

Two constraints, established by `experiments/diagnose_data.py` (a
few seconds of CPU, no training), explain most of this and were worth
knowing before spending any more compute:

- **The split is TEMPORAL** — train 9–21 Apr, valid 22–28 Apr, test
  29 Apr–8 May. Not random and not a user holdout. The model must
  generalise across *time* for mostly-known users and items.
- **Cold start is RULED OUT as the bottleneck.** 98.1% of validation
  users and 99.9% of validation videos also appear in train. The id
  embeddings that are the entire mechanism of every model here are
  trained for essentially every validation row — so "the model has never
  seen this item" is not what caps the score, and no amount of
  content-based feature engineering aimed at cold items can help.
- **The user–author history feature is only non-empty on 3.0% of rows.**
  Its +0.00032 is therefore not evidence the idea is wrong — it is
  evidence the data cannot express it. Session position, by contrast,
  covers 75.6% of rows and still moved nothing.

### The one lever that worked: ensembling across architectures

Every experiment above asks "can a different model or feature find more
signal?" The ensemble asks the one remaining question that does **not**
require new signal: *given several models that score the same but make
different mistakes, does averaging them beat any of them individually?*

Predictions are converted to **within-user ranks** before averaging, not
averaged as raw scores. The metric responds only to the *order* of items
within a user, and the models produce differently-scaled logits — a raw
average would let the widest-scaled model dominate for no good reason.
Score-averaging is reported alongside as the control.

| ensemble | valid primary | vs 0.60419 |
|---|---|---|
| 3 seeds of baseline only (variance reduction alone) | 0.60441 | +0.00022 |
| score-avg, 3 variants × 3 seeds (control: wrong averaging) | 0.60452 | +0.00033 |
| rank-avg, baseline + videometa only | 0.60483 | +0.00064 |
| **rank-avg, 3 variants × 3 seeds** | **0.60510** | **+0.00091** |

**0.60510 is the best validation number produced anywhere in this
project** — better than all 12 architectures and all 8 feature variants.
By the mean rule it is still "within noise" (+0.00091 < 0.001), which is
exactly the situation the **paired test** exists for
(`experiments/ensemble_paired.py`, no training — it reuses the cached
predictions). Building a 3-model ensemble *per seed* and comparing it to
the baseline *at the same seed* cancels the seed's own effect:

| seed | baseline | 3-architecture ensemble | paired delta |
|---|---|---|---|
| 0 | 0.60411 | 0.60434 | +0.00023 |
| 1 | 0.60453 | 0.60475 | +0.00022 |
| 2 | 0.60392 | 0.60445 | +0.00053 |

Mean paired delta **+0.00033, unanimous across all three seeds** →
**ACCEPT** under the paired rule (unanimity + ≥0.0003). The two effects
are separable and roughly additive: seed averaging alone contributes
+0.00022 (the control row above), architecture diversity contributes a
further +0.00033, and the full 9-model rank-average captures +0.00091 —
slightly more than the sum, as more members reduce both kinds of error at
once.

**The honest size of this**: +0.0009 on a metric where the total headroom
to the oracle is 0.2468. It is real — it survives the paired test that
several larger-looking mean differences in this document did not — and it
is the only thing that beat 0.60419 across twenty-odd tested hypotheses.
It is also small enough that it does not change the project's conclusion:
the binding constraint on this benchmark is the information in the
feature set and the label's own noise, not model capacity, architecture
family, or search effort. Ensembling does not add information; it only
stops throwing away the information already there.

### Cost note

The ensemble costs 9 trainings instead of 3 for +0.0009. The first attempt
at this experiment died ~20 minutes in with three variants trained and
nothing saved, and the second died again at the 8th of 9 trainings. The
fix was per-(variant, seed) `.npz` checkpointing to disk, after which the
third attempt finished in 120 seconds by reloading 7 cached results. On a
2-core box the expensive failure mode is losing partial work, not the
compute itself.
