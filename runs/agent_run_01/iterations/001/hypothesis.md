Switch from pointwise logloss to a pairwise BPR ranking loss.

Reasoning: the scored metrics (GAUC, nDCG@5) are both purely about
within-user ranking order, not calibrated probabilities, but the current
training objective (pointwise logloss) optimizes calibration. BPR
(-log(sigmoid(score(pos) - score(neg))), sampled within the same user)
optimizes exactly the pairwise ordering that GAUC measures directly. This
was the organizer's #1-ranked unexplored direction in the starter kit
README, ahead of feature/capacity changes (both already shown to be
dead ends by the organizer's own ablation).

Implementation: added FM.step_bpr() and a shared _adam_update() helper to
pipeline/model.py (step() refactored to call the same helper — verified
byte-identical output to the pre-refactor version via regression test
before trusting this run). Added build_bpr_index()/sample_bpr_batch()/
train_bpr() to pipeline/train.py for O(1) vectorized within-user
(positive, negative) pair sampling, gated behind a new --loss {pointwise,
bpr} flag (default stays "pointwise", so the existing baseline path is
unchanged). Same k=16, lr=0.001, batch size 8192, patience 4 as the
baseline, for a like-for-like comparison — no hyperparameter retuning yet.

Result: WORSE than baseline, and overfits fast. BPR loss drops
monotonically (0.614 -> 0.376 over 6 epochs) but validation primary peaks
at epoch 2 (0.5979) then degrades every epoch after, triggering early
stop at epoch 6. Best epoch: GAUC 0.6619 / nDCG@5 0.5339 / primary 0.5979,
vs. the pointwise baseline's 0.6671 / 0.5358 / 0.6015 (iteration 0).
24,290 of 26,210 train users were BPR-eligible (had both a positive and a
negative row), so eligibility wasn't the limiting factor.

Interpretation for the next iteration: the raw pairwise-loss magnitude
is not directly comparable to logloss, so lr=0.001 may be poorly scaled
for BPR gradients, and/or uniform random negative sampling (any impression
the user didn't long-view) is too easy/noisy relative to the effective
pair count per epoch, encouraging rapid overfitting to spurious pairs
before generalizing. Worth trying next: (a) lower lr and/or more L2 for
BPR specifically, (b) fewer pairs per epoch relative to model capacity,
(c) L2-only regularization tuning rather than abandoning the pairwise
objective outright, since directionally this is still the organizer's
top-ranked hypothesis and one under-tuned negative result doesn't rule it
out.

Decision: DISCARD as the new default (pointwise stays the live baseline
in pipeline/train.py's default --loss). The step_bpr/train_bpr code itself
is kept in the pipeline (doesn't affect the default path — regression-
tested) so it's available to retune rather than reimplement.
