Try listwise ranking loss (per-user softmax cross-entropy, ListNet-style),
the other half of the organizer's #1-ranked "unexplored headroom" direction
("换损失函数... 换成 pairwise (BPR) 或 listwise") — we tested pairwise (BPR)
in iterations 1-2 and it underperformed baseline; listwise is a mechanically
different way to align the loss with the ranking metrics, so it deserved an
independent test rather than being written off by BPR's result alone.

Reasoning: pointwise logloss (the baseline) never compares two rows from the
same user against each other, so it optimizes calibrated per-row probability,
not within-user order — exactly what GAUC/nDCG@5 measure. BPR (pairwise)
only compares one positive/negative pair at a time per gradient step, which
is a noisy, low-information view of a user's full ranking. Listwise
cross-entropy instead looks at a whole sampled batch of one user's rows at
once (softmax over their scores, cross-entropy against a target that's
uniform over that user's positives), so each gradient step sees the user's
local ranking context directly — plausibly less noisy than BPR's random-pair
sampling, which iterations 1-2's epoch logs showed overfitting fast.

Implementation: pipeline/model.py adds FM.step_listwise(X, y, group_id,
n_groups) — vectorized (no python loop over users) via scatter ops
(np.maximum.at for per-group max/stability, np.add.at for per-group softmax
denominator and positive-count), gradient = softmax_i - target_i per row,
scaled by 1/n_groups so a user with many sampled rows doesn't dominate the
batch more than a user with few (mirrors GAUC/nDCG's per-user, not per-row,
evaluation). pipeline/train.py adds build_listwise_groups() (groups train
row-indices by user, keeps only users with >=2 rows and >=1 positive — a
group with 0 positives has no target to normalize against),
sample_listwise_batch() (caps each user's per-batch row count at 30, a
python loop over ~256 users per batch — the vectorized softmax step itself
has no python loop), and train_listwise(), wired in via a new --loss
listwise CLI option.

Result: default lr=0.001 plateaus at valid primary 0.5985 (epoch 9, early
stop) — clearly worse than baseline (0.6015), similar magnitude of shortfall
to iteration 1's untuned BPR (0.5979). Ran the same lr sweep iteration 2 did
for BPR: lr=0.0005 -> 0.5987, lr=0.0002 -> 0.5997, lr=0.0001 -> 0.5995
(epoch 26, early stop) — improves with lower lr like BPR did, then flattens
out around 0.599-0.600, never crossing the 0.6015 baseline even at the best
setting found (lr=0.0002).

Decision: DISCARD. Current best stays iteration 3 (multi-task, primary
0.6018). This is a genuine negative result worth keeping, not just a failed
attempt: with BOTH pairwise (BPR, iterations 1-2) and now listwise ranking
losses underperforming plain pointwise logloss across a real lr sweep for
each, the organizer's #1-ranked hypothesis ("the metric/loss mismatch is
the most likely headroom") looks less promising on this specific dataset
than their own ranking suggested. A plausible reason: with only 5 sparse
categorical fields and no sequence features, the FM's representational
capacity may be the actual limiter here, not the loss function — pointwise
logloss with 40 epochs of full-batch-equivalent coverage may simply extract
more signal per gradient step than either sparser ranking-loss sampling
scheme (BPR: 1 pair/row; listwise: <=30 rows per user per batch) with the
data this size. This points the next iteration toward the organizer's
#2-ranked direction instead (user history / sequence signal — currently
completely unused), or combining the one loss/architecture change that DID
work (iteration 3's multi-task shared embeddings) with a cheap version of
sequence information.
