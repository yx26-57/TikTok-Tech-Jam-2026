Iteration 3's multi-task result used aux_weight=0.3 untuned. Swept
aux_weight in {0.1, 0.5, 1.0} (plus the existing 0.3 data point) to check
whether 0.3 was a lucky default or near the actual optimum, and whether
there's easy additional headroom on this same thread before moving on.

No code change -- pipeline/train.py already exposed --aux_weight as a CLI
override from iteration 3, so this is a pure hyperparameter sweep.

Results: aux_weight=0.1 -> primary 0.6017 | 0.3 -> 0.6018 (iteration 3,
best) | 0.5 -> 0.6016 | 1.0 -> 0.6009. Peaked at 0.3 with a fairly gentle
falloff on either side -- not a knife-edge, and not obviously leaving a
better value nearby untested.

Decision: DISCARD as a new best (nothing here beat iteration 3's 0.6018),
but keep as a validated finding: aux_weight=0.3 is confirmed as a good
choice, not an arbitrary default. Current best config remains iteration
3's multi-task model at aux_weight=0.3.
