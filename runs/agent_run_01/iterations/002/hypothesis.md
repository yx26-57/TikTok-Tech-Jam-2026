Iteration 1 showed BPR overfits fast (validation peaks epoch 2, degrades
after) at lr=0.001 — the same lr used for pointwise. Hypothesis: pairwise
gradient magnitudes are on a different scale than pointwise per-row
gradients, so lr=0.001 is effectively too aggressive for BPR specifically.
Exposed --lr/--l2 as CLI overrides in train.py (was hardcoded to FM's
defaults) and re-ran BPR at lr=0.0002 (5x lower), same architecture/pairs
budget otherwise.

Result: confirms the diagnosis but doesn't flip the conclusion. Training
is far more stable now (primary climbs smoothly and plateaus around
epoch 8-10 rather than spiking then collapsing), best primary 0.5992
(GAUC 0.6637, nDCG@5 0.5346) vs iteration 1's untuned 0.5979 -- better,
but still below the pointwise baseline's 0.6015.

Decision: DISCARD as new default. Two data points now on the BPR
direction (untuned: 0.5979 collapsing fast; lr-tuned: 0.5992 stable but
short of baseline) suggest plain within-user-random-negative BPR has a
ceiling below pointwise logloss on this dataset/model combination, not
just a tuning problem. A finer lr sweep or per-epoch pair budget change
might close the last ~0.002, but that's a smaller win than the ~0.005 gap
remaining, and it's not obviously going to cross 0.6015. This is exactly
the kind of "the direction has real signal but isn't the winning bet"
result that a good research log should preserve — the organizer's
top-ranked headroom idea gave -0.002 to -0.004, not the free win it might
have looked like from the README alone.
