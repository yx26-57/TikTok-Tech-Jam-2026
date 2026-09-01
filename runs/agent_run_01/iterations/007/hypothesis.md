Combine the two changes that each beat plain FM on seed 0 so far: iteration
3's multi-task shared embeddings (is_click auxiliary head, aux_weight=0.3)
and iteration 6's target-attention over user history. Neither beat the
other's single-seed gain individually, but they're different mechanisms
(denser-signal regularization of V vs. a candidate-dependent history
interaction term added to the main task's logits), so the hypothesis is
that their effects are complementary rather than redundant.

Implementation: pipeline/model.py adds FMAttnMTL(FM), combining FMAttn's
dim+1 padding / hist_table / attention (refactored the attention forward
and backward math out of FMAttn into shared module-level functions
_attention() / _attention_grad() first, so both classes call the exact same
verified implementation rather than duplicating it) with FMMultiTask's
Wa/ba/aux_weight auxiliary head. The attention extra term is added to the
MAIN task's logits only; the aux head stays plain pointwise, unchanged from
FMMultiTask. step_attn_multitask() sums three gradient sources into the
same gV: base FM per-field from the main task, base FM per-field from the
aux task, and the attention term's gradient (driven by the main task's
per-row coefficient only) -- verified against finite differences before
running (max relative error ~2e-6 on both V and Wa, see conversation).
pipeline/train.py adds train_attn_multitask(), wired via --loss
attn_multitask.

Result (seed 0): validation primary 0.6021 (GAUC 0.6677, nDCG@5 0.5365),
best at epoch 8 -- beats iteration 3 (0.6018), iteration 6 (0.6017), and
baseline (0.6015). This looked like the run's best result and roughly
doubles iteration 3's single-seed gain.

Decision at the time: KEEP as new best (single seed 0). See iteration 008:
a follow-up multi-seed robustness check found this result (and iteration
3's) does NOT hold up across seeds 1-2 -- mean primary across 3 seeds for
this config (0.60148) is statistically indistinguishable from baseline's
3-seed mean (0.60144). Retracted as "current best" in iteration 008; kept
here as a fully logged iteration since the implementation, gradient
verification, and single-seed result are all still valid and honestly
reported -- the correction is about the ACCEPT rule, not this iteration's
engineering.
