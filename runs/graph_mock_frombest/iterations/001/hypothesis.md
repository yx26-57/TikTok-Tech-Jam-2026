# Iteration 1

## Planner direction
Add AutoInt-style multi-head self-attention over the field embeddings.

## Rationale
Observation: DeepFM's nonlinear head is the one validated win. Bottleneck: FM weights all field pairs uniformly. Intervention: learned attention over field pairs. Mechanism: it varies per candidate item so it changes within-user ordering.

## Candidates considered
- **A** Add an AutoInt self-attention interaction block (gain HIGH, conf MEDIUM, cost 320s, novelty HIGH)
- **B** Sweep the DeepFM head's hidden size again (gain LOW, conf HIGH, cost 300s, novelty LOW)
- **C** Swap in LightGBM via a new training loop (gain LOW, conf HIGH, cost 400s, novelty MEDIUM)

**Selected:** A - B re-treads a measured-flat sweep and C is a measured negative; A is the only untried lever.

## Retrieved knowledge
arch-fm_autoint, technique-field-aware, arch-fm_afm

## Hypothesis
Control: a comment-only change must be discarded against the validated best.

## Reflection
NO_EFFECT — A comment-only edit cannot change the model; delta is exactly zero. NEXT: Try the AutoInt block properly.
