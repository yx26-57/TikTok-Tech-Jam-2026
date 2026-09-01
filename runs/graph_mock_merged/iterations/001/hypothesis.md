# Iteration 1

## Planner direction
Add a DeepFM-style nonlinear MLP interaction head on top of FM's logits.

## Rationale
Observation: loss-function and auxiliary-signal changes all landed at noise. Bottleneck: FM's fixed bilinear form cannot express nonlinear interactions. Intervention: a 2-layer MLP over the concatenated field embeddings. Mechanism: it varies per candidate item, so it changes within-user ordering.

## Retrieved knowledge
measured-deepfm, arch-fm_deepfm, arch-fm_nfm

## Hypothesis
A 2-layer MLP over concatenated field embeddings added to FM's logits.

## Reflection
IMPROVED — The nonlinear head captures interactions the bilinear form cannot. NEXT: Feed it explicit pairwise cross terms rather than raw embeddings.
