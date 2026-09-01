# Iteration 2

## Planner direction
Try a cross network over the embeddings.

## Rationale
Observation: DCN is untried. Bottleneck: bounded-degree crosses. Intervention: cross layers. Mechanism: explicit crossing.

## Retrieved knowledge
measured-dcn-variants, arch-fm_dcn_v2, technique-xdeepfm

## Hypothesis
A DCN cross layer should help.

## Reflection
IMPROVED — The nonlinear head captures interactions the bilinear form cannot. NEXT: Feed it explicit pairwise cross terms rather than raw embeddings.
