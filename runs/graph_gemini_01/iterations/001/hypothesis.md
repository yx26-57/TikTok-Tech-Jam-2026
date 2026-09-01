# Iteration 1

## Planner direction
Implement and evaluate Meta's DLRM architecture (`fm_dlrm`).

## Rationale
DLRM explicitly computes all pairwise dot products between field embeddings and concatenates them with the flattened field embeddings before feeding a top MLP head. On 5 field embeddings, the 10 pairwise dot products provide explicit second-order interaction signals directly to the non-linear deep network. This directly combines the strength of FM's dot-product interactions with deep non-linear representations.

## Retrieved knowledge
arch-fm_dlrm, measured-ranking-losses, arch-fm_xdeepfm

## Hypothesis
Implementing Meta's DLRM architecture (`fm_dlrm`), which computes explicit second-order pairwise dot-products between field embeddings and feeds them alongside flattened embeddings to a top MLP head, providing strong interaction signals for deep ranking.

## Reflection
IMPROVED — Computing explicit pairwise dot-products between field embeddings and feeding them directly into the top MLP head provides the network with pre-calculated second-order interaction terms, making it significantly easier for the deep layers to learn non-linear decision boundaries compared to learning interactions implicitly through raw concatenated embeddings. NEXT: Test adding a DCN-v2 (Vector Cross Network) component to the DLRM architecture or tune the interaction representation (e.g. adding self-attention over field embeddings via AutoInt/Transformer interaction layers) to see if higher-order dynamic feature interactions can extract further gains.
