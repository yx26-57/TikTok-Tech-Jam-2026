# Iteration 2

## Planner direction


## Rationale


## Retrieved knowledge
measured-deepfm, measured-dcn-variants, measured-ranking-losses

## Hypothesis
We add Swish (SiLU) non-linearity and Layer Normalization to the DeepFM MLP interaction head. Replacing rigid ReLU activation with smooth Swish and adding layer normalization will improve gradient flow, prevent premature neuron death, and stabilize feature representation learning in the non-linear interaction branch.

## Reflection
REGRESSED — Swish and LayerNorm in the MLP branch caused a significant drop (-0.00397) because Layer Normalization disrupts the scale of activations fed into the final unnormalized linear output sum, while Swish with uninitialized/unscaled weights altered the magnitude of the deep branch relative to the linear and FM cross-term components. NEXT: Revert LayerNorm and Swish, and instead test increasing the embedding dimension or adding explicit feature interaction cross-layers (e.g., DCN-v2 explicit cross network) to enrich representation capacity without distorting activation scaling across DeepFM branches.
