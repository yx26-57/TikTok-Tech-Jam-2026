# Iteration 3

## Planner direction
Implement the `FiBiNET` architecture (`fm_fibinet`) with SENET feature field reweighting and bilinear pairwise feature interactions.

## Rationale
Iteration 1 showed that explicit second-order pairwise feature interactions (DLRM) yielded our current top primary score (0.60408). FiBiNET extends explicit field interaction by introducing a SENET (Squeeze-and-Excitation) dynamic field-weighting mechanism to dynamically scale field embeddings before bilinear pairwise interaction ($u^T W v$). This directly tests whether non-uniform field importance enhances the second-order representation for user-item ranking.

## Retrieved knowledge
arch-fm_fibinet, arch-fm_autoint, technique-field-aware

## Hypothesis
I am introducing `FMFiBiNet` (`fm_fibinet`), which enhances the top-performing `FMDLRM` baseline by applying a SENET (Squeeze-and-Excitation) dynamic field-reweighting block over field embeddings and incorporating learned bilinear pairwise field interactions ($v_i W_{ij} v_j^T$). This allows the network to dynamically scale field importance and learn field-pair-specific interaction matrices prior to feeding the representations into the top MLP.

## Reflection
NO_EFFECT — The observed improvement of +0.00008 is well within the seed noise (~0.00033) and does not represent a genuine gain over the baseline. Adding SENET dynamic reweighting and bilinear interaction matrices ($W_{ij} \in \mathbb{R}^{k \times k}$) increases parameter count without meaningfully outperforming standard dot-product field interactions on this dataset. NEXT: Explore interaction architectures that preserve direct gradient paths without heavy matrix transformations, such as feature-wise attention (e.g., AutoInt-style multi-head self-attention over fields) or refining the embedding representations directly in `pipeline/data.py` (e.g., user-item interaction frequency features or non-linear scaling of dense inputs).
