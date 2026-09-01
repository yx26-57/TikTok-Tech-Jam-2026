# Iteration 1

## Planner direction
Implement DLRM (`fm_dlrm`) in `pipeline/model.py` by computing explicit upper-triangle pairwise dot products among the 5 field embeddings, concatenating them with raw embeddings, and feeding the combined representation through a 2-layer MLP head alongside the baseline FM logit.

## Rationale
Iteration 0 (FMDeepFM) observed a +0.00275 lift (+0.0028 over baseline) by passing raw concatenated embeddings into a nonlinear MLP. However, a plain MLP must learn pairwise interaction weights implicitly from high-dimensional inputs, which is inefficient with only 5 fields. DLRM addresses this bottleneck by explicitly computing all $F(F-1)/2 = 10$ pairwise dot products ($u_i^T v_j$) before feeding them to the top MLP. By providing explicit second-order interaction terms directly to the nonlinear head, the network gets the exact candidate-to-user and candidate-to-context overlap signals needed to refine within-user ranking (GAUC/nDCG@5) rather than forcing the MLP to re-estimate dot products from scratch.

## Candidates considered
- **A** DLRM (`fm_dlrm`): explicit second-order pairwise dot products concatenated with embeddings into a top MLP (gain M, conf H, cost ~18s, novelty M)
- **B** AutoInt (`fm_autoint`): multi-head self-attention over field embeddings to learn dynamic pairwise interaction weights (gain M, conf M, cost ~25s, novelty H)
- **C** Hyperparameter Tuning of DeepFM: test `hidden=64` or `128` and `k=32` on the baseline `fm_deep` (gain L, conf M, cost ~15s, novelty L)

**Selected:** A — DLRM beat AutoInt because explicit second-order cross-features are already gradient-verified to work on this benchmark (DeepFM win: +0.0028), and DLRM provides a direct, battle-tested structural formulation of explicit interactions without multi-head attention overhead.

## Retrieved knowledge
arch-fm_dlrm, measured-ranking-losses, measured-ceiling

## Hypothesis
Implementing DLRM by explicitly computing all pairwise field dot products and concatenating them with raw field embeddings before feeding them to the deep MLP head provides direct second-order interaction signals, overcoming the capacity bottleneck of plain concatenated embeddings (FMDeepFM) and improving within-user ranking metrics (GAUC/nDCG@5).

## Reflection
NO_EFFECT — The score decreased by 0.00046, which is within the range of noise (~0.0003-0.0008) and well under the 0.001 threshold, indicating that explicit pairwise inner products perform virtually identically to the existing nonlinear field-interaction head. The capacity to capture cross-feature interactions was already adequately handled by the dense MLP over concatenated field embeddings in FMDeepFM. NEXT: Explore pairwise ranking loss (BPR) or listwise objectives rather than architectural changes to feature interaction layers, as optimizing for relative within-user ordering targets GAUC/nDCG@5 directly.
