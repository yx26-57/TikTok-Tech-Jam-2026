# Iteration 2

## Planner direction
Implement the AutoInt architecture (`fm_autoint`) using multi-head self-attention across field embeddings to dynamically learn field-pair interaction weights.

## Rationale
In Iteration 1, Meta's DLRM architecture improved validation score from 0.60144 to 0.60408 by feeding explicit pairwise interactions into the deep head. AutoInt generalizes this interaction mechanism by replacing fixed dot products with a multi-head self-attention layer over field embeddings, allowing the model to adaptively weight which field pairs interact. Given the tight remaining experiment budget (2 runs left), testing AutoInt explores the highest-prior untried architecture family (attentional interactions) to see if adaptive field weighting outperforms fixed pair interactions.

## Retrieved knowledge
arch-fm_autoint, arch-fm_afm, measured-deepfm

## Hypothesis
I am adding `FMAutoInt` to `model.py`, which replaces fixed bilinear feature interactions with a multi-head self-attention layer (`nn.MultiheadAttention`) across field embeddings. This allows the network to learn adaptive field-pair interaction weights dynamically, generalizing the pairwise interaction signals that brought gains in DLRM.

## Reflection
FAILED_TO_RUN — The tensor output from PyTorch's `nn.MultiheadAttention` was non-contiguous, causing PyTorch to raise a `RuntimeError` when `.view(...)` was called instead of `.reshape(...)` or `.contiguous().view(...)`. NEXT: Fix the PyTorch tensor memory layout issue by using `.reshape(x.size(0), -1)` or `.contiguous().view(x.size(0), -1)` in `FMAutoInt` to properly evaluate self-attention interactions against the `FMDLRM` baseline.
