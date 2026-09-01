# Iteration 1

## Planner direction
Add a DeepFM-style nonlinear MLP interaction head on top of FM's logits.

## Rationale
The measured history shows changing the interaction's functional form is the only lever that has cleared the noise floor.

## Retrieved knowledge
measured-deepfm, measured-aux-tasks, measured-plain-mlp

## Hypothesis
A 2-layer MLP over the concatenated field embeddings, added to FM's logits, should beat baseline.

## Reflection
IMPROVED — The nonlinear head captures interactions FM's fixed bilinear form cannot express. NEXT: Feed the MLP FM's explicit pairwise cross terms rather than only raw embeddings.
