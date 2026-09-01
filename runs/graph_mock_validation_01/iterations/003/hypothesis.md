# Iteration 3

## Planner direction
Re-run the plain FM baseline as a no-op control.

## Rationale
A no-op must be rejected by the accept rule; this verifies the reject path end to end.

## Retrieved knowledge
measured-ceiling, measured-aux-tasks, measured-ranking-losses

## Hypothesis
A comment-only change; the score should be unchanged and this must be discarded.

## Reflection
NO_EFFECT — A comment-only edit cannot change the model; the delta is exactly zero. NEXT: Stop testing no-ops and pursue causal history modelling.
