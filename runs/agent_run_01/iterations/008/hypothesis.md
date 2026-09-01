Not a new model change — a methodology check. Iteration 7 (attention + multi-task
combined) looked like our best result yet on seed 0 (0.6021 vs baseline's
0.6015, +0.0006), roughly double iteration 3's gain. Before accepting it as
the new best and continuing to build on it, I re-ran the three "positive"
configs found so far (iteration 3's multitask, iteration 6's attn, iteration
7's attn+multitask) across two more seeds (1, 2) each, alongside two more
baseline seeds, because the starter kit's own README documents FM's
seed-to-seed std as 0.0008 on this benchmark -- and every "improvement" in
this run so far (+0.0003 to +0.0006) is smaller than that.

This run's iteration accept/reject rule (train.py's early stopping, and the
run_log's kept=True/False decision) has been "did primary go up at all,
single seed" since iteration 0. That rule cannot distinguish a real effect
from seed noise when the effect size is below std -- iteration 3 was
accepted on exactly that flawed basis.

Results (primary, 3 seeds each):

| config              | seed 0 | seed 1 | seed 2 | mean    | std     |
|---|---|---|---|---|---|
| baseline (pointwise)| 0.6015 | 0.6018 | 0.6011 | 0.60144 | 0.00034 |
| multitask (iter 3)  | 0.6018 | 0.6008 | 0.6013 | 0.60133 | 0.00049 |
| attn+multitask (iter 7) | 0.6021 | 0.6010 | 0.6013 | 0.60148 | 0.00056 |

Multitask's mean (0.60133) is actually slightly BELOW baseline's mean
(0.60144). Attn+multitask's mean (0.60148) is statistically identical to
baseline's (0.60144) -- the difference (0.00004) is an order of magnitude
smaller than either config's own std. None of the three tested
architecture/loss changes in this run (BPR, listwise, multitask, attention,
or the combination) produce an improvement that survives a multi-seed check.
Iteration 3's "first improvement over baseline" was a favorable single seed,
not a real effect.

Decision: retract the "current best" status from iteration 3 / iteration 7.
Plain pointwise FM (iteration 0) is the only config with evidence behind it
-- everything since has been noise-level. Going forward, no iteration should
be marked kept=True on a single seed; the accept rule needs at least 2-3
seeds averaged, with a minimum-effect-size bar (informed by the ~0.0003-0.0006
std observed here, comparable to the organizer's published 0.0008) before a
change counts as a real gain. This roughly triples compute cost per
iteration, which is a real tradeoff against the hackathon's remaining time
budget -- flagged to the user rather than silently absorbed.

This also reframes what's worth trying next: three different mechanisms
(pairwise loss, listwise loss, multi-task aux signal, history attention)
have now each nudged the metric by an amount smaller than seed noise. That's
a real, informative negative result about this dataset/model combination,
not a sign any one of them was implemented wrong (all were gradient-checked
and regression-tested). It suggests the remaining organizer-ranked
directions worth trying are the ones with a plausibly LARGER effect size,
not more small nudges: #4 (censored watch-time regression) or #5 (a
genuinely higher-capacity architecture like DeepFM/DCN) rather than another
FM-with-a-small-addition variant.
