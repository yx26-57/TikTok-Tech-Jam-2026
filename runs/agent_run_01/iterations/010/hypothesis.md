DeepFM-style nonlinear interaction head on top of plain FM — organizer's
#5-ranked direction, tried deliberately last (after multitask/attention,
iterations 3/6/7, turned out to be noise-level per iteration 8's multi-seed
check; and after confirming BPR is robustly worse, iteration 9).

Reasoning: the organizer's own capacity sweep (embedding dim k=8/16/32, all
~flat: 0.5895/0.5902/0.5887) ruled out MORE of the SAME capacity within
FM's bilinear interaction form -- but never tested a genuinely nonlinear
combination of the field embeddings. That's a qualitatively different
lever: FM's interaction term is a fixed closed-form bilinear function of
the embeddings; a small MLP on the same embeddings can learn interaction
patterns FM's form cannot represent at all, no matter how big k gets. So
this isn't "more capacity" in the sense the organizer already ruled out --
it's a different capacity axis entirely. Also motivated by iteration
8's finding that several *additive signal* changes (aux tasks, history
attention) couldn't clear the noise floor: this direction instead changes
the FUNCTIONAL FORM of the interaction itself, a bigger structural lever.

Implementation: pipeline/model.py adds FMDeepFM(FM). concat = V[X]
reshaped to (B, n_fields*k) -- the same 5 field embeddings FM's bilinear
term already uses, just concatenated instead of pairwise-interacted --
through Dense(hidden=32, relu) -> Dense(1) -> z_dnn, added on top of the
base FM logits (z_total = z_fm + z_dnn). Both step() and predict()
overridden (forward pass changed). DNN weights (W1/b1/W2/b2) get their own
Adam moments/step counter (t_dnn), same pattern as FMMultiTask's aux head.
Full backprop through the 2-layer MLP verified against finite differences
before running anything for real (max relative error ~7e-8 to ~6e-7 across
V/W1/b1/W2/b2 -- see conversation).

Given iteration 8's lesson (single-seed "kept" decisions are meaningless
below ~0.0008), this was multi-seed evaluated from the start, not
single-seed then checked later:

| seed | primary |
|---|---|
| 0 | 0.6041 |
| 1 | 0.6045 |
| 2 | 0.6039 |
| **mean** | **0.60419** (std 0.00031) |

vs. baseline's 3-seed mean 0.60144 (std 0.00034). Gap = **+0.00275**, about
8x either config's own seed std, and 3.4x the organizer's published 0.0008
baseline std. This is the first result in the whole run that clears the
noise floor by a wide margin instead of sitting inside it.

Convergence is also much faster: best epoch is 3-4 (vs. baseline's ~15+),
consistent with the DNN head learning useful nonlinear interaction
patterns quickly once V starts organizing, rather than needing many epochs
of fine per-field tuning.

Decision: KEEP as new best, on solid (multi-seed) footing this time.
Checkpoint saved (seed 0). Natural next steps if continuing: (a) a small
hidden-size sweep (16/32/64) to check 32 wasn't a lucky pick, (b)
combining this with iteration 3's multitask aux signal, now that we have a
validated, robust base to build a compound hypothesis on top of (unlike
iteration 7's compound, which was built on two noise-level pieces).
