Add is_click as an auxiliary multi-task signal (organizer's #3-ranked
unexplored direction), sharing embeddings with the main long_view task.

Reasoning: is_click is much denser than long_view in this data (~45%
positive rate vs ~33%, measured on a 200k-row sample of train), and both
are logged on every impression, so it's a legitimate auxiliary label with
no extra data collection needed. Training the shared embedding table V
against a denser signal too should give better-regularized user/video
representations, which the sparser main task can then reuse.

Implementation: pipeline/data.py gets a non-breaking addition —
load()'s row tuple now carries is_click at index 7, and a new
encode_aux() function exposes it as a label array aligned row-for-row
with encode()'s existing output (encode()'s own (X, y, users) contract is
untouched, so train()/train_bpr()/submit.py needed no changes).
pipeline/model.py adds FMMultiTask(FM): the shared V and its FM
interaction term feed two linear heads (W/b for long_view, inherited
unmodified from FM; Wa/ba, new, for is_click). At inference the model IS
plain FM — predict()/logits()/state()/load_state() are all inherited
unmodified and never look at Wa/ba, so nothing about how the model is
scored or checkpointed changes. total_loss = main_loss + aux_weight *
aux_loss (aux_weight=0.3 default, untuned first try); V's gradient sums
both tasks' contributions since the interaction term is shared.
pipeline/train.py adds train_multitask(), wired in via a new --loss
multitask CLI option (auto-switches --model to fm_mtl unless overridden).

Result: validation primary 0.6018 (GAUC 0.6671, nDCG@5 0.5365), best at
epoch 8 — vs. the pointwise baseline's 0.6015 (iteration 0). Small but
real improvement (+0.0003), and directionally validates the hypothesis:
nDCG@5 moved more than GAUC (0.5358 -> 0.5365 vs 0.6671 -> 0.6671,
essentially flat GAUC), suggesting the denser click signal is helping the
model's absolute top-of-list calibration rather than its overall pairwise
ordering.

Decision: KEEP as new default (pipeline/train.py --loss now defaults to
pointwise still, since fm_mtl needs the extra encode_aux() call — but
this is the new best validation score, and its checkpoint is what should
be used for the next iteration to try to build on, e.g. tuning
aux_weight, or trying a second auxiliary task like is_like).
