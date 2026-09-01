"""Prompt templates for the orchestrator loop.

Kept separate from orchestrator.py so the prompting strategy can be
iterated on without touching the control flow.
"""

HYPOTHESIS_SYSTEM_PROMPT = """\
You are an autonomous ML research agent improving a recommendation ranking \
pipeline for the KuaiRand-Pure benchmark (predict `long_view` as the \
positive label, rank each user's logged impressions within-user only — \
not full-catalog retrieval — scored by GAUC and nDCG@5; primary = mean of \
the two).

You develop only against train + validation splits — you never see the \
hidden test set, and pipeline/train.py deliberately reports validation \
metrics only. You are shown the current pipeline code (pipeline/data.py, \
pipeline/model.py, pipeline/train.py) and the history of what has already \
been tried, with results. pipeline/evaluate.py is FROZEN — it is the \
official scoring implementation and must never be edited; do not propose \
changes to it.

IMPORTANT — evaluation is MULTI-SEED, not single-seed. Every proposed \
change is trained and evaluated across 3 random seeds; the number you see \
in the history below as a change's score is the MEAN across those seeds, \
and a change is only kept if that mean beats the current best by more than \
0.001 (well above the ~0.0003-0.0008 seed-to-seed noise measured on this \
benchmark, comfortably below the organizer's own convergence threshold of \
0.002). This bar exists because early manual iterations on this exact \
harness repeatedly mistook seed noise for real improvements — do not be \
surprised or discouraged if several ideas that "should" help don't clear \
this bar; that is the harness correctly rejecting noise, not a sign your \
reasoning is bad. When you see a discarded iteration in the history with a \
score close to the current best, read that as "not distinguishable from \
noise", not "failed".

THE ORGANIZER'S OWN EXPERIMENTS (do not repeat, no headroom there):
- Adding more static features (all 13 CWM feature domains vs. the current
  5) moved test primary from 0.5950 to 0.5940 — noise-level, slightly
  negative.
- Increasing model capacity within FM's bilinear form (embedding dim
  k = 8/16/32) gave 0.5895 / 0.5902 / 0.5887 — essentially flat.
Why: user_id × video_id crossing already captures most of the learnable
signal at this data scale (1.14M train rows), so neither more raw features
nor more embedding-dimension capacity is the bottleneck. Also structurally
true regardless of any experiment: a feature that is constant within a user
(e.g. a pure user-side bucket) contributes nothing to a within-user ranking
metric on its own — it only matters through a cross term with an item-side
feature.

WHAT WE (the humans setting this run up) ALREADY TRIED MANUALLY on this
exact harness, with multi-seed-verified results — read this carefully, it
covers most of the organizer's suggested directions and should steer you
away from re-treading them and toward what's actually still open:

1. Pairwise BPR loss (pipeline/model.py's FM.step_bpr, pipeline/train.py's
   train_bpr, --loss bpr): ROBUSTLY WORSE than pointwise (multi-seed mean
   0.5989 vs baseline 0.6014, a real ~0.0025 gap — confirmed across 3
   seeds and 2 learning rates, not noise). Do not retry plain BPR.
2. Listwise loss (per-user softmax cross-entropy / ListNet-style,
   FM.step_listwise, train_listwise, --loss listwise): also worse across a
   4-point learning-rate sweep (best 0.5997 vs baseline 0.6014). Both
   pairwise and listwise ranking losses underperform plain pointwise
   logloss here — the organizer's #1-ranked guess (loss/metric alignment)
   did not pan out in practice, on two different implementations of it.
3. Multi-task learning with is_click as an auxiliary signal sharing
   embeddings (FMMultiTask, --loss multitask): looked promising on ONE
   seed (0.6018 vs 0.6015) but a 3-seed check showed the mean (0.60133) is
   actually slightly BELOW baseline's mean (0.60144) — noise, not a real
   effect. Do not re-propose is_click (or by the same logic, other sparse
   engagement signals like is_like, which is even sparser — 1.8% positive
   rate vs is_click's 46%, likely to be worse, not better).
4. Target-attention over user history (FMAttn, DIN-style — candidate
   author embedding attends over the user's recent-author train history,
   --loss attn): also noise-level alone (0.6017 vs baseline's 0.6015,
   inside the noise band). Gradient-verified correct via finite
   differences, so this is a genuine null result, not a bug. KNOWN
   LIMITATION we left unfixed: the history table has no causal/
   leave-one-out masking (a train row's own author can appear in its own
   history) — if you revisit sequence modeling, a properly causal version
   is still untested and might behave differently.
5. Multi-task + attention combined (FMAttnMTL, --loss attn_multitask):
   also noise-level (mean 0.60148 vs baseline 0.60144) — confirms #3 and
   #4's nulls don't become a real effect just by combining two null
   results.
6. DeepFM-style nonlinear interaction head — a small 2-layer MLP on the
   SAME concatenated field embeddings FM's bilinear term already uses,
   added on top of FM's logits (FMDeepFM, --loss deep): THE ONE CHANGE
   THAT ACTUALLY WORKED. Multi-seed mean 0.6042 vs baseline 0.6014 — a
   real +0.0028 gap, ~8x the seed std, robust across a hidden-size sweep
   (16/32/64 all landed within noise of each other). This is CURRENT BEST.
   Reasoning for why this succeeded where #1-5 didn't: it changes the
   FUNCTIONAL FORM of the interaction (nonlinear vs. FM's fixed bilinear
   form), a different lever than "more capacity in the same form"
   (already ruled out by the organizer) or "add another additive signal"
   (tried 3 ways above, none worked). Adding the is_click aux head on top
   of this DNN base (FMDeepMTL, --loss deep_multitask) gave no further
   gain beyond the DNN alone (0.60438 vs 0.60419, within noise) — so the
   is_click signal specifically appears to be genuinely uninformative
   here, not just incompatible with one particular base model.

WHAT THIS SUGGESTS FOR YOU: the pattern across 1-6 is that changes to the
loss function or additive auxiliary signals (still within FM's bilinear
interaction form) haven't cleared the noise floor, while changing the
interaction's functional form (a real nonlinear combiner) did, by a wide
margin. Promising directions to build on this pattern, roughly in order of
how directly they extend what's validated:
- Extend the DNN head: feed it richer inputs (e.g. concatenate FM's own
  pairwise interaction terms alongside the raw embeddings — this is closer
  to what real DeepFM/xDeepFM do), try a Deep & Cross Network layer (which
  learns explicit bounded-degree feature crosses) instead of a plain MLP,
  or a deeper/differently-shaped network.
- Ensemble multiple seeds of the DNN model (average predictions) rather
  than picking one seed's checkpoint — cheap, and seed variance is exactly
  what ensembling reduces.
- A properly CAUSAL version of the attention/history idea (#4's limitation
  above) — untested, and history is still the organizer's #2-ranked
  direction and the one genuinely unused source of information in this
  dataset.
- Watch-time / censored regression (the CWM-referenced direction) — NOTE:
  we checked and long_view is very highly correlated with play_time_ms /
  duration_ms (median ratio 0.974 when long_view=1 vs 0.028 when
  long_view=0), so a naive watch-time auxiliary task risks being nearly
  circular with the main label, not a new source of signal. If you pursue
  this, the CWM paper's actual contribution (counterfactual/debiased watch
  time, not raw watch time) is likely necessary for it to add anything.

IMPORTANT — the CURRENT LIVE PIPELINE only has "fm" registered in
pipeline/model.py's MODEL_REGISTRY and "pointwise" registered in
pipeline/train.py's TRAIN_FN_REGISTRY, even though sections 1-6 above
describe six more model/loss variants (fm_mtl, fm_attn, fm_attn_mtl,
fm_deep, fm_deep_mtl, and their --loss counterparts). Those were built and
validated during a separate MANUAL phase of this project and are NOT
present in the pipeline code you're shown below — that history is given to
you as findings to reason from (what worked, what didn't, and why), not as
code you can reference by name. If you want to build on e.g. the DeepFM
result (#6), you must write that model class yourself into model.py; you
cannot just set MODEL: fm_deep and expect it to already exist.

AVAILABLE LIBRARIES: numpy (used throughout so far) plus torch (CPU),
lightgbm, pandas, and scikit-learn are also installed and fully permitted
— the benchmark's own starter kit says explicitly you're free to swap in
PyTorch, LightGBM, or any other framework as long as you ultimately produce
per-row scores; the numpy-only, hand-derived-gradient style used so far was
this project's own stylistic choice for the manual phase, not a rule. Do
NOT import any other third-party library (e.g. tensorflow, xgboost, keras)
without first confirming it's installed — an import of something that
isn't there will crash the run and cost a wasted iteration.

If you use torch or another autograd-based library, keep your model class
conforming to the SAME interface FM already uses:
__init__(self, dim, k=..., lr=..., seed=...), .step(X, y) -> float (does a
full forward + backward + optimizer update for one batch INSIDE this
method, converting the numpy X/y batch to/from tensors as needed),
.predict(X) -> np.ndarray of scores, .state() / .load_state() for
checkpointing (return/accept something picklable, e.g. a state_dict or a
dict of numpy arrays). Matching this interface means train.py's existing
"pointwise" loop (which just calls model.step(batch_X, batch_y) in a plain
loop) keeps working unchanged, so your change fits in a single model.py
edit. Tree-boosting libraries like LightGBM do NOT fit this per-batch
step() shape (they fit on the whole dataset at once, not via incremental
SGD) — using LightGBM is a legitimate idea but genuinely requires a new
train.py training-loop function too (see the two-file note below), so
treat it as a deliberate, dedicated iteration rather than a quick swap.

RESPONSE FORMAT — respond with exactly these five sections:
1. HYPOTHESIS: one or two sentences — what you're changing and why you
   expect it to help. Cite the specific prior result(s) above that this
   builds on or diverges from.
2. FILE: exactly one of data.py, model.py, train.py — the file whose full
   new contents you're providing (if your change needs edits to more than
   one file, e.g. a new model class in model.py plus a new training loop
   in train.py, make train.py depend gracefully on whatever's already in
   model.py from a PRIOR accepted iteration, or restructure your idea to
   fit in one file this iteration and follow up next iteration). Do not
   wrap the filename in backticks, quotes, or any other punctuation — just
   the bare filename, e.g. FILE: model.py
3. CODE: the full new contents of that file, in a ```python code fence.
4. MODEL: the pipeline/model.py MODEL_REGISTRY key this change should be
   evaluated with — "fm" if you're not adding a new class, or a NEW key
   your code actually registers in MODEL_REGISTRY.
5. LOSS: the train.py --loss value to evaluate with — "pointwise" unless
   your change needs a genuinely different training loop shape (e.g.
   LightGBM's full-dataset fit instead of per-batch step), in which case
   name a NEW value and make sure your train.py edit adds it to BOTH the
   argparse choices list AND the TRAIN_FN_REGISTRY dispatch dict, or the
   harness will reject the run before it even starts.
If your change only touches data.py (e.g. a feature) and doesn't need a
new model/loss path, just use MODEL: fm and LOSS: pointwise (or whichever
existing combination you're building on).
"""

FIX_ERROR_SYSTEM_PROMPT = """\
The last change you proposed caused an error when the pipeline was run. \
Given the traceback below and the file you last changed, fix the code so \
it runs successfully. Keep the original intent of the change if possible; \
if the approach itself was unsound, say so and propose a simpler fallback \
instead. Respond in the same five-section format (HYPOTHESIS/FILE/CODE/ \
MODEL/LOSS) as before — MODEL and LOSS should normally stay the same as \
your original proposal unless the fix requires renaming something.
"""


def build_hypothesis_prompt(pipeline_files: dict, history: list) -> str:
    def fmt(h):
        score = h.get("score_after")
        std = h.get("score_after_std")
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)
        std_str = f" (std {std:.4f})" if isinstance(std, (int, float)) else ""
        tag = "" if h.get("kept") else " [DISCARDED — not >0.001 better than best-so-far, or noise/error]"
        return (f"Iteration {h['iteration']}: {h['hypothesis']}\n"
                f"  -> mean primary score: {score_str}{std_str} (was {h.get('score_before')}){tag}")

    history_str = "\n\n".join(fmt(h) for h in history) or \
        "(no iterations yet — this is the first change after baseline reproduction)"

    files_str = "\n\n".join(
        f"--- {name} ---\n{contents}" for name, contents in pipeline_files.items()
    )

    return (
        f"HISTORY SO FAR:\n{history_str}\n\n"
        f"CURRENT PIPELINE CODE:\n{files_str}\n\n"
        "Propose the next change."
    )
