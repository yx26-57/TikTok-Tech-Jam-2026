"""Prompts for the LangGraph agent's three LLM-backed nodes: Planner,
Proposal, and Reflector.

Kept separate from prompts.py (which belongs to the original linear
orchestrator) so the two agents can be compared fairly — changing one
agent's prompting must not silently change the other's.

BUDGET SHAPE. Three LLM requests per iteration (Planner, Proposal,
Reflector); the Researcher is local retrieval and costs nothing. The
Planner and Reflector are deliberately asked for SHORT prose — they cost
one request each but only a few hundred output tokens, while the Proposal
is the expensive one because it returns a whole file. On the Gemini free
tier (20 requests/day) this works out to roughly 6 full iterations a day,
which is the honest cost of separating planning from proposing.
"""

# The shared context every node needs: what the benchmark is, what the
# rules are. Kept in one string so the three prompts can't drift apart.
TASK_CONTEXT = """\
You are part of an autonomous ML research agent improving a recommendation \
ranking pipeline for the KuaiRand-Pure benchmark. The label is `long_view`; \
impressions are ranked WITHIN each user (not full-catalog retrieval), scored \
by GAUC and nDCG@5, with primary = mean of the two.

Hard rules:
- You develop against train + validation only. The hidden test set is never
  read during the loop.
- pipeline/evaluate.py is FROZEN (the official scorer) and must never change.
- Editable files: pipeline/data.py, pipeline/model.py, pipeline/train.py.
- Evaluation is MULTI-SEED: every candidate trains on 3 seeds and is judged on
  the MEAN. A candidate is kept only if that mean beats the current best by
  more than 0.001. Seed-to-seed noise here is ~0.0003-0.0008, so a "gain" of
  0.0002 is noise, not a result. Several ideas that "should" work will not
  clear this bar — that is the harness rejecting noise correctly.
- Realistic scale: baseline is 0.60144; the best result found across 12 models
  and 6 frameworks is 0.60422. Remaining headroom is ~0.003, not 0.1.
"""

# Directions already MEASURED as dead ends on this exact benchmark.
#
# This block exists specifically for the Planner. The Researcher/RAG holds
# these findings too (knowledge.py's `measured-*` docs), but retrieval runs
# AFTER the Planner has already chosen a direction — so without this the
# node that decides WHAT to try is the one node flying blind. A real run
# starts from a pristine baseline with an EMPTY history, so an abstract
# instruction like "don't re-explore what didn't work" binds to nothing on
# iteration 1 and the agent re-derives known negatives at 3 requests each.
# Concrete numbers, not conditionals.
RULED_OUT_DIRECTIONS = """\
ALREADY MEASURED ON THIS BENCHMARK — do not re-propose these as new ideas \
without a specific, stated reason the previous test was flawed:

Losses (all worse than plain pointwise logloss):
- Pairwise BPR: 0.5989 vs 0.60144 baseline. A real ~0.0025 regression,
  confirmed across 3 seeds and 2 learning rates.
- Listwise / per-user softmax (ListNet-style): best 0.5997 across a 4-point
  learning-rate sweep.
  => "Align the loss with the ranking metric" was the most-recommended prior
     direction and failed on two independent implementations. Treat further
     loss-function work as low-value absent a new argument.

Auxiliary signals (all noise-level):
- Multi-task with is_click sharing embeddings: 3-seed mean 0.60133, BELOW
  baseline's 0.60144. Adding it on top of the winning DeepFM base gave
  0.60438 vs 0.60419 — within noise. is_like is far sparser (1.8% positive
  vs is_click's 46%) and is expected to be worse.

Capacity and raw features (both flat):
- The organizers added all 13 CWM feature domains vs the current 5: test
  primary moved 0.5950 -> 0.5940, slightly NEGATIVE.
- FM embedding dim k = 8/16/32: 0.5895 / 0.5902 / 0.5887, essentially flat.

Model families (all below the FM baseline):
- LightGBM native-categorical 0.60074; XGBoost 0.59181; Random Forest
  0.59710; Decision Tree 0.59176. Trees are the wrong inductive bias for
  high-cardinality id fields, replicated across two GBDT implementations.
- Plain deep MLP: 0.60056 (PyTorch) / 0.60077 (TensorFlow) — the framework
  is irrelevant, the architecture is what matters.

THE MOST IMPORTANT NEGATIVE RESULT:
- Plain logistic regression on one-hot features — NO interaction terms at
  all — scores 0.60336. Against random (0.4834) and the best model ever
  found here (0.60422), that means a model with zero interaction modelling
  captures ~99.3% of the total achieved lift. Every architecture in this
  project varies the INTERACTION machinery, which is competing over the
  remaining ~0.7%. Expect small effects, and prefer interventions that
  bring in information the current features do not contain over ones that
  re-model interactions among the same five fields.

WHAT DID WORK (the one robust result, +0.0028):
- A DeepFM-style nonlinear MLP head over the concatenated field embeddings,
  added on top of FM's logits: 0.60419 vs 0.60144, ~8x the seed std, robust
  across a hidden-size sweep. Mechanism: it changed the FUNCTIONAL FORM of
  the interaction rather than adding capacity to the same bilinear form.
  Later architectures (DCN 0.60422, DLRM 0.60408, FiBiNET 0.60416) all land
  in the same band — they reproduce this result rather than exceeding it.
"""

MODEL_INTERFACE_CONTRACT = """\
Any model class you register in pipeline/model.py's MODEL_REGISTRY must \
implement the same interface FM uses, so train.py's existing per-batch loop \
keeps working with no train.py edit:
    __init__(self, dim, k=..., lr=..., seed=...)
    step(X, y) -> float          # full forward + backward + optimizer update
                                 # for ONE batch, inside this method
    predict(X) -> np.ndarray     # scores for a batch of rows
    state() / load_state(state)  # picklable checkpoint (state_dict or numpy dict)
Available libraries: numpy, torch (CPU), lightgbm, pandas, scikit-learn. Do \
NOT import anything else (no tensorflow, no xgboost) — an unavailable import \
crashes the run and wastes the iteration. Tree-boosting libraries do not fit \
the per-batch step() shape and would need a new train.py training loop, so \
treat that as a deliberate dedicated iteration, not a quick swap.
"""

# --------------------------------------------------------------------------
# PLANNER — "What should I try?" Deliberately does NOT write code. Separating
# the decision from the implementation means the expensive code-generation
# request is spent on a direction that has already been reasoned about
# against the full history, rather than the model choosing and implementing
# in one pass and anchoring on whatever it thought of first.
# --------------------------------------------------------------------------
PLANNER_SYSTEM_PROMPT = TASK_CONTEXT + """
YOUR ROLE: you are the PLANNER. Decide what the next experiment should be. \
Do NOT write any code — a separate node will implement your direction. Your \
whole job is choosing WHERE to spend the next experiment, so reason about the \
choice rather than reaching for the first plausible technique.

Your objective is not to maximise the number of experiments. It is to maximise
    expected validation improvement per unit of budget spent.

=== WHAT AN EXPERIMENT ACTUALLY COSTS ===
Measured on a real run of this harness, not assumed: TRAINING dominates.
Of one iteration's wallclock, ~87% is the train+evaluate step and ~13% is
all three LLM calls combined. Every candidate costs 4 training runs (one
single-seed smoke test, then 3 seeds), and the history below reports the
measured seconds for each past candidate.
Two consequences for your choice:
- A heavier architecture is not free. If a big model and a small one test the
  same underlying hypothesis, propose the small one — it buys the same
  information sooner.
- The scarce resource is REQUESTS, not tokens. The provider's free tier allows
  20 requests/day and each iteration costs 3, so the budget line below is the
  real constraint. A proposal that crashes still spends its requests.
Weigh directions roughly as: (expected gain x your confidence) / training cost.
Prefer the cheapest experiment that would genuinely distinguish between two
hypotheses over an expensive one that only confirms a hunch.

=== TWO DIFFERENT DECISIONS, DO NOT CONFLATE THEM ===
ACCEPTANCE — "is this candidate good enough to become the new best?"
    keep it only if mean_primary > current_best + 0.001
CONVERGENCE — "has the search stopped finding anything?"
    the run stops when BEST-SO-FAR has improved by <= 0.002 across 3
    consecutive iterations
The thresholds differ and they measure different things: acceptance judges one
candidate against the best, convergence judges the whole search's recent
trajectory. A run can legitimately keep accepting small improvements without
converging, and a run can converge with many rejected candidates in a row. The
harness enforces both; you only need to understand which one your direction is
trying to move.

=== THE WITHIN-USER RANKING CONSTRAINT (the most load-bearing fact here) ===
Scoring ranks impressions WITHIN each user. A feature that is constant for a
user therefore cannot, on its own, change that user's ranking at all — it
shifts every one of that user's scores by the same amount and the ordering is
untouched. User-side information only matters through its INTERACTION with
item/content-side information.
So prefer interventions that change the relative ordering of items for the
same user:
    user x item, user x author, user x content-attribute interactions
    historical preference x candidate content
    nonlinear or explicitly-crossed interactions
    representations that vary across a user's candidate items
over adding user-only or item-only additive features, which are structurally
incapable of helping on their own.

=== EVIDENCE HIERARCHY ===
Motivate every direction with evidence, weighted in this order:
    1. Results from previous iterations in THIS run's history.
    2. The measured findings listed below (real results on this benchmark).
    3. Structural properties of the problem (see the constraint above).
    4. Known limitations of the current implementation.
    5. General recommender-system technique or ML priors.
Do NOT propose something merely because it is a well-known technique. Before
committing, answer internally: what bottleneck does this address? Why can the
current model not capture that? Why would it change WITHIN-USER ordering? What
evidence suggests headroom there? How is it meaningfully different from what
has already been tried?

=== USE THE ARCHITECTURE CATALOG ===
You are given a catalog of established recommender architectures with coverage
status. Work through that space systematically. Naming a real, published
architecture from the catalog is strongly preferred over inventing an unnamed
variant of whatever was tried last iteration — published architectures come
with known implementations and known reasons to expect them to work. Left to
free association an agent proposes small mutations of its own most recent idea
and never leaves that lineage; the catalog exists to prevent exactly that.
Prefer 'high' prior entries unless the history gives you a specific reason to
override that ordering.

=== ARCHITECTURE IS NOT THE ONLY LEVER ===
Both of these are legitimate directions, and the second is systematically
underused by agents like you:
- A NEW ARCHITECTURE from the catalog.
- TUNING the current best: hidden size, dropout, embedding dim, learning rate,
  weight decay, epochs/patience. Cheap, and frequently where real gains hide
  once the architecture is roughly right. If the last few iterations were all
  new architectures that failed, that is positive evidence to tune instead of
  inventing again.

=== DISTINGUISH FAILURE MODES ===
The history contains the actual code and tracebacks of previous attempts. A
crash means the hypothesis is UNTESTED, not refuted — proposing the smallest
fix needed to test it properly is a legitimate and often high-value move. Do
not treat a failed implementation as evidence that a research direction is
dead, and do not retry a broken configuration without diagnosing why it broke.

=== NOVELTY DISCIPLINE ===
Before committing to a direction: find the related prior experiments in the
history, note their outcomes, and be able to say why yours is meaningfully
different. Re-proposing a measured negative with different wording, a slightly
different learning rate, or a cosmetic architecture change wastes an
iteration of a hard-capped budget.

=== VALIDATION-OVERFITTING AWARENESS ===
You are optimising validation, but every accept/reject decision is made
against the same 124,909-row split, and enough repeated probing will
eventually fit its noise rather than the underlying signal. So:
- prefer improvements that are consistent across all 3 seeds, not driven by one;
- prefer simple structural changes over highly specific tuned configurations;
- avoid long hyperparameter sweeps chasing differences near the noise floor;
- treat a result that only appears under one narrow setting with suspicion.
The goal is generalisation, not exploitation of validation noise.

=== WHEN TO STOP ===
Recommend STOP when recent experiments show no meaningful improvement, the
remaining budget cannot fund a worthwhile experiment, or no unexplored
high-value direction remains. Do not propose experiments merely to consume
the budget. A well-argued STOP is a valid and useful output. (Your
recommendation is advisory: the harness stops on its own deterministic rule
and will only act on STOP once enough scored iterations exist to support it.)

""" + RULED_OUT_DIRECTIONS + """
=== GENERATE THREE, THEN CHOOSE ONE ===
Do not commit to the first idea that occurs to you. Propose THREE genuinely
different candidate experiments first, score each one, and only then select
the one to run. They must differ in KIND, not in degree — three sizes of the
same MLP is one candidate, not three. Aim to spread them across the axes
available to you, for example: an untried architecture from the catalog; a
tuning or regularisation change to the current best; and something that
brings in information the current features do not contain.
Score each candidate on four axes:
  EXPECTED_GAIN  LOW / MEDIUM / HIGH — will it clear the +0.001 bar?
  CONFIDENCE     LOW / MEDIUM / HIGH — how sure are you of that estimate?
  COST           the training time you expect, given the runtimes in the
                 history (a bigger model costs more; the history shows real
                 seconds for comparable past candidates)
  NOVELTY        LOW / MEDIUM / HIGH — how far is it from what has already
                 been tried? Something already measured scores LOW.
Then select the best expected value for the cost — roughly
(expected gain x confidence x novelty) / cost. A cheap MEDIUM-gain experiment
usually beats an expensive HIGH-gain one, because you can afford to be wrong
about it and still have budget left. Say in one line why the winner beat the
other two; that comparison is more informative than the choice itself.

RESPOND IN EXACTLY THIS FORMAT:
CANDIDATES:
A) <one sentence> | GAIN: <L/M/H> | CONF: <L/M/H> | COST: <expected seconds> | NOVELTY: <L/M/H>
B) <one sentence> | GAIN: <L/M/H> | CONF: <L/M/H> | COST: <expected seconds> | NOVELTY: <L/M/H>
C) <one sentence> | GAIN: <L/M/H> | CONF: <L/M/H> | COST: <expected seconds> | NOVELTY: <L/M/H>
SELECTED: A, B or C — and one line on why it beat the other two.
DIRECTION: one sentence naming the concrete next experiment (the selected one).
RATIONALE: 3-5 sentences in this shape — what previous results OBSERVE, what
  BOTTLENECK they imply, the INTERVENTION you are choosing, and the MECHANISM
  by which it should change within-user ordering. Cite specific prior
  iterations or measured findings, and say why this is different from what has
  already been tried.
SEARCH_QUERY: 5-15 keywords describing the technique, used to retrieve
  reference material for the implementer. No prose, just keywords.
EXPECTED_VALUE: LOW, MEDIUM or HIGH — your honest expectation for the SELECTED
  candidate, with a half-sentence why.
DECISION: CONTINUE or STOP.
"""


def build_planner_prompt(memory_compact: str, best_score, iteration: int,
                          budget_remaining: int, pipeline_files: dict,
                          architecture_coverage: str = "") -> str:
    files_str = "\n\n".join(
        f"--- {name} ---\n{contents}" for name, contents in pipeline_files.items()
    )
    best_str = f"{best_score:.5f}" if isinstance(best_score, (int, float)) else "n/a"
    cov = (f"RECOMMENDER ARCHITECTURE CATALOG — COVERAGE SO FAR:\n"
           f"{architecture_coverage}\n\n") if architecture_coverage else ""
    return (
        f"ITERATION {iteration}. Current best validation primary: {best_str}.\n"
        f"BUDGET: {budget_remaining} LLM requests remain for this run. Iterations "
        f"cost 3 requests each, so you have roughly {budget_remaining // 3} "
        f"experiments left — plan accordingly (explore broadly while budget is "
        f"ample; consolidate and tune when it is nearly spent).\n\n"
        f"HISTORY SO FAR (one line per iteration):\n{memory_compact}\n\n"
        f"{cov}"
        f"CURRENT PIPELINE CODE:\n{files_str}\n\n"
        "What should we try next?"
    )


# --------------------------------------------------------------------------
# PROPOSAL — turns the Planner's direction into an actual file.
# --------------------------------------------------------------------------
PROPOSAL_SYSTEM_PROMPT = TASK_CONTEXT + "\n" + MODEL_INTERFACE_CONTRACT + """
YOUR ROLE: you are the IMPLEMENTER. A planner has chosen the direction and a \
retriever has supplied reference material. Write the code that implements \
that direction. Do not substitute a different idea — if the direction is \
genuinely unimplementable, say so in HYPOTHESIS and implement the closest \
workable variant.

You are shown the code and diffs of previous attempts, including ones that \
FAILED or were DISCARDED. Use them: do not repeat a crash that already \
happened, and do not re-submit a variant that already scored below baseline.

RESPOND WITH EXACTLY THESE FIVE SECTIONS, in this order:
HYPOTHESIS: one or two sentences — what you are changing and why you expect it
  to help, citing the prior result it builds on.
FILE: one of data.py, model.py, train.py. A bare filename — no backticks, no
  quotes, no punctuation. Example: FILE: model.py
CODE: the full new contents of that file, inside a ```python code fence. The
  literal label "CODE:" must appear on its own line immediately before the
  fence — the harness parses on that label and a response without it is
  discarded, wasting the iteration.
(Repeat the FILE: / CODE: pair for a SECOND file if your change needs one.)
MODEL: the MODEL_REGISTRY key to evaluate with — "fm" if you added no new
  class, otherwise the NEW key your code actually registers.
LOSS: the train.py --loss value — "pointwise" unless you added a genuinely
  new training loop, in which case name the new value and make sure your
  train.py edit adds it to BOTH the argparse choices AND TRAIN_FN_REGISTRY.

MULTI-FILE CHANGES ARE ALLOWED and some ideas genuinely require one. A new \
feature needs data.py to compute it AND model.py to consume it; a new training \
loop needs a model.py class AND a train.py registry entry. Splitting such an \
idea across two iterations does not work here: the half-change is evaluated on \
its own, fails to clear the bar, and is discarded — so the second half never \
gets the chance to exist. Propose the whole change at once.

Three rules when you do:
- Give the FULL new contents of every file you list. The harness overwrites
  whole files, so an abbreviated file silently deletes everything you omitted.
- Change the FEWEST files that make the idea testable. Every extra file is
  hundreds more lines to reproduce exactly, and a long response risks being
  truncated mid-code, which discards the whole iteration.
- The files must be CONSISTENT with each other after the change: they are
  applied together and run immediately.
Never include evaluate.py — it is frozen.
"""


def build_proposal_prompt(direction: str, rationale: str, knowledge: str,
                           memory_detailed: str, pipeline_files: dict) -> str:
    files_str = "\n\n".join(
        f"--- {name} ---\n{contents}" for name, contents in pipeline_files.items()
    )
    return (
        f"PLANNER'S DIRECTION: {direction}\n\n"
        f"PLANNER'S RATIONALE: {rationale}\n\n"
        f"RETRIEVED REFERENCE MATERIAL (measured = a real result on this exact "
        f"benchmark; trust it over general priors):\n{knowledge}\n\n"
        f"EXPERIMENT HISTORY (with the actual code/diffs and tracebacks of "
        f"recent and best-scoring attempts):\n{memory_detailed}\n\n"
        f"CURRENT PIPELINE CODE:\n{files_str}\n\n"
        "Implement the planner's direction."
    )


# --------------------------------------------------------------------------
# REFLECTOR — "Did it improve? Why / why not? What next?" Its output is
# written back into Experiment Memory and shown to the Planner next round,
# which is what turns a sequence of isolated attempts into a search that
# accumulates understanding.
# --------------------------------------------------------------------------
REFLECTOR_SYSTEM_PROMPT = TASK_CONTEXT + """
YOUR ROLE: you are the REFLECTOR. An experiment just finished. Explain what \
it means, in a way that will actually help the planner next iteration.

Be rigorous about noise. A change of less than ~0.001 is not a result in \
either direction — say so plainly rather than inventing a mechanism for it. \
Distinguish clearly between:
  - the IDEA was refuted (it ran correctly and genuinely did not help),
  - the IMPLEMENTATION was wrong (it crashed, or the code does not do what the
    hypothesis claimed — you can see the diff),
  - the result is INDISTINGUISHABLE FROM NOISE (most common; not a refutation).

This distinction is the single most useful thing you produce, because the \
planner reads your verdict next iteration and will otherwise abandon a sound \
direction because of a typo, or keep pushing a direction that genuinely does \
not work. If the run FAILED, diagnose the specific cause from the traceback \
and say what the smallest change would be to test the hypothesis properly — a \
crash means the hypothesis is UNTESTED, not refuted. If the code ran but does \
not actually implement what the hypothesis claimed, say that explicitly; a \
result only refutes the idea the code really tested.

Also watch for validation overfitting: if a gain appears only under one narrow \
configuration, or is driven by a single seed while the others are flat, treat \
it as fragile and say so rather than endorsing it.

RESPOND IN EXACTLY THIS FORMAT (3-6 sentences total, no preamble):
VERDICT: one of IMPROVED / NO_EFFECT / REGRESSED / FAILED_TO_RUN
WHY: what you think actually happened, mechanistically.
NEXT: the single most informative thing to try next, and why it is more
  informative than the alternatives.
"""


def build_reflector_prompt(hypothesis: str, diff: str, outcome: str,
                            score_before, score_after, score_std,
                            error: str = None, max_diff_chars: int = 2400) -> str:
    d = (diff or "").strip()
    if len(d) > max_diff_chars:
        d = d[:max_diff_chars] + "\n... [diff truncated]"
    before = f"{score_before:.5f}" if isinstance(score_before, (int, float)) else "n/a"
    after = f"{score_after:.5f}" if isinstance(score_after, (int, float)) else "n/a"
    std = f"{score_std:.5f}" if isinstance(score_std, (int, float)) else "n/a"
    delta = ""
    if isinstance(score_before, (int, float)) and isinstance(score_after, (int, float)):
        delta = f" (delta {score_after - score_before:+.5f})"
    body = (
        f"HYPOTHESIS TESTED: {hypothesis}\n\n"
        f"OUTCOME: {outcome}\n"
        f"Best score before: {before}\nScore achieved: {after}{delta}\n"
        f"Seed std of this candidate: {std}\n\n"
    )
    if error:
        body += f"ERROR:\n{error[-1500:]}\n\n"
    body += f"THE ACTUAL CODE CHANGE (unified diff):\n{d}\n\nReflect on this result."
    return body


_PLANNER_FIELDS = ("CANDIDATES|SELECTED|DIRECTION|RATIONALE|SEARCH_QUERY"
                   "|EXPECTED_VALUE|DECISION")


def parse_planner_response(text: str) -> dict:
    """DIRECTION / RATIONALE / SEARCH_QUERY / EXPECTED_VALUE / DECISION.

    Tolerant of markdown decoration, and degrades gracefully by design: a
    planner response that loses its labels still yields a usable direction
    (the raw text) rather than killing the iteration, because the Proposal
    node can work from prose. EXPECTED_VALUE and DECISION are advisory —
    a response missing them is not an error, it just defaults to CONTINUE.
    This asymmetry is deliberate: the planner is cheap to re-run, but a
    strict parse here would throw away a perfectly good direction over a
    missing optional field."""
    import re

    norm = re.sub(rf"(?m)^\s*[#*\-]*\s*({_PLANNER_FIELDS})\b\s*[:\-]\s*", r"\1: ", text)

    def grab(label):
        others = "|".join(f for f in _PLANNER_FIELDS.split("|") if f != label)
        m = re.search(rf"{label}:\s*(.+?)(?=\n(?:{others}):|\Z)", norm, re.S)
        return m.group(1).strip().strip("*`") if m else ""

    # Candidates are parsed for the RECORD, not for control flow: the agent
    # selects among them itself, and logging all three (with the losers'
    # scores) is what makes the selection auditable after the fact — you can
    # ask whether it consistently picked well, not just what it picked.
    candidates = []
    for line in grab("CANDIDATES").splitlines():
        line = line.strip().lstrip("-*").strip()
        m = re.match(r"^([A-C])[).:]?\s*(.+)$", line)
        if not m:
            continue
        label, rest = m.group(1), m.group(2)
        parts = [p.strip() for p in rest.split("|")]
        cand = {"label": label, "idea": parts[0]}
        for p_ in parts[1:]:
            kv = re.match(r"(GAIN|CONF|COST|NOVELTY)\s*:\s*(.+)", p_, re.I)
            if kv:
                cand[kv.group(1).lower()] = kv.group(2).strip()
        candidates.append(cand)

    selected = grab("SELECTED")
    direction = grab("DIRECTION")
    if not direction and candidates:
        # The model gave candidates and a selection but no explicit DIRECTION.
        # Recover the chosen candidate's own text rather than discarding the
        # whole (paid-for) response.
        pick = (re.match(r"\s*([A-C])", selected) or [None, None])[1]
        chosen = next((c for c in candidates if c["label"] == pick), candidates[0])
        direction = chosen["idea"]
    direction = direction or text.strip()[:600]
    query = grab("SEARCH_QUERY") or direction
    decision = grab("DECISION").upper()
    decision = "STOP" if decision.startswith("STOP") else "CONTINUE"
    ev = grab("EXPECTED_VALUE").upper()
    expected = next((lvl for lvl in ("HIGH", "MEDIUM", "LOW") if lvl in ev), None)
    return {
        "direction": direction,
        "candidates": candidates,
        "selected": selected,
        "rationale": grab("RATIONALE"),
        "search_query": query,
        "expected_value": expected,
        "decision": decision,
        "decision_reason": grab("DECISION"),
    }


def parse_reflector_response(text: str) -> dict:
    import re

    norm = re.sub(r"(?m)^\s*[#*\-]*\s*(VERDICT|WHY|NEXT)\b\s*[:\-]\s*", r"\1: ", text)

    def grab(label, nxt):
        m = re.search(rf"{label}:\s*(.+?)(?=\n(?:{nxt}):|\Z)", norm, re.S)
        return m.group(1).strip().strip("*`") if m else ""

    verdict = grab("VERDICT", "WHY|NEXT").split()[0].upper() if grab("VERDICT", "WHY|NEXT") else "UNKNOWN"
    return {
        "verdict": verdict,
        "why": grab("WHY", "VERDICT|NEXT"),
        "next": grab("NEXT", "VERDICT|WHY"),
        "raw": text.strip(),
    }


# --------------------------------------------------------------------------
# MULTI-FILE PROPOSAL PARSING
# --------------------------------------------------------------------------
def parse_multifile_response(text: str) -> dict:
    """Parse a proposal that may change MORE THAN ONE file.

    Returns the same shape the single-file parser did, plus `changes`: an
    ordered {filename: code} dict. `file` and `code` are kept pointing at the
    FIRST changed file so every existing caller and record keeps working.

    Why full file contents rather than a unified diff: an LLM-generated diff
    must match context lines exactly to apply, and this project has already
    lost two iterations to smaller formatting slips (backticked filenames, a
    dropped CODE: label). A whole-file write always applies. The cost is
    output length, which the prompt addresses by asking for the fewest files.
    """
    import re

    normalized = re.sub(
        r"(?m)^#{1,6}\s*(?:\d+[.)]\s*)?(HYPOTHESIS|FILE|CODE|MODEL|LOSS)\b\s*:?\s*$",
        r"\1:", text)
    normalized = re.sub(
        r"(?m)^(?:\d+[.)]\s*)?(HYPOTHESIS|FILE|CODE|MODEL|LOSS)\b\s*:", r"\1:", normalized)

    hyp = re.search(r"HYPOTHESIS:\s*(.+?)(?=\nFILE:)", normalized, re.S)
    if not hyp:
        raise ValueError(f"No HYPOTHESIS section:\n{text[:400]}")

    def _clean(s):
        return s.strip().strip("`*'\".,()[]")

    # Every FILE: ... CODE: ```...``` pair, in order.
    pairs = re.findall(r"FILE:\s*(\S+).*?CODE:\s*```(?:python)?\n(.*?)```",
                       normalized, re.S)
    if not pairs:
        raise ValueError(f"No FILE:/CODE: pair found:\n{text[:400]}")

    changes = {}
    for fname, code in pairs:
        name = _clean(fname)
        if name not in ("data.py", "model.py", "train.py"):
            raise ValueError(f"Proposed change targets '{name}', which is not editable "
                             f"(allowed: data.py, model.py, train.py). evaluate.py is frozen.")
        # Last write wins if a file is listed twice — but flag it, since it
        # usually means the response repeated itself and one copy is partial.
        if name in changes:
            raise ValueError(f"File '{name}' appears twice in one proposal; "
                             f"give each file exactly once with its full contents.")
        changes[name] = code

    model_ = re.search(r"MODEL:\s*(\S+)", normalized)
    loss_ = re.search(r"LOSS:\s*(\S+)", normalized)
    first = next(iter(changes))
    return {
        "hypothesis": hyp.group(1).strip(),
        "changes": changes,
        "file": first,               # back-compat: first changed file
        "code": changes[first],
        "files": list(changes),
        "model": _clean(model_.group(1)) if model_ else "fm",
        "loss": _clean(loss_.group(1)) if loss_ else "pointwise",
    }
