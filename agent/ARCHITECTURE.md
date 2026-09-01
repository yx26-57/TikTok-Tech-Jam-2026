# Agent architecture

Two agents live in this repo. Both are runnable; neither replaces the other.

| | `orchestrator.py` (linear) | `graph_agent.py` (LangGraph) |
|---|---|---|
| control flow | one `while True:` loop | 11-node `StateGraph` |
| LLM requests / iteration | 2 (propose, fix-on-error) | 3 (plan, propose, reflect) |
| planning | fused with implementation | separate `Planner` node |
| history shown to LLM | hypothesis + score | + code diffs, tracebacks, reflections |
| pre-flight checks | none | `Validator` node (AST, registry, imports, budget) |
| learning across iterations | none | `Reflector` writes back into memory |
| status | validated baseline, produced the real results | new; mock-validated end to end |

`orchestrator.py` is deliberately kept unchanged as the control. Comparing
a new agent against a moving baseline proves nothing.

## The graph

```
Experiment Memory ─→ Planner ─→ Researcher/RAG ─→ Experiment Proposal
                                                          │
                                                          ▼
                                                  Experiment Validator
                                                    │            │
                                              valid │            │ invalid
                                                    ▼            │
                                          Deterministic ML       │
                                                    │            │
                                                    ▼            │
                                               Evaluator         │
                                                    │            │
                                                    ▼            │
                                               Reflector         │
                                              │         │        │
                                     improved │         │ failed │
                                              ▼         ▼        ▼
                                        Checkpoint     Recovery ←┘
                                              │         │
                                              └────┬────┘
                                                   ▼
                                          Convergence Check
                                            │           │
                                   continue │           │ stop
                                            └─→ Memory  END
```

Verified wiring (`app.get_graph().edges`) matches this exactly — see
`test_graph_nodes.py`.

## Nodes

**Experiment Memory** (`memory.py`) — append-only record of every
iteration: hypothesis, config, metrics, outcome, error, reflection, *and
the actual code diff*. `render_for_prompt()` spends context where it
teaches: the current-best iteration and the last 3 iterations get their
full diff (or traceback); older ones degrade to a summary line so long
runs don't blow the context window.

**Planner** (LLM, ~1.2k tokens) — "what should I try?" Writes no code.
Sees the compact history, the current best, and its *remaining request
budget*, so it can explore early and consolidate late. Explicitly prompted
that tuning an existing winner is as legitimate as inventing a new
architecture — the linear agent never once proposed a hyperparameter
sweep across two real runs.

**Researcher / RAG** (`knowledge.py`, **no LLM call**) — TF-IDF retrieval
over a 26-document corpus: recsys techniques, this project's own measured
results (including the negative ones), and the 12 architecture entries from
`model_zoo.py`. Made local on purpose:
request count, not tokens, is the binding constraint (Gemini free tier =
20/day), and a local corpus of measured facts beats recalled paper titles.
Deterministic, so mock replays retrieve identically.

**Architecture catalog** (`model_zoo.py`, no LLM) — 12 named recommender
architectures (NCF/NeuMF, DLRM, AutoInt, FiBiNET, NFM, AFM, DIN/DIEN,
xDeepFM/CIN, two-tower, plus the ones already measured here), each with
its distinctive structural idea, an implementation sketch against this
pipeline's `step()/predict()/state()` interface, and an honest `prior`
for *this* benchmark with the reasoning attached. `tried_keys()` diffs the
catalog against experiment memory — matching both the `MODEL:` key and
architecture names appearing in hypothesis prose — and `render_coverage()`
shows the Planner, every iteration, what is covered and what remains,
high-prior first.

This exists because coverage was the observed failure. Across two real
runs the linear agent proposed DeepFM → xDeepFM → DCN → a DCN variant: one
narrow lineage, mutating its most recent idea, never reaching whole
families that are standard on this exact problem. Nothing was steering
coverage, so nothing covered. The catalog turns "what should I try?" from
open-ended recall into working through a known space. The entries are also
registered as retrievable documents, so a planner direction naming "DLRM"
pulls DLRM's implementation guidance into the Proposal node's prompt.

**Experiment Proposal** (LLM, the expensive call) — implements the
planner's direction as a full file. Reuses the hardened
`parse_llm_response` from `orchestrator.py`.

**Experiment Validator** (no LLM) — rejects a proposal *before* spending
~2 minutes of training on it. Every check maps to a failure actually
observed in this project: non-editable target, code that doesn't parse, a
`MODEL:` key never registered in `MODEL_REGISTRY`, a new `LOSS:` not wired
into `TRAIN_FN_REGISTRY`, an unavailable import, exhausted budget.

**Deterministic ML** (no LLM) — copies the pipeline to a scratch dir,
applies the change, runs a single-seed smoke test, then the 3-seed
evaluation. The live `pipeline/` is never touched here.

**Evaluator** (no LLM) — GAUC / nDCG@5 / primary. Compares against
`best_score`, which only moves on an accepted candidate — never against
the previous candidate's score (that was a real bug in the linear agent:
a worse model was kept because it beat an even worse discarded one).

**Reflector** (LLM, ~0.9k tokens) — verdict / why / next, written back
into memory and shown to the next Planner. Runs on failures too, which is
exactly when it's most valuable. Prompted hard on noise: a <0.001 change
is "no result", not a mechanism to explain.

**Checkpoint** — promotes the change into `pipeline/` and advances
`best_score`. **Recovery** — records everything (code, traceback, reason)
and leaves `pipeline/` untouched.

**Convergence Check** — the fixed rule (below), plus a budget stop so a
run ends on its own terms instead of dying on a provider 429.

## The two fixes this design carries

**Fix #1 — measure epsilon against the right quantity** (`convergence.py`).
The competition's own `epsilon = 0.002` and `n = 3` are **kept exactly**.
What was wrong was not the constants but what they were compared against.

The old rule tested each candidate against the one immediately before it
and stopped when `all(delta <= epsilon)` across the window. Two failures
followed. First, it tested *per-step* deltas rather than improvement
*across* the window: a run making steady real gains of +0.0016 then
+0.0011 — a cumulative +0.0027, comfortably past epsilon — was scored as
"no single step exceeded 0.002, therefore plateaued". Second, `scores`
holds every evaluated candidate including discarded ones, so a failed
candidate produced a large *negative* delta that trivially satisfied
`delta <= epsilon` and actively counted as evidence *for* convergence.
Since most ideas in a healthy search fail, the rule fired fastest exactly
when the agent was exploring properly. Live cost: run 03 stopped after 5
iterations reporting `score_plateaued` while its two most recent
iterations had just improved the score.

Now the rule reads the way the spec does — "has not improved by more than
epsilon over the last N consecutive iterations" — as the **cumulative
improvement in best-so-far across the last n iterations**
(`improvement_over_last_n()`). Discarded candidates leave best-so-far flat,
contributing no progress but no false evidence of convergence either; and
accumulated progress keeps the run alive even when no individual step
clears epsilon. `epsilon` being larger than the accept threshold is
harmless under these semantics, and is what the competition specifies.

**Fix #2 — failures carry their code** (`memory.py`). The old prompt
showed one line per past iteration: the hypothesis sentence and the score.
The code was never shown, and tracebacks were logged to disk but never fed
back. So the agent could not distinguish "the idea is wrong" from "my
implementation was wrong", and nothing stopped it re-proposing a crash it
had already caused. Now discarded and errored iterations surface their
diff and traceback, labelled as such.

## Where prompt guidance lives, and why

A prompt-engineering review proposed a single ~15-section system prompt
covering objectives, history discipline, evidence hierarchy, novelty
checks, overfitting awareness, stopping criteria, and a 9-section response
format. Most of that content was right; putting it all in one call was
not, because this graph has already split planning from implementation.
Guidance was routed by which node can afford it:

| Guidance | Node | Why there |
|---|---|---|
| Within-user ranking constraint, evidence hierarchy, experiment selection, hypothesis schema (observation → bottleneck → intervention → mechanism), novelty discipline, **validation-overfitting awareness**, stopping criteria | **Planner** | It emits ~200 tokens of prose, so structured reasoning is nearly free, and it is the node that actually chooses the direction |
| Measured dead ends with real numbers (`RULED_OUT_DIRECTIONS`) | **Planner** | See below — this is the one non-negotiable |
| Implementation-failure vs. hypothesis-failure diagnosis | **Reflector** | Already its job; its verdict feeds the next Planner |
| Model interface contract, available libraries, 5-section format | **Proposal** | Kept deliberately lean |
| Compare against current best, inspect history, novelty check, `MODEL_REGISTRY` registration | **code, not prose** | `memory.py`, `model_zoo.py` and the Validator enforce these; asking politely is strictly weaker than a check that refuses |

Two decisions worth recording:

**The measured negatives must reach the Planner, not just the Researcher.**
The RAG corpus holds them, but retrieval runs *after* the Planner has
already chosen a direction — so the node deciding *what* to try was the
one node flying blind. A real run also starts from a pristine baseline
with an empty history, so an abstract instruction like "don't re-explore
what didn't work" binds to nothing on iteration 1 and the agent re-derives
known dead ends at 3 requests each. `RULED_OUT_DIRECTIONS` gives it the
actual numbers (BPR 0.5989, listwise 0.5997, multi-task 0.60133, trees all
sub-baseline, 13 extra feature domains → flat) plus the logistic-regression
result that frames the whole ceiling.

**The Proposal response format stays at five sections.** The review
proposed adding EVIDENCE, NOVELTY, EXPECTED IMPROVEMENT and DECISION
around what is already a full-file code dump. This project has lost two
real iterations to exactly that failure surface — one to backtick-wrapped
filenames, one to Gemini dropping the `CODE:` label mid-long-output — and
each costs a whole iteration of a hard-capped daily budget. Those fields
moved to the Planner, where the output is short prose and a malformed
response is cheap. `test_graph_nodes.py` asserts the proposal format never
grows.

**Advisory STOP.** The Planner may answer `DECISION: STOP`. It is honoured
only once more than `n` candidates have actually been scored, and only if
the deterministic convergence rule has not already fired — measured
evidence outranks the model's opinion, and a pessimistic first-iteration
answer can never end a run before it has produced any.

## Starting state, and the candidate-selection step

**The run starts from the validated best, not the pristine baseline**
(`agent/seed_pipeline.py`). Previously the agent began at FM (0.60144), so
its task was "beat the baseline" — achievable by re-deriving DeepFM, which
the manual phase had already established. Now:

```bash
python3 agent/seed_pipeline.py --state manual-best   # FM + validated FMDeepFM
python3 agent/graph_agent.py --base-model fm_deep ...
```

and the task becomes "beat 0.60419", which is the question worth asking.

Copying `pipeline_manual_best/` wholesale does NOT work and was checked:
that directory predates the current CLI contract — its `train.py` uses the
old `train(splits, ...)` signature with no `TRAIN_FN_REGISTRY` and no
`load_encode_cached`, and its `data.py` differs. So `seed_pipeline.py`
ports only the thing carrying the validated result: the `FMDeepFM` class,
101 lines of pure numpy subclassing `FM`, into the current pipeline.
Verified faithful — the ported class reproduces the manual phase's
per-seed scores exactly (0.60411 / 0.60453 / 0.60392, mean 0.60419), not
merely closely. It also replaces what had been ad-hoc hand resets between
runs, which is itself a reproducibility fix: a comparison between two runs
means nothing if their starting states were assembled by hand each time.

**The Planner proposes three candidates, scores them, and selects one** —
in a SINGLE call, so it costs zero extra requests. Each candidate carries
expected gain, confidence, cost (in training seconds, drawn from the
history's real runtimes) and novelty; the winner must be justified against
the other two. All three are written into memory and into the iteration's
`hypothesis.md`, so the **selection** is auditable and not just the pick —
you can ask whether the agent consistently chose well given what it
considered, which is a different question from whether its experiments
worked.

## Bugs the mock harness caught (at zero API cost)

Both were in the new graph code, found by running the whole thing against
scripted responses before spending a single real request:

1. **`state.get("error", "").startswith(...)` crashed the run.** After a
   successful iteration the `"error"` key *exists* with value `None`, so
   the `""` default never applied and `None.startswith` raised. The guard
   was a no-op anyway and is gone.
2. **The Validator rejected valid work.** Its import check used a
   hand-written allowlist of stdlib modules, which omitted `csv` — so a
   legitimate edit to `data.py` (which imports `csv`) was rejected. Now it
   uses `sys.stdlib_module_names`. A validator that rejects valid
   proposals is worse than no validator: it silently burns the request
   budget on work that would have run fine. `test_graph_nodes.py`
   regression-tests this by validating the three real pipeline files
   against it.

## Running

```bash
# zero-cost harness test — no network, scripted responses
LLM_PROVIDER=mock MOCK_SCRIPT_PATH=agent/mock_script_graph.json \
  python3 agent/graph_agent.py --run-name graph_mock_01 \
    --data-dir starter_kit/KuaiRand-Pure/data --max-llm-calls 9

# unit tests for the deterministic nodes (no LLM, no training)
python3 agent/test_graph_nodes.py

# real run
GEMINI_API_KEY=... python3 agent/graph_agent.py --run-name graph_01 \
  --data-dir starter_kit/KuaiRand-Pure/data --max-llm-calls 18
```

`--max-llm-calls` is a hard cap enforced in the Validator and the
Convergence node. At 3 requests per iteration, the Gemini free tier's
20/day works out to ~6 experiments per day — the honest cost of separating
planning from implementation.

## Outputs

- `runs/<name>/run_log.jsonl` — one `ExperimentRecord` per iteration
- `runs/<name>/graph_trace.jsonl` — **node-level** trace: which node ran,
  what it decided, which branch was taken
- `runs/<name>/iterations/NNN/` — hypothesis.md (with planner direction,
  retrieved doc ids, and reflection), diff.patch, metrics.json,
  pipeline_snapshot/
- `runs/<name>/summary.json` — iterations, requests, tokens, stop reason,
  best score
