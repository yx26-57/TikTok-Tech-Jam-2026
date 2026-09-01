# Autonomous MLE Agent — KuaiRand-Pure

An LLM-driven agent that autonomously runs the ML-engineer iteration loop
(read problem → inspect data → engineer features → train/tune → evaluate →
reflect) against the KuaiRand-Pure benchmark, to beat the official baseline
on GAUC / nDCG@5 with minimal human intervention.

## Status

Four phases, per the challenge's own emphasis on autonomy over any single
number: a manual phase to validate the harness and establish real test
cases; an autonomous phase where `agent/orchestrator.py` proposes and
tests its own hypotheses via an LLM (Gemini), without being told which
experiment to run; a rebuild of that agent as a LangGraph state machine
after reviewing what the linear loop got structurally wrong; and a breadth
search that asked whether *anything* beats the incumbent.

**The headline numbers, up front.** Final submission
`submissions/final_test_ensemble.csv`: **test primary 0.5985** vs the
published FM baseline's 0.5946, a **+0.0039** gap, checked against test
exactly once. Best validation number found anywhere in the project:
**0.60510**, a cross-architecture rank-averaged ensemble (Phase 4), up
from the single-model best of 0.60419.

**Phase 1 (manual, `runs/agent_run_01/`, 11 iterations):** harness
validated end-to-end — iteration 0 (unmodified baseline) reproduces the
published numbers (validation primary 0.6015 vs. official 0.6016, within
seed noise). Iterations 1-8 (pairwise BPR, listwise loss, multi-task
is_click aux, attention over user history, and combinations) either
underperformed baseline or, on closer multi-seed inspection (iteration 8),
turned out to be noise — every single-seed "improvement" found was smaller
than FM's own ~0.0003–0.0008 seed-to-seed std, and none survived averaging
across 3 seeds. This was an important self-caught mistake, documented
openly rather than quietly corrected — see iteration 8's hypothesis.md.

**Iteration 10 found a real, validated improvement**: a small DeepFM-style
nonlinear interaction head (2-layer MLP on the concatenated field
embeddings, added on top of FM's logits) — gradient-verified against
finite differences, then evaluated multi-seed from the start. Result:
**mean validation primary 0.6042 across 3 seeds (std 0.0003) vs.
baseline's 0.6014 — a +0.0028 gap, ~8x the seed std.** Confirmed on the
actual held-out test set too (touched exactly once, per train.py's own
"never probe test during development" rule): **ensembled across the 3
validated seeds, test primary 0.5985 vs. the published baseline's
0.5946 — a +0.0039 gap.** Final submission:
`submissions/final_test_ensemble.csv`. Full numbers in
`results/results_table.md`.

**Phase 2 (autonomous, `runs/agent_autonomous_03/`, the successful run):**
`agent/orchestrator.py` runs the loop for real against Gemini
(`gemini-3.6-flash`), starting from a clean pipeline reset to the pristine
baseline (Phase 1's evolved code is preserved in `pipeline_manual_best/`
and referenced, not duplicated, in `agent/prompts.py`'s history so the
agent doesn't waste iterations re-deriving what's already known). The
orchestrator's accept/reject rule was rebuilt around Phase 1's own lesson:
every candidate is trained across 3 seeds and only kept if the mean beats
the current best by >0.001, not on a single seed. See that run's
`run_log.jsonl` / `summary.json` for the actual autonomous iterations and
outcome; `results/results_table.md`'s "Autonomous phase" section has the
full numbers.

Getting a real LLM-driven run going hit real infrastructure problems worth
recording honestly rather than smoothing over: an uncaught parser exception
crashed the process mid-run (fixed — every LLM-response parse in the loop
is now wrapped so a bad response degrades to one failed iteration, not a
dead process), a convergence-check bug let a run blow past the 50-iteration
cap to 391 near-instant no-op "iterations" once the LLM provider's daily
quota was exhausted (fixed — the cap now counts attempted iterations, not
just scored ones), Gemini's free tier turned out to be capped at 20
requests/day (exhausted during development itself), and — caught live
during the first real run that got past all of the above,
`runs/agent_autonomous_02_attempt1_scorebeforebug/` — a real accept/reject
correctness bug that let a worse candidate overwrite better code in
`pipeline/`; see the Limitations section below for the full writeup and
fix. `runs/agent_autonomous_03/` is the run after all four fixes: it
completed cleanly, converged (not a crash or quota exhaustion) after 5
iterations in ~10 minutes, using 62k tokens. Reviewing *that* run then
turned up a fifth bug — its `score_plateaued` stop was itself wrong; the
convergence rule was comparing the competition's epsilon against the
wrong quantity, and cut the run short while it was still improving. See
Limitations and `agent/ARCHITECTURE.md`.

**Harness validation (`runs/agent_mock_validation_01/`, zero API cost):**
before spending more of a scarce daily quota, we validated the fixed
orchestrator end-to-end using `LLM_PROVIDER=mock` (`agent/llm_client.py`,
`agent/mock_script.json`) — a scripted, ordered replay of real LLM
responses with no network calls at all, run through the *actual*
parse -> apply -> train -> multi-seed-evaluate -> accept/reject -> log
pipeline. Iteration 1 replayed a real Gemini response captured earlier
today (the DeepFM proposal that had been kept mid-run before the crash):
it reproduced bit-for-bit — mean validation primary 0.60322 vs baseline
0.60144, kept — confirming both full determinism and that the accept path
correctly identifies a genuine improvement. Iteration 2 was a deliberate
no-op (a comment-only edit) to confirm the *reject* path: score delta was
exactly 0.0, correctly discarded. Iterations 3-50 then exercised the
now-fixed failure path (mock script deliberately exhausted after 2
entries) — each failed cleanly and was logged without crashing, and the
run self-terminated exactly at the 50-iteration cap
(`"Converged after 51 iterations: max_iterations_reached"`), confirming
the convergence-cap fix. This is a harness/mechanism test, not a claim of
autonomous LLM iteration — `pipeline/model.py` was reset to pristine again
immediately afterward so a real run starts from true baseline.

**Phase 3 (LangGraph agent, `agent/graph_agent.py`):** a second agent,
built as an 11-node LangGraph state machine
(Memory → Planner → Researcher/RAG → Proposal → Validator →
Deterministic ML → Evaluator → Reflector → Checkpoint|Recovery →
Convergence). It exists because reviewing Phase 2's real run surfaced
three structural limits in the linear loop, not just bugs: planning and
implementation were fused into one request (so the model committed to its
first idea and then rationalised it), failed candidates' *code* was never
shown back to the model (so it could not tell a bad idea from a bad
implementation), and nothing checked a proposal before spending ~2 minutes
of training on it. The graph separates those concerns into nodes, and
carries the two correctness fixes described in Limitations below. Full
design notes, including the honest cost (3 LLM requests per iteration
instead of 2, so ~6 experiments/day on Gemini's free tier):
`agent/ARCHITECTURE.md`. `orchestrator.py` is kept unchanged as the
control — comparing a new agent against a moving baseline proves nothing.

A fourth limit showed up on review that was about *coverage*, not
mechanics: across both real runs the agent proposed DeepFM → xDeepFM →
DCN → a DCN variant, one narrow lineage of mutations on its own most
recent idea, never reaching whole architecture families that are standard
on this exact problem. `agent/model_zoo.py` answers it with an explicit
catalog of 12 named recommender architectures (NCF/NeuMF, DLRM, AutoInt,
FiBiNET, NFM, AFM, DIN, xDeepFM/CIN, two-tower, ...), each carrying its
distinguishing structural idea, an implementation sketch against the
pipeline's model interface, and an honest prior for this benchmark with
the reasoning attached. Coverage is tracked against experiment memory —
matching architecture names in hypothesis prose, not just `MODEL:` keys —
and the untried set is shown to the Planner every iteration, high-prior
first. The entries are retrievable documents too, so a direction naming
"DLRM" pulls DLRM's implementation guidance into the implementer's prompt.

The graph is validated end to end at zero API cost
(`runs/graph_mock_validation_01/`, `LLM_PROVIDER=mock`): all three
branches exercised — an accepted improvement through Checkpoint
(+0.00250, correctly detected), a Validator rejection that spent **no**
compute at all, and a valid-but-not-better candidate correctly discarded
through Recovery — plus 140 unit tests over the deterministic nodes
(`agent/test_graph_nodes.py`). That mock run also caught two real bugs in
the new graph code before a single live request was spent; both are
written up in `agent/ARCHITECTURE.md`.

**The graph agent's two real LLM-driven runs** are
`runs/graph_gemini_01/` and `runs/graph_gemini_02_frombest/` — the
evidence that Phase 3 is a working agent and not just a design:

| run | starting state | what happened |
|---|---|---|
| `graph_gemini_01` | pristine baseline (0.60144) | iteration 1 proposed and kept a real improvement to **0.60408**; iteration 2's candidate crashed during training and was logged and recovered from without killing the run; iteration 3 scored 0.60416 and was correctly **discarded** for not clearing the bar |
| `graph_gemini_02_frombest` | manual-best (0.60419, via `seed_pipeline.py`) | two candidates, 0.60373 and 0.60022, **both correctly rejected** — the harder and more informative test, since starting from the incumbent means the agent has to beat a genuinely strong baseline rather than an easy one |

Both are short (3 and 2 scored iterations) because Gemini's free tier caps
at 20 requests/day and the graph spends 3 per iteration. The second run is
the one worth reading: an agent that cannot improve on a strong starting
point and *correctly says so* is behaving properly, and it is the same
result the twenty-hypothesis breadth search in Phase 4 reached
independently.

**Phase 4 (breadth search, `experiments/`):** with the submission fixed,
the remaining question was whether *anything* beats 0.60419 — and the
answer, across roughly twenty hypotheses in three families, is one thing.
Full numbers in `results/results_table.md`; the short version:

| family | how many tried | best | verdict |
|---|---|---|---|
| architectures (6 libraries) | 12 | 0.60419 (FMDeepFM) | nothing beat the incumbent |
| feature / data variants | 8 | 0.60442 (video metadata) | all inside noise; 4 scored *below* baseline |
| **ensembling across architectures** | 4 schemes | **0.60510** | **the only lever that worked** |

The ensemble rank-averages 3 feature variants × 3 seeds. **Ranks, not raw
scores** — the metric reads only the order of items *within* a user, and
the models produce differently-scaled logits, so averaging raw scores lets
the widest-scaled model dominate. That choice alone is worth +0.0006
(0.60510 rank-avg vs 0.60452 score-avg).

Its +0.00091 sits just under the project's 0.001 mean bar, so it was
judged by a **paired test** (`experiments/ensemble_paired.py`, no
training — it reuses cached predictions): build the ensemble and the
baseline from the *same* seed, cancelling the seed's own effect. Result
**+0.00033, unanimous across all three seeds → accept.** Seed averaging
alone accounts for +0.00022; architecture diversity adds the rest.

Two diagnostics costing seconds of CPU (`experiments/diagnose_data.py`)
explain the two dead ends, and are the kind of thing worth running *before*
more compute: the split is **temporal** (train 9–21 Apr, valid 22–28 Apr,
test 29 Apr–8 May), and **cold start is ruled out** — 98.1% of validation
users and 99.9% of validation videos appear in training, so the id
embeddings every model here depends on are trained for essentially every
validation row.

**Conclusion: the binding constraint is the information in the feature set
and the label's own noise, not model capacity, architecture family, or
search effort** — matching the organizers' own pre-challenge finding that
adding 8 feature domains and sweeping embedding capacity both landed flat.
Ensembling helps precisely because it adds no information; it only stops
discarding what is already there.

## Project layout

```
starter_kit/        organizer-provided reference — baseline.py, evaluate.py,
                    submit.py, fixed splits, and KuaiRand-Pure/data/ (the
                    dataset itself). Never modified. Every path in the code
                    resolves against this folder.
data/               a second, identical copy of the KuaiRand-Pure CSVs as
                    originally downloaded, kept for provenance. Nothing
                    reads from here — delete it to save ~200 MB.
pipeline/           the "live" pipeline the autonomous agent edits: data.py,
                    model.py, train.py, evaluate.py — reset to the pristine
                    baseline for Phase 2 (see Status)
pipeline_manual_best/  Phase 1's evolved pipeline (FMDeepFM and every other
                    hand-built variant), preserved as a reference/archive —
                    not touched by the autonomous run
agent/              the agents themselves (infrastructure, not ML content).
                    Two of them, both runnable — see agent/ARCHITECTURE.md:
                      orchestrator.py   linear loop (the validated baseline
                                        that produced the real results)
                      graph_agent.py    LangGraph 11-node state machine
                      memory.py         experiment memory (carries code +
                                        tracebacks back into the prompt)
                      knowledge.py      local TF-IDF RAG over recsys
                                        techniques + this project's measured
                                        results (no LLM call)
                      seed_pipeline.py  put pipeline/ into a named starting
                                        state (baseline | manual-best) so a
                                        run's result is relative to something
                                        reproducible
                      model_zoo.py      catalog of 12 recommender
                                        architectures (NCF, DLRM, AutoInt,
                                        FiBiNET, NFM, AFM, DIN, ...) with
                                        coverage tracking, so the search
                                        works through a known space
                      graph_prompts.py  planner / proposal / reflector prompts
                      prompts.py        the linear agent's prompts
                      llm_client.py     gemini | anthropic | openai | mock
                      convergence.py    shared stopping rule
                      test_graph_nodes.py  140 zero-cost unit tests
experiments/        the Phase 3 breadth search — standalone scripts, each
                    self-documenting in its own docstring:
                      run_all.py / model_zoo_check.py, run_dcn.py,
                                        run_deep_mlp.py, run_tf_mlp.py,
                                        run_wide_deep.py, run_xgboost.py,
                                        lightgbm_check.py
                                        the 12-architecture sweep
                      run_feature_variants.py   CTR / session-position /
                                        video-metadata feature variants
                      run_ffm_and_pairvec.py    field-aware FM, pair vectors
                      run_user_author_history.py
                      run_ensemble.py   rank-averaging across architectures
                                        (the one thing that worked), with
                                        per-(variant,seed) disk checkpointing
                      ensemble_paired.py  the paired significance test —
                                        no training, reuses cached predictions
                      diagnose_data.py  split type, cold start, distribution
                                        shift — seconds of CPU, no training
                    *_results.json hold each sweep's raw numbers.
runs/               one folder per agent run; each run has a snapshot + log
                    per iteration (hypothesis, diff, metrics, errors).
                    Model checkpoints (.pkl) are omitted — they are
                    regenerable weights, not evidence of process.
submissions/        final hidden-test-format CSV submissions
results/            results_table.md (scores), resource_usage.md (tokens,
                    wallclock, per-node timing, human interventions),
                    dashboard.html + build_*.py (per-iteration dashboard)
```

## Setup and installation

- Python 3.9+, numpy only (`pip install numpy`) — no torch/pandas/sklearn
  needed for the FM baseline or any hand-implemented variant (Phase 1,
  manual). For Phase 2 (autonomous), `torch`, `lightgbm`, `pandas`, and
  `scikit-learn` are also installed and explicitly permitted — the starter
  kit itself says any framework is fine as long as it ultimately produces
  per-row scores for `evaluate.py`; numpy-only was our own stylistic choice
  for the manual phase, not a competition rule. `agent/prompts.py`
  instructs the agent to keep any torch-based model class conforming to
  FM's existing `.step()/.predict()/.state()` interface so a change stays
  a single-file edit to `model.py` (LightGBM's full-dataset `fit()` doesn't
  fit that per-batch shape and genuinely needs a `train.py` change too).
- **What each part actually needs** — the core pipeline deliberately needs
  the least, so a reviewer can reproduce the headline result with one
  dependency:

  | to run | needs |
  |---|---|
  | `pipeline/` (baseline → FMDeepFM), `pipeline_manual_best/`, `agent/orchestrator.py` | numpy only |
  | `experiments/run_feature_variants.py`, `run_ffm_and_pairvec.py`, `run_user_author_history.py`, `run_ensemble.py`, `ensemble_paired.py`, `diagnose_data.py` | numpy only |
  | `experiments/run_dcn.py`, `run_deep_mlp.py`, `run_wide_deep.py` | `torch` |
  | `experiments/run_tf_mlp.py` | `tensorflow` |
  | `experiments/run_xgboost.py`, `lightgbm_check.py`, `model_zoo_check.py` | `xgboost`, `lightgbm`, `scikit-learn` |
  | `agent/graph_agent.py` and its tests | `pip install langgraph` |

  The graph agent is the only part with a non-obvious dependency:
  `agent/test_graph_nodes.py` imports `graph_agent`, so without
  `langgraph` installed it fails at import rather than reporting a test
  failure. Everything that produced a number in `results/results_table.md`
  runs on numpy alone.
- LLM provider for `agent/llm_client.py`, selected via `LLM_PROVIDER` env
  var (default `gemini`):
  - **Gemini** (default): `pip install google-genai`, set `GEMINI_API_KEY`
    (free tier, no billing required — get one at
    https://aistudio.google.com/apikey). If running behind an
    organization's network allowlist, `generativelanguage.googleapis.com`
    needs to be reachable — this blocked us initially (an org-level egress
    policy only allowlisted `api.anthropic.com`) until an org admin added
    it under Admin settings → Capabilities.
  - **Anthropic**: `LLM_PROVIDER=anthropic`, `pip install anthropic`, set
    `ANTHROPIC_API_KEY` (requires Console credits, separate from a
    claude.ai subscription).
- Data: download `KuaiRand-Pure.tar.gz` from
  https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz and
  extract it — you'll get `KuaiRand-Pure/data/`. Point `--data-dir` at
  that folder. (Not fetched automatically by this repo — the dataset
  isn't reachable from every network.)

## Steps to reproduce results

1. `cd pipeline && python3 train.py --data_dir /path/to/KuaiRand-Pure/data --model fm --save_checkpoint ../runs/iter0.pkl`
   — confirms the official baseline reproduces the published validation
   numbers (GAUC 0.6674 / nDCG@5 0.5357, primary 0.6016). Sanity-check the
   harness itself first with `--model random` from `pipeline/model.py`'s
   registry if you add it — should land near primary 0.48.
2. `python agent/orchestrator.py --run-name <name> --data-dir /path/to/KuaiRand-Pure/data`
   — runs the autonomous loop. Iteration 0 inside the orchestrator repeats
   the baseline reproduction automatically (across 3 seeds — see Status);
   iterations 1+ are agent-proposed changes to `pipeline/data.py` /
   `model.py` / `train.py` only — `pipeline/evaluate.py` is frozen and the
   orchestrator rejects any diff that targets it. A change is kept only if
   its 3-seed mean beats the current best by more than 0.001. Stops at 50
   iterations, 6h wall-clock, or when validation primary hasn't improved
   by more than 0.002 over 3 consecutive iterations.
3. Pick the run's best iteration (`runs/<name>/summary.json`'s
   `best_iteration`), retrain it with `--save_checkpoint` if needed, then:
   `python pipeline/submit.py submissions/final.csv --data_dir ... --split test --make --checkpoint <path>`
   followed by `python pipeline/submit.py submissions/final.csv --data_dir ... --split test --check`
   to validate the schema before calling it final.

## Search strategy: why linear, not tree search

We considered a tree-search controller (branch into several concurrent
hypotheses per round, evaluate all, keep only the best, prune the rest —
the approach AIDE uses) and deliberately chose not to adopt it. The
challenge's own rules define "iteration" as one hypothesis / one diff /
one metrics result / one run-log entry, and cap it at 50 with a
convergence rule written for a single trajectory (stop once the last 3
iterations haven't improved by more than 0.002). Branching factor B per
round consumes B iterations of that fixed budget per round, and each
evaluation here costs about a minute of CPU with no GPU involved — tree
search earns its keep when individual evaluations are expensive enough
that parallel exploration is worth the overhead (that's the regime AIDE
and MLE-bench's harder tasks live in); it isn't here.

Instead, `agent/orchestrator.py` runs a linear-with-memory search: one
hypothesis per iteration, applied to a scratch copy, evaluated, and kept
only if it beats the current best — otherwise discarded and the next
hypothesis is proposed from the best-so-far state, not from the failed
branch. That already gets tree search's main safety property (a bad
change never compounds into the next iteration, and a crash gets bounded
retries before the branch is abandoned) without needing to redefine what
"one iteration" means against the official convergence rule. In search
terms this is a degenerate tree search with branching factor 1, always
rooted at the best node — not the naive "linear loop that overwrites good
code" failure mode that motivates tree search in the first place.

## Run & iteration logs

Per-iteration logs live under `runs/<run_name>/iterations/<NNN>/`
(hypothesis, code diff, metrics, error/recovery events) and are indexed by
`runs/<run_name>/run_log.jsonl`. `runs/<run_name>/summary.json` reports
total tokens, wall-clock, iteration count, and number of manual
interventions.

Ten runs are kept: the two that produced results (`agent_run_01`,
`agent_autonomous_03`), the two real LLM-driven graph runs
(`graph_gemini_01`, `graph_gemini_02_frombest`), four zero-cost mock
validation runs, and two runs named for the bugs they exposed
(`..._parserbug`, `..._scorebeforebug`) — kept deliberately, since the
Limitations section below discusses each.

Two things were pruned before submission, noted here rather than silently
dropped. **The quota-exhausted run** described above was removed: the
convergence bug made it 391 near-identical no-op iterations across 394
files, which is the same record repeated, not 391 pieces of evidence — the
incident is written up above and in Limitations. **Model checkpoints
(`.pkl`)** were removed throughout: they are regenerable weights, ~2.7 MB
each, and nothing in the write-up depends on them. Every hypothesis, diff,
metric and error record is intact.

## Limitations & what I'd improve with more time

- **Multi-seed evaluation triples compute per iteration.** The convergence
  rule and iteration cap are unchanged, but each candidate now needs 3x
  the training runs to accept/reject honestly. Fixed one real, measured
  part of this cost: `pipeline/train.py` was re-parsing the raw CSVs and
  rebuilding the categorical vocabulary from scratch on every single
  subprocess call (every seed, of every iteration) — profiling showed
  that alone was ~13-17s of a ~40-90s run. `load_encode_cached()` now
  caches the encoded (train/valid/test) arrays to
  `{data_dir}/.encoded_cache/<hash>.pkl`, keyed by a hash of `data.py`'s
  own current source, so any edit to `load()`/`encode()` (e.g. the agent
  adding a feature) automatically invalidates the cache — verified this
  by hand: same `data.py` → cache hit, 0.1s, bit-identical output; edited
  `data.py` → cache miss, correctly recomputes. (Caught and fixed a real
  bug in my own first attempt at this: it hashed `train.py`'s own source
  instead of `data.py`'s, which would have silently served stale
  pre-edit data forever after any feature change — worth flagging since
  it's exactly the kind of quiet correctness bug that's easy to ship by
  testing only the happy path.) Cutting the per-call overhead is
  complementary to, not a replacement for, the two remaining ideas: still
  worth parallelizing the 3 seeds (`run_train_eval_multiseed` is an
  obvious fan-out point) or making the seed count itself adaptive (1 seed
  to cheaply reject clear losers, escalate to 3 only for promising
  candidates) with more time budget.
- **The causal-history gap in the attention model (iteration 6) is still
  unfixed.** `FMAttn`'s history table has no leave-one-out masking — a
  training row's own author can appear in its own attention history. It
  didn't matter for the result (the model was noise-level anyway), but a
  properly causal version is untested and is still the most-recommended
  unexplored direction on the organizer's own list.
- ~~**The autonomous agent starts from a clean baseline, not from Phase 1's
  validated best.**~~ **FIXED** — `agent/seed_pipeline.py --state manual-best`
  now seeds the pipeline with the validated FMDeepFM (verified to reproduce
  its per-seed scores exactly), so the agent's task is to beat 0.60419
  rather than 0.60144. Original note kept below for context: This was a deliberate choice (see Status) to keep
  each full-file rewrite small and low-risk for the LLM, at the cost of
  the agent potentially "rediscovering" ground Phase 1 already covered
  instead of extending it directly. A resume-from-checkpoint mode that
  hands the agent an already-evolved pipeline, with enough scaffolding
  that it doesn't need to reproduce hundreds of lines of untouched code
  per response, would be worth building with more time.
- **Watch-time / censored regression (organizer's #4 direction) was
  investigated but not implemented.** We found `long_view` is very highly
  correlated with `play_time_ms / duration_ms` (median ratio 0.974 vs.
  0.028 by label), so a naive watch-time auxiliary task looked likely to
  be circular with the main label rather than a new signal — the CWM
  paper's actual contribution (a *counterfactual*, debiased watch-time
  correction, not the raw ratio) would be needed for this to plausibly
  add anything, and that's a genuinely research-depth undertaking we
  didn't attempt in the time available.
- **No proper DCN (Deep & Cross Network) layer was tried**, despite the
  DeepFM head being the one change that worked — a cross layer that
  learns explicit bounded-degree feature crosses (rather than hoping a
  plain MLP's ReLU layers find them implicitly) is a natural, likely
  higher-value extension of the one validated result, flagged in
  `agent/prompts.py` for the autonomous agent to consider but not built
  by hand.
- **Ensembling was only tried at the very end**, across 3 seeds of the
  single best architecture. A more thorough approach (ensembling across
  the top-N *distinct* architectures found, not just seeds of one) wasn't
  explored.
- **The convergence rule was comparing the competition's epsilon against
  the wrong quantity, and stopped a live run mid-improvement — now fixed.**
  The spec says a run has converged when the score "has not improved by
  more than epsilon (0.002) over the last N (3) consecutive iterations".
  The implementation instead tested each candidate against the one
  immediately preceding it and stopped when every *step* in the window was
  `<= epsilon`. Two consequences, both real. (a) Steady genuine progress
  read as a plateau: `runs/agent_autonomous_03/` improved +0.0016 then
  +0.0011 — cumulatively +0.0027, well past epsilon — and was stopped
  anyway, because no *individual* step exceeded 0.002. (b) Because the
  score list contains discarded candidates too, a failed candidate
  produced a large negative delta which trivially satisfied `<= epsilon`
  and actively pushed the run toward "converged" — so the rule fired
  fastest precisely when the agent was exploring normally, which is when
  most candidates fail. Fixed by keeping epsilon and n at the
  competition's values and comparing epsilon against the **cumulative
  improvement in best-so-far across the last n iterations**, which is what
  the sentence in the spec actually describes. Verified by replaying run
  03's exact score sequence (now correctly continues) alongside a
  genuinely flat sequence (still correctly stops).
- **A real accept/reject correctness bug was caught live during the first
  real autonomous (Gemini-driven) run, `runs/agent_autonomous_02_attempt1_scorebeforebug/`,
  and is now fixed.** `agent/orchestrator.py`'s accept/reject decision used
  `score_before = tracker.scores[-1]` — the *last-recorded* score — but
  `tracker.record()` logs every multi-seed-evaluated candidate, kept or
  not. So a discarded candidate's score could become the comparison
  baseline for the *next* candidate, instead of the actual best score
  live in `pipeline/`. Concretely: iteration 1 (`fm_deep`, 0.60394) was
  correctly kept; iteration 2 (a worse `fm_deep` variant, 0.60002) was
  correctly discarded; but iteration 3 (`fm_dcn`, 0.60279 — worse than
  iteration 1, still better than iteration 2) was compared against
  iteration 2's discarded 0.60002 rather than iteration 1's real best
  0.60394, so it was incorrectly marked `kept=True` and its (worse) code
  overwrote the better `fm_deep` code in `pipeline/model.py`. This
  silently violated the guarantee this README documents below ("a bad
  change never compounds into the next iteration"). Fixed by introducing
  a dedicated `best_score` variable that is updated only when a candidate
  is actually kept, and using that (not `tracker.scores[-1]`) as
  `score_before`; verified against the exact real sequence above (iter 3
  is now correctly rejected). `pipeline/model.py` was restored from the
  iteration-1 snapshot (re-verified live: `fm_deep` reproduces 0.6040)
  and the affected run was archived under `runs/agent_autonomous_02_attempt1_scorebeforebug/`
  rather than deleted, per this project's practice of keeping failed
  attempts visible rather than hiding them.

## Team member contributions

Solo project — see the run logs and commit-equivalent iteration snapshots
under `runs/agent_run_01/` and `runs/agent_autonomous_01/` for a full
record of what was built and when.
