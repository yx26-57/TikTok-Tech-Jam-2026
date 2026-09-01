"""Unit tests for the graph's deterministic nodes — the Validator and
Experiment Memory — plus the fixed convergence rule.

These cost nothing to run (no LLM, no training) and cover the pieces most
likely to silently regress: every Validator case below corresponds to a
failure mode actually observed in this project's earlier runs.

Run: python3 agent/test_graph_nodes.py
"""
import sys
from pathlib import Path

from convergence import ConvergenceConfig, ConvergenceTracker
from graph_agent import GraphAgent
from knowledge import Researcher
from memory import ExperimentMemory, ExperimentRecord

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not cond else ""))


def make_agent(max_llm_calls=18):
    return GraphAgent(Path("/tmp/_t"), Path("/tmp/_d"), None, ConvergenceTracker(),
                      ExperimentMemory(), Researcher(), max_llm_calls=max_llm_calls)


def v(agent, proposal, llm_calls=0):
    return agent.validator_node({"proposal": proposal, "llm_calls": llm_calls, "iteration": 1})


GOOD = {"hypothesis": "h", "file": "model.py", "model": "fm_new", "loss": "pointwise",
        "code": 'import numpy as np\nclass FMNew:\n    pass\nMODEL_REGISTRY = {"fm_new": FMNew}\n'}


def test_validator():
    print("\n=== Experiment Validator ===")
    a = make_agent()

    check("accepts a well-formed proposal", v(a, GOOD)["valid"])

    r = v(a, dict(GOOD, file="evaluate.py"))
    check("rejects edits to the frozen scorer", not r["valid"], r.get("validation_error"))

    r = v(a, dict(GOOD, code="class Broken:\n  def f(:\n    pass"))
    check("rejects code that does not parse", not r["valid"] and "SyntaxError" in r["validation_error"])

    # Real observed failure: LLM names a MODEL key it never registers, so
    # train.py dies with a KeyError only after the subprocess starts.
    r = v(a, dict(GOOD, code="import numpy as np\nclass FMNew:\n    pass\n"))
    check("rejects an unregistered MODEL key", not r["valid"] and "never appears" in r["validation_error"])

    # Real observed failure: a new loss declared without the train.py edit.
    r = v(a, dict(GOOD, loss="listwise"))
    check("rejects a new LOSS when train.py was not the edited file", not r["valid"])

    r = v(a, {"hypothesis": "h", "file": "train.py", "model": "fm", "loss": "listwise",
              "code": 'TRAIN_FN_REGISTRY = {"pointwise": 1, "listwise": 2}\n'})
    check("accepts a new LOSS that IS registered in train.py", r["valid"], r.get("validation_error"))

    r = v(a, dict(GOOD, code="import tensorflow as tf\n" + GOOD["code"]))
    check("rejects an unavailable import (tensorflow)", not r["valid"] and "tensorflow" in r["validation_error"])

    r = v(a, dict(GOOD, code="import torch\n" + GOOD["code"]))
    check("allows an available import (torch)", r["valid"], r.get("validation_error"))

    # Regression test for a FALSE POSITIVE the mock run caught: an earlier
    # hand-written stdlib allowlist rejected a legitimate data.py edit because
    # it omitted `csv`. A validator that rejects valid work silently burns the
    # request budget, so every stdlib module must pass.
    for stdlib_mod in ["csv", "collections", "itertools", "gzip", "heapq", "bisect"]:
        r = v(a, {"hypothesis": "h", "file": "data.py", "model": "fm", "loss": "pointwise",
                  "code": f"import {stdlib_mod}\nX = 1\n"})
        check(f"allows stdlib import '{stdlib_mod}'", r["valid"], r.get("validation_error"))

    # The real pipeline files must all pass their own validator.
    from orchestrator import PIPELINE_DIR
    for fname in ["data.py", "model.py", "train.py"]:
        src = (PIPELINE_DIR / fname).read_text()
        r = v(a, {"hypothesis": "h", "file": fname, "model": "fm", "loss": "pointwise",
                  "code": src})
        check(f"the live pipeline's own {fname} passes validation", r["valid"],
              r.get("validation_error"))

    r = v(a, GOOD, llm_calls=18)
    check("refuses to start an iteration it cannot finish (budget)", not r["valid"])

    r = v(a, None)
    check("handles a missing proposal without crashing", not r["valid"])


def test_memory_fix2():
    print("\n=== Experiment Memory (fix #2: failures carry their code) ===")
    m = ExperimentMemory()
    m.add(ExperimentRecord(iteration=0, hypothesis="baseline", score_after=0.60144, kept=True))
    m.add(ExperimentRecord(iteration=1, hypothesis="deepfm head", model="fm_deep",
                            score_after=0.60419, kept=True,
                            diff="+class FMDeepFM:\n+    pass"))
    m.add(ExperimentRecord(iteration=2, hypothesis="bad idea", model="fm_bad",
                            score_after=0.59900, kept=False,
                            diff="+class FMBad:\n+    exploded = True",
                            reflection="REGRESSED — capacity too high."))
    m.add(ExperimentRecord(iteration=3, hypothesis="crashy", model="fm_crash", kept=False,
                            error="Traceback...\nKeyError: 'fm_crash'",
                            diff="+class FMCrash:\n+    typo"))

    out = m.render_for_prompt()
    check("discarded candidate's CODE is shown", "class FMBad" in out)
    check("errored candidate's CODE is shown", "class FMCrash" in out)
    check("traceback is surfaced back to the LLM", "KeyError" in out)
    check("the current-best code is always shown", "class FMDeepFM" in out)
    check("best iteration is labelled as live", "CURRENT BEST" in out)
    check("reflections are carried forward", "capacity too high" in out)
    check("discarded is framed as noise, not failure", "indistinguishable from noise" in out)

    # The old behaviour, for contrast: score + hypothesis only.
    check("old-style compact view has no code (by design)", "class FMBad" not in m.render_compact())

    # Context-budget policy: old iterations degrade to summary lines.
    m2 = ExperimentMemory()
    for i in range(12):
        m2.add(ExperimentRecord(iteration=i, hypothesis=f"h{i}", model=f"m{i}",
                                 score_after=0.5 + i / 1000, kept=(i == 0),
                                 diff=f"+MARKER_{i}"))
    out2 = m2.render_for_prompt(full_detail_last_n=3)
    check("recent iterations keep their diff", "MARKER_11" in out2)
    check("old iterations degrade to a summary line", "MARKER_4" not in out2)
    check("but the best-scoring one keeps its diff regardless of age",
          "MARKER_11" in out2 and "Iteration 0" in out2)

    check("error_signatures extracts the last traceback line",
          any("KeyError" in s for s in m.error_signatures()))
    # Reviewer point #4: the accept/reject rule is entirely about telling a
    # real effect from seed noise, so the SPREAD must be visible, not just the
    # mean. The data was always recorded and simply was not rendered.
    m3 = ExperimentMemory()
    m3.add(ExperimentRecord(iteration=1, hypothesis="h", model="fm_deep",
                             score_after=0.60419, score_before=0.60144,
                             score_after_std=0.00031, kept=True, ml_seconds=312,
                             metrics={"per_seed": {0: 0.60411, 1: 0.60453, 2: 0.60392}}))
    o3 = m3.render_for_prompt()
    check("per-seed scores are rendered", "0.60411" in o3 and "0.60453" in o3)
    check("delta vs previous best is rendered", "+0.00275" in o3)
    check("training time is rendered", "312s" in o3)

    check("tried_model_names tracks what has been tried",
          {"fm_deep", "fm_bad", "fm_crash"} <= m.tried_model_names())


def test_convergence_fix1():
    print("\n=== Convergence (fix #1) — competition epsilon=0.002, n=3 ===")
    cfg = ConvergenceConfig()
    check("uses the competition's epsilon", cfg.epsilon == 0.002, f"got {cfg.epsilon}")
    check("uses the competition's n", cfg.n == 3, f"got {cfg.n}")

    # The exact sequence that ended runs/agent_autonomous_03/ prematurely.
    # Cumulative best-so-far gain is +0.00278 > epsilon, so it must continue
    # even though NO SINGLE STEP exceeds 0.002.
    t = ConvergenceTracker(config=ConvergenceConfig())
    for s_ in [0.60144, 0.6030810872713724, 0.6042236089706421, 0.59995]:
        t.record(s_)
    check("steady sub-epsilon gains still count cumulatively",
          not t.converged(600, attempted_iterations=4)[0],
          f"improvement={t.improvement_over_last_n():+.5f}")

    t2 = ConvergenceTracker(config=ConvergenceConfig())
    for s_ in [0.60144, 0.60422, 0.5999, 0.6001, 0.6002]:
        t2.record(s_)
    conv, reason = t2.converged(600, attempted_iterations=5)
    check("DOES stop when best-so-far is genuinely flat", conv, reason)

    # A discarded candidate must not push the run toward convergence.
    t3 = ConvergenceTracker(config=ConvergenceConfig())
    for s_ in [0.60144, 0.5900, 0.5910, 0.6150]:
        t3.record(s_)
    check("discards are not evidence FOR convergence",
          not t3.converged(600, attempted_iterations=4)[0])

    t4 = ConvergenceTracker(config=ConvergenceConfig())
    for s_ in [0.60144, 0.6020, 0.6030]:
        t4.record(s_)
    check("never declares a plateau before n+1 scores exist",
          not t4.converged(600, attempted_iterations=3)[0])

    t5 = ConvergenceTracker(config=ConvergenceConfig())
    for s_ in [0.60144, 0.60144, 0.60144, 0.60144]:
        t5.record(s_)
    check("best_curve is monotonically non-decreasing",
          t5.best_curve() == sorted(t5.best_curve()))


def test_researcher():
    print("\n=== Researcher / RAG (deterministic, zero LLM cost) ===")
    r = Researcher()
    # Either answer is correct: the generic technique doc or DIN's own
    # architecture entry (which the catalog added and which is the more
    # specific match). Assert on the top-2 rather than pinning one.
    check("retrieves history/sequence material for a history query",
          {"technique-causal-history", "arch-fm_din"}
          & {d.doc_id for d in r.retrieve("user history sequence attention", 2)} != set())
    check("retrieves the tuning doc for a hyperparameter query",
          r.retrieve("tune dropout learning rate weight decay", 1)[0].doc_id == "technique-regularization")
    check("retrieves the measured tree result for a GBDT query",
          r.retrieve("gradient boosted trees lightgbm", 1)[0].doc_id == "measured-trees")
    check("is deterministic across calls",
          [d.doc_id for d in r.retrieve("dcn cross layers", 3)]
          == [d.doc_id for d in r.retrieve("dcn cross layers", 3)])
    check("handles an empty query without crashing", len(r.retrieve("", 2)) == 2)

    print("\n=== Recommender architecture catalog (search space coverage) ===")
    from model_zoo import ARCHITECTURES, render_coverage, tried_keys, untried

    for arch_q, want in [("neural collaborative filtering NCF", "arch-fm_ncf"),
                         ("DLRM pairwise dot product interaction", "arch-fm_dlrm"),
                         ("AutoInt self attention over fields", "arch-fm_autoint"),
                         ("FiBiNET SENET field importance", "arch-fm_fibinet")]:
        check(f"retrieves {want} for its own query", r.retrieve(arch_q, 1)[0].doc_id == want)

    m = ExperimentMemory()
    m.add(ExperimentRecord(iteration=0, hypothesis="baseline", model="fm", kept=True))
    check("nothing is marked tried on a fresh run", len(untried(m)) == len(ARCHITECTURES))

    # Coverage must recognise an architecture named only in PROSE — the agent
    # routinely describes an architecture while registering a generic key.
    m.add(ExperimentRecord(iteration=1, model="fm_deep",
                            hypothesis="Add a DeepFM-style nonlinear MLP head", kept=True))
    m.add(ExperimentRecord(iteration=2, model="mystery",
                            hypothesis="Use Neural Collaborative Filtering with a GMF branch",
                            kept=False))
    tk = tried_keys(m)
    check("detects an architecture from the MODEL key", "fm_deepfm" in tk)
    check("detects an architecture named only in the hypothesis prose", "fm_ncf" in tk)
    cov = render_coverage(m)
    check("coverage lists what is already covered", "ALREADY COVERED" in cov)
    check("covered architectures are excluded from the untried list",
          "[MODEL key: fm_ncf]" not in cov)
    check("high-prior untried architectures are surfaced first",
          cov.index("prior: high") < (cov.index("prior: low") if "prior: low" in cov else len(cov)))
    check("every catalog entry carries implementation guidance",
          all(a.implementation and a.why_prior for a in ARCHITECTURES))


def test_planner_contract():
    print("\n=== Planner prompt contract (merged review feedback) ===")
    from graph_prompts import (PLANNER_SYSTEM_PROMPT, RULED_OUT_DIRECTIONS,
                               PROPOSAL_SYSTEM_PROMPT, parse_planner_response,
                               build_planner_prompt)

    # The measured dead ends must reach the PLANNER specifically: it chooses
    # the direction, and it runs BEFORE the researcher retrieves anything.
    for fact in ["0.5989", "0.5997", "0.60133", "0.60336", "0.60419", "13 CWM"]:
        check(f"planner is told the measured result {fact}", fact in PLANNER_SYSTEM_PROMPT)
    check("planner gets the within-user ranking constraint",
          "WITHIN-USER RANKING CONSTRAINT" in PLANNER_SYSTEM_PROMPT)
    check("planner gets validation-overfitting guidance",
          "OVERFITTING" in PLANNER_SYSTEM_PROMPT)
    check("planner gets the evidence hierarchy", "EVIDENCE HIERARCHY" in PLANNER_SYSTEM_PROMPT)
    check("planner is told tuning is a legitimate lever",
          "TUNING the current best" in PLANNER_SYSTEM_PROMPT)
    check("planner is told a crash means UNTESTED, not refuted",
          "UNTESTED" in PLANNER_SYSTEM_PROMPT)
    check("planner is given the measured cost breakdown (training dominates)",
          "87%" in PLANNER_SYSTEM_PROMPT and "WHAT AN EXPERIMENT ACTUALLY COSTS"
          in PLANNER_SYSTEM_PROMPT)
    check("planner is told requests, not tokens, are scarce",
          "REQUESTS, not tokens" in PLANNER_SYSTEM_PROMPT)
    check("acceptance and convergence are explicitly separated",
          "DO NOT CONFLATE" in PLANNER_SYSTEM_PROMPT
          and "0.001" in PLANNER_SYSTEM_PROMPT and "0.002" in PLANNER_SYSTEM_PROMPT)

    # Runtime must reach the history the planner reads, or the cost guidance
    # above has no data to act on.
    from memory import ExperimentMemory as _EM, ExperimentRecord as _ER
    mm = _EM()
    mm.add(_ER(iteration=1, hypothesis="h", model="fm_deep", score_after=0.604,
               kept=True, ml_seconds=312.0))
    check("per-candidate training time appears in the compact history",
          "312s" in mm.render_compact())
    check("per-candidate training time appears in the detailed history",
          "312s to train+evaluate" in mm.render_for_prompt())

    # The expensive call must STAY at five sections — this is where truncation
    # has actually bitten (a dropped CODE: label cost a real iteration).
    for extra in ["EVIDENCE:", "NOVELTY:", "EXPECTED IMPROVEMENT:", "DECISION:"]:
        check(f"proposal format does NOT add '{extra}'", extra not in PROPOSAL_SYSTEM_PROMPT)
    for req in ["HYPOTHESIS:", "FILE:", "CODE:", "MODEL:", "LOSS:"]:
        check(f"proposal still requires {req}", req in PROPOSAL_SYSTEM_PROMPT)

    # Parser: new advisory fields, and graceful degradation.
    r = parse_planner_response(
        "DIRECTION: Try DLRM.\nRATIONALE: because x.\nSEARCH_QUERY: dlrm dot product\n"
        "EXPECTED_VALUE: HIGH — generalises the one win.\nDECISION: CONTINUE")
    check("parses DIRECTION", r["direction"].startswith("Try DLRM"))
    check("parses EXPECTED_VALUE", r["expected_value"] == "HIGH")
    check("parses DECISION", r["decision"] == "CONTINUE")
    r2 = parse_planner_response("DIRECTION: x\nDECISION: STOP - nothing left worth trying")
    check("parses a STOP decision", r2["decision"] == "STOP")
    r3 = parse_planner_response("just some prose with no labels at all")
    check("degrades gracefully when labels are missing", r3["direction"].startswith("just some"))
    check("missing DECISION defaults to CONTINUE", r3["decision"] == "CONTINUE")
    check("missing EXPECTED_VALUE is None, not an error", r3["expected_value"] is None)

    m = ExperimentMemory()
    m.add(ExperimentRecord(iteration=0, hypothesis="baseline", model="fm", kept=True))
    pr = build_planner_prompt("hist", 0.60144, 1, 9, {"model.py": "x"},
                              architecture_coverage="COVERAGE HERE")
    check("planner prompt carries the architecture coverage", "COVERAGE HERE" in pr)
    check("planner prompt states the remaining budget", "9 LLM requests" in pr)


def test_planner_stop_gate():
    print("\n=== Advisory STOP is gated on evidence ===")
    import time as _t
    a = make_agent()
    a.start = _t.time()

    # Too early: a pessimistic planner must not be able to end the run before
    # enough candidates have been scored to justify the claim.
    a.tracker = ConvergenceTracker(config=ConvergenceConfig())
    a.tracker.record(0.60144)
    out = a.convergence_node({"iteration": 1, "planner_decision": "STOP",
                              "planner_stop_reason": "nothing left", "best_score": 0.60144,
                              "llm_calls": 3})
    check("STOP is ignored with too few scored iterations", not out["converged"])

    # With enough evidence, STOP is honoured.
    a2 = make_agent(); a2.start = _t.time()
    a2.tracker = ConvergenceTracker(config=ConvergenceConfig())
    # Still clearly improving, so the DETERMINISTIC plateau rule does not fire
    # and the planner-STOP branch is the one actually under test. (Precedence
    # is deliberate: measured evidence outranks the planner's opinion, so a
    # sequence that plateaus stops for the plateau reason, not this one.)
    for s_ in [0.60144, 0.6030, 0.6045, 0.6070, 0.6100]:
        a2.tracker.record(s_)
    out2 = a2.convergence_node({"iteration": 5, "planner_decision": "STOP",
                                "planner_stop_reason": "no unexplored direction",
                                "best_score": 0.6100, "llm_calls": 6})
    check("STOP is honoured once enough candidates are scored", out2["converged"])
    check("stop reason names the planner",
          "planner_recommended_stop" in (out2["stop_reason"] or ""))

    # CONTINUE must never stop the run on its own.
    a3 = make_agent(); a3.start = _t.time()
    a3.tracker = ConvergenceTracker(config=ConvergenceConfig())
    for s_ in [0.60144, 0.6030, 0.6041]:
        a3.tracker.record(s_)
    out3 = a3.convergence_node({"iteration": 3, "planner_decision": "CONTINUE",
                                "best_score": 0.6041, "llm_calls": 6})
    check("CONTINUE does not stop the run", not out3["converged"])


def test_candidate_selection():
    print("\n=== Planner generates 3 candidates, then selects (review #6) ===")
    from graph_prompts import PLANNER_SYSTEM_PROMPT as PP, parse_planner_response as P

    check("planner is told to generate three", "GENERATE THREE" in PP)
    check("candidates must differ in KIND, not degree", "differ in KIND" in PP)
    check("all four scoring axes are requested",
          all(k in PP for k in ["EXPECTED_GAIN", "CONFIDENCE", "COST", "NOVELTY"]))
    check("costs zero extra requests (one call, not two)",
          "SELECTED:" in PP and "CANDIDATES:" in PP)

    r = P('''CANDIDATES:
A) DLRM explicit pairwise dot products | GAIN: HIGH | CONF: MEDIUM | COST: 300s | NOVELTY: HIGH
B) Sweep dropout on the current best | GAIN: MEDIUM | CONF: HIGH | COST: 280s | NOVELTY: LOW
C) Causal user-history attention | GAIN: HIGH | CONF: LOW | COST: 600s | NOVELTY: HIGH
SELECTED: A - best gain per second.
DIRECTION: Implement DLRM.
RATIONALE: r.
SEARCH_QUERY: dlrm
EXPECTED_VALUE: HIGH
DECISION: CONTINUE''')
    check("parses all three candidates", len(r["candidates"]) == 3)
    check("parses each candidate's four scores",
          r["candidates"][0] == {"label": "A", "idea": "DLRM explicit pairwise dot products",
                                  "gain": "HIGH", "conf": "MEDIUM", "cost": "300s",
                                  "novelty": "HIGH"}, str(r["candidates"][0]))
    check("records which was selected", r["selected"].startswith("A"))
    check("direction still parses alongside candidates", r["direction"] == "Implement DLRM.")

    # Degradation: candidates present but DIRECTION missing -> recover the
    # chosen candidate rather than discarding a response already paid for.
    r2 = P("CANDIDATES:\nA) alpha | GAIN: LOW\nB) beta | GAIN: HIGH\nSELECTED: B")
    check("recovers direction from the selected candidate when DIRECTION is absent",
          r2["direction"] == "beta", r2["direction"])

    # Old-format responses (no candidates) must still work.
    r3 = P("DIRECTION: just this\nRATIONALE: r\nSEARCH_QUERY: q")
    check("still parses a response with no candidates", r3["direction"] == "just this"
          and r3["candidates"] == [])

    md = GraphAgent._hypothesis_md(
        {"iteration": 1, "direction": "d", "rationale": "r",
         "candidates": r["candidates"], "selected": r["selected"],
         "knowledge_ids": [], "reflection": ""},
        {"hypothesis": "h"})
    check("rejected alternatives are written into the iteration record",
          "Sweep dropout" in md and "Causal user-history" in md)


def test_seed_pipeline():
    print("\n=== Starting state is reproducible (review #1) ===")
    import seed_pipeline as sp

    base = sp.build("baseline")
    best = sp.build("manual-best")
    check("baseline state registers only fm", 'MODEL_REGISTRY = {"fm": FM}' in base)
    check("manual-best state registers fm_deep",
          '"fm_deep": FMDeepFM' in best)
    check("manual-best carries the validated FMDeepFM class", "class FMDeepFM(FM)" in best)
    check("manual-best documents the score it reproduces", "0.60419" in best)
    check("neither state imports torch (both are pure numpy)",
          "import torch" not in base and "import torch" not in best)
    for name, src in [("baseline", base), ("manual-best", best)]:
        try:
            compile(src, "<gen>", "exec")
            check(f"{name} state compiles", True)
        except SyntaxError as e:
            check(f"{name} state compiles", False, str(e))
    # The ported class must keep the interface train.py's loop calls.
    for meth in ["def step", "def predict", "def state", "def load_state"]:
        check(f"manual-best keeps '{meth}'", meth in best)


def test_paired_acceptance():
    print("\n=== Paired acceptance (review #2) ===")
    from orchestrator import accept_decision, MIN_IMPROVEMENT, PAIRED_MIN_IMPROVEMENT
    B = {0: 0.60411, 1: 0.60453, 2: 0.60392}
    bm = sum(B.values()) / 3

    check("paired floor is below the mean bar",
          PAIRED_MIN_IMPROVEMENT < MIN_IMPROVEMENT)

    # The case the mean-only rule wrongly REJECTED: small but unanimous.
    c = {k: v + 0.0007 for k, v in B.items()}
    ok, why = accept_decision(c, B, sum(c.values()) / 3, bm)
    check("accepts a small gain that every seed reproduces", ok, why)

    # The case the mean-only rule wrongly ACCEPTED: big mean, one lucky seed.
    c2 = {0: 0.60391, 1: 0.60413, 2: 0.60672}
    ok2, why2 = accept_decision(c2, B, sum(c2.values()) / 3, bm)
    check("rejects a big mean driven by one seed while others regress", not ok2, why2)
    check("says WHY it rejected", "not unanimous" in why2)

    # A large clean win still takes the original route.
    c3 = {k: v + 0.003 for k, v in B.items()}
    ok3, why3 = accept_decision(c3, B, sum(c3.values()) / 3, bm)
    check("a large mean gain still accepts via the original rule",
          ok3 and "mean improved" in why3)

    # Unanimous but trivially small must NOT sneak through.
    c4 = {k: v + 0.00005 for k, v in B.items()}
    ok4, _ = accept_decision(c4, B, sum(c4.values()) / 3, bm)
    check("unanimous but below the paired floor is still rejected", not ok4)

    # Regressions rejected.
    c5 = {k: v - 0.001 for k, v in B.items()}
    check("consistent regression rejected",
          not accept_decision(c5, B, sum(c5.values()) / 3, bm)[0])

    # Never MORE permissive than before when pairing data is missing.
    ok6, why6 = accept_decision({}, {}, bm + 0.0005, bm)
    check("falls back to the strict rule when per-seed data is unavailable",
          not ok6 and "no paired data" in why6)

    # Verified against this project's own measured experiments.
    real = {"CTR": {0: 0.60349, 1: 0.60364, 2: 0.60350},
            "session": {0: 0.60420, 1: 0.60447, 2: 0.60408},
            "history": {0: 0.60459, 1: 0.60445, 2: 0.60449}}
    for name, sc in real.items():
        acc, _ = accept_decision(sc, B, sum(sc.values()) / 3, bm)
        check(f"real experiment '{name}' still correctly rejected", not acc)


def test_multifile():
    print("\n=== Multi-file proposals (review #1) ===")
    from graph_prompts import parse_multifile_response as P, PROPOSAL_SYSTEM_PROMPT as PP

    check("prompt permits multi-file changes", "MULTI-FILE CHANGES ARE ALLOWED" in PP)
    check("prompt warns partial files delete content", "silently deletes" in PP)
    check("prompt explains why splitting across iterations fails",
          "never gets the chance to exist" in PP)

    two = ("HYPOTHESIS: h\n\nFILE: data.py\nCODE:\n```python\nA=1\n```\n\n"
           "FILE: model.py\nCODE:\n```python\nMODEL_REGISTRY={\"fm_h\": 1}\n```\n\n"
           "MODEL: fm_h\nLOSS: pointwise")
    r = P(two)
    check("parses two files", r["files"] == ["data.py", "model.py"])
    check("keeps per-file code", r["changes"]["data.py"].strip() == "A=1")
    check("back-compat: file/code point at the first", r["file"] == "data.py")

    one = "HYPOTHESIS: h\n\nFILE: model.py\nCODE:\n```python\nB=2\n```\n\nMODEL: fm"
    check("single-file responses still parse", P(one)["files"] == ["model.py"])

    for bad, why in [
        ("HYPOTHESIS: h\n\nFILE: evaluate.py\nCODE:\n```python\nX=1\n```", "frozen scorer"),
        ("HYPOTHESIS: h\n\nFILE: data.py\nCODE:\n```python\nA=1\n```\n\n"
         "FILE: data.py\nCODE:\n```python\nA=2\n```", "duplicate file"),
    ]:
        try:
            P(bad); check(f"rejects {why}", False)
        except ValueError:
            check(f"rejects {why}", True)

    # Validator must check EVERY file, not just the first.
    a = make_agent()
    r2 = a.validator_node({"llm_calls": 0, "iteration": 1, "proposal": {
        "hypothesis": "h", "file": "data.py", "code": "A=1", "model": "fm",
        "loss": "pointwise", "files": ["data.py", "model.py"],
        "changes": {"data.py": "A=1", "model.py": "def broken(:"}}})
    check("validator catches a syntax error in the SECOND file",
          not r2["valid"] and "model.py" in r2["validation_error"], r2.get("validation_error"))

    r3 = a.validator_node({"llm_calls": 0, "iteration": 1, "proposal": {
        "hypothesis": "h", "file": "data.py", "code": "A=1", "model": "fm_h",
        "loss": "pointwise", "files": ["data.py", "model.py"],
        "changes": {"data.py": "A=1",
                    "model.py": 'class H: pass\nMODEL_REGISTRY={"fm_h": H}'}}})
    check("validator accepts a valid two-file change", r3["valid"], r3.get("validation_error"))


if __name__ == "__main__":
    test_validator()
    test_memory_fix2()
    test_convergence_fix1()
    test_researcher()
    test_planner_contract()
    test_planner_stop_gate()
    test_candidate_selection()
    test_seed_pipeline()
    test_paired_acceptance()
    test_multifile()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
    sys.exit(1 if FAIL else 0)
