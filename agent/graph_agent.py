"""LangGraph agent — stateful orchestration of the ML research loop.

Implements this graph:

    Experiment Memory -> Planner -> Researcher/RAG -> Experiment Proposal
      -> Experiment Validator -> Deterministic ML -> Evaluator -> Reflector
      -> {Checkpoint | Recovery} -> Convergence Check -> {Planner | STOP}

WHAT THIS ADDS OVER agent/orchestrator.py (which stays in the repo,
unchanged and still runnable, as the validated linear baseline):

1. PLANNING IS SEPARATED FROM IMPLEMENTATION. The old loop asked for a
   hypothesis and its full implementation in a single request, so the model
   committed to whatever it thought of first and then rationalised it. Here
   the Planner reasons about direction against the whole history with no
   code to write, and only then does the Proposal node implement it.
2. MEMORY CARRIES CODE, NOT JUST SCORES (fix #2). See memory.py — failed and
   discarded attempts surface their actual diff and traceback, so the agent
   can tell an idea failure from an implementation failure and stop
   re-proposing things it already broke.
3. THERE IS A VALIDATOR. Proposals are checked (AST-parses, targets an
   editable file, registers the MODEL key it claims, declares its LOSS in
   TRAIN_FN_REGISTRY, budget remains) BEFORE spending ~40-90s x 3 seeds of
   compute on them. An invalid proposal costs nothing but the request that
   produced it.
4. THERE IS A REFLECTOR. Its verdict/why/next is written back into memory
   and shown to the Planner, so the search accumulates understanding across
   iterations instead of restarting its reasoning each round.
5. CONVERGENCE IS FIXED (fix #1). See convergence.py. The competition's own
   epsilon (0.002) and n (3) are kept exactly; what changed is what epsilon
   is measured against — the CUMULATIVE improvement in best-so-far across
   the last n iterations, rather than each individual step. The old rule
   tested step-by-step deltas over the raw score list, so steady real gains
   of +0.0016 then +0.0011 read as "no step exceeded 0.002, therefore
   plateaued", and discarded candidates' negative deltas actively counted
   as evidence FOR convergence. It stopped a live run after 5 iterations
   while its two most recent iterations had just improved the score.
6. THE SEARCH SPACE IS EXPLICIT. See model_zoo.py: a catalog of named
   recommender architectures with coverage tracked against memory, so the
   Planner works through a known space instead of mutating its own most
   recent idea (which is what both real runs of the linear agent did).

BUDGET. Three LLM requests per iteration (Planner, Proposal, Reflector); the
Researcher is local TF-IDF retrieval and costs nothing. `--max-llm-calls`
caps total requests and is enforced in the Validator, so a run stops
cleanly on its own terms rather than dying on a provider 429 — which
matters because the Gemini free tier allows 20 requests/day. A separate
circuit breaker stops the run after 3 consecutive quota/rate-limit errors,
since those never resolve by retrying and each fails in well under a
second.

Usage:
    python3 agent/graph_agent.py --run-name <name> --data-dir <path> \\
        [--max-llm-calls N] [--max-iterations N]
    LLM_PROVIDER=mock python3 agent/graph_agent.py ...   # zero-cost harness test
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional, TypedDict

from langgraph.graph import END, StateGraph

from convergence import ConvergenceConfig, ConvergenceTracker
from graph_prompts import (
    PLANNER_SYSTEM_PROMPT,
    PROPOSAL_SYSTEM_PROMPT,
    REFLECTOR_SYSTEM_PROMPT,
    build_planner_prompt,
    build_proposal_prompt,
    build_reflector_prompt,
    parse_multifile_response,
    parse_planner_response,
    parse_reflector_response,
)
from knowledge import Researcher
from llm_client import LLMClient, TokenMeter
from memory import ExperimentMemory, ExperimentRecord
from model_zoo import render_coverage, untried
from orchestrator import (
    EDITABLE_FILES,
    accept_decision,
    EVAL_SEEDS,
    MIN_IMPROVEMENT,
    PIPELINE_DIR,
    ROOT,
    diff_text,
    parse_llm_response,
    read_pipeline,
    run_train_eval,
    run_train_eval_multiseed,
)

LLM_CALLS_PER_ITERATION = 3  # planner + proposal + reflector


class AgentState(TypedDict, total=False):
    """The graph's shared state. LangGraph threads one of these through
    every node; each node returns a partial dict that gets merged in."""
    iteration: int
    run_dir: str
    data_dir: str
    # planner
    direction: str
    rationale: str
    search_query: str
    expected_value: str
    candidates: list
    selected: str
    planner_decision: str
    planner_stop_reason: str
    # researcher
    knowledge: str
    knowledge_ids: list
    # proposal
    proposal: Optional[dict]
    # validator
    valid: bool
    validation_error: Optional[str]
    # ml + evaluator
    ok: bool
    metrics: Optional[dict]
    error: Optional[str]
    improved: bool
    score_before: Optional[float]
    score_after: Optional[float]
    ml_seconds: float
    # reflector
    reflection: Optional[str]
    # control
    best_score: float
    best_per_seed: dict     # the incumbent's PER-SEED scores, kept so the
                            # accept test can be PAIRED against the candidate's
                            # (same seeds => the seed's own effect cancels out)
    accept_reason: str
    converged: bool
    stop_reason: str
    llm_calls: int


class GraphAgent:
    def __init__(self, run_dir: Path, data_dir: Path, llm: LLMClient,
                 tracker: ConvergenceTracker, memory: ExperimentMemory,
                 researcher: Researcher, max_llm_calls: int,
                 base_model: str = "fm", base_loss: str = "pointwise"):
        self.run_dir = run_dir
        self.data_dir = data_dir
        self.llm = llm
        self.tracker = tracker
        self.memory = memory
        self.researcher = researcher
        self.max_llm_calls = max_llm_calls
        self.base_model = base_model
        self.base_loss = base_loss
        self.consecutive_quota_failures = 0
        self.iterations_dir = run_dir / "iterations"
        self.iterations_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = run_dir / "graph_trace.jsonl"

    # -- small helpers -----------------------------------------------------

    def _trace(self, node: str, **fields):
        """Node-level trace. The graph's whole appeal is that you can see
        which node did what; without this a failure is just as opaque as
        the linear loop's was."""
        rec = {"t": round(time.time(), 3), "node": node, **fields}
        with open(self.trace_path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        detail = " ".join(f"{k}={str(v)[:110]}" for k, v in fields.items())
        print(f"  [{node}] {detail}", flush=True)

    def _budget_left(self, state) -> int:
        return self.max_llm_calls - state.get("llm_calls", 0)

    @staticmethod
    def _is_quota_error(err: str) -> bool:
        e = (err or "").lower()
        return ("resource_exhausted" in e or "429" in e or "rate limit" in e
                or "quota" in e)

    def _note_llm_error(self, err: str):
        """Circuit breaker for provider quota / rate-limit errors.

        Same bug class already fixed once in the linear orchestrator: a
        provider-side 429 does NOT resolve by retrying immediately, and
        every failing call returns in well under a second, so an exhausted
        daily quota lets the loop race through empty iterations doing no
        real work. The graph needs its own breaker because its nodes catch
        LLM exceptions individually (so the run degrades gracefully rather
        than crashing) — which without this would mean degrading gracefully
        into a fast spin."""
        if self._is_quota_error(err):
            self.consecutive_quota_failures += 1
        else:
            self.consecutive_quota_failures = 0

    # ================= NODES =============================================

    def memory_node(self, state: AgentState) -> dict:
        """Experiment Memory — surface what is known before planning."""
        best = self.memory.best_score()
        self._trace("memory", iteration=state["iteration"],
                    records=len(self.memory.records),
                    best_score=f"{best:.5f}" if best else "n/a",
                    budget_left=self._budget_left(state))
        return {"best_score": best if best is not None else state.get("best_score", 0.0)}

    def planner_node(self, state: AgentState) -> dict:
        """Planner — 'What should I try?' Writes no code."""
        prompt = build_planner_prompt(
            memory_compact=self.memory.render_compact(),
            best_score=state.get("best_score"),
            iteration=state["iteration"],
            budget_remaining=self._budget_left(state),
            pipeline_files=read_pipeline(),
            # Explicit coverage of the recommender-architecture catalog, so the
            # planner works through a known space instead of mutating whatever
            # it proposed last iteration (see model_zoo.py's module docstring).
            architecture_coverage=render_coverage(self.memory),
        )
        try:
            # 4000, not 1200. Two reasons, both learned the hard way here:
            # (a) the planner's job grew — it now emits 3 scored candidates,
            #     a selection with justification, plus direction / rationale /
            #     query / expected-value / decision. 1200 was sized for the
            #     old one-direction output and was never raised to match,
            #     which is a bug I introduced when adding candidate selection.
            # (b) Gemini's REASONING tokens count against max_output_tokens
            #     (see llm_client.py) — so a budget that merely fits the
            #     visible answer can be consumed entirely by thinking, and the
            #     call returns EMPTY. Seen live in graph_gemini_02_frombest
            #     iteration 2: planner returned nothing, direction was blank.
            # Output tokens are not the scarce resource here; REQUESTS are.
            # A too-small budget wastes a whole request, so err generous.
            resp = self.llm.complete(PLANNER_SYSTEM_PROMPT, prompt, max_tokens=4000)
            if not (resp or "").strip():
                # Distinct from "malformed": an empty body almost always means
                # the token budget was exhausted before any visible output.
                # Name it, so it is not misdiagnosed as a prompt-format problem.
                raise RuntimeError(
                    "planner returned an EMPTY response — the output token "
                    "budget was likely consumed by reasoning tokens before any "
                    "visible text; raise max_tokens for this node")
            plan = parse_planner_response(resp)
        except Exception as e:
            # A planner failure must not kill the run: fall back to a generic
            # direction and let the Proposal node work from history alone.
            self._note_llm_error(f"{type(e).__name__}: {e}")
            self._trace("planner", error=f"{type(e).__name__}: {e}",
                        consecutive_quota_failures=self.consecutive_quota_failures)
            return {"direction": "", "rationale": "", "search_query": "",
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "error": f"planner failed: {type(e).__name__}: {e}"}
        self.consecutive_quota_failures = 0
        cands = plan.get("candidates") or []
        self._trace("planner", direction=plan["direction"][:120],
                    considered=len(cands), selected=(plan.get("selected") or "")[:60],
                    expected=plan.get("expected_value"), decision=plan.get("decision"))
        for c in cands:
            self._trace("planner.candidate", label=c.get("label"),
                        gain=c.get("gain"), conf=c.get("conf"),
                        cost=c.get("cost"), novelty=c.get("novelty"),
                        idea=(c.get("idea") or "")[:90])
        return {"direction": plan["direction"], "rationale": plan["rationale"],
                "search_query": plan["search_query"],
                "candidates": cands, "selected": plan.get("selected"),
                "expected_value": plan.get("expected_value"),
                "planner_decision": plan.get("decision", "CONTINUE"),
                "planner_stop_reason": plan.get("decision_reason", ""),
                "llm_calls": state.get("llm_calls", 0) + 1}

    def researcher_node(self, state: AgentState) -> dict:
        """Researcher / RAG — local retrieval, zero LLM cost."""
        docs = self.researcher.retrieve(state.get("search_query") or state.get("direction", ""), k=3)
        self._trace("researcher", retrieved=[d.doc_id for d in docs])
        return {"knowledge": Researcher.render(docs),
                "knowledge_ids": [d.doc_id for d in docs]}

    def proposal_node(self, state: AgentState) -> dict:
        """Experiment Proposal — features / model / hyperparameters as code."""
        # NOTE: a failed Planner is deliberately NOT fatal here — the proposal
        # prompt still carries the full history, so the implementer can pick a
        # direction itself. (An earlier version guarded this with
        # `state.get("error", "").startswith(...)`, which crashed the run: the
        # "error" key EXISTS with value None after a successful iteration, so
        # the "" default never applies and None.startswith blew up. Caught by
        # the mock harness at zero API cost — the guard was a no-op anyway.)
        prompt = build_proposal_prompt(
            direction=state.get("direction", "(no explicit direction — use the history)"),
            rationale=state.get("rationale", ""),
            knowledge=state.get("knowledge", ""),
            memory_detailed=self.memory.render_for_prompt(),
            pipeline_files=read_pipeline(),
        )
        try:
            resp = self.llm.complete(PROPOSAL_SYSTEM_PROMPT, prompt)
            # Multi-file capable. orchestrator.py keeps its single-file parser
            # unchanged — it is the control agent and must not drift.
            change = parse_multifile_response(resp)
        except Exception as e:
            self._note_llm_error(f"{type(e).__name__}: {e}")
            self._trace("proposal", error=f"{type(e).__name__}: {e}",
                        consecutive_quota_failures=self.consecutive_quota_failures)
            return {"proposal": None,
                    "error": f"proposal failed: {type(e).__name__}: {e}",
                    "llm_calls": state.get("llm_calls", 0) + 1}
        self.consecutive_quota_failures = 0
        self._trace("proposal", files=",".join(change["files"]),
                    model=change["model"], loss=change["loss"])
        return {"proposal": change, "error": None,
                "llm_calls": state.get("llm_calls", 0) + 1}

    def validator_node(self, state: AgentState) -> dict:
        """Experiment Validator — cheap static checks BEFORE burning ~4 minutes
        of training on a proposal that cannot possibly work.

        Each check below corresponds to a failure mode actually observed in
        this project's earlier runs, not a hypothetical one."""
        change = state.get("proposal")
        if not change:
            return {"valid": False,
                    "validation_error": state.get("error") or "no proposal produced"}

        changes = change.get("changes") or {change["file"]: change["code"]}

        # 1. Every target must be an editable file (evaluate.py is frozen).
        for fname in changes:
            if fname not in EDITABLE_FILES:
                return {"valid": False,
                        "validation_error": f"targets non-editable file {fname}"}

        # 2. EVERY changed file must parse. With multi-file changes this matters
        #    more, not less: one broken file makes the whole set unrunnable, and
        #    catching it here turns a wasted 3-seed train into a free rejection.
        trees = {}
        for fname, code in changes.items():
            try:
                trees[fname] = ast.parse(code)
            except SyntaxError as e:
                return {"valid": False,
                        "validation_error": f"SyntaxError in {fname} line {e.lineno}: {e.msg}"}
        tree = trees[change["file"]]

        # 3. If it claims a MODEL key, model.py must really register it.
        #    (Observed failure mode: the LLM names a class it never adds to
        #    MODEL_REGISTRY, so train.py dies with a KeyError three seeds deep.)
        if "model.py" in changes and change["model"] != "fm":
            src = changes["model.py"]
            if f'"{change["model"]}"' not in src and f"'{change['model']}'" not in src:
                return {"valid": False,
                        "validation_error": f"MODEL key '{change['model']}' never appears in the "
                                            f"model.py source — it must be registered in MODEL_REGISTRY"}

        # 4. A new LOSS requires a train.py edit registering it in BOTH places.
        if change["loss"] != "pointwise":
            if "train.py" not in changes:
                return {"valid": False,
                        "validation_error": f"LOSS '{change['loss']}' is new but train.py is not "
                                            f"among the changed files ({list(changes)}) — a new "
                                            f"loss must be registered in TRAIN_FN_REGISTRY"}
            if change["loss"] not in changes["train.py"]:
                return {"valid": False,
                        "validation_error": f"LOSS '{change['loss']}' not found in the train.py source"}

        # 5. Imports must be limited to what is actually installed.
        #
        # Uses sys.stdlib_module_names rather than a hand-written list of
        # stdlib modules. An earlier version hand-listed them and immediately
        # produced a FALSE POSITIVE in the mock run: it rejected a legitimate
        # edit to data.py because data.py imports `csv`, which the list
        # happened to omit. A hand-maintained allowlist of the standard
        # library is guaranteed to be incomplete, and a validator that
        # rejects valid work is worse than no validator — it silently burns
        # the request budget on proposals that would have run fine.
        allowed = (set(sys.stdlib_module_names)
                   | {"numpy", "torch", "lightgbm", "pandas", "sklearn", "scipy"}
                   | {"data", "evaluate", "model", "train"})  # pipeline-local
        for node in [n for t in trees.values() for n in ast.walk(t)]:
            mod = None
            if isinstance(node, ast.Import):
                mod = node.names[0].name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module.split(".")[0]
            if mod and mod not in allowed:
                return {"valid": False,
                        "validation_error": f"imports '{mod}', which is not installed — allowed: "
                                            f"the standard library plus numpy, torch, lightgbm, "
                                            f"pandas, sklearn, scipy"}

        # 6. Budget: refuse to start an iteration we cannot finish (the
        #    Reflector still needs a request after the ML run).
        if self._budget_left(state) < 1:
            return {"valid": False, "validation_error": "LLM budget exhausted"}

        self._trace("validator", verdict="valid", files=",".join(changes))
        return {"valid": True, "validation_error": None}

    def ml_node(self, state: AgentState) -> dict:
        """Deterministic ML — data.py -> features -> model -> train. No LLM."""
        change = state["proposal"]
        t_ml = time.time()
        scratch = self.run_dir / "_scratch"
        if scratch.exists():
            shutil.rmtree(scratch)
        shutil.copytree(PIPELINE_DIR, scratch)
        for fname, code in (change.get("changes") or {change["file"]: change["code"]}).items():
            (scratch / fname).write_text(code)

        # Single-seed smoke test first — "does it run at all" is far cheaper
        # to answer than "is it better".
        ok, _, log_output = run_train_eval(scratch, self.data_dir,
                                            model=change["model"], loss=change["loss"], seed=0)
        if not ok:
            self._trace("ml", result="smoke test failed", secs=f"{time.time()-t_ml:.0f}")
            return {"ok": False, "metrics": None, "ml_seconds": time.time() - t_ml,
                    "error": f"training failed:\n{log_output[-2500:]}"}

        ms_ok, ms_metrics, ms_log = run_train_eval_multiseed(
            scratch, self.data_dir, model=change["model"], loss=change["loss"])
        if not ms_ok:
            self._trace("ml", result="multi-seed failed", secs=f"{time.time()-t_ml:.0f}")
            return {"ok": False, "metrics": None, "ml_seconds": time.time() - t_ml,
                    "error": f"passed single-seed smoke test but failed multi-seed eval:\n{ms_log[-2000:]}"}
        self._trace("ml", result="ok", primary=f"{ms_metrics['primary']:.5f}",
                    secs=f"{time.time()-t_ml:.0f}")
        return {"ok": True, "metrics": ms_metrics, "error": None,
                "ml_seconds": time.time() - t_ml}

    def evaluator_node(self, state: AgentState) -> dict:
        """Evaluator — GAUC / nDCG@5 / primary, and the accept decision.

        Compares against best_score (only ever updated on an accepted
        candidate), never against the previous candidate's score — that
        distinction was a real bug in the linear orchestrator."""
        if not state.get("ok"):
            return {"improved": False, "score_after": None,
                    "score_before": state.get("best_score")}
        m = state["metrics"]
        before = state.get("best_score")
        cand_seeds = {int(k): float(v) for k, v in (m.get("per_seed") or {}).items()}
        best_seeds = {int(k): float(v) for k, v in (state.get("best_per_seed") or {}).items()}
        improved, reason = accept_decision(cand_seeds, best_seeds, m["primary"], before)
        self.tracker.record(m["primary"])
        self._trace("evaluator", primary=f"{m['primary']:.5f}", before=f"{before:.5f}",
                    delta=f"{m['primary']-before:+.5f}", improved=improved,
                    GAUC=f"{m['valid']['GAUC']:.4f}", nDCG5=f"{m['valid']['nDCG@5']:.4f}",
                    why=reason)
        return {"improved": improved, "score_after": m["primary"], "score_before": before,
                "accept_reason": reason}

    def reflector_node(self, state: AgentState) -> dict:
        """Reflector — did it improve, why, what next. Feeds the Planner."""
        change = state.get("proposal") or {}
        if self._budget_left(state) < 1:
            return {"reflection": "(reflection skipped — LLM budget exhausted)"}
        outcome = ("IMPROVED — kept" if state.get("improved")
                   else "FAILED TO RUN" if not state.get("ok")
                   else "did not clear the +0.001 bar — discarded")
        current = read_pipeline()
        diff = diff_text(current.get(change.get("file"), ""), change.get("code", ""),
                         change.get("file", "?")) if change else ""
        prompt = build_reflector_prompt(
            hypothesis=change.get("hypothesis", "(no hypothesis — proposal failed)"),
            diff=diff, outcome=outcome,
            score_before=state.get("score_before"), score_after=state.get("score_after"),
            score_std=(state.get("metrics") or {}).get("primary_std"),
            error=state.get("error"),
        )
        try:
            resp = self.llm.complete(REFLECTOR_SYSTEM_PROMPT, prompt, max_tokens=2000)
            parsed = parse_reflector_response(resp)
            text = f"{parsed['verdict']} — {parsed['why']} NEXT: {parsed['next']}"
        except Exception as e:
            self._note_llm_error(f"{type(e).__name__}: {e}")
            self._trace("reflector", error=f"{type(e).__name__}: {e}",
                        consecutive_quota_failures=self.consecutive_quota_failures)
            return {"reflection": f"(reflection failed: {type(e).__name__}: {e})",
                    "llm_calls": state.get("llm_calls", 0) + 1}
        self._trace("reflector", verdict=parsed["verdict"])
        return {"reflection": text, "llm_calls": state.get("llm_calls", 0) + 1}

    def checkpoint_node(self, state: AgentState) -> dict:
        """Improved -> promote the change into the live pipeline."""
        change = state["proposal"]
        scratch = self.run_dir / "_scratch"
        promoted = list(change.get("changes") or {change["file"]: change["code"]})
        for fname in promoted:
            shutil.copy(scratch / fname, PIPELINE_DIR / fname)
        new_best = state["score_after"]
        self._trace("checkpoint", promoted=",".join(promoted), new_best=f"{new_best:.5f}")
        self._record(state, kept=True)
        # Advance the incumbent's PER-SEED scores alongside its mean — otherwise
        # the next paired comparison would be against a stale set of seeds.
        new_seeds = {int(k): float(v)
                     for k, v in ((state.get("metrics") or {}).get("per_seed") or {}).items()}
        return {"best_score": new_best, "best_per_seed": new_seeds}

    def recovery_node(self, state: AgentState) -> dict:
        """Failed / discarded -> record everything (including the code and the
        traceback) so the next Planner and Proposal can actually learn from it.
        The live pipeline is left untouched."""
        reason = (state.get("validation_error") or state.get("error")
                  or "did not beat best-so-far by >0.001")
        self._trace("recovery", reason=str(reason)[:160])
        self._record(state, kept=False)
        return {}

    @staticmethod
    def _hypothesis_md(state: AgentState, change: dict) -> str:
        """The human-readable write-up for one iteration.

        Includes the candidates the planner considered and REJECTED, not just
        the one it ran — the rejected alternatives and their scores are what
        make the selection auditable after the fact."""
        parts = [
            f"# Iteration {state['iteration']}\n",
            f"## Planner direction\n{state.get('direction', '')}\n",
            f"## Rationale\n{state.get('rationale', '')}\n",
        ]
        cands = state.get("candidates") or []
        if cands:
            lines = "\n".join(
                f"- **{c.get('label')}** {c.get('idea', '')} "
                f"(gain {c.get('gain', '?')}, conf {c.get('conf', '?')}, "
                f"cost {c.get('cost', '?')}, novelty {c.get('novelty', '?')})"
                for c in cands
            )
            parts.append(f"## Candidates considered\n{lines}\n")
            parts.append(f"**Selected:** {state.get('selected', '')}\n")
        parts.append(
            f"## Retrieved knowledge\n{', '.join(state.get('knowledge_ids') or [])}\n")
        parts.append(f"## Hypothesis\n{change['hypothesis']}\n")
        parts.append(f"## Reflection\n{state.get('reflection', '')}\n")
        return "\n".join(parts)

    def _record(self, state: AgentState, kept: bool):
        change = state.get("proposal") or {}
        current = read_pipeline()
        chg = change.get("changes") or ({change["file"]: change["code"]}
                                        if change.get("code") else {})
        # One combined diff across every changed file, so the record (and the
        # memory the next planner reads) shows the WHOLE change, not just part.
        diff = "\n".join(diff_text(current.get(f, ""), c, f) for f, c in chg.items()) or None
        rec = ExperimentRecord(
            iteration=state["iteration"],
            hypothesis=change.get("hypothesis"),
            file=change.get("file"), files=list(chg) or None,
            model=change.get("model"), loss=change.get("loss"),
            score_before=state.get("score_before"), score_after=state.get("score_after"),
            score_after_std=(state.get("metrics") or {}).get("primary_std"),
            metrics=state.get("metrics"), kept=kept,
            error=state.get("validation_error") or state.get("error"),
            diff=diff, code=change.get("code"),
            reflection=state.get("reflection"),
            plan=state.get("direction"), knowledge_used=state.get("knowledge_ids"),
            expected_value=state.get("expected_value"),
            candidates=state.get("candidates"),
            selected=state.get("selected"),
            ml_seconds=state.get("ml_seconds"),
        )
        self.memory.add(rec)
        it_dir = self.iterations_dir / f"{state['iteration']:03d}"
        it_dir.mkdir(parents=True, exist_ok=True)
        (it_dir / "metrics.json").write_text(json.dumps(asdict(rec), indent=2, default=float))
        if change.get("hypothesis"):
            (it_dir / "hypothesis.md").write_text(self._hypothesis_md(state, change))
        if diff:
            (it_dir / "diff.patch").write_text(diff)
        scratch = self.run_dir / "_scratch"
        if scratch.exists():
            shutil.copytree(scratch, it_dir / "pipeline_snapshot", dirs_exist_ok=True)

    def convergence_node(self, state: AgentState) -> dict:
        """Convergence Check — the FIXED rule (plateau on best-so-far)."""
        elapsed = time.time() - self.start
        converged, reason = self.tracker.converged(
            elapsed, attempted_iterations=state["iteration"])
        # The planner may recommend STOP ("no unexplored high-value direction
        # remains"), which is real information the deterministic rule cannot
        # see. It is ADVISORY and deliberately gated: honoured only once
        # enough candidates have actually been scored to support the claim,
        # so a pessimistic first-iteration answer can never end a run before
        # it has produced any evidence.
        if not converged and state.get("planner_decision") == "STOP":
            if len(self.tracker.scores) > self.tracker.config.n:
                converged, reason = True, (
                    f"planner_recommended_stop: "
                    f"{(state.get('planner_stop_reason') or '').strip()[:200]}")
            else:
                self._trace("convergence", planner_stop="ignored — only "
                            f"{len(self.tracker.scores)} scored iterations so far, "
                            f"need > {self.tracker.config.n} before honouring STOP")
        if not converged and self.consecutive_quota_failures >= 3:
            converged, reason = True, (
                f"llm_provider_quota_exhausted ({self.consecutive_quota_failures} consecutive "
                f"quota/rate-limit failures — retrying will not help; the daily cap resets at "
                f"midnight Pacific)")
        if not converged and self._budget_left(state) < LLM_CALLS_PER_ITERATION:
            converged, reason = True, (f"llm_budget_exhausted ({state.get('llm_calls')}/"
                                        f"{self.max_llm_calls} requests used)")
        self._trace("convergence", converged=converged, reason=reason or "continue",
                    best=f"{state.get('best_score'):.5f}")
        return {"converged": converged, "stop_reason": reason,
                "iteration": state["iteration"] + 1}

    # ================= GRAPH WIRING ======================================

    def build(self):
        g = StateGraph(AgentState)
        for name, fn in [
            ("memory", self.memory_node), ("planner", self.planner_node),
            ("researcher", self.researcher_node), ("proposal", self.proposal_node),
            ("validator", self.validator_node), ("ml", self.ml_node),
            ("evaluator", self.evaluator_node), ("reflector", self.reflector_node),
            ("checkpoint", self.checkpoint_node), ("recovery", self.recovery_node),
            ("convergence", self.convergence_node),
        ]:
            g.add_node(name, fn)

        g.set_entry_point("memory")
        g.add_edge("memory", "planner")
        g.add_edge("planner", "researcher")
        g.add_edge("researcher", "proposal")
        g.add_edge("proposal", "validator")

        # Validator gates the expensive ML run: an invalid proposal skips
        # straight to Recovery, costing zero compute.
        g.add_conditional_edges("validator", lambda s: "ml" if s.get("valid") else "recovery",
                                {"ml": "ml", "recovery": "recovery"})
        g.add_edge("ml", "evaluator")
        g.add_edge("evaluator", "reflector")
        # Reflector runs on BOTH branches — a failure is exactly when
        # reflection is most valuable, so it must not be skipped on failure.
        g.add_conditional_edges("reflector",
                                lambda s: "checkpoint" if s.get("improved") else "recovery",
                                {"checkpoint": "checkpoint", "recovery": "recovery"})
        g.add_edge("checkpoint", "convergence")
        g.add_edge("recovery", "convergence")
        g.add_conditional_edges("convergence",
                                lambda s: END if s.get("converged") else "memory",
                                {END: END, "memory": "memory"})
        return g.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", default=None, help="LLM model id; defaults to the provider default")
    ap.add_argument("--base-model", default="fm")
    ap.add_argument("--base-loss", default="pointwise")
    ap.add_argument("--max-llm-calls", type=int, default=18,
                    help="hard cap on LLM requests (Gemini free tier is 20/day)")
    ap.add_argument("--max-iterations", type=int, default=50)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    run_dir = ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    meter = TokenMeter()
    llm = LLMClient(model=args.model, meter=meter)
    tracker = ConvergenceTracker(config=ConvergenceConfig(max_iterations=args.max_iterations))
    memory = ExperimentMemory(path=run_dir / "run_log.jsonl")
    agent = GraphAgent(run_dir, data_dir, llm, tracker, memory, Researcher(),
                        max_llm_calls=args.max_llm_calls,
                        base_model=args.base_model, base_loss=args.base_loss)
    agent.start = time.time()

    # --- Iteration 0: reproduce the official baseline, unmodified. Outside
    # the graph deliberately — it is not an agent decision, it is the
    # harness proving it is wired correctly before any LLM is consulted.
    print(f"Iteration 0: reproducing official baseline across {len(EVAL_SEEDS)} seeds...", flush=True)
    it0 = run_dir / "iterations" / "000"
    it0.mkdir(parents=True, exist_ok=True)
    ok, metrics, log_output = run_train_eval_multiseed(
        PIPELINE_DIR, data_dir, model=args.base_model, loss=args.base_loss,
        checkpoint_path=it0 / "checkpoint.pkl")
    if not ok:
        raise RuntimeError(f"Baseline reproduction failed — fix the harness first:\n{log_output}")
    tracker.record(metrics["primary"])
    memory.add(ExperimentRecord(
        iteration=0, hypothesis="(baseline reproduction, unmodified starter kit)",
        model=args.base_model, loss=args.base_loss, score_after=metrics["primary"],
        score_after_std=metrics.get("primary_std"), metrics=metrics, kept=True))
    (it0 / "metrics.json").write_text(json.dumps(asdict(memory.records[0]), indent=2, default=float))
    print(f"  baseline valid primary (mean of {len(EVAL_SEEDS)} seeds) = {metrics['primary']:.5f} "
          f"(std {metrics['primary_std']:.5f}, GAUC {metrics['valid']['GAUC']:.4f}, "
          f"nDCG@5 {metrics['valid']['nDCG@5']:.4f})", flush=True)

    app = agent.build()
    init: AgentState = {"iteration": 1, "best_score": metrics["primary"],
                        "best_per_seed": {int(k): float(v)
                                          for k, v in (metrics.get("per_seed") or {}).items()},
                        "llm_calls": 0, "converged": False,
                        "run_dir": str(run_dir), "data_dir": str(data_dir)}
    # recursion_limit must cover nodes-per-iteration x iterations, not
    # iterations — LangGraph counts node visits ("super-steps"), and the
    # default of 25 would abort after ~2 iterations of an 11-node graph.
    final = app.invoke(init, {"recursion_limit": args.max_iterations * 12 + 20})

    summary = {
        "agent": "langgraph",
        "iterations": final.get("iteration", 0) - 1,
        "wallclock_seconds": time.time() - agent.start,
        "llm_requests": final.get("llm_calls"),
        "tokens_input": meter.input_tokens, "tokens_output": meter.output_tokens,
        "tokens_total": meter.total,
        "manual_interventions": 0,
        "stop_reason": final.get("stop_reason"),
        "best_iteration": tracker.best_index(),
        "best_valid_primary_score": max(tracker.scores) if tracker.scores else None,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
