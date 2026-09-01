"""Experiment Memory — the graph's persistent record of what has been
tried, and the single place that decides what the LLM gets to SEE about
its own history.

WHY THIS MODULE EXISTS (fix #2). The original orchestrator showed the LLM
only a one-line summary per past iteration: the hypothesis sentence and
the resulting score. It never showed the CODE that produced that score.
The practical consequence, seen live: when a candidate was discarded the
agent knew "the DCN-with-more-capacity idea scored 0.5999" but had no way
to see what was actually written, so it could not tell whether the idea
was wrong, the implementation was wrong, or a hyperparameter was badly
chosen — and nothing stopped it from re-proposing a near-identical thing
next iteration. Errors were worse: a traceback was recorded in the run
log but never surfaced back into the next hypothesis prompt at all, so
the agent could repeat a crash it had already caused.

This module stores, for every iteration: the hypothesis, the config
(file/model/loss), the metrics, the accept/reject outcome, any error, the
reflection, AND the actual code diff. `render_for_prompt()` then decides
how much of that to spend context on, because the whole history cannot
fit in a prompt: recent and instructive entries get their diff included,
older ones degrade to a summary line. See render_for_prompt's docstring
for the budget rules.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ExperimentRecord:
    iteration: int
    hypothesis: Optional[str] = None
    file: Optional[str] = None          # first changed file (back-compat)
    files: Optional[list] = None        # ALL files changed this iteration
    model: Optional[str] = None
    loss: Optional[str] = None
    score_before: Optional[float] = None
    score_after: Optional[float] = None
    score_after_std: Optional[float] = None
    metrics: Optional[dict] = None
    kept: bool = False
    error: Optional[str] = None
    # --- fix #2 payload: what was actually tried, not just what was claimed ---
    diff: Optional[str] = None          # unified diff vs. the then-current file
    code: Optional[str] = None          # full proposed file contents
    reflection: Optional[str] = None    # the Reflector node's "why / what next"
    plan: Optional[str] = None          # the Planner node's stated direction
    candidates: Optional[list] = None   # all 3 experiments the Planner weighed,
                                        # with its gain/confidence/cost/novelty
                                        # scores. Kept so the SELECTION is
                                        # auditable, not just the pick: it lets
                                        # you ask whether the agent chose well
                                        # given what it considered.
    selected: Optional[str] = None      # which candidate it picked, and why
    expected_value: Optional[str] = None  # Planner's LOW/MEDIUM/HIGH forecast —
                                        # logged so the agent's calibration can be
                                        # checked after the fact, not just its picks
    knowledge_used: Optional[list] = None  # Researcher/RAG doc ids retrieved
    ml_seconds: Optional[float] = None  # wallclock for train+eval of this candidate.
                                        # Recorded because TRAINING, not the LLM, is
                                        # the real cost: node timings from a live run
                                        # put the ml node at 87% of wallclock and all
                                        # three LLM calls together at ~13%. An agent
                                        # told to weigh "expected gain per unit cost"
                                        # needs the number that actually dominates.

    def outcome(self) -> str:
        if self.error:
            return "ERROR"
        if self.kept:
            return "KEPT"
        return "DISCARDED"


class ExperimentMemory:
    """Append-only experiment log with prompt-rendering policy."""

    def __init__(self, path: Path = None):
        self.records: list[ExperimentRecord] = []
        self.path = Path(path) if path else None

    def add(self, record: ExperimentRecord) -> None:
        self.records.append(record)
        if self.path:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(asdict(record), default=float) + "\n")

    # ---- queries the Planner / Validator use -------------------------------

    def best_record(self) -> Optional[ExperimentRecord]:
        scored = [r for r in self.records if isinstance(r.score_after, (int, float))]
        return max(scored, key=lambda r: r.score_after) if scored else None

    def best_score(self) -> Optional[float]:
        b = self.best_record()
        return b.score_after if b else None

    def failures(self) -> list[ExperimentRecord]:
        return [r for r in self.records if not r.kept and r.iteration > 0]

    def tried_model_names(self) -> set:
        return {r.model for r in self.records if r.model}

    def error_signatures(self) -> list[str]:
        """Last line of each traceback — cheap way to let the Validator and
        the prompt flag 'you already crashed this exact way once'."""
        sigs = []
        for r in self.records:
            if r.error:
                last = [ln for ln in r.error.strip().splitlines() if ln.strip()]
                if last:
                    sigs.append(last[-1][:200])
        return sigs

    # ---- prompt rendering (the actual fix #2) ------------------------------

    def render_for_prompt(self, max_diff_chars: int = 2600,
                          full_detail_last_n: int = 3,
                          max_error_chars: int = 900) -> str:
        """Render history for the LLM, spending context where it teaches most.

        Budget rules, in priority order:
          1. The CURRENT BEST iteration always gets its diff shown — it is
             the code the agent is building on top of, so it must be able
             to see what actually worked.
          2. The last `full_detail_last_n` iterations get their diff shown
             (or their traceback, if they errored) — these are the ones the
             agent is most likely to iterate on or repeat.
          3. Everything older degrades to a one-line summary, exactly as
             before, so long runs don't blow the context window.
        Diffs are truncated to `max_diff_chars` with an explicit marker so
        the agent knows it's seeing a fragment, not the whole change.
        """
        if not self.records:
            return "(no iterations yet — this is the first change after baseline reproduction)"

        best = self.best_record()
        best_iter = best.iteration if best else None
        recent_cutoff = max(r.iteration for r in self.records) - full_detail_last_n + 1

        blocks = []
        for r in self.records:
            score_str = (f"{r.score_after:.5f}" if isinstance(r.score_after, (int, float))
                         else str(r.score_after))
            std_str = (f" (std {r.score_after_std:.5f})"
                       if isinstance(r.score_after_std, (int, float)) else "")
            tag = {"KEPT": "[KEPT]",
                   "DISCARDED": "[DISCARDED — did not beat best-so-far by >0.001; "
                                "treat a near-miss as 'indistinguishable from noise', not 'bad idea']",
                   "ERROR": "[ERROR — this candidate never produced a score]"}[r.outcome()]
            if r.iteration == best_iter:
                tag += " <-- CURRENT BEST; this is the code now live in the pipeline"

            rt = f" [{r.ml_seconds:.0f}s to train+evaluate]" if r.ml_seconds else ""
            # Per-seed scores, not just the mean. The whole accept/reject rule
            # rests on distinguishing a real effect from seed noise, so the
            # agent needs to SEE the spread it is being asked to reason about:
            # a mean that sits on three tightly-clustered seeds means something
            # different from the same mean produced by one outlier. The data
            # was already recorded in metrics['per_seed'] and simply was not
            # being rendered.
            seeds = (r.metrics or {}).get("per_seed") or {}
            seed_str = ""
            if isinstance(seeds, dict) and seeds:
                inner = "  ".join(f"seed{k}={float(v):.5f}" for k, v in seeds.items()
                                  if isinstance(v, (int, float)))
                if inner:
                    seed_str = f"\n  per-seed: {inner}"
            delta_str = ""
            if isinstance(r.score_after, (int, float)) and isinstance(r.score_before, (int, float)):
                delta_str = f"  (delta {r.score_after - r.score_before:+.5f})"
            head = (f"Iteration {r.iteration}: {r.hypothesis}\n"
                    f"  config: files={r.files or [r.file]} model={r.model} loss={r.loss}\n"
                    f"  -> mean primary {score_str}{std_str} (was {r.score_before})"
                    f"{delta_str}{rt} {tag}{seed_str}")

            detailed = (r.iteration == best_iter) or (r.iteration >= recent_cutoff)

            if detailed and r.error:
                err = r.error.strip()
                if len(err) > max_error_chars:
                    err = err[:max_error_chars] + "\n  ... [traceback truncated]"
                head += ("\n  WHAT WENT WRONG (do not repeat this failure mode):\n"
                         + "\n".join("    " + ln for ln in err.splitlines()))

            if detailed and r.diff:
                d = r.diff.strip()
                if len(d) > max_diff_chars:
                    d = d[:max_diff_chars] + "\n... [diff truncated]"
                label = ("CODE THAT PRODUCED THIS RESULT" if not r.error
                         else "CODE THAT FAILED")
                head += (f"\n  {label} (unified diff):\n"
                         + "\n".join("    " + ln for ln in d.splitlines()))

            if r.reflection:
                head += f"\n  REFLECTION: {r.reflection.strip()}"

            blocks.append(head)

        return "\n\n".join(blocks)

    def render_compact(self) -> str:
        """One line per iteration — used by the Planner, which needs the
        shape of the search so far, not the code."""
        out = []
        for r in self.records:
            s = (f"{r.score_after:.5f}" if isinstance(r.score_after, (int, float)) else "n/a")
            rt = f" {r.ml_seconds:.0f}s" if r.ml_seconds else ""
            out.append(f"  iter {r.iteration}: {r.outcome():10s} {s}{rt}  "
                       f"model={r.model}  {(r.hypothesis or '(error)')[:110]}")
        return "\n".join(out)
