"""Extract every iteration across every agent run into one JSON blob for
results/dashboard.html.

Deliberately a separate step from the dashboard itself: the run logs are
the source of truth, and regenerating the data must never involve
hand-editing the page. Re-run this after any new agent run, then
re-publish the dashboard.

Usage: python3 results/build_dashboard_data.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

# Which runs to surface, in narrative order, with the context a reader needs
# to interpret the numbers. Mock/harness runs are included but flagged, so
# nobody mistakes a scripted replay for a real result.
RUN_META = [
    ("agent_run_01", {
        "phase": "Phase 1 — manual",
        "short": "PHASE 1 · manual",
        "agent": "human-driven",
        "real": True,
        "note": "Hand-built iterations that validated the harness and found the one "
                "robust improvement (DeepFM head). Iteration 8 is a methodology check "
                "that retracts two earlier single-seed 'wins' as noise.",
    }),
    ("agent_autonomous_02_attempt1_scorebeforebug", {
        "phase": "Phase 2 — autonomous (aborted)",
        "short": "PHASE 2 · aborted",
        "agent": "linear orchestrator",
        "real": True,
        "note": "Killed mid-run: iteration 3 was compared against iteration 2's "
                "DISCARDED score instead of the true best, so a worse model was kept "
                "and overwrote better code. Kept as the record of that bug.",
    }),
    ("agent_autonomous_03", {
        "phase": "Phase 2 — autonomous",
        "short": "PHASE 2 · linear",
        "agent": "linear orchestrator",
        "real": True,
        "note": "The linear agent after the accept/reject fix. Stopped on "
                "'score_plateaued' after 5 iterations — itself later found to be a "
                "convergence bug: it was still improving when it quit.",
    }),
    ("graph_gemini_01", {
        "phase": "Phase 3 — LangGraph",
        "short": "PHASE 3 · graph",
        "agent": "graph agent",
        "real": True,
        "note": "Planner/Researcher/Validator/Reflector as separate nodes, with an "
                "explicit architecture catalog. Note the proposals: DLRM, AutoInt, "
                "FiBiNET — distinct named architectures rather than one mutating lineage.",
    }),
    ("graph_mock_validation_01", {
        "phase": "Harness test",
        "short": "MOCK · graph",
        "agent": "graph agent (mock)",
        "real": False,
        "note": "Scripted replay, no LLM and no network — exercises all three graph "
                "branches at zero API cost. Not a research result.",
    }),
    ("agent_mock_validation_01", {
        "phase": "Harness test",
        "short": "MOCK · linear",
        "agent": "linear orchestrator (mock)",
        "real": False,
        "note": "Scripted replay validating the linear agent's accept/reject and "
                "failure paths. Not a research result.",
    }),
]

BASELINE = 0.60144

# Phase 1 iterations 9 and 11 were multi-seeded by hand before the harness
# wrote a structured metrics.json, so their means survive only in
# results/results_table.md. Transcribed here rather than left blank, with
# the source named, so the dashboard is complete and every number in it is
# traceable to a file in the repo. Iteration 8 is deliberately absent: it
# is a methodology check comparing three configs, not a single candidate,
# and has no one score to report.
PHASE1_TABLE_SCORES = {
    ("agent_run_01", 9): {"score_after": 0.5989, "score_std": None,
                          "note": "3-seed mean, from results/results_table.md "
                                  "(iteration 9 predates structured metrics.json)"},
    ("agent_run_01", 11): {"score_after": 0.60438, "score_std": None,
                           "note": "3-seed mean, from results/results_table.md "
                                   "(iteration 11 predates structured metrics.json)"},
}


def diff_stats(run_dir: Path, iteration: int, rec: dict):
    """Summarise what actually changed: +/- line counts and any classes or
    functions added. 'What are the main changes' is the question a reader
    has when a hypothesis says 'add a cross layer' — the diff answers it."""
    diff = rec.get("diff")
    if not diff:
        p = run_dir / "iterations" / f"{iteration:03d}" / "diff.patch"
        if p.exists():
            diff = p.read_text()
    if not diff:
        return None
    added = [l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    new_defs = []
    for l in added:
        m = re.match(r"\+\s*(class|def)\s+(\w+)", l)
        if m:
            new_defs.append(f"{m.group(1)} {m.group(2)}")
    return {
        "added": len(added),
        "removed": len(removed),
        "new_defs": new_defs[:12],
        "patch": diff if len(diff) < 7000 else diff[:7000] + "\n... [truncated]",
    }


def load_run(name: str, meta: dict):
    run_dir = RUNS / name
    log = run_dir / "run_log.jsonl"
    if not log.exists():
        return None
    iters = []
    for line in log.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        m = rec.get("metrics") or {}
        valid = m.get("valid") or {}
        it = rec.get("iteration")
        files = rec.get("files") or ([rec["file"]] if rec.get("file") else [])

        # Phase 1's later iterations (8-11) predate the orchestrator's
        # run_log format: they were multi-seeded by hand and their scores
        # live only in the per-iteration metrics.json, under a different
        # shape ({mean_primary, std_primary, seeds:{seed0:{...}}}). Without
        # this the dashboard would show "no score" for the single most
        # important result in the whole project (DeepFM, 0.60419).
        side = run_dir / "iterations" / f"{it:03d}" / "metrics.json" if isinstance(it, int) else None
        if rec.get("score_after") is None and side and side.exists():
            try:
                sm = json.loads(side.read_text())
            except Exception:
                sm = {}
            if "mean_primary" in sm:
                rec["score_after"] = sm["mean_primary"]
                rec["score_after_std"] = sm.get("std_primary")
                rec["score_before"] = rec.get("score_before") or sm.get("baseline_mean_primary")
                s0 = (sm.get("seeds") or {}).get("seed0") or {}
                valid = {"GAUC": s0.get("GAUC"), "nDCG@5": s0.get("nDCG@5")}
                m = dict(m, per_seed={k: v.get("primary") for k, v in
                                       (sm.get("seeds") or {}).items()})
                if sm.get("verdict"):
                    rec["reflection"] = sm["verdict"]
        override = PHASE1_TABLE_SCORES.get((name, it))
        if override and rec.get("score_after") is None:
            rec["score_after"] = override["score_after"]
            rec["score_after_std"] = override["score_std"]

        iters.append({
            "iteration": it,
            "source_note": override["note"] if override else None,
            "hypothesis": rec.get("hypothesis"),
            "plan": rec.get("plan"),
            "reflection": rec.get("reflection"),
            "files": files,
            "model": rec.get("model"),
            "loss": rec.get("loss"),
            "score_before": rec.get("score_before"),
            "score_after": rec.get("score_after"),
            "score_std": rec.get("score_after_std") or m.get("primary_std"),
            "gauc": valid.get("GAUC"),
            "ndcg5": valid.get("nDCG@5"),
            "per_seed": m.get("per_seed"),
            "kept": bool(rec.get("kept")),
            "error": rec.get("error"),
            "knowledge_used": rec.get("knowledge_used"),
            "diff": diff_stats(run_dir, it, rec) if isinstance(it, int) else None,
        })

    summary = {}
    sp = run_dir / "summary.json"
    if sp.exists():
        try:
            summary = json.loads(sp.read_text())
        except Exception:
            pass

    # Phase 1's iteration 8 was a methodology check that RETRACTED the
    # "kept" status of iterations 3 and 7 — both had been accepted on a
    # single seed, and a 3-seed re-test showed neither was distinguishable
    # from baseline. Marking them keeps the dashboard honest: a reader
    # scanning for green "kept" badges would otherwise count two
    # improvements that this project itself later withdrew.
    if name == "agent_run_01":
        for i in iters:
            if i["iteration"] in (3, 7):
                i["retracted"] = ("Retracted by iteration 8: accepted on a single seed, "
                                  "but the 3-seed mean is not distinguishable from baseline.")

    scored = [i for i in iters if isinstance(i["score_after"], (int, float))]
    kept_scored = [i for i in scored
                   if i["kept"] and not i.get("retracted") and i["iteration"] != 0]
    return {
        "name": name,
        **meta,
        "iterations": iters,
        "summary": summary,
        "n_iterations": len(iters),
        "n_kept": sum(1 for i in iters
                      if i["kept"] and not i.get("retracted") and i["iteration"] != 0),
        "n_errors": sum(1 for i in iters if i["error"]),
        # 'best' is the highest score any candidate reached; 'best_kept' is
        # the highest score actually ACCEPTED and left live in the pipeline.
        # They differ when a candidate scores highest but fails the
        # >0.001 bar (Phase 1 iteration 11 scored 0.60438 but was correctly
        # discarded as within noise of iteration 10's 0.60419).
        "best": max((i["score_after"] for i in scored), default=None),
        "best_kept": max((i["score_after"] for i in kept_scored), default=None),
    }


def main():
    runs = []
    for name, meta in RUN_META:
        r = load_run(name, meta)
        if r:
            runs.append(r)
        else:
            print(f"  (skipped {name}: no run_log.jsonl)")
    out = {"baseline": BASELINE, "runs": runs}
    dest = ROOT / "results" / "dashboard_data.json"
    dest.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {dest}")
    for r in runs:
        b = f"{r['best']:.5f}" if r["best"] else "n/a"
        print(f"  {r['name']:45s} {r['n_iterations']:3d} iters  best={b}  "
              f"kept={r['n_kept']}  errors={r['n_errors']}")


if __name__ == "__main__":
    main()
