"""Generate results/resource_usage.md — the cost side of every agent run.

The README's project layout promises `results/` holds a "results table +
resource usage summary". The results table existed; this is the summary
that did not. It matters more than a normal cost report would, because
this challenge grades AUTONOMY: "how many times did a human have to step
in" and "what did the search cost" are close to headline metrics, and
every run already records them in summary.json — nothing was aggregating
them.

Also emits per-NODE wallclock for the graph runs (recoverable from
graph_trace.jsonl timestamps), which answers a question the per-run totals
cannot: of the ~19 minutes a 3-iteration run takes, how much is the LLM
thinking versus GPUs-less CPU training? The answer drives what is worth
optimising, and feeds the agent's own cost-awareness.

Usage: python3 results/build_resource_usage.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

# Runs in narrative order, with how each one ended. Runs that were killed or
# crashed have no summary.json, so their outcome is recorded here by hand —
# omitting them would flatter the numbers by counting only clean runs.
RUN_ORDER = [
    ("agent_run_01", "Phase 1 — manual", "human-driven",
     "Completed. 11 hand-built iterations; no LLM in the loop."),
    ("agent_autonomous_01_attempt1_parserbug", "Phase 2 — attempt 1", "linear",
     "CRASHED after iteration 0 — an unhandled parser exception took down the process."),
    ("agent_autonomous_01_attempt2_quota_exhausted", "Phase 2 — attempt 2", "linear",
     "RAN AWAY to 391 no-op iterations after the daily LLM quota was exhausted; "
     "the iteration cap was counting scored iterations only."),
    ("agent_autonomous_02_attempt1_scorebeforebug", "Phase 2 — attempt 3", "linear",
     "KILLED BY HAND mid-run after an accept/reject bug was spotted live: a worse "
     "candidate had been kept and had overwritten better code."),
    ("agent_autonomous_03", "Phase 2 — final", "linear",
     "Completed cleanly. (Its 'score_plateaued' stop was later found to be a "
     "convergence bug — it quit while still improving.)"),
    ("graph_gemini_01", "Phase 3 — LangGraph", "graph",
     "Completed cleanly on the iteration cap, 9/9 LLM requests used."),
    ("graph_mock_validation_01", "Harness test", "graph (mock)",
     "Scripted replay, no LLM and no network. Not a research result."),
    ("graph_mock_merged", "Harness test", "graph (mock)",
     "Scripted replay validating the merged planner prompt. Not a research result."),
    ("agent_mock_validation_01", "Harness test", "linear (mock)",
     "Scripted replay validating the linear agent's accept/reject paths."),
]

# Interventions a human actually made, per run. summary.json's
# `manual_interventions` counter is only ever incremented by hand and reads 0
# everywhere — which is TRUE for its intended meaning (nobody edited a running
# run's state or hand-fixed a candidate) but would be misleading reported
# alone, because two runs were terminated by a human. Recorded explicitly so
# the autonomy claim is defensible rather than an artefact of an
# under-incremented counter.
HUMAN_INTERVENTIONS = {
    "agent_autonomous_01_attempt2_quota_exhausted":
        "1 — run terminated by hand once the runaway was noticed.",
    "agent_autonomous_02_attempt1_scorebeforebug":
        "1 — run terminated by hand after the accept/reject bug was spotted.",
}


def node_timings(run_dir: Path):
    """Per-node wallclock from graph_trace.jsonl. Each trace line is written
    when a node FINISHES, so a node's duration is its own timestamp minus the
    previous line's. The first line has no predecessor and is skipped."""
    p = run_dir / "graph_trace.jsonl"
    if not p.exists():
        return None
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if len(rows) < 2:
        return None
    per = {}
    for prev, cur in zip(rows, rows[1:]):
        per.setdefault(cur["node"], []).append(cur["t"] - prev["t"])
    return {k: (sum(v), len(v)) for k, v in sorted(per.items())}


def load(name):
    d = RUNS / name
    if not d.exists():
        return None
    out = {"name": name}
    sp = d / "summary.json"
    if sp.exists():
        try:
            out.update(json.loads(sp.read_text()))
        except Exception:
            pass
    log = d / "run_log.jsonl"
    if log.exists():
        recs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        out["n_records"] = len(recs)
        out["n_kept"] = sum(1 for r in recs if r.get("kept") and r.get("iteration"))
        out["n_errors"] = sum(1 for r in recs if r.get("error"))
    out["nodes"] = node_timings(d)
    return out


def fmt_secs(s):
    if s is None:
        return "—"
    return f"{s/60:.1f} min" if s >= 90 else f"{s:.0f} s"


def main():
    runs = [(n, ph, ag, note, load(n)) for n, ph, ag, note in RUN_ORDER]
    runs = [r for r in runs if r[4]]

    L = []
    L.append("# Resource usage\n")
    L.append("Generated by `results/build_resource_usage.py` from each run's "
             "`summary.json`, `run_log.jsonl` and `graph_trace.jsonl`. "
             "Regenerate after any new run.\n")

    # ---- autonomy -------------------------------------------------------
    L.append("## Human interventions\n")
    L.append("The challenge grades autonomy, so this is the number that matters "
             "most. Two senses of it, kept separate on purpose:\n")
    L.append("**Inside a run — 0, across every run.** No run had its state edited "
             "by hand, no candidate was hand-fixed, no score was hand-entered, and "
             "no experiment was chosen for the agent. Every iteration in every log "
             "was proposed, applied, trained, scored and accepted or rejected "
             "without a human in the loop. This is what `manual_interventions: 0` "
             "in each `summary.json` records.\n")
    L.append("**Starting and stopping runs — 2.** A human killed two runs after "
             "spotting bugs in the harness itself (a runaway iteration counter, "
             "and an accept/reject comparison against the wrong baseline). Those "
             "are interventions on the *experiment*, not on the agent's reasoning, "
             "but reporting a flat zero without them would be misleading:\n")
    for k, v in HUMAN_INTERVENTIONS.items():
        L.append(f"- `{k}` — {v}")
    L.append("")

    # ---- per-run table --------------------------------------------------
    L.append("## Per-run cost\n")
    L.append("| run | agent | iters | wallclock | LLM reqs | tokens in | tokens out | total |")
    L.append("|---|---|---|---|---|---|---|---|")
    tot_in = tot_out = tot_wall = tot_req = 0
    for name, phase, agent, _note, d in runs:
        real = d.get("tokens_total", 0) > 0
        reqs = d.get("llm_requests")
        if reqs is None and real and agent == "linear":
            # The linear orchestrator never recorded a request count. Its shape
            # is known and fixed (1 hypothesis call per iteration, plus up to
            # MAX_FIX_ATTEMPTS on error), so the floor is one per iteration.
            # Marked with ">=" rather than silently reported as exact.
            reqs = f">={d.get('n_records', 0) - 1}"
        if real:
            tot_in += d.get("tokens_input", 0)
            tot_out += d.get("tokens_output", 0)
            tot_req += reqs if isinstance(reqs, int) else 0
        tot_wall += d.get("wallclock_seconds", 0) or 0
        L.append(f"| `{name}` | {agent} | {d.get('n_records','—')} | "
                 f"{fmt_secs(d.get('wallclock_seconds'))} | {reqs if reqs else '—'} | "
                 f"{d.get('tokens_input',0) or '—'} | {d.get('tokens_output',0) or '—'} | "
                 f"{d.get('tokens_total',0) or '—'} |")
    L.append(f"| **totals (real-LLM runs)** | | | {fmt_secs(tot_wall)} | {tot_req}+ | "
             f"{tot_in:,} | {tot_out:,} | **{tot_in+tot_out:,}** |")
    L.append("")
    L.append("The request count is exact only for the graph agent, which tracks it. "
             "The linear orchestrator recorded tokens but never a request count, so "
             "its figure is a floor (one hypothesis call per iteration, plus up to "
             "3 more per iteration that hit an error) — worth noting because on a "
             "20-requests/day free tier, requests, not tokens, are the scarce "
             "resource.")
    L.append("")
    L.append("Mock rows show zero tokens by design — the mock provider replays "
             "scripted responses with no network call, which is the point of it: "
             "the whole graph can be exercised end to end for free.\n")

    # ---- how each run ended --------------------------------------------
    L.append("## How each run ended\n")
    for name, phase, agent, note, d in runs:
        stop = d.get("stop_reason")
        L.append(f"- **`{name}`** ({phase}) — {note}"
                 + (f" Stop reason: `{stop}`." if stop else ""))
    L.append("")

    # ---- where the time goes -------------------------------------------
    L.append("## Where the wallclock actually goes\n")
    L.append("Per-node totals from the graph runs' `graph_trace.jsonl`. This is "
             "the breakdown that decides what is worth optimising — and it says "
             "the LLM is not the bottleneck.\n")
    for name, phase, agent, _n, d in runs:
        if not d.get("nodes"):
            continue
        total = sum(t for t, _ in d["nodes"].values())
        L.append(f"**`{name}`** — {fmt_secs(total)} traced\n")
        L.append("| node | total | calls | mean | share |")
        L.append("|---|---|---|---|---|")
        shown = 0
        for node, (t, n) in sorted(d["nodes"].items(), key=lambda kv: -kv[1][0]):
            if total and 100 * t / total < 0.5:
                continue   # sub-1% bookkeeping nodes; listed in aggregate below
            shown += t
            L.append(f"| {node} | {fmt_secs(t)} | {n} | {fmt_secs(t/n)} | "
                     f"{100*t/total:.0f}% |")
        rest = total - shown
        if rest > 0:
            L.append(f"| *(all other nodes)* | {fmt_secs(rest)} | | | "
                     f"{100*rest/total:.0f}% |")
        L.append("")

    # ---- efficiency -----------------------------------------------------
    L.append("## Cost per result\n")
    real_runs = [(n, d) for n, _p, _a, _no, d in runs if d.get("tokens_total", 0) > 0]
    for n, d in real_runs:
        kept = d.get("n_kept", 0)
        toks = d.get("tokens_total", 0)
        wall = d.get("wallclock_seconds", 0)
        per = f"{toks//kept:,} tokens" if kept else "no accepted change"
        L.append(f"- `{n}`: {toks:,} tokens and {fmt_secs(wall)} produced "
                 f"{kept} accepted improvement(s) — {per} each.")
    L.append("")
    L.append("Read that alongside `results_table.md`: the accepted improvements "
             "in the autonomous runs land in the same 0.6041–0.6042 band as the "
             "hand-built DeepFM result, so the honest reading is that the token "
             "spend bought *reproduction* of a known ceiling by independent "
             "routes, not movement past it.\n")

    # ---- budget ---------------------------------------------------------
    L.append("## Budget headroom\n")
    L.append("The competition allows 50 iterations and 6 hours of wallclock. "
             "Nothing here came close to either — the binding constraint was "
             "never compute:\n")
    L.append("- Longest run: "
             f"{fmt_secs(max(d.get('wallclock_seconds',0) for _n,_p,_a,_no,d in runs))} "
             "against a 6-hour ceiling.")
    L.append("- The real limit was the **LLM provider's free tier: 20 requests/day**. "
             "At 3 requests per iteration the graph agent gets ~6 experiments a day, "
             "which is why `--max-llm-calls` exists and why the Validator rejects "
             "bad proposals before spending training time on them.")
    L.append("- Training cost per candidate is ~4 runs (1 smoke test + 3 seeds). "
             "The encoded-data cache cut the per-run load+encode step from ~13-17 s "
             "to ~0.1 s, which is why a 3-seed evaluation is affordable at all.\n")

    dest = ROOT / "results" / "resource_usage.md"
    dest.write_text("\n".join(L))
    print(f"wrote {dest}")
    print(f"  {len(real_runs)} real-LLM runs, {tot_in+tot_out:,} tokens total, "
          f"{tot_req} LLM requests, {fmt_secs(tot_wall)} wallclock")


if __name__ == "__main__":
    main()
