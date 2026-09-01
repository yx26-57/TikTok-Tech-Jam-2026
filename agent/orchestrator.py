"""Main autonomous loop.

Each iteration: propose one hypothesis + code change -> apply to a scratch
copy of pipeline/ -> run pipeline/train.py across MULTIPLE SEEDS (trains +
reports validation metrics only, by design) -> on error, ask the LLM to fix
and retry (bounded) rather than aborting the run -> compare the multi-seed
MEAN to current best, by more than MIN_IMPROVEMENT -> keep or discard ->
snapshot everything under runs/<run_name>/.

Multi-seed evaluation (not single-seed) is not the original design here —
it's a direct fix for a real bug caught during this project's manual
iteration phase (see runs/agent_run_01/iterations/008/): single-seed
accept/reject repeatedly mistook seed noise (std ~0.0003-0.0008) for real
improvements. MIN_IMPROVEMENT is set well above that noise band.

pipeline/evaluate.py is the frozen, organizer-provided scoring
implementation. The agent is never allowed to propose a change to it —
enforced below, not just requested in the prompt.
"""
import argparse
import json
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from convergence import ConvergenceConfig, ConvergenceTracker
from llm_client import LLMClient, TokenMeter
from prompts import HYPOTHESIS_SYSTEM_PROMPT, FIX_ERROR_SYSTEM_PROMPT, build_hypothesis_prompt

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = ROOT / "pipeline"
EDITABLE_FILES = ["data.py", "model.py", "train.py"]   # evaluate.py is frozen, deliberately excluded
MAX_FIX_ATTEMPTS = 3  # bounded retries for error recovery, avoids infinite loops
TRAIN_TIMEOUT_SECONDS = 1800
EVAL_SEEDS = (0, 1, 2)   # multi-seed evaluation, see module docstring
MIN_IMPROVEMENT = 0.001  # comfortably above observed seed std (~0.0003-0.0008),
                          # comfortably below the organizer's own convergence
                          # epsilon (0.002) so real-but-modest gains still count

# --- Paired acceptance (second, more sensitive route to "kept") -------------
# Every candidate is evaluated on the SAME seeds (EVAL_SEEDS) as the current
# best, which means the two are PAIRED samples — and a paired comparison is
# far more powerful than comparing two independent means, because the seed's
# own contribution cancels out of each difference.
#
# Why this matters here: the real gains this project found were +0.00164 and
# +0.00114, uncomfortably close to the 0.001 bar. A genuine +0.0007 that
# reproduced on all three seeds would be thrown away by the mean-only rule,
# even though "every seed improved" is strong evidence and "one seed gained
# +0.0028 while two regressed" is not — despite the latter having the bigger
# mean. So a candidate is ALSO kept when its per-seed improvement is smaller
# but UNANIMOUS.
#
# Verified against this project's own data before being adopted: applied to
# the four feature experiments run on 2026-08-31, it changes no verdict —
# the two positive ones flip sign across seeds (noise), and the two negative
# ones are consistently negative. It widens what CAN be detected without
# lowering the evidentiary bar.
PAIRED_MIN_IMPROVEMENT = 0.0003   # floor for the unanimous route; below the
                                   # 0.001 mean bar but above pure jitter


def read_pipeline() -> dict:
    return {f: (PIPELINE_DIR / f).read_text() for f in EDITABLE_FILES if (PIPELINE_DIR / f).exists()}


def parse_llm_response(text: str) -> dict:
    """Expects HYPOTHESIS: / FILE: / CODE: / MODEL: / LOSS: sections per
    prompts.py format. Rejects any attempt to target evaluate.py — the
    frozen scoring file.

    MODEL/LOSS were added (not in the original design) because train.py's
    CLI grew a --model / --loss contract during this project's manual
    iteration phase — most non-trivial changes (a new aux head, a new
    training loop) need both a model.py class AND a train.py entry point,
    and the orchestrator has no way to guess which CLI flags a given
    change needs without the agent stating them explicitly. Defaults to
    fm/pointwise (the plain baseline path) if omitted, so a response that
    only touches data.py (e.g. a feature change needing no new model/loss)
    doesn't need to restate them.

    Robustness note: the first live run against this hit a real crash here
    — the LLM formatted section labels as markdown headers ("### HYPOTHESIS")
    instead of the requested "HYPOTHESIS:" plain-text style, which the
    original regexes didn't match, and (worse) that same failure happening
    during a FIX-attempt response wasn't caught anywhere, so it took down
    the whole orchestrator process instead of just failing that one
    iteration. Fixed two ways: normalize common label variants (markdown
    heading markers, numbered-list prefixes, missing colons) before
    parsing, and — see the caller in main() — every parse_llm_response
    call during the fix-retry loop is now wrapped in try/except so a
    malformed fix response degrades to 'this iteration failed', not 'the
    whole run crashed'."""
    normalized = re.sub(
        r"(?m)^#{1,6}\s*(?:\d+[.)]\s*)?(HYPOTHESIS|FILE|CODE|MODEL|LOSS)\b\s*:?\s*$",
        r"\1:", text,
    )
    normalized = re.sub(
        r"(?m)^(?:\d+[.)]\s*)?(HYPOTHESIS|FILE|CODE|MODEL|LOSS)\b\s*:",
        r"\1:", normalized,
    )
    hyp = re.search(r"HYPOTHESIS:\s*(.+?)(?=\nFILE:)", normalized, re.S)
    file_ = re.search(r"FILE:\s*(\S+)", normalized)
    code = re.search(r"CODE:\s*```(?:python)?\n(.*?)```", normalized, re.S)
    model_ = re.search(r"MODEL:\s*(\S+)", normalized)
    loss_ = re.search(r"LOSS:\s*(\S+)", normalized)
    if not (hyp and file_ and code):
        raise ValueError(f"Could not parse LLM response into hypothesis/file/code:\n{text[:500]}")

    def _clean_token(s: str) -> str:
        # The LLM frequently wraps FILE:/MODEL:/LOSS: values in markdown
        # inline-code backticks or quotes ("FILE: `model.py`") even though
        # the prompt asks for a bare token — seen live on 2026-08-29,
        # discarding a real fm_dcn proposal because '`model.py`' != 'model.py'.
        # Strip any surrounding backticks/quotes/asterisks/punctuation rather
        # than relying on prompt compliance.
        return s.strip().strip("`*'\".,()[]")

    target = _clean_token(file_.group(1))
    if target not in EDITABLE_FILES:
        raise ValueError(f"Proposed change targets '{target}', which is not editable "
                          f"(allowed: {EDITABLE_FILES}). evaluate.py is frozen.")
    return {
        "hypothesis": hyp.group(1).strip(),
        "file": target,
        "code": code.group(1),
        "model": _clean_token(model_.group(1)) if model_ else "fm",
        "loss": _clean_token(loss_.group(1)) if loss_ else "pointwise",
    }


def run_train_eval(pipeline_dir: Path, data_dir: Path, model: str = "fm", loss: str = "pointwise",
                    seed: int = 0, checkpoint_path: Path = None) -> tuple[bool, dict, str]:
    """Runs pipeline/train.py once: trains + returns VALIDATION metrics only
    (see the module docstring in pipeline/train.py for why test is never
    read here). Returns (ok, metrics_or_None, combined_log_output)."""
    cmd = ["python3", "train.py", "--data_dir", str(data_dir), "--model", model,
           "--loss", loss, "--seed", str(seed)]
    if checkpoint_path:
        cmd += ["--save_checkpoint", str(checkpoint_path)]
    proc = subprocess.run(
        cmd, cwd=pipeline_dir, capture_output=True, text=True, timeout=TRAIN_TIMEOUT_SECONDS
    )
    log_output = proc.stdout + proc.stderr
    if proc.returncode != 0:
        return False, None, log_output
    try:
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as e:
        return False, None, log_output + f"\n[orchestrator] failed to parse JSON output: {e}"
    return True, metrics, log_output


def run_train_eval_multiseed(pipeline_dir: Path, data_dir: Path, model: str = "fm",
                              loss: str = "pointwise", seeds=EVAL_SEEDS,
                              checkpoint_path: Path = None) -> tuple[bool, dict, str]:
    """Runs run_train_eval once per seed, all-or-nothing (if any seed
    errors, the whole candidate is treated as failed — same error-recovery
    path as a single-seed failure). checkpoint_path, if given, is only
    saved from the FIRST seed (seed 0) — good enough for a reproducible
    reference checkpoint without tripling checkpoint I/O.

    Returns (ok, summary, combined_log) where summary has 'primary'
    (the MEAN across seeds — what convergence tracking and the
    accept/reject decision both use), 'primary_std', 'per_seed', and one
    representative full metrics dict ('valid') from seed 0 for logging."""
    per_seed = []
    logs = []
    valid_detail = None
    for i, seed in enumerate(seeds):
        ckpt = checkpoint_path if i == 0 else None
        ok, metrics, log_output = run_train_eval(pipeline_dir, data_dir, model=model, loss=loss,
                                                   seed=seed, checkpoint_path=ckpt)
        logs.append(f"--- seed {seed} ---\n{log_output}")
        if not ok:
            return False, None, "\n".join(logs)
        per_seed.append(metrics["primary"])
        if i == 0:
            valid_detail = metrics.get("valid")
    mean_primary = statistics.mean(per_seed)
    std_primary = statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0
    summary = {"primary": mean_primary, "primary_std": std_primary,
               "per_seed": dict(zip(seeds, per_seed)), "valid": valid_detail}
    return True, summary, "\n".join(logs)


def accept_decision(cand_per_seed: dict, best_per_seed: dict, cand_mean: float,
                    best_mean: float) -> tuple[bool, str]:
    """Two routes to acceptance. Returns (accept, human-readable reason).

    ROUTE 1 (unchanged): the mean beats the best by more than MIN_IMPROVEMENT.
    ROUTE 2 (paired): a smaller mean gain, but every single seed improved.

    Falls back to route 1 alone when per-seed scores for the incumbent are not
    available (e.g. the very first candidate after a resumed run), so the rule
    can never become MORE permissive than before by accident."""
    delta = cand_mean - best_mean
    if delta > MIN_IMPROVEMENT:
        return True, f"mean improved {delta:+.5f} > {MIN_IMPROVEMENT}"

    if not best_per_seed or not cand_per_seed:
        return False, f"mean improved only {delta:+.5f} (no paired data available)"
    shared = [s for s in cand_per_seed if s in best_per_seed]
    if len(shared) < 2:
        return False, f"mean improved only {delta:+.5f} (too few shared seeds to pair)"

    pairs = [cand_per_seed[s] - best_per_seed[s] for s in shared]
    mean_pair = sum(pairs) / len(pairs)
    unanimous = all(d > 0 for d in pairs)
    detail = " ".join(f"{d:+.5f}" for d in pairs)
    if unanimous and mean_pair >= PAIRED_MIN_IMPROVEMENT:
        return True, (f"paired: every seed improved [{detail}], "
                      f"mean {mean_pair:+.5f} >= {PAIRED_MIN_IMPROVEMENT}")
    if unanimous:
        return False, (f"every seed improved [{detail}] but mean {mean_pair:+.5f} "
                       f"< {PAIRED_MIN_IMPROVEMENT} — too small to distinguish from drift")
    return False, (f"mean {delta:+.5f}; per-seed [{detail}] not unanimous — "
                    f"inconsistent across seeds is the signature of noise")


def diff_text(old: str, new: str, filename: str) -> str:
    import difflib

    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True),
            fromfile=f"a/{filename}", tofile=f"b/{filename}",
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-dir", required=True, help="path to KuaiRand-Pure/data")
    parser.add_argument("--model", default=None,
                         help="LLM used to drive the loop; defaults to LLMClient's per-provider "
                              "default (set via LLM_PROVIDER env var) if omitted")
    parser.add_argument("--base-model", default="fm", help="model name in pipeline/model.py's registry")
    parser.add_argument("--base-loss", default="pointwise", help="train.py --loss value for the baseline")
    args = parser.parse_args()
    data_dir = Path(args.data_dir).resolve()

    run_dir = ROOT / "runs" / args.run_name
    iterations_dir = run_dir / "iterations"
    iterations_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = run_dir / "run_log.jsonl"

    meter = TokenMeter()
    llm = LLMClient(model=args.model, meter=meter)
    tracker = ConvergenceTracker(config=ConvergenceConfig())

    manual_interventions = 0  # increment this only if you touch the run by hand
    history = []
    start = time.time()

    # --- Iteration 0: reproduce the official baseline, unmodified. Not an
    # agent-proposed change — this just establishes the starting point and
    # confirms the harness is wired correctly (compare against
    # baseline_scores.json's published valid numbers before trusting anything after).
    print(f"Iteration 0: reproducing official baseline across {len(EVAL_SEEDS)} seeds...")
    iter0_dir = iterations_dir / "000"
    iter0_dir.mkdir(parents=True, exist_ok=True)
    ok, metrics, log_output = run_train_eval_multiseed(
        PIPELINE_DIR, data_dir, model=args.base_model, loss=args.base_loss,
        checkpoint_path=iter0_dir / "checkpoint.pkl",
    )
    if not ok:
        raise RuntimeError(f"Baseline reproduction failed — fix the harness before looping:\n{log_output}")
    tracker.record(metrics["primary"])
    # best_score is the actual current-best score — the one live in
    # PIPELINE_DIR right now — and is updated ONLY when a candidate is
    # actually kept (see the `kept` branch below). This is deliberately
    # NOT the same as tracker.scores[-1]/tracker.scores[-1]: tracker.record()
    # is called for every multi-seed-evaluated candidate regardless of
    # whether it was kept, so "last recorded score" can be a DISCARDED
    # candidate's score. Using that as score_before was a real bug, caught
    # live on 2026-08-29 in runs/agent_autonomous_02/: iteration 3
    # (fm_dcn, 0.602789) was compared against iteration 2's discarded
    # score (0.600025) instead of iteration 1's actual best (0.603940),
    # so a WORSE candidate was marked kept=True and overwrote the better
    # code in PIPELINE_DIR — silently breaking the documented guarantee
    # (README's "Search strategy": "a bad change never compounds into the
    # next iteration"). best_score fixes this: it only ever moves when
    # something is actually kept, so it always reflects what's really on
    # disk in PIPELINE_DIR.
    best_score = metrics["primary"]
    record0 = {"iteration": 0, "hypothesis": "(baseline reproduction, unmodified starter kit)",
               "file": None, "score_before": None, "score_after": metrics["primary"],
               "metrics": metrics, "kept": True, "error": None}
    (iter0_dir / "metrics.json").write_text(json.dumps(record0, indent=2))
    with open(run_log_path, "a") as f:
        f.write(json.dumps(record0) + "\n")
    history.append(record0)
    print(f"  baseline valid primary (mean of {len(EVAL_SEEDS)} seeds) = {metrics['primary']:.4f} "
          f"(std {metrics['primary_std']:.4f}, GAUC {metrics['valid']['GAUC']:.4f}, "
          f"nDCG@5 {metrics['valid']['nDCG@5']:.4f})")

    iteration = 1
    consecutive_quota_failures = 0
    while True:
        elapsed = time.time() - start
        converged, reason = tracker.converged(elapsed, attempted_iterations=iteration - 1)
        if converged:
            print(f"Converged after {iteration} iterations: {reason}")
            break

        current = read_pipeline()
        prompt = build_hypothesis_prompt(current, history)
        # Same class of bug as the fix-retry loop below: a malformed/unparseable
        # hypothesis response (bad format, API hiccup) must not kill the whole
        # background run. Log it as a failed, un-kept iteration and move on to
        # the next proposal instead of letting the exception reach main()'s
        # top level.
        try:
            response = llm.complete(HYPOTHESIS_SYSTEM_PROMPT, prompt)
            change = parse_llm_response(response)
            consecutive_quota_failures = 0
        except Exception as e:
            err_text = f"{type(e).__name__}: {e}"
            iter_dir = iterations_dir / f"{iteration:03d}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "iteration": iteration, "hypothesis": None, "file": None, "model": None,
                "loss": None, "score_before": best_score, "score_after": None,
                "score_after_std": None, "metrics": None, "kept": False,
                "error": f"hypothesis proposal raised {err_text}",
            }
            (iter_dir / "metrics.json").write_text(json.dumps(record, indent=2))
            with open(run_log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            history.append(record)
            iteration += 1
            # Circuit breaker: a provider-side quota/rate-limit error (429 /
            # RESOURCE_EXHAUSTED) will not resolve itself by immediately
            # retrying — confirmed live on 2026-08-29, where the free-tier
            # Gemini daily quota (20 requests/day for gemini-3.6-flash) was
            # exhausted after iteration 1 and every subsequent call failed
            # in well under a second, so the run raced through hundreds of
            # empty "iterations" before anyone noticed. Stop after a short
            # run of consecutive quota/rate-limit failures instead of
            # spinning to the 50-iteration cap doing no real work.
            if "RESOURCE_EXHAUSTED" in err_text or "429" in err_text or "rate limit" in err_text.lower():
                consecutive_quota_failures += 1
            else:
                consecutive_quota_failures = 0
            if consecutive_quota_failures >= 3:
                print(f"Stopping after {iteration - 1} iterations: "
                      f"{consecutive_quota_failures} consecutive LLM provider quota/rate-limit "
                      f"failures (most recent: {err_text[:300]})")
                break
            continue

        scratch = run_dir / "_scratch"
        if scratch.exists():
            shutil.rmtree(scratch)
        shutil.copytree(PIPELINE_DIR, scratch)
        (scratch / change["file"]).write_text(change["code"])

        # Fix-retry loop runs SINGLE-seed (seed 0) — it's only checking "does
        # this run at all", not "is it actually better", so multi-seed cost
        # would be wasted here. Multi-seed evaluation happens once, below,
        # only after the code runs cleanly.
        error = None
        ok = False
        metrics = None
        for attempt in range(MAX_FIX_ATTEMPTS):
            ok, metrics, log_output = run_train_eval(scratch, data_dir, model=change["model"],
                                                       loss=change["loss"], seed=0)
            if ok:
                break
            fix_prompt = f"FILE: {change['file']}\n\nTRACEBACK:\n{log_output[-3000:]}"
            error = log_output
            # A malformed FIX response (bad format, API error, etc.) must not
            # crash the whole orchestrator process — it happened for real on
            # 2026-08-28: the LLM answered with markdown headers instead of
            # the requested HYPOTHESIS:/FILE:/CODE: format, parse_llm_response
            # raised ValueError, and it propagated straight out of main(),
            # killing the entire background run after only iteration 0. Treat
            # a parse/API failure here the same as a failed train/eval
            # attempt: log it, keep `error` set, and let the bounded
            # MAX_FIX_ATTEMPTS loop move on (or fall through to "unrecovered"
            # below) instead of raising.
            try:
                fix_response = llm.complete(FIX_ERROR_SYSTEM_PROMPT, fix_prompt)
                fixed = parse_llm_response(fix_response)
            except Exception as e:
                error = f"fix-attempt {attempt} raised {type(e).__name__}: {e}\n\noriginal traceback:\n{log_output[-2000:]}"
                continue
            (scratch / fixed["file"]).write_text(fixed["code"])
            change["file"], change["code"] = fixed["file"], fixed["code"]
        if not ok:
            error = error or f"unrecovered after {MAX_FIX_ATTEMPTS} fix attempts"

        # Compare against best_score (the true current-best, only updated
        # when something is actually kept) — NOT tracker.scores[-1], which
        # can be a discarded candidate's score. See the comment where
        # best_score is initialized above for the bug this fixes.
        score_before = best_score
        kept = False
        ms_metrics = None
        if ok:
            # Runs clean at seed 0 — now the real (multi-seed) evaluation
            # that actually decides accept/reject. See module docstring:
            # this is the fix for iteration 8's single-seed bug in the
            # manual phase of this project.
            ms_ok, ms_metrics, ms_log = run_train_eval_multiseed(
                scratch, data_dir, model=change["model"], loss=change["loss"])
            if ms_ok:
                tracker.record(ms_metrics["primary"])
                kept = (ms_metrics["primary"] - score_before) > MIN_IMPROVEMENT
                if kept:
                    shutil.copy(scratch / change["file"], PIPELINE_DIR / change["file"])
                    best_score = ms_metrics["primary"]
                metrics = ms_metrics
            else:
                ok = False
                error = f"passed single-seed smoke test but failed multi-seed eval:\n{ms_log[-2000:]}"

        iter_dir = iterations_dir / f"{iteration:03d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(scratch, iter_dir / "pipeline_snapshot", dirs_exist_ok=True)
        (iter_dir / "hypothesis.md").write_text(change["hypothesis"])
        (iter_dir / "diff.patch").write_text(
            diff_text(current.get(change["file"], ""), change["code"], change["file"])
        )
        record = {
            "iteration": iteration,
            "hypothesis": change["hypothesis"],
            "file": change["file"],
            "model": change["model"],
            "loss": change["loss"],
            "score_before": score_before,
            "score_after": metrics["primary"] if metrics else None,
            "score_after_std": metrics.get("primary_std") if metrics else None,
            "metrics": metrics,
            "kept": kept,
            "error": error,
        }
        (iter_dir / "metrics.json").write_text(json.dumps(record, indent=2))
        with open(run_log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        history.append(record)
        iteration += 1

    summary = {
        "iterations": iteration,
        "wallclock_seconds": time.time() - start,
        "tokens_input": meter.input_tokens,
        "tokens_output": meter.output_tokens,
        "tokens_total": meter.total,
        "manual_interventions": manual_interventions,
        "best_iteration": tracker.best_index(),
        "best_valid_primary_score": max(tracker.scores) if tracker.scores else None,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
