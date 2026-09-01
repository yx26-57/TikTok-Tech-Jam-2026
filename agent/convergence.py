"""Convergence rule for the agent run, per the challenge spec:

A run is converged when the validation primary score has not improved by
more than epsilon over the last N consecutive iterations, or when the
iteration/wall-clock caps are hit — whichever comes first.

PLATEAU SEMANTICS (rewritten — see the bug note on `converged()`): "has
not improved" is measured against the BEST-SO-FAR score, the standard
early-stopping definition, not against the previous candidate's score.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ConvergenceConfig:
    # epsilon = 0.002 is THE COMPETITION'S OWN convergence epsilon and is
    # kept at that value deliberately. It is larger than the accept
    # threshold (orchestrator.MIN_IMPROVEMENT = 0.001), which is fine —
    # but ONLY because of how it is applied: epsilon is compared against
    # the CUMULATIVE improvement in best-so-far across the last n
    # iterations, never against a single step. See converged() for why
    # that distinction is the whole ballgame.
    epsilon: float = 0.002
    n: int = 3
    max_iterations: int = 50
    max_wallclock_seconds: float = 6 * 3600


@dataclass
class ConvergenceTracker:
    config: ConvergenceConfig = field(default_factory=ConvergenceConfig)
    scores: List[float] = field(default_factory=list)
    start_time: float = 0.0

    def record(self, primary_score: float) -> None:
        self.scores.append(primary_score)

    def best_so_far(self) -> float:
        return max(self.scores) if self.scores else float("-inf")

    def best_curve(self) -> List[float]:
        """Running best-so-far after each recorded candidate. This is the
        curve the competition's convergence rule is actually about — the
        raw per-candidate scores go up and down as ideas are tried and
        discarded, but the pipeline's quality only ever moves when
        something is kept."""
        curve, best = [], float("-inf")
        for s in self.scores:
            best = max(best, s)
            curve.append(best)
        return curve

    def improvement_over_last_n(self) -> float:
        """How much best-so-far improved across the last n iterations.

        This is the quantity the competition's epsilon is compared against:
        "the validation primary score has not improved by more than epsilon
        over the last N consecutive iterations". Note it is CUMULATIVE over
        the window, not per-step — a run making steady +0.0015 gains has
        improved by +0.0045 over 3 iterations and is plainly not
        plateaued, even though no single step exceeds epsilon=0.002."""
        curve = self.best_curve()
        if len(curve) <= self.config.n:
            return float("inf")   # not enough history to declare a plateau
        return curve[-1] - curve[-(self.config.n + 1)]

    def converged(self, elapsed_seconds: float, attempted_iterations: int = 0) -> tuple[bool, str]:
        # max_iterations must cap ATTEMPTED iterations, not just the ones that
        # produced a recorded score. `record()` is only called after a
        # candidate survives to multi-seed evaluation — a proposal that fails
        # earlier (parse error, API error) never adds to `scores`. Checking
        # len(scores) alone let a real run blow straight past the 50-iteration
        # cap to 391 "iterations" in minutes once the LLM provider's daily
        # quota was exhausted and every hypothesis call started failing
        # near-instantly with no score ever recorded — confirmed live on
        # 2026-08-29. Callers should pass the loop's own attempted-iteration
        # counter here; attempted_iterations defaults to 0 for backward
        # compatibility but every real call site must pass it.
        if len(self.scores) >= self.config.max_iterations:
            return True, "max_iterations_reached"
        if attempted_iterations >= self.config.max_iterations:
            return True, "max_iterations_reached (attempted, not all scored)"
        if elapsed_seconds >= self.config.max_wallclock_seconds:
            return True, "wallclock_ceiling_reached"

        # PLATEAU — the competition's rule, applied to the right quantity.
        #
        # The rule: "converged when the validation primary score has not
        # improved by more than epsilon over the last N consecutive
        # iterations." epsilon (0.002) and n (3) are the competition's own
        # values and are unchanged. What changed is WHAT epsilon is
        # measured against.
        #
        # BUG THIS FIXES (found 2026-08-30; it cost runs/agent_autonomous_03/
        # its entire remaining search budget). The previous version compared
        # each candidate to the one immediately before it:
        #     window = scores[-(n+1):]; deltas = pairwise diffs
        #     if all(d <= epsilon): converged
        # Two things were wrong. (a) It tested each STEP against epsilon
        # rather than the improvement ACROSS the window, so a run making
        # steady real gains of +0.0016 then +0.0011 — a cumulative +0.0027,
        # comfortably past epsilon — was scored as "no step exceeded 0.002,
        # therefore plateaued". (b) `scores` holds every evaluated candidate,
        # kept or DISCARDED, so a discarded candidate scoring below the
        # current best produced a large NEGATIVE delta, which trivially
        # satisfies `d <= epsilon` and actively pushed the run toward
        # "converged". Since most ideas in a healthy search fail, that rule
        # fired fastest exactly when the agent was exploring properly. Live
        # consequence: run 03 stopped after 5 iterations reporting
        # "score_plateaued" while its two most recent iterations had just
        # improved the score.
        #
        # Correct reading, and the one implemented here: measure the
        # improvement in BEST-SO-FAR across the last n iterations and
        # compare THAT to epsilon. Discarded candidates leave best-so-far
        # flat (they contribute no progress, but no false evidence of
        # convergence either), and genuine accumulated progress keeps the
        # run alive even when no single step clears epsilon on its own.
        improvement = self.improvement_over_last_n()
        if improvement <= self.config.epsilon:
            return True, (f"score_plateaued (best-so-far improved {improvement:+.5f} over the "
                          f"last {self.config.n} iterations, <= epsilon {self.config.epsilon})")
        return False, ""

    def best_index(self) -> int:
        """Index of the validation-best iteration — this is what gets
        scored on hidden test, not the last iteration."""
        return max(range(len(self.scores)), key=lambda i: self.scores[i])
