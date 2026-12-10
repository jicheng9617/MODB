"""ParetoDuel-Elim with a caller-supplied objective-wise comparison oracle."""

import math
import random
from dataclasses import dataclass
from typing import Callable, NamedTuple, Tuple


@dataclass(frozen=True)
class CheckResult:
    """Surviving arm IDs, number of duels, and whether all certificates resolved."""

    candidates: Tuple[int, ...]
    queries: int
    certified: bool


@dataclass
class _Evidence:
    count: int = 0
    wins: int = 0
    mean: float = 0.5
    radius: float = math.inf
    lower: float = 0.0
    upper: float = 1.0

    def observe(self, win: int, log_factor: float) -> None:
        self.count += 1
        self.wins += win
        self.mean = self.wins / self.count
        self.radius = math.sqrt((log_factor + 2 * math.log(self.count)) / (2 * self.count))
        self.lower = max(0.0, self.mean - self.radius)
        self.upper = min(1.0, self.mean + self.radius)


class _Challenge(NamedTuple):
    arm: int
    objectives: Tuple[int, ...]
    priority: Tuple[int, bool, int, float]


def _objective_priority(evidence: _Evidence, strict_threshold: float) -> tuple:
    if evidence.count == 0:
        return (6, 0.0, evidence.radius)
    if evidence.lower < 0.5 <= evidence.upper:
        if evidence.mean < 0.5:
            return (5, 0.5 - evidence.upper, evidence.radius)
        return (4, evidence.lower - 0.5, evidence.radius)
    if evidence.mean > strict_threshold:
        return (3, evidence.lower - strict_threshold, evidence.radius)
    return (1, -abs(evidence.mean - strict_threshold), evidence.radius)


def _choose_max(options, key, rng):
    scored = [(key(option), option) for option in options]
    best = max(score for score, _ in scored)
    return rng.choice([option for score, option in scored if score == best])


def identify_pareto(
    num_arms: int,
    num_objectives: int,
    duel: Callable[[int, int, int], int],
    *,
    epsilon: float = 0.1,
    delta: float = 0.05,
    seed: int = 0,
    max_queries: int = 10_000,
) -> CheckResult:
    """Run ParetoDuel-Elim on zero-based arm and objective IDs.

    Each duel(i, j, objective) returns 1 if i wins and 0 if j wins.
    The oracle supplies independent Bernoulli draws with fixed, reciprocal probabilities.
    A budget-limited result may still contain unresolved dominance relations.
    """
    if any(type(size) is not int or size < 1 for size in (num_arms, num_objectives)):
        raise ValueError("num_arms and num_objectives must be positive integers")
    if not 0 < epsilon < 0.5 or not 0 < delta < 1:
        raise ValueError("epsilon must be in (0, 0.5) and delta in (0, 1)")
    if type(max_queries) is not int or max_queries < 0:
        raise ValueError("max_queries must be a nonnegative integer")

    arms = range(num_arms)
    candidates = list(arms)
    evidence = {
        (i, j): [_Evidence() for _ in range(num_objectives)]
        for i in arms
        for j in arms
        if i != j
    }
    strict = 0.5 + epsilon
    log_factor = math.log(4 * num_arms**2 * num_objectives) - math.log(delta)
    rng = random.Random(seed)
    queries = 0

    while True:
        remaining = []
        pending = {}
        for j in candidates:
            challenges = []
            # Eliminated arms remain eligible to challenge any surviving arm.
            for i in arms:
                if i == j:
                    continue
                stats = evidence[i, j]
                if all(s.lower >= 0.5 for s in stats) and any(s.lower > strict for s in stats):
                    break
                if any(s.upper < 0.5 for s in stats) or all(s.upper <= strict for s in stats):
                    continue
                unresolved = tuple(
                    d for d, s in enumerate(stats)
                    if s.lower < 0.5 <= s.upper or s.lower <= strict < s.upper
                )
                sampled = [s for s in stats if s.count]
                priority = (
                    sum(s.mean >= 0.5 for s in sampled),
                    any(s.mean > strict for s in sampled),
                    len(sampled),
                    max(stats[d].radius for d in unresolved),
                )
                challenges.append(_Challenge(i, unresolved, priority))
            else:
                remaining.append(j)
                if challenges:
                    pending[j] = challenges

        candidates = remaining
        if not pending or queries == max_queries:
            return CheckResult(tuple(candidates), queries, certified=not pending)

        j = _choose_max(
            pending,
            lambda arm: (len(pending[arm]), max(c.priority for c in pending[arm])),
            rng,
        )
        challenge = _choose_max(pending[j], lambda c: c.priority, rng)
        i = challenge.arm
        d = _choose_max(
            challenge.objectives, lambda obj: _objective_priority(evidence[i, j][obj], strict), rng
        )
        win = duel(i, j, d)
        if win not in (0, 1):
            raise ValueError("duel must return a binary outcome (0 or 1)")
        evidence[i, j][d].observe(int(win), log_factor)
        evidence[j, i][d].observe(1 - int(win), log_factor)
        queries += 1


def _demo() -> None:
    # Each objective ranks all arms. Arm 1 dominates arm 3 on both objectives.
    scores = ((3, 0), (2, 2), (0, 3), (1, 1))
    rng = random.Random(7)

    def duel(i: int, j: int, objective: int) -> int:
        probability = 0.9 if scores[i][objective] > scores[j][objective] else 0.1
        return int(rng.random() < probability)

    result = identify_pareto(len(scores), len(scores[0]), duel)
    print("Candidate arms:", result.candidates)
    print("Objective-wise comparisons:", result.queries)
    print("Certified:", result.certified)


if __name__ == "__main__":
    _demo()
