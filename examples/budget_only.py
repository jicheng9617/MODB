"""An example policy that samples uniformly and returns an empirical front."""

from collections import Counter
from itertools import combinations, product
import random

from paretoduel import CheckResult


def solve(num_arms, num_objectives, duel, *, epsilon, delta, seed, max_queries):
    arms = range(num_arms)
    objectives = range(num_objectives)
    coordinates = [(i, j, d) for (i, j), d in product(combinations(arms, 2), objectives)]
    if not coordinates:
        return CheckResult(tuple(arms), queries=0, certified=True)

    rng = random.Random(seed)
    wins = Counter()
    totals = Counter()
    for _ in range(max_queries):
        i, j, d = rng.choice(coordinates)
        outcome = duel(i, j, d)
        wins[i, j, d] += outcome
        wins[j, i, d] += 1 - outcome
        totals[i, j, d] += 1
        totals[j, i, d] += 1

    survivors = set(arms)
    for i, j in combinations(arms, 2):
        if not all(totals[i, j, d] for d in objectives):
            continue
        rates = [wins[i, j, d] / totals[i, j, d] for d in objectives]
        if all(p >= 0.5 for p in rates) and any(p > 0.5 + epsilon for p in rates):
            survivors.discard(j)
        if all(p <= 0.5 for p in rates) and any(p < 0.5 - epsilon for p in rates):
            survivors.discard(i)

    return CheckResult(tuple(sorted(survivors)), queries=max_queries, certified=False)
