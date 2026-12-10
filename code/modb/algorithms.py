from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .instances import MODBInstance


Pair = Tuple[int, int]


@dataclass
class RunResult:
    method: str
    output: Set[int]
    total_samples: int
    stopped: bool
    counts: List[List[List[int]]]
    query_counts: List[List[List[int]]]
    metadata: dict


class EliminationRunner:
    def __init__(
        self,
        instance: MODBInstance,
        delta: float,
        method: str,
        seed: int,
        max_samples: int = 200000,
        challenger_pool: str = "all",
        radius_scale: float = 1.0,
        paretoduel_pair_strategy: str = "certificate",
        paretoduel_objective_priority: str = "nonworse",
    ) -> None:
        self.inst = instance
        self.delta = delta
        self.method = method
        self.seed = seed
        self.max_samples = max_samples
        self.challenger_pool = challenger_pool
        self.radius_scale = radius_scale
        self.paretoduel_pair_strategy = paretoduel_pair_strategy
        self.paretoduel_objective_priority = paretoduel_objective_priority
        self.rng = random.Random(seed)
        self.k = instance.k
        self.d = instance.d
        self.counts = [[[0 for _ in range(self.d)] for _ in range(self.k)] for _ in range(self.k)]
        self.wins = [[[0 for _ in range(self.d)] for _ in range(self.k)] for _ in range(self.k)]
        self.query_counts = [[[0 for _ in range(self.d)] for _ in range(self.k)] for _ in range(self.k)]
        self.active: Set[int] = set(range(self.k))
        self.total_samples = 0

    def radius(self, n: int) -> float:
        if n <= 0:
            return float("inf")
        base = math.sqrt(math.log(4.0 * self.k * self.k * self.d * n * n / self.delta) / (2.0 * n))
        return self.radius_scale * base

    def interval(self, i: int, j: int, obj: int) -> Tuple[float, float]:
        n = self.counts[i][j][obj]
        if n == 0:
            return 0.0, 1.0
        phat = self.wins[i][j][obj] / float(n)
        rad = self.radius(n)
        return max(0.0, phat - rad), min(1.0, phat + rad)

    def dom_cert(self, i: int, j: int) -> bool:
        lows = [self.interval(i, j, obj)[0] for obj in range(self.d)]
        return all(x >= self.inst.theta0 for x in lows) and any(x > self.inst.theta1 for x in lows)

    def reject(self, i: int, j: int) -> bool:
        ups = [self.interval(i, j, obj)[1] for obj in range(self.d)]
        return any(x < self.inst.theta0 for x in ups) or all(x <= self.inst.theta1 for x in ups)

    def unresolved(self, i: int, j: int) -> bool:
        return not self.dom_cert(i, j) and not self.reject(i, j)

    def unresolved_objectives(self, i: int, j: int) -> List[int]:
        out: List[int] = []
        for obj in range(self.d):
            low, up = self.interval(i, j, obj)
            if low < self.inst.theta0 <= up or low <= self.inst.theta1 < up:
                out.append(obj)
        return out

    def challengers_for(self, j: int) -> Sequence[int]:
        pool = self.active if self.challenger_pool == "active" else range(self.k)
        return [i for i in pool if i != j]

    def sample(self, i: int, j: int, obj: int) -> None:
        y = 1 if self.rng.random() < self.inst.p[i][j][obj] else 0
        self.counts[i][j][obj] += 1
        self.wins[i][j][obj] += y
        self.counts[j][i][obj] += 1
        self.wins[j][i][obj] += 1 - y
        self.query_counts[i][j][obj] += 1
        self.total_samples += 1

    def eliminate_certified(self) -> bool:
        removed: List[int] = []
        for j in list(self.active):
            if any(self.dom_cert(i, j) for i in self.challengers_for(j)):
                removed.append(j)
        for j in removed:
            self.active.remove(j)
        return bool(removed)

    def unresolved_pairs(self) -> List[Pair]:
        pairs: List[Pair] = []
        for j in sorted(self.active):
            for i in self.challengers_for(j):
                if self.unresolved(i, j):
                    pairs.append((i, j))
        return pairs

    def select_pair(self, pairs: Sequence[Pair]) -> Pair:
        if self.method == "uniform_pair_objective":
            return self.rng.choice(list(pairs))
        if self.method == "radius_lucb":
            return max(pairs, key=lambda pair: self.radius_lucb_pair_priority(pair[0], pair[1]))

        by_candidate: Dict[int, List[int]] = {}
        for i, j in pairs:
            by_candidate.setdefault(j, []).append(i)
        max_count = max(len(v) for v in by_candidate.values())
        candidates = [j for j, vals in by_candidate.items() if len(vals) == max_count]
        if self.method == "paretoduel" and self.paretoduel_pair_strategy == "certificate":
            j = max(candidates, key=lambda candidate: self.candidate_priority(candidate, by_candidate[candidate]))
        else:
            j = min(candidates)
        challengers = by_candidate[j]

        def score(i: int) -> float:
            objs = self.unresolved_objectives(i, j)
            if not objs:
                return -1.0
            return max(self.radius(self.counts[i][j][obj]) for obj in objs)

        if self.method == "paretoduel" and self.paretoduel_pair_strategy == "certificate":
            return max(((i, j) for i in challengers), key=lambda pair: self.pair_priority(pair[0], pair[1]))
        return max(((i, j) for i in challengers), key=lambda pair: score(pair[0]))

    def radius_lucb_pair_priority(self, i: int, j: int) -> Tuple[float, int, int, int]:
        unresolved = self.unresolved_objectives(i, j)
        max_radius = max((self.radius(self.counts[i][j][obj]) for obj in unresolved), default=-1.0)
        return max_radius, len(unresolved), -j, -i

    def candidate_priority(self, j: int, challengers: Sequence[int]) -> Tuple[int, bool, int, float, int]:
        best = max(self.pair_priority(i, j) for i in challengers)
        return best + (j,)

    def pair_priority(self, i: int, j: int) -> Tuple[int, bool, int, float]:
        sampled = 0
        nonworse = 0
        strict_candidate = False
        for obj in range(self.d):
            n = self.counts[i][j][obj]
            if n == 0:
                continue
            sampled += 1
            phat = self.empirical_mean(i, j, obj)
            if phat >= self.inst.theta0:
                nonworse += 1
            if phat > self.inst.theta1:
                strict_candidate = True
        unresolved = self.unresolved_objectives(i, j)
        max_radius = max((self.radius(self.counts[i][j][obj]) for obj in unresolved), default=-1.0)
        return nonworse, strict_candidate, sampled, max_radius

    def select_objective(self, i: int, j: int) -> int:
        unresolved = self.unresolved_objectives(i, j)
        if self.method == "uniform_pair_objective":
            return self.rng.randrange(self.d)
        if self.method == "random_objective":
            return self.rng.choice(unresolved)
        if self.method == "paretoduel":
            unseen = [obj for obj in unresolved if self.counts[i][j][obj] == 0]
            if unseen:
                return self.rng.choice(unseen)
            return max(unresolved, key=lambda obj: self.certificate_priority(i, j, obj))
        return max(unresolved, key=lambda obj: self.radius(self.counts[i][j][obj]))

    def empirical_mean(self, i: int, j: int, obj: int) -> float:
        n = self.counts[i][j][obj]
        if n == 0:
            return 0.5
        return self.wins[i][j][obj] / float(n)

    def certificate_priority(self, i: int, j: int, obj: int) -> Tuple[int, float, float]:
        n = self.counts[i][j][obj]
        if n == 0:
            return (0, 0.0, 0.0)
        phat = self.empirical_mean(i, j, obj)
        low, up = self.interval(i, j, obj)
        rad = self.radius(n)
        if self.paretoduel_objective_priority == "nonworse":
            if phat < self.inst.theta0 and low < self.inst.theta0 <= up:
                return (5, -(up - self.inst.theta0), rad)
            if phat >= self.inst.theta0 and low < self.inst.theta0 <= up:
                return (4, -(self.inst.theta0 - low), rad)
            if phat > self.inst.theta1 and low <= self.inst.theta1 < up:
                return (3, -(self.inst.theta1 - low), rad)
            if low < self.inst.theta0 <= up:
                return (2, -abs(phat - self.inst.theta0), rad)
            return (1, -abs(phat - self.inst.theta1), rad)
        if phat < self.inst.theta0 and low < self.inst.theta0 <= up:
            return (4, -(up - self.inst.theta0), rad)
        if phat > self.inst.theta1 and low <= self.inst.theta1 < up:
            return (3, -(self.inst.theta1 - low), rad)
        if low < self.inst.theta0 <= up:
            return (2, -abs(phat - self.inst.theta0), rad)
        return (1, -abs(phat - self.inst.theta1), rad)

    def run(self) -> RunResult:
        if self.method == "independent_reconstruct":
            return self.run_independent_reconstruct()
        if self.method == "hidden_poset_collapse":
            return self.run_hidden_poset_collapse()

        stopped = False
        while self.total_samples < self.max_samples:
            if self.eliminate_certified():
                continue
            pairs = self.unresolved_pairs()
            if not pairs:
                stopped = True
                break
            i, j = self.select_pair(pairs)
            if self.method == "all_objective_elim":
                for obj in range(self.d):
                    if self.total_samples >= self.max_samples:
                        break
                    self.sample(i, j, obj)
            else:
                obj = self.select_objective(i, j)
                self.sample(i, j, obj)

        return RunResult(
            method=self.method if self.challenger_pool == "all" else f"{self.method}_active_only",
            output=set(self.active),
            total_samples=self.total_samples,
            stopped=stopped,
            counts=self.counts,
            query_counts=self.query_counts,
            metadata={
                "seed": self.seed,
                "challenger_pool": self.challenger_pool,
                "paretoduel_pair_strategy": self.paretoduel_pair_strategy,
                "paretoduel_objective_priority": self.paretoduel_objective_priority,
            },
        )

    def independent_unresolved_coordinate(self) -> Optional[Tuple[int, int, int]]:
        best: Optional[Tuple[int, int, int]] = None
        best_radius = -1.0
        for i in range(self.k):
            for j in range(i + 1, self.k):
                for obj in range(self.d):
                    if self.independent_coordinate_unresolved(i, j, obj):
                        rad = self.radius(self.counts[i][j][obj])
                        if rad > best_radius:
                            best = (i, j, obj)
                            best_radius = rad
        return best

    def independent_coordinate_unresolved(self, i: int, j: int, obj: int) -> bool:
        low, up = self.interval(i, j, obj)
        return (
            low < 0.5 - self.inst.epsilon <= up
            or low < self.inst.theta0 <= up
            or low <= self.inst.theta1 < up
        )

    def run_independent_reconstruct(self) -> RunResult:
        stopped = False
        coords = [(i, j, obj) for i in range(self.k) for j in range(i + 1, self.k) for obj in range(self.d)]
        cursor = 0
        while self.total_samples < self.max_samples:
            if not coords:
                stopped = True
                break
            cursor %= len(coords)
            coord = coords[cursor]
            self.sample(*coord)
            if self.independent_coordinate_unresolved(*coord):
                cursor += 1
            else:
                coords.pop(cursor)

        output = set(range(self.k))
        for j in range(self.k):
            if any(i != j and self.dom_cert(i, j) for i in range(self.k)):
                output.discard(j)

        return RunResult(
            method=self.method,
            output=output,
            total_samples=self.total_samples,
            stopped=stopped,
            counts=self.counts,
            query_counts=self.query_counts,
            metadata={"seed": self.seed, "challenger_pool": "all"},
        )

    def poset_relation_resolved(self, i: int, j: int) -> bool:
        return self.dom_cert(i, j) or self.dom_cert(j, i) or (self.reject(i, j) and self.reject(j, i))

    def unresolved_poset_objectives(self, i: int, j: int) -> List[int]:
        out: List[int] = []
        for obj in range(self.d):
            low_ij, up_ij = self.interval(i, j, obj)
            low_ji, up_ji = self.interval(j, i, obj)
            unresolved_ij = low_ij < self.inst.theta0 <= up_ij or low_ij <= self.inst.theta1 < up_ij
            unresolved_ji = low_ji < self.inst.theta0 <= up_ji or low_ji <= self.inst.theta1 < up_ji
            if unresolved_ij or unresolved_ji:
                out.append(obj)
        return out

    def unresolved_poset_pairs(self) -> List[Pair]:
        active = sorted(self.active)
        pairs: List[Pair] = []
        for pos, i in enumerate(active):
            for j in active[pos + 1 :]:
                if not self.poset_relation_resolved(i, j):
                    pairs.append((i, j))
        return pairs

    def eliminate_poset_certified(self) -> bool:
        removed: Set[int] = set()
        active = sorted(self.active)
        for pos, i in enumerate(active):
            if i in removed:
                continue
            for j in active[pos + 1 :]:
                if j in removed:
                    continue
                if self.dom_cert(i, j):
                    removed.add(j)
                elif self.dom_cert(j, i):
                    removed.add(i)
                    break
        self.active.difference_update(removed)
        return bool(removed)

    def select_poset_pair(self, pairs: Sequence[Pair]) -> Pair:
        def score(pair: Pair) -> float:
            i, j = pair
            objs = self.unresolved_poset_objectives(i, j)
            if not objs:
                return -1.0
            return max(self.radius(self.counts[i][j][obj]) for obj in objs)

        return max(pairs, key=score)

    def select_poset_objective(self, i: int, j: int) -> int:
        unresolved = self.unresolved_poset_objectives(i, j)
        if not unresolved:
            return self.rng.randrange(self.d)
        return max(unresolved, key=lambda obj: self.radius(self.counts[i][j][obj]))

    def run_hidden_poset_collapse(self) -> RunResult:
        stopped = False
        while self.total_samples < self.max_samples:
            if self.eliminate_poset_certified():
                continue
            pairs = self.unresolved_poset_pairs()
            if not pairs:
                stopped = True
                break
            i, j = self.select_poset_pair(pairs)
            obj = self.select_poset_objective(i, j)
            self.sample(i, j, obj)

        return RunResult(
            method=self.method,
            output=set(self.active),
            total_samples=self.total_samples,
            stopped=stopped,
            counts=self.counts,
            query_counts=self.query_counts,
            metadata={"seed": self.seed, "challenger_pool": "active_poset"},
        )


def run_method(
    instance: MODBInstance,
    method: str,
    delta: float,
    seed: int,
    max_samples: int,
    challenger_pool: str = "all",
    radius_scale: float = 1.0,
    paretoduel_pair_strategy: str = "certificate",
    paretoduel_objective_priority: str = "nonworse",
) -> RunResult:
    runner = EliminationRunner(
        instance,
        delta,
        method,
        seed,
        max_samples,
        challenger_pool,
        radius_scale,
        paretoduel_pair_strategy,
        paretoduel_objective_priority,
    )
    return runner.run()
