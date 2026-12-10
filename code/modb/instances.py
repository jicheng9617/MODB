from dataclasses import dataclass
import csv
import math
import random
from typing import List, Optional, Sequence, Set


Matrix3D = List[List[List[float]]]


@dataclass
class MODBInstance:
    name: str
    p: Matrix3D
    epsilon: float
    metadata: dict

    @property
    def k(self) -> int:
        return len(self.p)

    @property
    def d(self) -> int:
        return len(self.p[0][0])

    @property
    def theta0(self) -> float:
        return 0.5

    @property
    def theta1(self) -> float:
        return 0.5 + self.epsilon

    def dominates(self, i: int, j: int) -> bool:
        vals = self.p[i][j]
        return all(x >= 0.5 for x in vals) and any(x > 0.5 for x in vals)

    def safe_dominates(self, i: int, j: int) -> bool:
        vals = self.p[i][j]
        return all(x >= self.theta0 for x in vals) and any(x > self.theta1 for x in vals)

    def pareto_set(self) -> Set[int]:
        return {j for j in range(self.k) if not any(i != j and self.dominates(i, j) for i in range(self.k))}

    def safe_pareto_set(self) -> Set[int]:
        return {j for j in range(self.k) if not any(i != j and self.safe_dominates(i, j) for i in range(self.k))}


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def _empty_matrix(k: int, d: int) -> Matrix3D:
    p = [[[0.5 for _ in range(d)] for _ in range(k)] for _ in range(k)]
    return p


def _set_oriented(p: Matrix3D, i: int, j: int, values: Sequence[float]) -> None:
    for obj, val in enumerate(values):
        p[i][j][obj] = val
        p[j][i][obj] = 1.0 - val


def _instance_from_minimization_values(
    name: str,
    values: Sequence[Sequence[float]],
    epsilon: float,
    beta: float,
    metadata: dict,
) -> MODBInstance:
    """Convert finite minimization objective values into objective-wise duels."""
    k = len(values)
    d = len(values[0])
    scales = []
    for obj in range(d):
        col = [values[i][obj] for i in range(k)]
        span = max(col) - min(col)
        scales.append(span if span > 1e-12 else 1.0)

    p = _empty_matrix(k, d)
    for i in range(k):
        for j in range(i + 1, k):
            probs = []
            for obj in range(d):
                probs.append(sigmoid(beta * (values[j][obj] - values[i][obj]) / scales[obj]))
            _set_oriented(p, i, j, probs)

    meta = dict(metadata)
    meta.update({"K": k, "D": d, "beta": beta, "objective_values": [list(v) for v in values]})
    return MODBInstance(name=name, p=p, epsilon=epsilon, metadata=meta)


def _zdt_values(x: Sequence[float], variant: str) -> List[float]:
    f1 = x[0]
    g = 1.0 + 9.0 * sum(x[1:]) / float(max(1, len(x) - 1))
    if variant == "zdt1":
        h = 1.0 - math.sqrt(f1 / g)
    elif variant == "zdt2":
        h = 1.0 - (f1 / g) ** 2
    else:
        raise ValueError(f"unsupported ZDT variant: {variant}")
    return [f1, g * h]


def _dtlz2_values(x: Sequence[float], objectives: int) -> List[float]:
    m = objectives
    g = sum((xi - 0.5) ** 2 for xi in x[m - 1 :])
    vals = []
    for obj in range(m):
        val = 1.0 + g
        for idx in range(m - obj - 1):
            val *= math.cos(x[idx] * math.pi / 2.0)
        if obj > 0:
            val *= math.sin(x[m - obj - 1] * math.pi / 2.0)
        vals.append(val)
    return vals


def _correct01(x: float) -> float:
    if -1e-10 <= x <= 0.0:
        return 0.0
    if 1.0 <= x <= 1.0 + 1e-10:
        return 1.0
    return _clip01(x)


def _s_linear(y: float, a: float) -> float:
    return _correct01(abs(y - a) / abs(math.floor(a - y) + a))


def _b_flat(y: float, a: float, b: float, c: float) -> float:
    left = min(0.0, math.floor(y - b)) * a * (b - y) / b
    right = -min(0.0, math.floor(c - y)) * (1.0 - a) * (y - c) / (1.0 - c)
    return _correct01(a + left + right)


def _b_poly(y: float, alpha: float) -> float:
    return _correct01(y ** alpha)


def _r_sum(vals: Sequence[float], weights: Sequence[float]) -> float:
    denom = sum(weights)
    return _correct01(sum(v * w for v, w in zip(vals, weights)) / denom)


def _wfg_convex(x: Sequence[float], m_index: int) -> float:
    objectives = len(x)
    result = 1.0
    for idx in range(objectives - m_index):
        result *= 1.0 - math.cos(x[idx] * math.pi / 2.0)
    if m_index != 1:
        result *= 1.0 - math.sin(x[objectives - m_index] * math.pi / 2.0)
    return _correct01(result)


def _wfg_mixed(x: Sequence[float], a: int = 5, alpha: float = 1.0) -> float:
    y = 1.0 - x[0] - math.cos(2.0 * a * math.pi * x[0] + math.pi / 2.0) / (2.0 * a * math.pi)
    return _correct01(y ** alpha)


def _wfg1_values(z: Sequence[float], objectives: int, position_params: int) -> List[float]:
    n = len(z)
    weights = [2.0 * (idx + 1) for idx in range(n)]
    y = [_clip01(z[idx] / (2.0 * (idx + 1))) for idx in range(n)]

    t1 = list(y)
    for idx in range(position_params, n):
        t1[idx] = _s_linear(t1[idx], 0.35)

    t2 = list(t1)
    for idx in range(position_params, n):
        t2[idx] = _b_flat(t2[idx], 0.8, 0.75, 0.85)

    t3 = [_b_poly(val, 0.02) for val in t2]

    t4 = []
    group = position_params // (objectives - 1)
    for obj in range(objectives - 1):
        lo = obj * group
        hi = (obj + 1) * group
        t4.append(_r_sum(t3[lo:hi], weights[lo:hi]))
    t4.append(_r_sum(t3[position_params:], weights[position_params:]))

    x = []
    for idx in range(objectives - 1):
        x.append(max(t4[-1], 1.0) * (t4[idx] - 0.5) + 0.5)
    x.append(t4[-1])

    shapes = [_wfg_convex(x, obj + 1) for obj in range(objectives - 1)]
    shapes.append(_wfg_mixed(x))
    return [x[-1] + 2.0 * (obj + 1) * shapes[obj] for obj in range(objectives)]


def generate_moo_benchmark_instance(
    benchmark: str,
    k: int,
    epsilon: float,
    beta: float,
    seed: int,
    decision_dim: int = 12,
    objectives: int = 0,
    front_count: int = 0,
) -> MODBInstance:
    """Generate a finite-arm MODB instance from a standard MOO test function.

    The returned instance is finite-arm: objective vectors are evaluated first,
    then converted to objective-wise Bernoulli duels for minimization.
    """
    bench = benchmark.lower()
    rng = random.Random(seed)
    if front_count <= 0:
        front_count = max(3, min(k - 3, int(round(0.35 * k))))
    if not (2 <= front_count < k):
        raise ValueError("front_count must satisfy 2 <= front_count < K")

    decisions: List[List[float]] = []
    values: List[List[float]] = []

    if bench in {"zdt1", "zdt2"}:
        n = max(2, decision_dim)
        for idx in range(front_count):
            x0 = (idx + 0.5) / float(front_count)
            x = [x0] + [0.0 for _ in range(n - 1)]
            decisions.append(x)
            values.append(_zdt_values(x, bench))
        for idx in range(k - front_count):
            witness = idx % front_count
            x = list(decisions[witness])
            x[0] = min(0.98, x[0] + 0.025 + 0.01 * (idx // front_count) + rng.uniform(0.0, 0.01))
            x[1:] = [rng.uniform(0.20, 0.95) for _ in range(n - 1)]
            decisions.append(x)
            values.append(_zdt_values(x, bench))
        obj_count = 2

    elif bench == "dtlz2":
        obj_count = objectives if objectives > 0 else 3
        n = max(decision_dim, obj_count + 4)
        for idx in range(front_count):
            x = [rng.uniform(0.08, 0.92) for _ in range(obj_count - 1)]
            x += [0.5 for _ in range(n - obj_count + 1)]
            decisions.append(x)
            values.append(_dtlz2_values(x, obj_count))
        for idx in range(k - front_count):
            witness = idx % front_count
            x = list(decisions[witness])
            x[obj_count - 1 :] = [rng.choice([0.18, 0.82]) + rng.uniform(-0.04, 0.04) for _ in x[obj_count - 1 :]]
            x = [_clip01(v) for v in x]
            decisions.append(x)
            values.append(_dtlz2_values(x, obj_count))

    elif bench in {"wfg1", "wfg1_lite"}:
        obj_count = objectives if objectives > 0 else 3
        position_params = 2 * (obj_count - 1)
        n = max(decision_dim, position_params + 4)
        for idx in range(front_count):
            y = [rng.uniform(0.08, 0.92) for _ in range(position_params)]
            y += [0.35 for _ in range(n - position_params)]
            z = [y_i * 2.0 * (pos + 1) for pos, y_i in enumerate(y)]
            decisions.append(z)
            values.append(_wfg1_values(z, obj_count, position_params))
        for idx in range(k - front_count):
            witness = idx % front_count
            z = list(decisions[witness])
            for pos in range(position_params, n):
                y = rng.choice([0.05, 0.85]) + rng.uniform(-0.03, 0.03)
                z[pos] = _clip01(y) * 2.0 * (pos + 1)
            decisions.append(z)
            values.append(_wfg1_values(z, obj_count, position_params))

    else:
        raise ValueError("benchmark must be one of zdt1, zdt2, dtlz2, wfg1")

    order = list(range(k))
    rng.shuffle(order)
    decisions = [decisions[idx] for idx in order]
    values = [values[idx] for idx in order]

    return _instance_from_minimization_values(
        name=f"{bench}_K{k}_D{obj_count}_F{front_count}_seed{seed}",
        values=values,
        epsilon=epsilon,
        beta=beta,
        metadata={
            "generator": "moo_benchmark",
            "benchmark": bench,
            "W_requested": front_count,
            "front_count": front_count,
            "decision_dim": decision_dim,
            "seed": seed,
            "decisions": decisions,
        },
    )


def generate_latent_width_instance(
    k: int,
    d: int,
    width: int,
    epsilon: float,
    beta: float,
    domination_margin: float,
    seed: int,
) -> MODBInstance:
    """Generate a finite synthetic-function instance with a controlled Pareto width.

    The first ``width`` arms lie on a two-objective trade-off curve. The remaining
    arms are generated below one Pareto witness on every objective.
    """
    if d < 2:
        raise ValueError("controlled-width latent instances require d >= 2")
    if not (1 <= width < k):
        raise ValueError("width must satisfy 1 <= width < k")

    rng = random.Random(seed)
    scores: List[List[float]] = []
    for w in range(width):
        x = 0.5 if width == 1 else w / float(width - 1)
        vec = [x, 1.0 - x]
        for obj in range(2, d):
            vec.append(0.52 + 0.08 * math.sin((w + 1) * (obj + 2)))
        scores.append(vec)

    for m in range(k - width):
        witness = m % width
        jitter = [rng.uniform(0.0, domination_margin * 0.25) for _ in range(d)]
        scores.append([scores[witness][obj] - domination_margin - jitter[obj] for obj in range(d)])

    p = _empty_matrix(k, d)
    for i in range(k):
        for j in range(i + 1, k):
            vals = [sigmoid(beta * (scores[i][obj] - scores[j][obj])) for obj in range(d)]
            _set_oriented(p, i, j, vals)

    return MODBInstance(
        name=f"latent_width_K{k}_D{d}_W{width}_seed{seed}",
        p=p,
        epsilon=epsilon,
        metadata={
            "generator": "latent_width",
            "K": k,
            "D": d,
            "W_requested": width,
            "beta": beta,
            "domination_margin": domination_margin,
            "seed": seed,
            "scores": scores,
        },
    )


def generate_hard_width_instance(k: int, d: int, width: int, epsilon: float, gamma: float) -> MODBInstance:
    """Generate the direct width-hard construction used for controlled-width tests.

    Objectives 0 and 1 encode blockers in the two possible directions. When
    ``d > 2``, additional objectives are filled with noncritical values. This
    makes no-short-circuit baselines pay for extra objectives while the
    certificate-aware algorithm can often stop after one blocker.
    """
    if d < 2:
        raise ValueError("hard_width generator requires d >= 2")
    if k - width < 3:
        raise ValueError("hard_width generator requires K-W >= 3")
    if not (0.0 < epsilon <= gamma / 4.0):
        raise ValueError("hard_width generator requires 0 < epsilon <= gamma/4")

    theta0 = 0.5
    theta1 = 0.5 + epsilon
    h = theta1 + 2.0 * gamma
    m = theta0 + 2.0 * gamma
    l = theta0 - 2.0 * gamma
    if not (0.0 < l < 0.5 < m < h < 1.0):
        raise ValueError("invalid epsilon/gamma: probabilities must remain in (0, 1)")

    p = _empty_matrix(k, d)

    # Default two-way blockers for every unordered pair.
    default_vals = [l, h] + [m for _ in range(d - 2)]
    for i in range(k):
        for j in range(i + 1, k):
            _set_oriented(p, i, j, default_vals)

    # Dominated b-arms form a directed witness cycle.
    b0 = width
    b_count = k - width
    for r in range(b_count):
        b = b0 + r
        witness = b0 + ((r + 1) % b_count)
        _set_oriented(p, witness, b, [h] + [m for _ in range(d - 1)])

    return MODBInstance(
        name=f"hard_width_K{k}_D{d}_W{width}",
        p=p,
        epsilon=epsilon,
        metadata={
            "generator": "hard_width",
            "K": k,
            "D": d,
            "W_requested": width,
            "gamma": gamma,
            "H": h,
            "M": m,
            "L": l,
        },
    )


def generate_cycle_stress_instance(k: int, d: int, epsilon: float, gamma: float) -> MODBInstance:
    """Generate a non-transitive empty-front stress instance.

    Every arm is safely dominated by its predecessor in a directed cycle, while
    non-cycle pairs have reciprocal blockers. The true and safe Pareto sets are
    therefore empty, so active-only challenger pools cannot rely on a surviving
    maximal arm to certify the remaining eliminations.
    """
    if d < 2:
        raise ValueError("cycle_stress generator requires d >= 2")
    if k < 3:
        raise ValueError("cycle_stress generator requires K >= 3")
    if not (0.0 < epsilon <= gamma / 4.0):
        raise ValueError("cycle_stress generator requires 0 < epsilon <= gamma/4")

    theta0 = 0.5
    theta1 = 0.5 + epsilon
    h = theta1 + 2.0 * gamma
    m = theta0 + 2.0 * gamma
    l = theta0 - 2.0 * gamma
    if not (0.0 < l < 0.5 < m < h < 1.0):
        raise ValueError("invalid epsilon/gamma: probabilities must remain in (0, 1)")

    p = _empty_matrix(k, d)

    default_vals = [l, h] + [m for _ in range(d - 2)]
    for i in range(k):
        for j in range(i + 1, k):
            _set_oriented(p, i, j, default_vals)

    cycle_vals = [h] + [m for _ in range(d - 1)]
    for j in range(k):
        predecessor = (j - 1) % k
        _set_oriented(p, predecessor, j, cycle_vals)

    return MODBInstance(
        name=f"cycle_stress_empty_K{k}_D{d}",
        p=p,
        epsilon=epsilon,
        metadata={
            "generator": "cycle_stress",
            "K": k,
            "D": d,
            "W_requested": 0,
            "gamma": gamma,
            "H": h,
            "M": m,
            "L": l,
        },
    )


def generate_random_planted_cyclic_instance(
    k: int,
    d: int,
    width: int,
    epsilon: float,
    gamma: float,
    seed: int,
) -> MODBInstance:
    """Generate a randomized non-transitive instance with a nonempty front.

    The first ``width`` arms are planted Pareto arms. Every other arm has a
    planted safe-dominating witness from the front, while dominated arms also
    form a random directed safe-dominance cycle. All non-witness pairs receive
    reciprocal blockers on randomly chosen objectives, so the construction is
    not induced by a latent utility order.
    """
    if d < 2:
        raise ValueError("random_planted_cyclic generator requires d >= 2")
    if not (1 <= width < k):
        raise ValueError("width must satisfy 1 <= width < K")
    if k - width < 3:
        raise ValueError("random_planted_cyclic generator requires K-W >= 3")
    if not (0.0 < epsilon <= gamma / 4.0):
        raise ValueError("random_planted_cyclic generator requires 0 < epsilon <= gamma/4")

    rng = random.Random(seed)
    theta0 = 0.5
    theta1 = 0.5 + epsilon
    h = theta1 + 2.0 * gamma
    m = theta0 + 2.0 * gamma
    l = theta0 - 2.0 * gamma
    if not (0.0 < l < 0.5 < m < h < 1.0):
        raise ValueError("invalid epsilon/gamma: probabilities must remain in (0, 1)")

    p = _empty_matrix(k, d)
    blocker_pairs = []

    # Start from randomized reciprocal blockers for every unordered pair.
    for i in range(k):
        for j in range(i + 1, k):
            low_obj, high_obj = rng.sample(range(d), 2)
            vals = [theta0 + rng.choice([-1.0, 1.0]) * rng.uniform(gamma, 2.0 * gamma) for _ in range(d)]
            vals[low_obj] = l
            vals[high_obj] = h
            _set_oriented(p, i, j, vals)
            blocker_pairs.append((i, j, low_obj, high_obj))

    front = list(range(width))
    dominated = list(range(width, k))
    front_witness = {}
    cycle_edges = []

    for idx, arm in enumerate(dominated):
        witness = front[(idx + rng.randrange(width)) % width]
        strict_obj = rng.randrange(d)
        vals = [m for _ in range(d)]
        vals[strict_obj] = h
        _set_oriented(p, witness, arm, vals)
        front_witness[arm] = witness

    shuffled = list(dominated)
    rng.shuffle(shuffled)
    for pos, arm in enumerate(shuffled):
        predecessor = shuffled[(pos - 1) % len(shuffled)]
        strict_obj = rng.randrange(d)
        vals = [m for _ in range(d)]
        vals[strict_obj] = h
        _set_oriented(p, predecessor, arm, vals)
        cycle_edges.append((predecessor, arm, strict_obj))

    return MODBInstance(
        name=f"random_planted_cyclic_K{k}_D{d}_W{width}_seed{seed}",
        p=p,
        epsilon=epsilon,
        metadata={
            "generator": "random_planted_cyclic",
            "K": k,
            "D": d,
            "W_requested": width,
            "gamma": gamma,
            "H": h,
            "M": m,
            "L": l,
            "seed": seed,
            "front": front,
            "front_witness": front_witness,
            "cycle_edges": cycle_edges,
            "blocker_pairs": blocker_pairs,
        },
    )


def generate_csv_metric_instance(
    data_path: str,
    epsilon: float,
    beta: float,
    directions: Optional[Sequence[str]] = None,
    id_col: Optional[str] = None,
) -> MODBInstance:
    """Build a MODB instance from a finite real-world multi-indicator table.

    Numeric columns become objectives. Directions are ``max`` or ``min``. For
    maximization objectives, larger values are preferred; for minimization,
    smaller values are preferred.
    """
    with open(data_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("CSV file is empty")

    fieldnames = list(rows[0].keys())
    numeric_cols = []
    for col in fieldnames:
        if id_col and col == id_col:
            continue
        try:
            [float(row[col]) for row in rows]
        except (TypeError, ValueError):
            continue
        numeric_cols.append(col)
    if not numeric_cols:
        raise ValueError("CSV file has no numeric objective columns")

    if directions is None or not directions:
        directions = ["max"] * len(numeric_cols)
    if len(directions) != len(numeric_cols):
        raise ValueError("number of directions must match numeric objective columns")
    dirs = [x.lower() for x in directions]
    if any(x not in {"max", "min"} for x in dirs):
        raise ValueError("directions must be max or min")

    values = [[float(row[col]) for col in numeric_cols] for row in rows]
    k = len(values)
    d = len(numeric_cols)
    scales = []
    for obj in range(d):
        col_vals = [values[i][obj] for i in range(k)]
        span = max(col_vals) - min(col_vals)
        scales.append(span if span > 0 else 1.0)

    p = _empty_matrix(k, d)
    for i in range(k):
        for j in range(i + 1, k):
            probs = []
            for obj in range(d):
                diff = values[i][obj] - values[j][obj]
                if dirs[obj] == "min":
                    diff = -diff
                probs.append(sigmoid(beta * diff / scales[obj]))
            _set_oriented(p, i, j, probs)

    ids = [row[id_col] if id_col else str(idx) for idx, row in enumerate(rows)]
    return MODBInstance(
        name=f"csv_metrics_K{k}_D{d}",
        p=p,
        epsilon=epsilon,
        metadata={
            "generator": "csv_metrics",
            "data_path": data_path,
            "K": k,
            "D": d,
            "objective_columns": numeric_cols,
            "directions": dirs,
            "ids": ids,
            "beta": beta,
        },
    )
