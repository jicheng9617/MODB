"""Evaluate ParetoDuel-Elim and optional local methods on shared duel oracles."""

import argparse
from contextlib import redirect_stdout
import csv
import importlib.util
import json
import math
from numbers import Integral
from pathlib import Path
import random
import sys

from paretoduel import CheckResult, identify_pareto


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

from modb.instances import (  # noqa: E402
    MODBInstance,
    generate_csv_metric_instance,
    generate_moo_benchmark_instance,
)


TABLES = {
    "hw-nas": ("hw_nas_fbnet_k36_w4_d4.csv", "arch_id", ("min",) * 4),
    "helpsteer2": ("helpsteer2_quality_k12_d3.csv", "response_id", ("max",) * 3),
    "movielens": ("movielens_k36_d4.csv", "movie_id", ("max",) * 4),
}
BENCHMARKS = ("zdt1", "zdt2", "dtlz2", "wfg1")


def load_method(specification, index):
    filename, separator, name = specification.rpartition(":")
    path = Path(filename).resolve()
    if not separator or not name.isidentifier() or path.suffix != ".py" or not path.is_file():
        raise ValueError("--method expects an existing Python file and function, e.g. my_method.py:solve")
    module_name = f"_modb_local_method_{index}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    method = getattr(module, name, None)
    if not callable(method):
        raise ValueError(f"{path.name} has no callable named {name}")
    return f"{path.stem}:{name}", method


def load_csv(path, id_column, directions, epsilon, beta):
    # Check the user-facing CSV contract before the experiment loader selects numeric columns.
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        if not columns or "" in columns or len(set(columns)) != len(columns):
            raise ValueError("the CSV must have unique, nonempty column names")
        if id_column and id_column not in columns:
            raise ValueError(f"the CSV has no ID column named {id_column!r}")
        objectives = [name for name in columns if name != id_column]
        if not objectives:
            raise ValueError("the CSV needs at least one objective column")
        ids = set()
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV row {reader.line_num} has the wrong number of columns")
            for objective in objectives:
                try:
                    value = float(row[objective])
                except ValueError:
                    value = math.nan
                if not math.isfinite(value):
                    raise ValueError(f"CSV row {reader.line_num}, {objective!r} needs a finite number")
            if id_column:
                arm = row[id_column]
                if not arm.strip() or arm in ids:
                    raise ValueError(f"CSV row {reader.line_num} needs a unique, nonempty arm ID")
                ids.add(arm)

    instance = generate_csv_metric_instance(
        str(path), epsilon=epsilon, beta=beta, directions=directions, id_col=id_column,
    )
    if any(not math.isfinite(p) for row in instance.p for pair in row for p in pair):
        raise ValueError("rescale the CSV objective values to avoid overflow")
    return instance


def make_instance(args, seed):
    if args.csv:
        directions = tuple(x.strip().lower() for x in args.directions.split(",")) if args.directions else None
        return load_csv(args.csv, args.id_col, directions, args.epsilon, args.beta)
    if args.dataset in TABLES:
        filename, id_column, directions = TABLES[args.dataset]
        return generate_csv_metric_instance(
            str(ROOT / "data" / "processed" / filename),
            epsilon=args.epsilon, beta=args.beta, directions=directions, id_col=id_column,
        )
    if args.dataset in BENCHMARKS:
        return generate_moo_benchmark_instance(
            args.dataset, k=8, epsilon=args.epsilon, beta=args.beta, seed=seed, front_count=3,
        )

    scores = ((3, 0), (2, 2), (0, 3), (1, 1))
    probabilities = [
        [
            [0.5 if a == b else (0.875 if a > b else 0.125) for a, b in zip(left, right)]
            for right in scores
        ]
        for left in scores
    ]
    return MODBInstance("toy", probabilities, args.epsilon, {})


def evaluate_method(name, method, instance, seed, delta, max_queries):
    """Evaluate a method on a fixed instance with a shared per-coordinate seed."""
    streams = {}
    queries = 0

    def duel(i, j, objective):
        nonlocal queries
        if (
            any(not isinstance(index, Integral) or isinstance(index, bool) for index in (i, j, objective))
            or not 0 <= i < instance.k or not 0 <= j < instance.k or i == j
            or not 0 <= objective < instance.d
        ):
            raise ValueError(f"{name} requested an invalid duel {(i, j, objective)}")
        if queries >= max_queries:
            raise ValueError(f"{name} exceeded the {max_queries}-query budget")
        first, second = sorted((i, j))
        coordinate = (first, second, objective)
        if coordinate not in streams:
            streams[coordinate] = random.Random(f"{seed}:{first}:{second}:{objective}")
        first_won = int(streams[coordinate].random() < instance.p[first][second][objective])
        queries += 1
        return first_won if i == first else 1 - first_won

    result = method(
        instance.k, instance.d, duel,
        epsilon=instance.epsilon, delta=delta, seed=seed, max_queries=max_queries,
    )
    if not isinstance(result, CheckResult):
        raise ValueError(f"{name} must return paretoduel.CheckResult")
    if type(result.queries) is not int or result.queries != queries:
        raise ValueError(f"{name} reported {result.queries!r} queries, observed {queries}")
    if type(result.certified) is not bool:
        raise ValueError(f"{name} must report certified as True or False")
    if not isinstance(result.candidates, tuple) or any(
        not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < instance.k
        for i in result.candidates
    ):
        raise ValueError(f"{name} must return a tuple of zero-based candidate IDs")
    candidates = set(result.candidates)
    if len(candidates) != len(result.candidates):
        raise ValueError(f"{name} returned duplicate candidate IDs")
    pareto = instance.pareto_set()
    safe_pareto = instance.safe_pareto_set()
    ids = instance.metadata.get("ids", range(instance.k))
    return {
        "instance": instance.name,
        "method": name,
        "seed": seed,
        "queries": queries,
        "certified": int(result.certified),
        "bracket_ok": int(pareto <= candidates <= safe_pareto),
        "precision": len(candidates & pareto) / len(candidates) if candidates else 0.0,
        "recall": len(candidates & pareto) / len(pareto) if pareto else 1.0,
        "candidate_ids": json.dumps([ids[i] for i in sorted(candidates)], ensure_ascii=False),
    }


def write_results(rows, destination):
    writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=("toy", *BENCHMARKS, *TABLES), default="toy")
    source.add_argument("--csv", type=Path, help="UTF-8 CSV with one arm per row and numeric objectives")
    parser.add_argument("--id-col", help="Optional arm ID column in a custom CSV")
    parser.add_argument("--directions", help="Comma-separated max/min directions for custom CSV objectives")
    parser.add_argument("--method", action="append", default=[], metavar="FILE:FUNCTION",
                        help="Add a method by executing a local Python file you trust; repeat to compare more")
    parser.add_argument("--seed", type=int, default=0, help="First random seed")
    parser.add_argument("--seeds", type=int, default=1, help="Number of consecutive seeds")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=20.0, help="Preference strength for tabular objectives")
    parser.add_argument("--max-queries", type=int, default=10_000, help="Comparison budget per method and seed")
    parser.add_argument("--out", type=Path, help="Write per-seed CSV results to this file instead of stdout")
    args = parser.parse_args()
    if not 0 < args.epsilon < 0.5 or not 0 < args.delta < 1:
        parser.error("epsilon must be in (0, 0.5) and delta in (0, 1)")
    if not math.isfinite(args.beta) or args.beta <= 0 or args.seeds < 1 or args.max_queries < 0:
        parser.error("beta and seeds must be positive, and max-queries must be nonnegative")
    if (args.id_col or args.directions) and not args.csv:
        parser.error("--id-col and --directions require --csv")
    if args.out and args.csv and args.out.resolve() == args.csv.resolve():
        parser.error("--out must differ from the input CSV")

    try:
        with redirect_stdout(sys.stderr):
            methods = [("paretoduel", identify_pareto)]
            methods.extend(load_method(spec, index) for index, spec in enumerate(args.method))
            if len({name for name, _ in methods}) != len(methods):
                raise ValueError("method names must be distinct")
            fixed_instance = make_instance(args, args.seed) if args.dataset not in BENCHMARKS else None
            rows = []
            for seed in range(args.seed, args.seed + args.seeds):
                instance = fixed_instance or make_instance(args, seed)
                for name, method in methods:
                    rows.append(evaluate_method(name, method, instance, seed, args.delta, args.max_queries))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", newline="", encoding="utf-8") as destination:
                write_results(rows, destination)
        else:
            write_results(rows, sys.stdout)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
