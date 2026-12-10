import argparse
import csv
import gzip
import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


DEFAULT_METRICS = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


def better_or_equal(a: float, b: float, direction: str) -> bool:
    return a >= b if direction == "max" else a <= b


def strictly_better(a: float, b: float, direction: str) -> bool:
    return a > b if direction == "max" else a < b


def dominates(u: Sequence[float], v: Sequence[float], directions: Sequence[str]) -> bool:
    return all(better_or_equal(a, b, d) for a, b, d in zip(u, v, directions)) and any(
        strictly_better(a, b, d) for a, b, d in zip(u, v, directions)
    )


def strictly_dominates(u: Sequence[float], v: Sequence[float], directions: Sequence[str]) -> bool:
    return all(strictly_better(a, b, d) for a, b, d in zip(u, v, directions))


def oriented_features(values: np.ndarray, directions: Sequence[str]) -> np.ndarray:
    oriented = values.copy().astype(float)
    for idx, direction in enumerate(directions):
        if direction == "min":
            oriented[:, idx] = -oriented[:, idx]
    lo = oriented.min(axis=0)
    span = np.maximum(oriented.max(axis=0) - lo, 1e-12)
    return (oriented - lo) / span


def pareto_indices(values: np.ndarray, directions: Sequence[str]) -> List[int]:
    out = []
    tuples = [tuple(row) for row in values.tolist()]
    for i, row in enumerate(tuples):
        if not any(i != j and dominates(other, row, directions) for j, other in enumerate(tuples)):
            out.append(i)
    return out


def greedy_diverse(indices: Iterable[int], features: np.ndarray, count: int, chosen: List[int]) -> List[int]:
    candidates = [idx for idx in indices if idx not in chosen]
    selected = []
    while candidates and len(selected) < count:
        if not chosen and not selected:
            center = features[candidates].mean(axis=0)
            scores = ((features[candidates] - center) ** 2).sum(axis=1)
        else:
            ref = features[chosen + selected]
            scores = ((features[candidates, None, :] - ref[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        pos = int(np.argmax(scores))
        selected.append(candidates.pop(pos))
    return selected


def choose_dominated(
    values: np.ndarray,
    features: np.ndarray,
    directions: Sequence[str],
    chosen_front: List[int],
    count: int,
) -> List[int]:
    tuples = [tuple(row) for row in values.tolist()]
    pool = [
        idx
        for idx, row in enumerate(tuples)
        if idx not in chosen_front and any(strictly_dominates(tuples[front], row, directions) for front in chosen_front)
    ]
    if not pool:
        pool = [
            idx
            for idx, row in enumerate(tuples)
            if idx not in chosen_front and any(dominates(tuples[front], row, directions) for front in chosen_front)
        ]
    if len(pool) <= count:
        return pool

    ref = features[chosen_front]
    distances = ((features[pool, None, :] - ref[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    order = [idx for _, idx in sorted(zip(distances, pool))]
    positions = np.linspace(0.25, 0.95, count)
    selected = []
    used = set()
    for pos in positions:
        cursor = min(len(order) - 1, max(0, int(round(pos * (len(order) - 1)))))
        for radius in range(len(order)):
            for candidate_pos in (cursor - radius, cursor + radius):
                if 0 <= candidate_pos < len(order):
                    idx = order[candidate_pos]
                    if idx not in used:
                        selected.append(idx)
                        used.add(idx)
                        break
            if len(selected) == len(used) and selected[-1] in used:
                break
    return selected


def metric_value(row: dict, metric: str) -> float:
    if metric == "prompt_chars":
        return float(len(row["prompt"]))
    if metric == "response_chars":
        return float(len(row["response"]))
    return float(row[metric])


def load_unique_records(path: str, metrics: Sequence[str], drop_perfect: bool) -> List[dict]:
    representatives: Dict[Tuple[float, ...], dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for source_row, line in enumerate(f):
            row = json.loads(line)
            values = tuple(metric_value(row, m) for m in metrics)
            scored_metrics = [m for m in DEFAULT_METRICS if m in metrics]
            if drop_perfect and scored_metrics and all(float(row[m]) == 4.0 for m in scored_metrics):
                continue
            if values not in representatives:
                representatives[values] = {
                    "source_row": source_row,
                    "prompt": row["prompt"],
                    "response": row["response"],
                    "values": values,
                }
    return list(representatives.values())


def build_task(args: argparse.Namespace) -> None:
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    directions = [d.strip().lower() for d in args.directions.split(",") if d.strip()]
    if len(metrics) != len(directions):
        raise ValueError("metrics and directions must have the same length")

    records = load_unique_records(args.input, metrics, args.drop_perfect)
    values = np.array([record["values"] for record in records], dtype=float)
    features = oriented_features(values, directions)
    front = pareto_indices(values, directions)
    chosen_front = greedy_diverse(front, features, min(args.front_count, len(front), args.k), [])
    chosen = chosen_front + choose_dominated(values, features, directions, chosen_front, args.k - len(chosen_front))
    if len(chosen) < args.k:
        leftovers = [idx for idx in range(len(records)) if idx not in chosen]
        chosen.extend(greedy_diverse(leftovers, features, args.k - len(chosen), chosen))
    chosen = chosen[: args.k]

    selected_values = values[chosen]
    selected_front = set(pareto_indices(selected_values, directions))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["response_id"] + metrics
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for out_idx, record_idx in enumerate(chosen):
            record = records[record_idx]
            row = {
                "response_id": f"hs2_{out_idx:03d}",
            }
            for metric, value in zip(metrics, record["values"]):
                row[metric] = f"{value:g}"
            writer.writerow(row)

    if args.meta_output:
        os.makedirs(os.path.dirname(args.meta_output) or ".", exist_ok=True)
        with open(args.meta_output, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "response_id",
                "source_row",
                "selected_pareto",
                "prompt_chars",
                "response_chars",
                "prompt_preview",
                "response_preview",
            ] + metrics
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for out_idx, record_idx in enumerate(chosen):
                record = records[record_idx]
                row = {
                    "response_id": f"hs2_{out_idx:03d}",
                    "source_row": record["source_row"],
                    "selected_pareto": int(out_idx in selected_front),
                    "prompt_chars": len(record["prompt"]),
                    "response_chars": len(record["response"]),
                    "prompt_preview": record["prompt"][:120].replace("\n", " "),
                    "response_preview": record["response"][:160].replace("\n", " "),
                }
                for metric, value in zip(metrics, record["values"]):
                    row[metric] = f"{value:g}"
                writer.writerow(row)

    print(f"wrote {args.output}")
    print(f"unique_score_vectors={len(records)} global_front={len(front)} selected={len(chosen)} selected_front={len(selected_front)}")
    print("directions=" + ",".join(directions))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a HelpSteer2 finite response-candidate table for MODB.")
    parser.add_argument("--input", default=os.path.join("data", "raw", "helpsteer2", "train.jsonl.gz"))
    parser.add_argument("--output", default=os.path.join("data", "processed", "helpsteer2_k12_d5.csv"))
    parser.add_argument("--meta-output", default=os.path.join("data", "processed", "helpsteer2_k12_d5_meta.csv"))
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--directions", default="max,max,max,max,max")
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--front-count", type=int, default=4)
    parser.add_argument("--drop-perfect", action="store_true", default=True)
    parser.add_argument("--keep-perfect", action="store_false", dest="drop_perfect")
    args = parser.parse_args()
    build_task(args)


if __name__ == "__main__":
    main()
