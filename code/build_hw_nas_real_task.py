import argparse
import csv
import os
import pickle
import re
from typing import Iterable, List

import numpy as np


DEFAULT_METRICS = [
    "edgegpu_latency",
    "edgegpu_energy",
    "raspi4_latency",
    "pixel3_latency",
    "eyeriss_energy",
    "fpga_energy",
]


def normalize_min_objectives(values: np.ndarray) -> np.ndarray:
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    span = np.maximum(hi - lo, 1e-12)
    return (values - lo) / span


def pareto_mask_min(values: np.ndarray) -> np.ndarray:
    mask = np.ones(values.shape[0], dtype=bool)
    for i, candidate in enumerate(values):
        dominated = np.all(values <= candidate, axis=1) & np.any(values < candidate, axis=1)
        if np.any(dominated):
            mask[i] = False
    return mask


def pareto_ranks_min(values: np.ndarray, max_rank: int) -> np.ndarray:
    ranks = np.full(values.shape[0], -1, dtype=int)
    remaining = np.arange(values.shape[0])
    current_rank = 0
    while len(remaining) and current_rank <= max_rank:
        front_local = pareto_mask_min(values[remaining])
        front = remaining[front_local]
        ranks[front] = current_rank
        remaining = remaining[~front_local]
        current_rank += 1
    if len(remaining):
        ranks[remaining] = current_rank
    return ranks


def greedy_diverse(indices: Iterable[int], features: np.ndarray, count: int, chosen: List[int]) -> List[int]:
    candidates = [idx for idx in indices if idx not in chosen]
    if count <= 0 or not candidates:
        return []

    selected = []
    reference = chosen[:]
    while candidates and len(selected) < count:
        if not reference:
            scores = np.linalg.norm(features[candidates] - features[candidates].mean(axis=0), axis=1)
        else:
            ref = features[reference]
            distances = ((features[candidates, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
            scores = distances.min(axis=1)
        best_pos = int(np.argmax(scores))
        best = candidates.pop(best_pos)
        selected.append(best)
        reference.append(best)
    return selected


def dominated_by_any(features: np.ndarray, dominators: List[int]) -> np.ndarray:
    front = features[dominators]
    weak = np.all(front[:, None, :] <= features[None, :, :], axis=2)
    strict = np.any(front[:, None, :] < features[None, :, :], axis=2)
    return np.any(weak & strict, axis=0)


def balanced_dominated(indices: Iterable[int], features: np.ndarray, count: int, chosen: List[int]) -> List[int]:
    candidates = [idx for idx in indices if idx not in chosen]
    if count <= 0 or not candidates:
        return []

    ref = features[chosen]
    distances = ((features[candidates, None, :] - ref[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    order = [idx for _, idx in sorted(zip(distances, candidates))]
    if len(order) <= count:
        return order

    positions = np.linspace(0.20, 0.95, count)
    selected = []
    used = set()
    for pos in positions:
        cursor = min(len(order) - 1, max(0, int(round(pos * (len(order) - 1)))))
        for offset in range(len(order)):
            for candidate_pos in (cursor - offset, cursor + offset):
                if 0 <= candidate_pos < len(order):
                    idx = order[candidate_pos]
                    if idx not in used:
                        selected.append(idx)
                        used.add(idx)
                        break
            if len(selected) and selected[-1] in used and len(selected) == len(used):
                break
    return selected


def select_layered_candidates(
    features: np.ndarray,
    k: int,
    front_count: int,
    per_rank: int,
    max_rank: int,
) -> tuple[List[int], np.ndarray, int]:
    ranks = np.full(features.shape[0], -1, dtype=int)
    remaining = np.arange(features.shape[0])
    chosen: List[int] = []
    global_front_count = 0
    current_rank = 0

    while len(remaining) and len(chosen) < k and current_rank <= max_rank:
        front_local = pareto_mask_min(features[remaining])
        front = remaining[front_local]
        ranks[front] = current_rank
        if current_rank == 0:
            global_front_count = len(front)
            take = min(front_count, k - len(chosen))
        else:
            take = min(per_rank, k - len(chosen))
        chosen.extend(greedy_diverse(front.tolist(), features, take, chosen))
        remaining = remaining[~front_local]
        current_rank += 1

    if len(chosen) < k:
        ranks[remaining] = current_rank
        chosen.extend(greedy_diverse(remaining.tolist(), features, k - len(chosen), chosen))

    return chosen[:k], ranks, global_front_count


def select_dominated_challengers(
    features: np.ndarray,
    k: int,
    front_count: int,
) -> tuple[List[int], np.ndarray, int]:
    ranks = np.full(features.shape[0], -1, dtype=int)
    front = np.flatnonzero(pareto_mask_min(features)).tolist()
    ranks[front] = 0
    chosen = greedy_diverse(front, features, min(front_count, len(front), k), [])

    dominated_mask = dominated_by_any(features, chosen)
    dominated_mask[chosen] = False
    dominated_pool = np.flatnonzero(dominated_mask).tolist()
    ranks[dominated_pool] = 1
    chosen.extend(balanced_dominated(dominated_pool, features, k - len(chosen), chosen))

    if len(chosen) < k:
        leftovers = [idx for idx in range(features.shape[0]) if idx not in chosen]
        ranks[leftovers] = 2
        chosen.extend(greedy_diverse(leftovers, features, k - len(chosen), chosen))

    return chosen[:k], ranks, len(front)


def load_hw_nas_table(data: dict, args: argparse.Namespace, metrics: List[str]) -> tuple[List[str], List[str], np.ndarray]:
    if args.search_space == "fbnet":
        raw = data["fbnet"]
        names = list(raw[metrics[0]].keys())
        excluded = tuple(x.strip() for x in args.exclude_prefix.split(",") if x.strip())
        if excluded:
            names = [name for name in names if not name.startswith(excluded)]
        values = np.array([[float(raw[metric][name]) for metric in metrics] for name in names], dtype=float)
        ids = [re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:80] for name in names]
        return ids, names, values

    table = data[args.search_space][args.dataset]
    values = np.column_stack([np.asarray(table[m], dtype=float) for m in metrics])
    ids = [f"nb201_{idx:05d}" for idx in range(values.shape[0])]
    names = [config.get("arch_str", "") for config in table["config"]]
    return ids, names, values


def build_task(args: argparse.Namespace) -> None:
    with open(args.input, "rb") as f:
        data = pickle.load(f)

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    arm_ids, arm_names, values = load_hw_nas_table(data, args, metrics)
    features = normalize_min_objectives(values)
    if args.selection == "dominated":
        chosen, ranks, global_front_count = select_dominated_challengers(features, args.k, args.front_count)
    else:
        chosen, ranks, global_front_count = select_layered_candidates(
            features,
            args.k,
            args.front_count,
            args.per_rank,
            args.max_rank,
        )
    selected_values = values[chosen]
    selected_features = features[chosen]
    selected_front = pareto_mask_min(selected_features)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["arch_id", "arch_str"] + metrics
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in zip(chosen, selected_values):
            out = {
                "arch_id": arm_ids[idx],
                "arch_str": arm_names[idx],
            }
            for metric, value in zip(metrics, row):
                out[metric] = f"{float(value):.10g}"
            writer.writerow(out)

    if args.meta_output:
        os.makedirs(os.path.dirname(args.meta_output) or ".", exist_ok=True)
        with open(args.meta_output, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["arch_id", "source_index", "global_rank", "selected_pareto"] + metrics
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for idx, row, is_front in zip(chosen, selected_values, selected_front):
                out = {
                    "arch_id": arm_ids[idx],
                    "source_index": idx,
                    "global_rank": int(ranks[idx]),
                    "selected_pareto": int(is_front),
                }
                for metric, value in zip(metrics, row):
                    out[metric] = f"{float(value):.10g}"
                writer.writerow(out)

    print(f"wrote {args.output}")
    print(f"source_candidates={values.shape[0]} selected={len(chosen)} objectives={len(metrics)}")
    print(f"global_front={global_front_count} selected_front={int(selected_front.sum())}")
    print("directions=" + ",".join(["min"] * len(metrics)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a real HW-NAS finite-candidate CSV for MODB.")
    parser.add_argument("--input", default=os.path.join("data", "raw", "HW-NAS-Bench-v1_0.pickle"))
    parser.add_argument("--output", default=os.path.join("data", "processed", "hw_nas_nb201_cifar10_k20.csv"))
    parser.add_argument("--meta-output", default=os.path.join("data", "processed", "hw_nas_nb201_cifar10_k20_meta.csv"))
    parser.add_argument("--search-space", default="nasbench201")
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--exclude-prefix", default="")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--front-count", type=int, default=6)
    parser.add_argument("--per-rank", type=int, default=4)
    parser.add_argument("--max-rank", type=int, default=64)
    parser.add_argument("--selection", choices=["dominated", "layered"], default="dominated")
    args = parser.parse_args()
    build_task(args)


if __name__ == "__main__":
    main()
