import argparse
import csv
import os
import re
import zipfile
from collections import Counter, defaultdict
from typing import Iterable, List, Sequence

import numpy as np


DEFAULT_METRICS = ["mean_rating", "rating_count", "year", "genre_count"]


def dominates(u: Sequence[float], v: Sequence[float]) -> bool:
    return all(a >= b for a, b in zip(u, v)) and any(a > b for a, b in zip(u, v))


def strictly_dominates(u: Sequence[float], v: Sequence[float]) -> bool:
    return all(a > b for a, b in zip(u, v))


def pareto_indices(values: np.ndarray) -> List[int]:
    rows = [tuple(row) for row in values.tolist()]
    return [idx for idx, row in enumerate(rows) if not any(idx != j and dominates(other, row) for j, other in enumerate(rows))]


def normalize(values: np.ndarray) -> np.ndarray:
    lo = values.min(axis=0)
    span = np.maximum(values.max(axis=0) - lo, 1e-12)
    return (values - lo) / span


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


def choose_dominated(values: np.ndarray, features: np.ndarray, chosen_front: List[int], count: int) -> List[int]:
    rows = [tuple(row) for row in values.tolist()]
    pool = [
        idx
        for idx, row in enumerate(rows)
        if idx not in chosen_front and any(strictly_dominates(rows[front], row) for front in chosen_front)
    ]
    if not pool:
        pool = [idx for idx, row in enumerate(rows) if idx not in chosen_front and any(dominates(rows[front], row) for front in chosen_front)]
    if len(pool) <= count:
        return pool

    ref = features[chosen_front]
    distances = ((features[pool, None, :] - ref[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    order = [idx for _, idx in sorted(zip(distances, pool))]
    positions = np.linspace(0.20, 0.95, count)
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
            if selected and selected[-1] in used:
                break
    return selected


def parse_year(title: str) -> int:
    matches = re.findall(r"\((\d{4})\)", title)
    return int(matches[-1]) if matches else 0


def read_zip_csv(zip_path: str, member: str) -> List[dict]:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            text = (line.decode("utf-8") for line in f)
            return list(csv.DictReader(text))


def build_movie_rows(args: argparse.Namespace) -> List[dict]:
    prefix = args.prefix.rstrip("/") + "/"
    movies = read_zip_csv(args.input, prefix + "movies.csv")
    ratings = read_zip_csv(args.input, prefix + "ratings.csv")
    tags = read_zip_csv(args.input, prefix + "tags.csv")

    rating_sum = defaultdict(float)
    rating_count = Counter()
    tag_count = Counter()
    for row in ratings:
        movie_id = row["movieId"]
        rating_sum[movie_id] += float(row["rating"])
        rating_count[movie_id] += 1
    for row in tags:
        tag_count[row["movieId"]] += 1

    out = []
    for movie in movies:
        movie_id = movie["movieId"]
        count = rating_count[movie_id]
        year = parse_year(movie["title"])
        if count < args.min_ratings or year <= 0:
            continue
        genres = [g for g in movie["genres"].split("|") if g and g != "(no genres listed)"]
        out.append(
            {
                "movie_id": movie_id,
                "title": movie["title"],
                "mean_rating": rating_sum[movie_id] / float(count),
                "rating_count": float(count),
                "year": float(year),
                "genre_count": float(len(genres)),
                "tag_count": float(tag_count[movie_id]),
            }
        )
    return out


def build_task(args: argparse.Namespace) -> None:
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    rows = build_movie_rows(args)
    values = np.array([[row[m] for m in metrics] for row in rows], dtype=float)
    features = normalize(values)
    front = pareto_indices(values)
    chosen_front = greedy_diverse(front, features, min(args.front_count, len(front), args.k), [])
    chosen = chosen_front + choose_dominated(values, features, chosen_front, args.k - len(chosen_front))
    if len(chosen) < args.k:
        leftovers = [idx for idx in range(len(rows)) if idx not in chosen]
        chosen.extend(greedy_diverse(leftovers, features, args.k - len(chosen), chosen))
    chosen = chosen[: args.k]

    selected_values = values[chosen]
    selected_front = set(pareto_indices(selected_values))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["movie_id", "title"] + metrics
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in chosen:
            row = {"movie_id": rows[idx]["movie_id"], "title": rows[idx]["title"]}
            for metric in metrics:
                row[metric] = f"{rows[idx][metric]:.10g}"
            writer.writerow(row)

    if args.meta_output:
        os.makedirs(os.path.dirname(args.meta_output) or ".", exist_ok=True)
        with open(args.meta_output, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["movie_id", "selected_pareto"] + metrics + ["title"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for out_idx, idx in enumerate(chosen):
                row = {"movie_id": rows[idx]["movie_id"], "selected_pareto": int(out_idx in selected_front), "title": rows[idx]["title"]}
                for metric in metrics:
                    row[metric] = f"{rows[idx][metric]:.10g}"
                writer.writerow(row)

    print(f"wrote {args.output}")
    print(f"eligible_movies={len(rows)} global_front={len(front)} selected={len(chosen)} selected_front={len(selected_front)}")
    print("directions=" + ",".join(["max"] * len(metrics)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a MovieLens finite movie-candidate table for MODB.")
    parser.add_argument("--input", default=os.path.join("data", "raw", "movielens", "ml-latest-small.zip"))
    parser.add_argument("--prefix", default="ml-latest-small")
    parser.add_argument("--output", default=os.path.join("data", "processed", "movielens_k12_d4.csv"))
    parser.add_argument("--meta-output", default=os.path.join("data", "processed", "movielens_k12_d4_meta.csv"))
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--min-ratings", type=int, default=20)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--front-count", type=int, default=4)
    args = parser.parse_args()
    build_task(args)


if __name__ == "__main__":
    main()
