import argparse
import csv
import glob
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

from modb.plots import write_line_plot
from run_moo_benchmarks import write_grouped_bar, write_summary as write_moo_summary


def mean(vals: Iterable[float]) -> float:
    vals = list(vals)
    return sum(vals) / float(len(vals)) if vals else 0.0


def stdev(vals: Iterable[float]) -> float:
    vals = list(vals)
    if len(vals) <= 1:
        return 0.0
    mu = mean(vals)
    return (sum((x - mu) ** 2 for x in vals) / float(len(vals) - 1)) ** 0.5


def read_rows(patterns: List[str]) -> List[dict]:
    paths = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        paths.extend(matches if matches else [pattern])
    rows = []
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def write_rows(rows: List[dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_width_summary(rows: List[dict], out_path: str) -> None:
    grouped: Dict[Tuple[int, str], List[dict]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["W_requested"]), row["method"])].append(row)

    summary_rows = []
    for (width, method), group in sorted(grouped.items()):
        samples = [float(r["samples"]) for r in group]
        normalized = [float(r["normalized_complexity"]) for r in group]
        stopped = [int(r["stopped"]) for r in group]
        bracket = [int(r["bracket_ok"]) for r in group]
        precision = [float(r["precision"]) for r in group]
        recall = [float(r["recall"]) for r in group]
        summary_rows.append(
            {
                "W": width,
                "method": method,
                "runs": len(group),
                "samples_mean": mean(samples),
                "samples_sd": stdev(samples),
                "normalized_mean": mean(normalized),
                "stopped_rate": mean(stopped),
                "bracket_rate": mean(bracket),
                "precision_mean": mean(precision),
                "recall_mean": mean(recall),
            }
        )

    fieldnames = [
        "W",
        "method",
        "runs",
        "samples_mean",
        "samples_sd",
        "normalized_mean",
        "stopped_rate",
        "bracket_rate",
        "precision_mean",
        "recall_mean",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge MODB experiment result CSV files.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--kind", choices=["width", "moo"], required=True)
    args = parser.parse_args()

    rows = read_rows(args.inputs)
    if args.kind == "moo":
        rows.sort(key=lambda r: (r.get("benchmark", ""), int(r["run_seed"]), r["method"]))
    else:
        rows.sort(key=lambda r: (int(r["W_requested"]), int(r["run_seed"]), r["method"]))

    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, "results.csv")
    summary_path = os.path.join(args.out, "summary.csv")
    write_rows(rows, results_path)

    if args.kind == "moo":
        summary = write_moo_summary(rows, summary_path)
        write_grouped_bar(summary, os.path.join(args.out, "samples_by_benchmark.svg"))
    else:
        write_width_summary(rows, summary_path)
        write_line_plot(results_path, os.path.join(args.out, "samples_vs_width.svg"), "samples", "Unit Comparisons vs Pareto Width")
        write_line_plot(
            results_path,
            os.path.join(args.out, "normalized_vs_width.svg"),
            "normalized_complexity",
            "Normalized Complexity vs Pareto Width",
        )

    print(f"merged {len(rows)} rows into {results_path}")


if __name__ == "__main__":
    main()
