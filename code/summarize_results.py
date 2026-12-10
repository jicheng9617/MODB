import argparse
import csv
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple


def mean(vals: Iterable[float]) -> float:
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def stdev(vals: Iterable[float]) -> float:
    vals = list(vals)
    if len(vals) <= 1:
        return 0.0
    mu = mean(vals)
    return (sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5


def fmt(x: float) -> str:
    if abs(x) >= 100:
        return f"{x:.1f}"
    return f"{x:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize MODB experiment results.")
    parser.add_argument("csv_path")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    with open(args.csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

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

    header = [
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
    lines = [",".join(header)]
    for row in summary_rows:
        lines.append(
            ",".join(
                [
                    str(row["W"]),
                    row["method"],
                    str(row["runs"]),
                    fmt(row["samples_mean"]),
                    fmt(row["samples_sd"]),
                    fmt(row["normalized_mean"]),
                    fmt(row["stopped_rate"]),
                    fmt(row["bracket_rate"]),
                    fmt(row["precision_mean"]),
                    fmt(row["recall_mean"]),
                ]
            )
        )
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
