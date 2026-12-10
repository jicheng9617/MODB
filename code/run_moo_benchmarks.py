import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

from modb.algorithms import run_method
from modb.instances import generate_moo_benchmark_instance
from modb.metrics import summarize_result


METHODS = [
    ("paretoduel", "all"),
    ("random_objective", "all"),
    ("all_objective_elim", "all"),
    ("uniform_pair_objective", "all"),
    ("radius_lucb", "all"),
    ("independent_reconstruct", "all"),
]


def parse_methods(text: str) -> List[Tuple[str, str]]:
    if text.strip().lower() == "all":
        return METHODS
    out = []
    for raw in text.split(","):
        name = raw.strip()
        if not name:
            continue
        if name == "active_only":
            out.append(("paretoduel", "active"))
        else:
            out.append((name, "all"))
    return out


def radius_scale_for(method: str, args) -> float:
    if method == "paretoduel" and args.paretoduel_radius_scale >= 0.0:
        return args.paretoduel_radius_scale
    if method != "paretoduel" and args.baseline_radius_scale >= 0.0:
        return args.baseline_radius_scale
    return args.radius_scale


def run_single_task(task) -> dict:
    args, benchmark, seed, method, pool = task
    inst = generate_moo_benchmark_instance(
        benchmark=benchmark,
        k=args.K,
        epsilon=args.epsilon,
        beta=args.beta,
        seed=seed,
        decision_dim=args.decision_dim,
        objectives=args.objectives,
        front_count=args.front_count,
    )
    radius_scale = radius_scale_for(method, args)
    result = run_method(
        inst,
        method,
        args.delta,
        seed + 1009,
        args.max_samples,
        pool,
        radius_scale,
        args.paretoduel_pair_strategy,
        args.paretoduel_objective_priority,
    )
    row = summarize_result(inst, result, args.gamma)
    row["run_seed"] = seed
    row["radius_scale"] = radius_scale
    return row


def mean(vals: Iterable[float]) -> float:
    vals = list(vals)
    return sum(vals) / float(len(vals)) if vals else 0.0


def stdev(vals: Iterable[float]) -> float:
    vals = list(vals)
    if len(vals) <= 1:
        return 0.0
    mu = mean(vals)
    return (sum((x - mu) ** 2 for x in vals) / float(len(vals) - 1)) ** 0.5


def write_summary(rows: List[dict], out_path: str) -> List[dict]:
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark"], row["method"])].append(row)

    summary = []
    for (benchmark, method), group in sorted(grouped.items()):
        samples = [float(r["samples"]) for r in group]
        stopped = [int(r["stopped"]) for r in group]
        bracket = [int(r["bracket_ok"]) for r in group]
        precision = [float(r["precision"]) for r in group]
        recall = [float(r["recall"]) for r in group]
        widths = [float(r["W"]) for r in group]
        summary.append(
            {
                "benchmark": benchmark,
                "method": method,
                "runs": len(group),
                "K": group[0]["K"],
                "D": group[0]["D"],
                "W_mean": mean(widths),
                "samples_mean": mean(samples),
                "samples_sd": stdev(samples),
                "stopped_rate": mean(stopped),
                "bracket_rate": mean(bracket),
                "precision_mean": mean(precision),
                "recall_mean": mean(recall),
            }
        )

    fieldnames = [
        "benchmark",
        "method",
        "runs",
        "K",
        "D",
        "W_mean",
        "samples_mean",
        "samples_sd",
        "stopped_rate",
        "bracket_rate",
        "precision_mean",
        "recall_mean",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    return summary


def write_grouped_bar(summary: List[dict], out_path: str) -> None:
    benchmarks = sorted({row["benchmark"] for row in summary})
    methods = [
        "paretoduel",
        "random_objective",
        "all_objective_elim",
        "uniform_pair_objective",
        "radius_lucb",
        "independent_reconstruct",
    ]
    colors = {
        "paretoduel": "#1f77b4",
        "random_objective": "#d62728",
        "all_objective_elim": "#2ca02c",
        "uniform_pair_objective": "#9467bd",
        "radius_lucb": "#17becf",
        "independent_reconstruct": "#ff7f0e",
    }
    lookup = {(row["benchmark"], row["method"]): row for row in summary}
    values = [float(row["samples_mean"]) / 1000.0 for row in summary]
    ymax = max(values + [1.0]) * 1.18

    width_px, height_px = 980, 520
    left, right, top, bottom = 75, 25, 45, 95
    plot_w = width_px - left - right
    plot_h = height_px - top - bottom
    group_w = plot_w / float(len(benchmarks))
    bar_w = min(26.0, group_w / (len(methods) + 1.5))

    def sy(y: float) -> float:
        return top + plot_h - y / ymax * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width_px/2}" y="26" text-anchor="middle" font-family="Arial" font-size="20">Finite MOO benchmark comparisons</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
        f'<text x="18" y="{height_px/2}" transform="rotate(-90 18,{height_px/2})" text-anchor="middle" font-family="Arial" font-size="15">Unit comparisons (x10^3)</text>',
    ]
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        val = frac * ymax
        y = sy(val)
        parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="#333"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{val:.1f}</text>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#eee"/>')

    for b_idx, benchmark in enumerate(benchmarks):
        center = left + group_w * (b_idx + 0.5)
        start = center - bar_w * len(methods) / 2.0
        parts.append(f'<text x="{center:.1f}" y="{top+plot_h+24}" text-anchor="middle" font-family="Arial" font-size="13">{benchmark.upper()}</text>')
        for m_idx, method in enumerate(methods):
            row = lookup.get((benchmark, method))
            if row is None:
                continue
            val = float(row["samples_mean"]) / 1000.0
            x = start + m_idx * bar_w
            y = sy(val)
            h = top + plot_h - y
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w-2:.1f}" height="{h:.1f}" fill="{colors[method]}"/>')

    legend_x = left + 10
    legend_y = height_px - 50
    for idx, method in enumerate(methods):
        x = legend_x + idx * 180
        parts.append(f'<rect x="{x}" y="{legend_y}" width="12" height="12" fill="{colors[method]}"/>')
        parts.append(f'<text x="{x+17}" y="{legend_y+10}" font-family="Arial" font-size="12">{method}</text>')
    parts.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run finite MOO benchmark experiments for MODB.")
    parser.add_argument("--benchmarks", default="zdt1,zdt2,dtlz2,wfg1")
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--front-count", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--beta", type=float, default=18.0)
    parser.add_argument("--delta", type=float, default=0.10)
    parser.add_argument("--radius-scale", type=float, default=0.75)
    parser.add_argument(
        "--paretoduel-radius-scale",
        type=float,
        default=-1.0,
        help="Optional radius scale used only for ParetoDuel variants. Negative means use --radius-scale.",
    )
    parser.add_argument(
        "--baseline-radius-scale",
        type=float,
        default=-1.0,
        help="Optional radius scale used for non-ParetoDuel methods. Negative means use --radius-scale.",
    )
    parser.add_argument("--paretoduel-pair-strategy", choices=["index", "certificate"], default="certificate")
    parser.add_argument("--paretoduel-objective-priority", choices=["strict", "nonworse"], default="nonworse")
    parser.add_argument("--decision-dim", type=int, default=12)
    parser.add_argument("--objectives", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.10)
    parser.add_argument("--max-samples", type=int, default=250000)
    parser.add_argument("--methods", default="all")
    parser.add_argument("--out", default=os.path.join("outputs", "experiments", "moo_benchmarks"))
    parser.add_argument("--jobs", type=int, default=1, help="Number of CPU worker processes.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    methods = parse_methods(args.methods)
    rows = []
    benchmarks = [x.strip().lower() for x in args.benchmarks.split(",") if x.strip()]
    tasks = []
    for benchmark in benchmarks:
        for seed in range(args.seeds):
            for method, pool in methods:
                tasks.append((args, benchmark, seed, method, pool))

    if args.jobs <= 1:
        for task in tasks:
            row = run_single_task(task)
            rows.append(row)
            print(
                f"benchmark={row['benchmark']} seed={row['run_seed']} method={row['method']:<28} "
                f"samples={row['samples']:<7} stopped={row['stopped']} bracket={row['bracket_ok']} "
                f"precision={row['precision']:.2f} recall={row['recall']:.2f}"
            )
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(run_single_task, task) for task in tasks]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(
                    f"benchmark={row['benchmark']} seed={row['run_seed']} method={row['method']:<28} "
                    f"samples={row['samples']:<7} stopped={row['stopped']} bracket={row['bracket_ok']} "
                    f"precision={row['precision']:.2f} recall={row['recall']:.2f}"
                )

    method_order = {name if pool == "all" else f"{name}_active_only": idx for idx, (name, pool) in enumerate(methods)}
    benchmark_order = {name: idx for idx, name in enumerate(benchmarks)}
    rows.sort(
        key=lambda row: (
            benchmark_order.get(row["benchmark"], 999),
            int(row["run_seed"]),
            method_order.get(row["method"], 999),
        )
    )

    results_path = os.path.join(args.out, "results.csv")
    fieldnames = list(rows[0].keys()) if rows else []
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = write_summary(rows, os.path.join(args.out, "summary.csv"))
    write_grouped_bar(summary, os.path.join(args.out, "samples_by_benchmark.svg"))
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
