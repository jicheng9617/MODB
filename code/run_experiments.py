import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from typing import List, Tuple

from modb.algorithms import run_method
from modb.instances import (
    generate_cycle_stress_instance,
    generate_csv_metric_instance,
    generate_hard_width_instance,
    generate_latent_width_instance,
    generate_moo_benchmark_instance,
    generate_random_planted_cyclic_instance,
)
from modb.metrics import summarize_result
from modb.plots import write_heatmap, write_line_plot


METHODS = [
    ("paretoduel", "all"),
    ("random_objective", "all"),
    ("all_objective_elim", "all"),
    ("uniform_pair_objective", "all"),
    ("radius_lucb", "all"),
    ("independent_reconstruct", "all"),
    ("hidden_poset_collapse", "all"),
    ("paretoduel", "active"),
]


def parse_widths(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def build_instance(args, width: int, seed: int):
    if args.generator == "hard_width":
        return generate_hard_width_instance(args.K, args.D, width, args.epsilon, args.gamma)
    if args.generator == "cycle_stress":
        return generate_cycle_stress_instance(args.K, args.D, args.epsilon, args.gamma)
    if args.generator == "random_planted_cyclic":
        return generate_random_planted_cyclic_instance(args.K, args.D, width, args.epsilon, args.gamma, seed)
    if args.generator == "latent_width":
        return generate_latent_width_instance(
            args.K,
            args.D,
            width,
            args.epsilon,
            args.beta,
            args.domination_margin,
            seed,
        )
    if args.generator == "csv_metrics":
        return generate_csv_metric_instance(
            args.data,
            args.epsilon,
            args.beta,
            args.directions.split(",") if args.directions else None,
            args.id_col or None,
        )
    if args.generator == "moo_benchmark":
        return generate_moo_benchmark_instance(
            args.benchmark,
            args.K,
            args.epsilon,
            args.beta,
            seed,
            args.decision_dim,
            args.objectives,
            args.front_count,
        )
    raise ValueError(f"unknown generator: {args.generator}")


def parse_methods(text: str):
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


def run_single_task(task) -> Tuple[dict, object]:
    args, width, seed, method, pool = task
    inst = build_instance(args, width, seed)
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
    row["paretoduel_pair_strategy"] = args.paretoduel_pair_strategy if method == "paretoduel" else ""
    row["paretoduel_objective_priority"] = args.paretoduel_objective_priority if method == "paretoduel" else ""
    heatmap_payload = None
    if row["method"] == "paretoduel" and int(row["stopped"]) == 1:
        heatmap_payload = (result.query_counts, len(inst.pareto_set()))
    return row, heatmap_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MODB synthetic experiments.")
    parser.add_argument(
        "--generator",
        choices=[
            "latent_width",
            "hard_width",
            "cycle_stress",
            "random_planted_cyclic",
            "csv_metrics",
            "moo_benchmark",
        ],
        default="latent_width",
    )
    parser.add_argument("--K", type=int, default=12)
    parser.add_argument("--D", type=int, default=3)
    parser.add_argument("--widths", type=str, default="2,4,6")
    parser.add_argument("--benchmark", type=str, default="zdt1", help="MOO benchmark: zdt1, zdt2, dtlz2, or wfg1.")
    parser.add_argument("--decision-dim", type=int, default=12)
    parser.add_argument("--objectives", type=int, default=0, help="Number of objectives for DTLZ/WFG; 0 uses benchmark default.")
    parser.add_argument("--front-count", type=int, default=0, help="Number of near-front arms for moo_benchmark.")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.03)
    parser.add_argument("--gamma", type=float, default=0.12)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--domination-margin", type=float, default=0.20)
    parser.add_argument("--data", type=str, default="", help="CSV path for csv_metrics generator.")
    parser.add_argument("--directions", type=str, default="", help="Comma-separated max/min directions for CSV objectives.")
    parser.add_argument("--id-col", type=str, default="", help="Optional candidate id column for CSV data.")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument(
        "--radius-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to all confidence radii for sensitivity experiments.",
    )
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
    parser.add_argument(
        "--paretoduel-pair-strategy",
        choices=["index", "certificate"],
        default="certificate",
        help="Pair tie-break used by ParetoDuel when several candidates have the same unresolved-challenger count.",
    )
    parser.add_argument(
        "--paretoduel-objective-priority",
        choices=["strict", "nonworse"],
        default="nonworse",
        help="Objective priority used by ParetoDuel for unresolved certificates.",
    )
    parser.add_argument("--max-samples", type=int, default=200000)
    parser.add_argument(
        "--methods",
        type=str,
        default="all",
        help="Comma-separated methods, or all. Use active_only for active challenger ablation.",
    )
    parser.add_argument("--out", type=str, default=os.path.join("outputs", "experiments", "synthetic"))
    parser.add_argument("--jobs", type=int, default=1, help="Number of CPU worker processes.")
    args = parser.parse_args()
    methods = parse_methods(args.methods)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    tasks = []
    heatmap_written = False

    widths = [0] if args.generator in {"cycle_stress", "csv_metrics", "moo_benchmark"} else parse_widths(args.widths)
    for width in widths:
        for seed in range(args.seeds):
            for method, pool in methods:
                tasks.append((args, width, seed, method, pool))

    if args.jobs <= 1:
        for task in tasks:
            row, heatmap_payload = run_single_task(task)
            rows.append(row)
            print(
                f"instance={row['instance']} method={row['method']:<28} samples={row['samples']:<7} "
                f"stopped={row['stopped']} recall={row['recall']:.2f} bracket={row['bracket_ok']}"
            )
            if not heatmap_written and heatmap_payload is not None:
                counts, true_width = heatmap_payload
                write_heatmap(
                    counts,
                    os.path.join(args.out, "allocation_heatmap.svg"),
                    f"ParetoDuel allocation, W={true_width}",
                )
                heatmap_written = True
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(run_single_task, task) for task in tasks]
            for future in as_completed(futures):
                row, heatmap_payload = future.result()
                rows.append(row)
                print(
                    f"instance={row['instance']} method={row['method']:<28} samples={row['samples']:<7} "
                    f"stopped={row['stopped']} recall={row['recall']:.2f} bracket={row['bracket_ok']}"
                )
                if not heatmap_written and heatmap_payload is not None:
                    counts, true_width = heatmap_payload
                    write_heatmap(
                        counts,
                        os.path.join(args.out, "allocation_heatmap.svg"),
                        f"ParetoDuel allocation, W={true_width}",
                    )
                    heatmap_written = True

    method_order = {name if pool == "all" else f"{name}_active_only": idx for idx, (name, pool) in enumerate(methods)}
    rows.sort(key=lambda row: (int(row["W_requested"]), int(row["run_seed"]), method_order.get(row["method"], 999)))

    csv_path = os.path.join(args.out, "results.csv")
    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_line_plot(csv_path, os.path.join(args.out, "samples_vs_width.svg"), "samples", "Unit Comparisons vs Pareto Width")
    write_line_plot(
        csv_path,
        os.path.join(args.out, "normalized_vs_width.svg"),
        "normalized_complexity",
        "Normalized Complexity vs Pareto Width",
    )
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
