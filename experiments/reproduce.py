"""Run the public MODB experiment presets using the original experiment drivers."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from typing import NamedTuple, Tuple


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = "code/run_experiments.py"
BENCHMARKS = "code/run_moo_benchmarks.py"
JUDGE = "code/run_llm_judge_pilot.py"
COMPARISONS = "paretoduel,random_objective,all_objective_elim,uniform_pair_objective"
REAL_METHODS = COMPARISONS + ",hidden_poset_collapse,independent_reconstruct"
CONTROLLED_METHODS = COMPARISONS + ",radius_lucb,independent_reconstruct,active_only"
FIXTURE = "experiments/fixtures/llm_judge_judgments.jsonl"
HARD_FAMILY = ("--generator", "hard_width", "--K", "8", "--D", "8", "--epsilon", "0.02",
               "--delta", "0.10")


class Preset(NamedTuple):
    script: str
    seeds: int
    arguments: Tuple[str, ...]


def finite_table(filename, id_column, directions, epsilon, beta, scale, seeds, cap, strategy, priority):
    return Preset(
        SYNTHETIC, seeds,
        ("--generator", "csv_metrics", "--data", f"data/processed/{filename}.csv",
         "--id-col", id_column, "--directions", directions, "--epsilon", epsilon,
         "--delta", "0.10", "--gamma", "0.10", "--beta", beta, "--radius-scale", scale,
         "--max-samples", cap, "--methods", REAL_METHODS,
         "--paretoduel-pair-strategy", strategy, "--paretoduel-objective-priority", priority),
    )


PRESETS = {
    "smoke": Preset(SYNTHETIC, 1, (
        "--generator", "hard_width", "--K", "4", "--D", "2", "--widths", "1",
        "--delta", "0.10", "--epsilon", "0.02", "--gamma", "0.10",
        "--methods", "paretoduel,random_objective",
        "--max-samples", "4000",
    )),
    "controlled": Preset(SYNTHETIC, 10, HARD_FAMILY + (
        "--widths", "2,4,5", "--gamma", "0.10", "--radius-scale", "1.0", "--max-samples", "200000",
        "--methods", CONTROLLED_METHODS,
    )),
    "moo": Preset(BENCHMARKS, 10, (
        "--benchmarks", "zdt1,zdt2,dtlz2,wfg1", "--K", "20", "--objectives", "6",
        "--front-count", "6", "--decision-dim", "12", "--epsilon", "0.02",
        "--delta", "0.10", "--gamma", "0.10", "--beta", "100", "--radius-scale", "1.0",
        "--paretoduel-radius-scale", "0.35", "--max-samples", "250000",
        "--methods", COMPARISONS,
    )),
    "hw-nas": finite_table(
        "hw_nas_fbnet_k36_w4_d4", "arch_id", "min,min,min,min", "0.05", "100",
        "0.38", 5, "150000", "certificate", "nonworse",
    ),
    "helpsteer2": finite_table(
        "helpsteer2_quality_k12_d3", "response_id", "max,max,max", "0.02", "20",
        "0.24", 10, "120000", "certificate", "nonworse",
    ),
    "movielens": finite_table(
        "movielens_k36_d4", "movie_id", "max,max,max,max", "0.02", "60",
        "0.36", 5, "150000", "index", "strict",
    ),
    "llm": Preset(JUDGE, 20, ("--judgments", FIXTURE)),
    "cycle": Preset(SYNTHETIC, 10, (
        "--generator", "cycle_stress", "--K", "8", "--D", "8", "--epsilon", "0.02",
        "--delta", "0.10", "--gamma", "0.10", "--radius-scale", "1.0", "--max-samples", "200000",
        "--methods", COMPARISONS + ",radius_lucb,active_only",
    )),
}

for gap in ("0.08", "0.10", "0.14"):
    PRESETS[f"separation-{gap}"] = Preset(
        SYNTHETIC, 5,
        HARD_FAMILY + ("--radius-scale", "0.75", "--widths", "4", "--gamma", gap,
                       "--max-samples", "200000", "--methods", "paretoduel"),
    )
for strategy, priority in (("index", "strict"), ("certificate", "strict"), ("index", "nonworse")):
    PRESETS[f"scheduler-{strategy}-{priority}"] = Preset(
        JUDGE, 20, ("--judgments", FIXTURE, "--methods", "paretoduel",
                    "--paretoduel-pair-strategy", strategy, "--paretoduel-objective-priority", priority),
    )

MAIN = ("controlled", "moo", "hw-nas", "helpsteer2", "movielens", "llm")
APPENDIX = tuple(name for name in PRESETS if name not in MAIN and name != "smoke")
SUITES = {"appendix": APPENDIX, "all": MAIN + APPENDIX}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[*PRESETS, *SUITES])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "reproduction",
                        help="Directory under which each preset writes its results")
    parser.add_argument("--jobs", type=positive_int, default=1, help="CPU workers for non-LLM runs")
    parser.add_argument("--seeds", type=positive_int, help="Override the number of run seeds")
    parser.add_argument("--max-samples", type=positive_int, help="Override each run's comparison cap")
    parser.add_argument("--print-command", action="store_true", help="Print commands without running them")
    args = parser.parse_args()

    for name in SUITES.get(args.experiment, (args.experiment,)):
        preset = PRESETS[name]
        seed_flag = "--run-seeds" if preset.script == JUDGE else "--seeds"
        command = [
            sys.executable, preset.script, *preset.arguments,
            seed_flag, str(args.seeds or preset.seeds),
            "--out", str(args.out.resolve() / name),
        ]
        if preset.script != JUDGE:
            command += ["--jobs", str(args.jobs)]
        if args.max_samples is not None:
            command += ["--max-samples", str(args.max_samples)]
        if args.print_command:
            print(shlex.join(command))
        else:
            print(f"Running {name}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
