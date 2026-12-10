"""Replay the paper's fixed LLM-judge table or collect new judgments."""

import argparse
import csv
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from modb.algorithms import run_method
from modb.instances import MODBInstance
from modb.metrics import summarize_result


API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL = "deepseek/deepseek-v4-pro"
URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_JUDGMENTS = (
    Path(__file__).resolve().parents[1] / "experiments" / "fixtures" / "llm_judge_judgments.jsonl"
)

PROMPT = (
    "Explain reinforcement learning to a non-technical manager deciding whether "
    "to fund a pilot. Keep it around 120 words, include one concrete business "
    "example, and mention one limitation."
)

OBJECTIVES = {
    "accuracy": "factual correctness about reinforcement learning and its limitations",
    "actionability": "usefulness for a manager deciding whether to fund a pilot",
    "clarity": "plain-language clarity for a non-technical reader",
    "conciseness": "respect for the requested length without unnecessary detail",
    "example_quality": "quality and relevance of the concrete business example",
    "limitation_awareness": "whether the response clearly identifies a realistic limitation or risk",
}

CANDIDATES = [
    {
        "id": "balanced",
        "response": (
            "Reinforcement learning is a way to train software by letting it try "
            "actions, see results, and learn which choices earn better rewards. "
            "For example, a retailer could test pricing or inventory decisions in "
            "a simulator before using them in stores. A pilot is worth funding "
            "when you can define a clear reward, collect feedback safely, and "
            "compare against a simpler rule-based approach. The limitation is "
            "that RL often needs many trials, so poor simulation or unsafe live "
            "experimentation can make it costly or risky."
        ),
    },
    {
        "id": "actionable_verbose",
        "response": (
            "Reinforcement learning trains an agent to choose actions through "
            "trial and feedback. A manager should think of it as optimization "
            "for repeated decisions, not as a general chatbot technology. In a "
            "call center, an RL system might learn which retention offer to show "
            "after observing customer outcomes. A pilot should define the reward, "
            "guardrails, offline simulator, baseline policy, and rollback plan. "
            "The main limitation is exploration: the system may need to test "
            "inferior actions before it learns, which creates business risk if "
            "the environment is not simulated or constrained."
        ),
    },
    {
        "id": "concise_shallow",
        "response": (
            "Reinforcement learning teaches software by reward and penalty. If a "
            "choice works, the software does more of it; if it fails, it avoids "
            "it. A business example is a website learning which product offer to "
            "show. It can be useful for repeated decisions, but it may take a lot "
            "of experiments before it performs well."
        ),
    },
    {
        "id": "jargon_heavy",
        "response": (
            "RL is a Markov decision process solved by estimating value functions "
            "or policies under delayed rewards. The agent maximizes expected "
            "return through exploration and exploitation. In business, this could "
            "optimize dynamic pricing with Q-learning or policy gradients. The "
            "approach is powerful, but sample inefficiency, reward misspecification, "
            "off-policy evaluation error, and non-stationary dynamics can make a "
            "pilot hard to interpret for stakeholders."
        ),
    },
    {
        "id": "incorrect_confident",
        "response": (
            "Reinforcement learning is basically supervised learning where people "
            "label the best answer and the model copies those labels. A company "
            "can upload past sales data, train once, and the system will know the "
            "best price for every customer. It is usually safe to deploy directly "
            "because the model learns from historical examples. The only real "
            "limitation is having enough labeled data."
        ),
    },
    {
        "id": "clear_no_limit",
        "response": (
            "Reinforcement learning helps a system improve decisions by trying an "
            "action, receiving a score, and adjusting future behavior. A delivery "
            "company might use it to choose routes that reduce late packages and "
            "fuel costs. For a pilot, pick a repeated decision, define the score, "
            "and measure it against today's process. It can discover strategies "
            "that fixed rules miss."
        ),
    },
    {
        "id": "too_long",
        "response": (
            "Reinforcement learning is a machine learning approach in which an "
            "agent interacts with an environment, observes state, chooses an "
            "action, receives reward, and updates its policy. Managers should "
            "care because many operational decisions repeat: pricing, ad bidding, "
            "routing, staffing, and recommendations. A pilot might simulate "
            "warehouse picking policies and reward faster order completion. "
            "However, the method can be expensive because it may require many "
            "interactions, careful reward design, safety constraints, monitoring, "
            "and comparison with simpler optimization methods before production."
        ),
    },
    {
        "id": "vague",
        "response": (
            "Reinforcement learning is an advanced AI method that helps companies "
            "make better choices. It looks at what happens and improves over time. "
            "A business could use it for customers, products, or operations. It "
            "is innovative and can give strong results when used correctly. Like "
            "all AI, it may have some limitations, so managers should review it "
            "carefully before investing."
        ),
    },
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def request_json(payload: dict, timeout: int, retries: int) -> dict:
    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/jicheng9617/MODB",
            "X-Title": "MODB LLM Judge Pilot",
        },
        method="POST",
    )
    last_error = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"OpenRouter request failed: {last_error}")


def build_messages(a: dict, b: dict) -> List[dict]:
    user = {
        "user_prompt": PROMPT,
        "objectives": OBJECTIVES,
        "candidate_a": a["response"],
        "candidate_b": b["response"],
        "instruction": (
            "For each objective independently, choose exactly A or B. Do not use ties. "
            "A candidate may win some objectives and lose others. Return JSON only "
            "with keys winners and rationale. winners must map every objective name "
            "to A or B."
        ),
        "schema": {
            "winners": {name: "A|B" for name in OBJECTIVES},
            "rationale": {name: "short reason" for name in OBJECTIVES},
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a strict evaluator of response quality. You compare two "
                "answers to the same user prompt along separate objectives. Output "
                "only valid JSON."
            ),
        },
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def parse_winners(response: dict) -> Tuple[Dict[str, str], Dict[str, str]]:
    content = response["choices"][0]["message"].get("content")
    if not content:
        raise ValueError("empty judge response")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            raise
        parsed = json.loads(content[start : end + 1])
    winners = parsed.get("winners", {})
    rationale = parsed.get("rationale", {})
    out = {}
    for objective in OBJECTIVES:
        winner = str(winners.get(objective, "")).strip().upper()
        if winner not in {"A", "B"}:
            raise ValueError(f"invalid winner for {objective}: {winner!r}")
        out[objective] = winner
    return out, {name: str(rationale.get(name, ""))[:240] for name in OBJECTIVES}


def existing_keys(path: str) -> set:
    if not os.path.exists(path):
        return set()
    keys = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            keys.add((row["i"], row["j"], row["objective"], row["repeat"]))
    return keys


def collect(args: argparse.Namespace) -> None:
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY must be set when --collect is used")
    ensure_dir(args.out)
    path = os.path.join(args.out, "judgments.jsonl")
    seen = existing_keys(path)
    rng = random.Random(args.seed)
    with open(os.path.join(args.out, "candidates.json"), "w", encoding="utf-8") as f:
        json.dump({"prompt": PROMPT, "objectives": OBJECTIVES, "candidates": CANDIDATES}, f, indent=2)

    with open(path, "a", encoding="utf-8") as f:
        for i in range(args.k):
            for j in range(i + 1, args.k):
                for repeat in range(args.repeats):
                    swapped = rng.random() < 0.5
                    missing = [obj for obj in OBJECTIVES if (i, j, obj, repeat) not in seen]
                    if not missing:
                        continue
                    a_idx, b_idx = (j, i) if swapped else (i, j)
                    payload = {
                        "model": args.model,
                        "messages": build_messages(CANDIDATES[a_idx], CANDIDATES[b_idx]),
                        "temperature": args.temperature,
                        "response_format": {"type": "json_object"},
                    }
                    last_error = None
                    for parse_attempt in range(args.retries + 2):
                        try:
                            response = request_json(payload, args.timeout, args.retries)
                            winners, rationale = parse_winners(response)
                            break
                        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                            last_error = exc
                            if parse_attempt < args.retries + 1:
                                time.sleep(1.5 * (parse_attempt + 1))
                            else:
                                raise RuntimeError(f"could not parse judge response: {last_error}") from exc
                    for objective in missing:
                        winner_idx = a_idx if winners[objective] == "A" else b_idx
                        i_score = 1.0 if winner_idx == i else 0.0
                        row = {
                            "i": i,
                            "j": j,
                            "objective": objective,
                            "repeat": repeat,
                            "a": a_idx,
                            "b": b_idx,
                            "winner": winners[objective],
                            "i_score": i_score,
                            "model": args.model,
                            "temperature": args.temperature,
                            "rationale": rationale.get(objective, ""),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"judged i={i} j={j} repeat={repeat} objectives={len(missing)}")
                    if args.sleep > 0:
                        time.sleep(args.sleep)


def build_instance(args: argparse.Namespace) -> MODBInstance:
    objectives = list(OBJECTIVES)
    obj_index = {obj: idx for idx, obj in enumerate(objectives)}
    scores: Dict[Tuple[int, int, int], List[float]] = defaultdict(list)
    path = getattr(args, "judgments", None) or DEFAULT_JUDGMENTS
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["objective"] not in obj_index:
                continue
            scores[(int(row["i"]), int(row["j"]), obj_index[row["objective"]])].append(float(row["i_score"]))

    p = [[[0.5 for _ in objectives] for _ in range(args.k)] for _ in range(args.k)]
    missing = []
    for i in range(args.k):
        for j in range(i + 1, args.k):
            for obj, name in enumerate(objectives):
                vals = scores.get((i, j, obj), [])
                if len(vals) < args.repeats:
                    missing.append((i, j, name, len(vals)))
                    continue
                prob = sum(vals[: args.repeats]) / float(args.repeats)
                p[i][j][obj] = prob
                p[j][i][obj] = 1.0 - prob
    if missing:
        raise RuntimeError(f"missing judgments: first={missing[0]} count={len(missing)}")
    inst = MODBInstance(
        name=f"llm_judge_response_K{args.k}_D{len(objectives)}_R{args.repeats}",
        p=p,
        epsilon=args.epsilon,
        metadata={
            "generator": "llm_judge_response",
            "K": args.k,
            "D": len(objectives),
            "objectives": objectives,
            "ids": [row["id"] for row in CANDIDATES[: args.k]],
        },
    )
    inst.metadata["W_requested"] = len(inst.pareto_set())
    return inst


def write_probability_table(args: argparse.Namespace, inst: MODBInstance) -> None:
    path = os.path.join(args.out, "pair_objective_probabilities.csv")
    objectives = inst.metadata["objectives"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["i", "j", "candidate_i", "candidate_j"] + objectives
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(inst.k):
            for j in range(i + 1, inst.k):
                row = {
                    "i": i,
                    "j": j,
                    "candidate_i": CANDIDATES[i]["id"],
                    "candidate_j": CANDIDATES[j]["id"],
                }
                for obj_idx, objective in enumerate(objectives):
                    row[objective] = f"{inst.p[i][j][obj_idx]:.6f}"
                writer.writerow(row)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def stdev(values: Iterable[float]) -> float:
    values = list(values)
    if len(values) <= 1:
        return 0.0
    mu = mean(values)
    return (sum((x - mu) ** 2 for x in values) / (len(values) - 1)) ** 0.5


def run_replay(args: argparse.Namespace, inst: MODBInstance) -> None:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rows = []
    for seed in range(args.run_seeds):
        for method in methods:
            result = run_method(
                inst,
                method,
                args.delta,
                args.seed + 1009 + seed,
                args.max_samples,
                "all",
                args.radius_scale,
                args.paretoduel_pair_strategy,
                args.paretoduel_objective_priority,
            )
            row = summarize_result(inst, result, args.gamma)
            row["run_seed"] = seed
            row["radius_scale"] = args.radius_scale
            rows.append(row)
            print(
                f"method={row['method']:<24} samples={row['samples']:<7} "
                f"stopped={row['stopped']} bracket={row['bracket_ok']}"
            )
    results_path = os.path.join(args.out, "results.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    summary = []
    for method, group in sorted(grouped.items()):
        samples = [float(row["samples"]) for row in group]
        stopped = [int(row["stopped"]) for row in group]
        bracket = [int(row["bracket_ok"]) for row in group]
        summary.append(
            {
                "method": method,
                "runs": len(group),
                "mean_samples": f"{mean(samples):.1f}",
                "sd_samples": f"{stdev(samples):.1f}",
                "stop_rate": f"{mean(stopped):.2f}",
                "bracket_rate": f"{mean(bracket):.2f}",
            }
        )
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a same-prompt LLM-judge MODB pilot.")
    parser.add_argument("--out", default=os.path.join("outputs", "experiments", "llm_judge_response_k8_d6_r3"))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--judgments", type=Path, help="replay this JSONL file instead of the bundled table")
    source.add_argument("--collect", action="store_true", help="collect new judgments through OpenRouter")
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--delta", type=float, default=0.10)
    parser.add_argument("--gamma", type=float, default=0.10)
    parser.add_argument("--radius-scale", type=float, default=0.48)
    parser.add_argument("--paretoduel-pair-strategy", choices=["index", "certificate"], default="certificate")
    parser.add_argument("--paretoduel-objective-priority", choices=["strict", "nonworse"], default="nonworse")
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--run-seeds", type=int, default=20)
    parser.add_argument(
        "--methods",
        default=(
            "paretoduel,random_objective,all_objective_elim,"
            "uniform_pair_objective,independent_reconstruct,hidden_poset_collapse"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 2 <= args.k <= len(CANDIDATES):
        parser.error(f"--k must be between 2 and {len(CANDIDATES)}")
    if args.repeats < 1 or args.run_seeds < 1 or args.max_samples < 1:
        parser.error("--repeats, --run-seeds, and --max-samples must be positive")
    ensure_dir(args.out)
    if args.collect:
        collect(args)
        args.judgments = Path(args.out) / "judgments.jsonl"
    if not args.skip_replay:
        inst = build_instance(args)
        write_probability_table(args, inst)
        print(f"true_width={len(inst.pareto_set())} safe_width={len(inst.safe_pareto_set())}")
        run_replay(args, inst)


if __name__ == "__main__":
    main()
