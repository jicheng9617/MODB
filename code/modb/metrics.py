from typing import Dict, Set

from .algorithms import RunResult
from .instances import MODBInstance


def allocation_diagnostics(result: RunResult) -> Dict[str, object]:
    query_counts = result.query_counts
    k = len(query_counts)
    d = len(query_counts[0][0]) if k else 0
    queried_ordered_pairs = 0
    queried_pair_objectives = 0
    queried_unordered_pairs = 0
    full_vector_pair_rounds = 0

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            pair_total = sum(query_counts[i][j][obj] for obj in range(d))
            if pair_total > 0:
                queried_ordered_pairs += 1
            for obj in range(d):
                if query_counts[i][j][obj] > 0:
                    queried_pair_objectives += 1

    for i in range(k):
        for j in range(i + 1, k):
            per_objective = [query_counts[i][j][obj] + query_counts[j][i][obj] for obj in range(d)]
            if any(count > 0 for count in per_objective):
                queried_unordered_pairs += 1
                full_vector_pair_rounds += max(per_objective)

    mean_objectives_per_pair = (
        queried_pair_objectives / float(queried_ordered_pairs) if queried_ordered_pairs else 0.0
    )
    return {
        "queried_ordered_pairs": queried_ordered_pairs,
        "queried_unordered_pairs": queried_unordered_pairs,
        "queried_pair_objectives": queried_pair_objectives,
        "full_vector_pair_rounds": full_vector_pair_rounds,
        "mean_objectives_per_queried_pair": mean_objectives_per_pair,
    }


def summarize_result(instance: MODBInstance, result: RunResult, gamma: float) -> Dict[str, object]:
    true_pareto: Set[int] = instance.pareto_set()
    safe_pareto: Set[int] = instance.safe_pareto_set()
    output = result.output
    width = len(true_pareto)
    denom = instance.d * (instance.k - width) + width * (instance.k - 1)
    precision = len(output & true_pareto) / float(len(output)) if output else 0.0
    recall = len(output & true_pareto) / float(len(true_pareto)) if true_pareto else 1.0
    bracket_ok = true_pareto.issubset(output) and output.issubset(safe_pareto)
    row = {
        "instance": instance.name,
        "generator": instance.metadata.get("generator", ""),
        "benchmark": instance.metadata.get("benchmark", ""),
        "method": result.method,
        "K": instance.k,
        "D": instance.d,
        "W": width,
        "W_requested": instance.metadata.get("W_requested", width),
        "epsilon": instance.epsilon,
        "gamma": gamma,
        "samples": result.total_samples,
        "stopped": int(result.stopped),
        "precision": precision,
        "recall": recall,
        "bracket_ok": int(bracket_ok),
        "missing_true_pareto": len(true_pareto - output),
        "outside_safe_pareto": len(output - safe_pareto),
        "output_size": len(output),
        "safe_pareto_size": len(safe_pareto),
        "normalized_complexity": result.total_samples * gamma * gamma / float(max(1, denom)),
    }
    row.update(allocation_diagnostics(result))
    return row
