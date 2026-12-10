# LLM-judge response-selection pilot

The pilot compares eight responses to the same reinforcement learning prompt on six objectives. The archived collection used `deepseek/deepseek-v4-pro` through OpenRouter at temperature 0.4. For each unordered pair, each of three requests returned one judgment per objective. A fixed Bernoulli oracle replays the resulting empirical win rates.

## Replay the paper's table

Run from the repository root. Python's standard library and the bundled judgments suffice.

```sh
python code/run_llm_judge_pilot.py --out outputs/reproduction/llm-judge
```

The [judgment fixture](fixtures/llm_judge_judgments.jsonl) contains the 504 archived binary decisions. Each row gives the ordered IDs `i < j`, an objective, and the indicator `i_score` that arm `i` won. The runner averages three judgments per pair and objective, then replays all six methods over 20 seeds. It writes `pair_objective_probabilities.csv`, `results.csv`, and `summary.csv`. ParetoDuel-Elim averages 711.0 comparisons with a standard deviation of 123.6 and a bracket rate of 1.00. Comparison counts refer to the Bernoulli replay.

### Scheduler sensitivity

Run a single ParetoDuel-Elim variant by adding `--methods paretoduel` and choosing the pair and objective rules. For example, the following command runs the `index/nonworse` variant.

```sh
python code/run_llm_judge_pilot.py --methods paretoduel --paretoduel-pair-strategy index --paretoduel-objective-priority nonworse --out outputs/reproduction/llm-index-nonworse
```

The current runner reproduces the main pilot and the archived `index/nonworse` sensitivity result. With the same fixture and seeds, its `strict` settings give different comparison counts from the historical sensitivity table.

| Pair and objective rules | Archived mean | Current mean |
| --- | ---: | ---: |
| `certificate/strict` | 1881.6 | 1861.0 |
| `index/strict` | 2672.2 | 2527.7 |

## Collect a new judgment table

Set `OPENROUTER_API_KEY` in your environment and use a fresh output directory for a new collection. The script uses the same prompt, candidates, and six objectives as the archived experiment. New judge outputs can differ across calls.

```sh
python code/run_llm_judge_pilot.py --collect --out outputs/reproduction/llm-judge-fresh
```

To replay an existing judgment file, pass `--judgments path/to/judgments.jsonl` with the matching `--k` and `--repeats` settings.
