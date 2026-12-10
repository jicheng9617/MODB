<h1 align="center">MODB</h1>

<p align="center">
  <strong>AAAI 2027</strong> · <strong>ParetoDuel-Elim</strong> · Python
</p>

<p align="center">
  <em>Multi-Objective Dueling Bandits for Fixed-Confidence Pareto Set Identification</em>
</p>

<p align="center">
  Ji Cheng · Song Lai · Tingli Xie · Xufeng Huang
</p>

<p align="center">
  <img src="assets/paretoduel-workflow.png" alt="ParetoDuel-Elim workflow. Query two arms on one objective, update reciprocal confidence bounds, then eliminate the candidate, rule out the challenger, or sample again." width="900">
</p>

Identify Pareto candidates from noisy comparisons. Each query asks which of two arms performs better on one objective. **ParetoDuel-Elim** uses the answer to update confidence bounds in both directions and focuses later queries on comparisons that can still change a dominance decision.

## Quick start

From the repository root, run the demo with Python 3.8 or later. It uses only the standard library.

~~~sh
python paretoduel.py
~~~

The seeded demo compares four arms on two objectives and certifies candidates **0, 1, and 2**.

## Use your own comparisons

Pass a callback `duel(i, j, objective)` that returns `1` if arm `i` wins and `0` if arm `j` wins. Arm and objective indices start at zero. The statistical model assumes independent Bernoulli observations with fixed, reciprocal win probabilities. Reversing the order of the arms changes a win probability `p` to `1 - p`.

~~~python
from paretoduel import identify_pareto

result = identify_pareto(
    num_arms=4,
    num_objectives=2,
    duel=duel,
    epsilon=0.1,
    delta=0.05,
    seed=0,
    max_queries=10_000,
)

print(result.candidates, result.queries, result.certified)
~~~

## How the check works

- **Eliminate a candidate** when a challenger is confidently at least as likely to win as to lose on every objective and has a win probability above `0.5 + epsilon` on at least one.
- **Rule out a challenger** when an objective confidently favors the candidate, or when every objective rules out the required strict improvement.
- **Query again** when the pair still lacks a certificate. Only objectives whose confidence intervals cross a relevant threshold remain eligible.

Eliminated arms remain eligible to challenge surviving candidates.

When `result.certified` is `True`, the algorithm has resolved all challenges to the remaining candidates. If the query budget runs out first, `result.candidates` holds the surviving candidates so far and `result.certified` is `False`.

## Citation

For citation metadata, see [CITATION.cff](CITATION.cff).
