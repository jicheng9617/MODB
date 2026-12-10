<h1 align="center">MODB · ParetoDuel-Elim</h1>

<p align="center">
  <strong>AAAI 2027</strong>
</p>

<p align="center">
  <em>Multi-Objective Dueling Bandits for Fixed-Confidence Pareto Set Identification</em>
</p>

<p align="center">
  Ji Cheng · Song Lai · Tingli Xie · Xufeng Huang
</p>

<p align="center">
  <a href="paper/MODB_full_paper.pdf">Extended paper (PDF)</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#use-your-own-comparisons">Python API</a> ·
  <a href="#evaluate-your-own-method">Test a method</a> ·
  <a href="#paper-experiments">Paper experiments</a> ·
  <a href="#citation">Citation</a> ·
  <a href="LICENSE">MIT License</a>
</p>

<p align="center">
  <img src="assets/paretoduel-concept.png" alt="An illustrated ParetoDuel-Elim workshop. Compare A and B on one objective, update confidence bounds in both directions, and either eliminate B, rule out A as its dominator, or query again." width="900">
</p>

Identify Pareto candidates from noisy comparisons. Each query asks which of two arms performs better on one objective. **ParetoDuel-Elim** updates confidence bounds in both directions and focuses later queries on comparisons that can still change a dominance decision.

## Quick start

With Python 3.8 or later, run ParetoDuel-Elim on a bundled example. The algorithm and evaluator use only the standard library.

~~~sh
git clone https://github.com/jicheng9617/MODB.git
cd MODB
python evaluate.py
~~~

### Try it on your own table

Give each option a row and each objective a numeric column. Specify `max` or `min` in CSV column order. The evaluator converts objective differences into pairwise win probabilities.

~~~sh
python evaluate.py --csv examples/candidates.csv --id-col candidate --directions max,min
~~~

## Use your own comparisons

Run `python -m pip install .` from the checkout to import the algorithm in another project. Pass a callback `duel(i, j, objective)` that returns `1` if arm `i` wins and `0` if arm `j` wins. Indices start at zero. The confidence bounds assume independent Bernoulli observations with fixed, reciprocal probabilities.

~~~python
from paretoduel import identify_pareto

# The first objective is quality. The second is negative latency.
objectives = [(0.96, -140), (0.91, -95), (0.80, -125)]


def duel(i, j, objective):
    return int(objectives[i][objective] > objectives[j][objective])


result = identify_pareto(3, 2, duel, max_queries=10_000)
print(result.candidates, result.queries, result.certified)
~~~

The example uses deterministic wins. Replace `duel` with a simulator, a human comparison, or another evaluator that can compare one objective at a time. `certified` indicates whether all challenges to the surviving arms have been resolved.

## Evaluate your own method

Provide a local Python function with the same arguments as `identify_pareto` and return a [`CheckResult`](paretoduel.py). The evaluator runs both methods on the same instance and comparison budget. It records the comparisons used, whether each run reports a certified stop, whether its output satisfies the ground-truth Pareto bracket, and precision and recall.

~~~sh
python evaluate.py --dataset toy --method examples/budget_only.py:solve --seeds 3 --max-queries 2000 --out outputs/method-comparison.csv
~~~

Use the [example policy](examples/budget_only.py) as a starting point. You can switch to a finite benchmark, an indicator table such as `--dataset helpsteer2`, or your own CSV. Run `python evaluate.py --help` for the available environments, parameters, and budget options.

## Method

- **Eliminate a candidate** when a challenger is confidently at least as likely to win as to lose on every objective and has a win probability above `0.5 + epsilon` on at least one.
- **Rule out a challenger** when an objective confidently favors the candidate, or when every objective rules out the required strict improvement.
- **Query again** when the pair still lacks a certificate. Only objectives whose confidence intervals cross a relevant threshold remain eligible.

Eliminated arms remain eligible to challenge surviving candidates.

## Paper experiments

The full extended version of the paper—including complete upper- and lower-bound proofs, hard-family constructions, and supplementary diagnostic tables (Appendices A–D)—is available in [`paper/MODB_full_paper.pdf`](paper/MODB_full_paper.pdf) (LaTeX source in [`paper/`](paper/)).

`experiments/reproduce.py` runs the configurations reported in the paper. The [experiment guide](experiments/README.md) lists seeds, baseline parameters, output files, and differences between historical and current reruns.

| Experiment | Preset |
| --- | --- |
| Controlled front-size hard family | `python experiments/reproduce.py controlled` |
| ZDT1, ZDT2, DTLZ2, and WFG1 | `python experiments/reproduce.py moo` |
| HW-NAS-Bench FBNet | `python experiments/reproduce.py hw-nas` |
| HelpSteer2 | `python experiments/reproduce.py helpsteer2` |
| MovieLens | `python experiments/reproduce.py movielens` |
| LLM-judge pilot | `python experiments/reproduce.py llm` |
| Appendix diagnostics | `python experiments/reproduce.py appendix` |

See the [archived per-seed results](experiments/reference), [data and rebuild instructions](data/README.md), and [offline replay and live collection protocol](experiments/llm-judge.md).

## Citation

~~~bibtex
@inproceedings{cheng2027modb,
  title     = {Multi-Objective Dueling Bandits for Fixed-Confidence Pareto Set Identification},
  author    = {Cheng, Ji and Lai, Song and Xie, Tingli and Huang, Xufeng},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
~~~

Software citation metadata is available in [CITATION.cff](CITATION.cff).

## License

The software is available under the [MIT License](LICENSE). The [dataset guide](data/README.md#sources-and-terms) lists the terms for each third-party dataset.
