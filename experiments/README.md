# Paper experiments

The presets use the experiment implementation and baselines in [`code/modb/`](../code/modb). Run them from the repository root with Python 3.8 or later. The presets use the standard library, and the included LLM replay uses saved judge labels.

~~~sh
python experiments/reproduce.py smoke
python experiments/reproduce.py controlled --jobs 4
python experiments/reproduce.py moo --jobs 4
python experiments/reproduce.py hw-nas --jobs 4
python experiments/reproduce.py helpsteer2 --jobs 4
python experiments/reproduce.py movielens --jobs 4
python experiments/reproduce.py llm
python experiments/reproduce.py appendix --jobs 4
~~~

`all` runs the paper presets and appendix diagnostics. Each preset writes a per-seed `results.csv` under `outputs/reproduction/<preset>/`. Use `--out` to choose a different parent directory. `--print-command` shows the exact driver arguments. Use `--seeds 1 --max-samples 20` for a quick check that a preset starts and writes results. Full runs can take substantial CPU time.

| Preset | Paper experiment | Configuration |
| --- | --- | --- |
| `controlled` | Front-size hard family and allocation diagnostics | 8 arms, 8 objectives, front sizes 2, 4, and 5, 10 seeds. Filter the output to front size 4 for the allocation diagnostics. |
| `moo` | Finite multi-objective benchmarks | ZDT1, ZDT2, DTLZ2, and WFG1. 20 arms, front size 6, 10 seeds, radii scaled by 0.35 for ParetoDuel-Elim and 1.0 for the baselines. |
| `hw-nas` | HW-NAS-Bench FBNet | 36 arms, 4 minimized indicators, 5 seeds, radius scale 0.38. |
| `helpsteer2` | HelpSteer2 | 12 arms, 3 maximized quality scores, 10 seeds, radius scale 0.24. |
| `movielens` | MovieLens | 36 arms, 4 maximized indicators, 5 seeds, radius scale 0.36. |
| `llm` | LLM-judge replay | 8 responses, 6 objectives, 20 replay seeds, radius scale 0.48. |
| `cycle` | Empty-front directed cycle | 8 arms, 8 objectives, 10 seeds. |
| `separation-0.08`, `separation-0.10`, `separation-0.14` | Hard-family gap sensitivity | Front size 4, radius scale 0.75, 5 seeds per gap. |
| `scheduler-index-strict`, `scheduler-certificate-strict`, `scheduler-index-nonworse` | LLM replay scheduler sensitivity | Uses the same judge labels and replay seeds as `llm`, which supplies the certificate/nonworse row. |

The [finite indicator tables](../data/processed) are checked in. The three dataset builder scripts in [`code/`](../code) allow those inputs to be regenerated from the upstream data. See the [dataset sources and terms](../data/README.md).

## Archived and rerun results

The [reference CSVs](reference) contain the archived per-seed results behind the paper tables. The finite-table CSVs combine the original rows for each of the six reported methods. To summarize a table, group by method and by benchmark or front size when applicable. Compute the mean and sample standard deviation of `samples` and divide by 1,000 for the paper's display units. `stopped` and `bracket_ok` record certificate closure and bracket validity separately.

- The historical MovieLens ParetoDuel-Elim row used the index/strict scheduler. The `movielens` preset uses that setting.
- The MOO archive preserves the exact per-seed results that appear in the paper. It lacks complete run metadata, including the scheduler and code revision. The MOO preset uses the paper's benchmark sizes and radius scales with the available generator and certificate/nonworse scheduler. Its comparison counts can differ from the archived counts.
- The LLM main replay matches the archived results. With the same judge labels, the current certificate/strict and index/strict scheduler variants produce different counts from the archived sensitivity rows. The index/nonworse variant matches its archived counts.

The standalone [`paretoduel.py`](../paretoduel.py) is a small demonstration of the algorithm. The presets above use the experiment implementation, which also provides the baselines, radius scales, and allocation metrics.
