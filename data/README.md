# Finite indicator tables

The CSVs preserve the exact candidate order, IDs, and objective values used by the paper's finite-table experiments. Each row is one arm. The experiments turn observed indicator values into synthetic pairwise win probabilities. The CSVs contain only the columns the experiments consume.

| Dataset | Experiment input | Arms | Objectives | Direction |
| --- | --- | ---: | --- | --- |
| HW-NAS-Bench (FBNet) | [CSV](processed/hw_nas_fbnet_k36_w4_d4.csv) | 36 | Edge GPU latency, Raspberry Pi 4 latency, Eyeriss energy, FPGA energy | Minimize all |
| HelpSteer2 | [CSV](processed/helpsteer2_quality_k12_d3.csv) | 12 | Helpfulness, correctness, coherence | Maximize all |
| MovieLens latest-small | [CSV](processed/movielens_k36_d4.csv) | 36 | Mean rating, rating count, release year, genre count | Maximize all |

## Sources and terms

- **HW-NAS-Bench** by Chaojian Li and colleagues. The CSV selects 36 FBNet rows after excluding skip-only blocks and keeps the four listed indicators along with the architecture identifier. Copyright © 2022 GaTech-EIC. [Upstream benchmark](https://github.com/GATECH-EIC/HW-NAS-Bench) · [Paper](https://openreview.net/forum?id=_0kaDkv3dVf) · [MIT license](licenses/HW-NAS-Bench.txt)
- **HelpSteer2** by Zhilin Wang and colleagues at NVIDIA. The CSV selects 12 training candidates after removing duplicate score profiles and perfect-score candidates. It contains anonymous local IDs and the three numerical scores. [Upstream dataset](https://huggingface.co/datasets/nvidia/HelpSteer2) · [Paper](https://arxiv.org/abs/2406.08673) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **MovieLens latest-small** by GroupLens Research at the University of Minnesota. The CSV keeps the movie ID and four aggregate indicators for 36 selected movies with at least 20 ratings and a parsed release year. The transformed data are distributed under the original GroupLens usage conditions, including the research-use and acknowledgment terms. [Upstream dataset](https://grouplens.org/datasets/movielens/latest/) · [Dataset citation](https://doi.org/10.1145/2827872) · [GroupLens usage terms](licenses/MovieLens.txt)

## Rebuild the tables from upstream

The experiment runner reads the supplied CSVs directly. Rebuilding from upstream is optional and requires NumPy. Save each source file to the path shown, then run the commands from the repository root. The builders write regenerated tables and metadata under `data/generated/`.

| Source download | Local path | SHA-256 of the archived input |
| --- | --- | --- |
| [HW-NAS-Bench v1.0 pickle](https://raw.githubusercontent.com/GATECH-EIC/HW-NAS-Bench/main/HW-NAS-Bench-v1_0.pickle) | `data/raw/HW-NAS-Bench-v1_0.pickle` | `57f92c2d7b88814fa337d00f4597c8ca30d507c5a855c18d6fac57e5ad872700` |
| [HelpSteer2 training split](https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main/train.jsonl.gz) | `data/raw/helpsteer2/train.jsonl.gz` | `c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713` |
| [MovieLens latest-small archive](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) | `data/raw/movielens/ml-latest-small.zip` | `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436` |

```sh
python -m pip install numpy
python code/build_hw_nas_real_task.py --search-space fbnet --exclude-prefix Skip --k 36 --front-count 4 --selection dominated --metrics edgegpu_latency,raspi4_latency,eyeriss_energy,fpga_energy --output data/generated/hw_nas_fbnet_k36_w4_d4.csv --meta-output data/generated/hw_nas_meta.csv
python code/build_helpsteer2_real_task.py --metrics helpfulness,correctness,coherence --directions max,max,max --k 12 --front-count 3 --output data/generated/helpsteer2_quality_k12_d3.csv --meta-output data/generated/helpsteer2_meta.csv
python code/build_movielens_real_task.py --k 36 --front-count 8 --output data/generated/movielens_k36_d4.csv --meta-output data/generated/movielens_meta.csv
```

The HW-NAS-Bench and MovieLens builders also emit descriptive columns in their regenerated tables. The experiment loader reads the four objective columns shown above for each table.
