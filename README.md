# Abnormal EEG Classification Pipeline

A reproducible CNN+LSTM pipeline for classifying clinical EEG recordings as
normal or abnormal, trained and evaluated on the TUH Abnormal EEG Corpus
(TUAB).

The project studies **how a model is selected** rather than proposing a new
architecture. The architecture is held fixed so that differences can be
attributed to random seeds, patient sampling, model capacity, and the
selection rule itself. Its main result is a cost-aware selection objective
that charges a configuration for its latency and parameter count alongside
its score, which selected a model 32 times smaller and 3.1 times faster than
the configuration chosen by score alone, with no detectable difference on the
held-out partition.

---

## Quick start

No GPU, no cluster, and no TUAB access required. The demo runs the entire
pipeline on synthetic data in about 20 seconds on a CPU:

```bash
git clone https://github.com/hayes-waddell2/DeepLearning-EEG-Pipeline.git
cd DeepLearning-EEG-Pipeline

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"

python scripts/run_demo.py
```

---

## Requirements

- Python 3.11 or newer
- Optional, for training on the full corpus: NVIDIA GPU with a CUDA 12.x
  driver

### Dependencies

Installed automatically by `pip install -e ".[dev]"`.

| Package | Purpose |
| --- | --- |
| `torch` | Model definition and training loop |
| `numpy` (<2) | Array operations |
| `scipy` | Filtering and statistical utilities |
| `scikit-learn` | Metrics (AUROC, partial AUC, F1) and split generation |
| `pandas` | Manifest and tabular data handling |
| `mne` | EEG file I/O and preprocessing |
| `pyedflib` | Writing the synthetic EEG files used by the demo |
| `optuna` | Hyperparameter search |
| `matplotlib` | Figures |
| `pyyaml` | Config file parsing |
| `loguru` | Structured logging |
| `pytest` | Test runner (dev) |
| `black`, `flake8` | Formatting and lint (dev) |

A `requirements.txt` and a conda `environment.yml` are also provided for
environments where the editable install is inconvenient.

### Installation on CPU only

The default `torch` wheel bundles CUDA libraries that are several gigabytes
and unnecessary for the demo. To avoid them, install the CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

---

## Data

### The `data/` folder

This repository contains **no data**. The TUAB data use agreement prohibits
redistribution of the corpus, and the derived artifacts (segment arrays,
manifests, split files, prediction files) carry patient identifiers and
recording filenames. `data/` is therefore git-ignored and is populated
locally, either by downloading TUAB or by generating synthetic sample data.

Only code, configuration, and aggregate metrics are committed.

### TUH EEG Abnormal Corpus (full dataset)

The corpus is distributed by Temple University and requires credentialed
access.

1. Request access at
   [isip.piconepress.com/projects/nedc/html/tuh_eeg](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/).
2. Once approved, download **TUH EEG Abnormal Corpus v3.0.1** by rsync with
   the credentials you are issued.
3. Store it outside this repository and point the configs at it.

The corpus provides 2,993 recordings: 2,717 from 2,076 patients for training
and 276 from 253 patients as the held-out evaluation partition. No patient
appears in both.

### Synthetic sample data

`scripts/create_sample_data.py` generates a small synthetic dataset in the
TUAB directory layout. The signals contain alpha oscillations, 60 Hz line
noise, and slow drift, so every preprocessing stage has a visible effect.

```bash
python scripts/create_sample_data.py --n_normal 15 --n_abnormal 15
```

This writes:

```text
data/raw/edf/
├── train/
│   ├── normal/01_tcp_ar/
│   └── abnormal/01_tcp_ar/
└── eval/
    ├── normal/01_tcp_ar/
    └── abnormal/01_tcp_ar/
```

The synthetic classes are separable by construction, so any run on this data
reports near-perfect scores. It exercises the pipeline; it is not a
classification result.

---

## Running the pipeline

### End-to-end demonstration (CPU, ~20 seconds)

```bash
python scripts/run_demo.py          # or: bash scripts/run_demo.sh
```

Six stages: generate synthetic EDF recordings, preprocess the training split,
preprocess the held-out split, train the selected configuration and score the
held-out split, measure inference cost on this CPU, and print performance and
cost together.

`configs/demo.yaml` carries the `tiny_2` architecture verbatim from
`configs/ablation_full5.json` — the configuration chosen by the cost-aware
objective — so the demo builds the same 7,705-parameter model the paper
evaluates.

Outputs land in `outputs/demo/`: `best.pt`, `benchmark.json`, the two
prediction files, `latency_demo.json`, and `demo_report.txt`.

Useful flags:

```bash
python scripts/run_demo.py --normal 25 --abnormal 25   # more recordings
python scripts/run_demo.py --keep-data                 # skip regeneration
python scripts/run_demo.py --verbose                   # full preprocessing log
```

### Preprocessing the full corpus

```bash
python -m eeg_cnn_lstm.preprocessing.preprocessing \
  --input  <TUAB>/edf/train \
  --output data/processed

python -m eeg_cnn_lstm.preprocessing.preprocessing \
  --input  <TUAB>/edf/eval \
  --output data/processed
```

Each recording is loaded, channel names are standardized, non-EEG channels
removed, the 19 standard 10–20 channels selected, a 60 Hz notch and 0.3 Hz
high-pass applied, the signal resampled to 250 Hz, a common average montage
applied, and the result segmented into 10 s windows with 50% overlap and
saved as `.npy` with a manifest CSV.

### Patient-level splits

```bash
python scripts/make_splits.py
```

Splits are generated once with `StratifiedGroupKFold` grouped by patient
identifier and written to a split file that every later stage reads, so the
search, the seed validation, the capacity ablation, and the cross-validation
all see identical folds.

### Cluster runs

The full-corpus stages run under SLURM. Each job script reads a YAML config
and a JSON configuration list, both version controlled, and accepts a seed
that defaults to 42. Adjust the paths at the top of each script for your own
cluster.

```bash
sbatch jobs/hpo.sh                  # hyperparameter search (Optuna, TPE)
sbatch jobs/seed_validate.sh        # re-train the leading configurations
sbatch jobs/ablation_shape.sh       # capacity ablation
sbatch jobs/ablation_full5.sh       # capacity ablation at five seeds
sbatch jobs/cross_validate.sh       # 10-fold patient-level cross-validation
sbatch jobs/final_eval.sh           # held-out evaluation
```

---

## Reproducing the paper's results

The analysis stages read run files and finish in seconds, so they can be
re-run without a GPU once the training outputs exist.

| Result | Command |
| --- | --- |
| Capacity ablation figure and noise floor | `python scripts/analyze_ablation.py --runs <runs.json> --out-dir results/ablation` |
| Inference latency per configuration | `python scripts/measure_latency.py --points configs/ablation_full5.json --threads 1 --batch 1 --repeats 100` |
| Cost-aware selection | `python scripts/cost_aware_select.py --runs <runs.json> --latency <latency.json> --metric pauc_tpr0.9 --rule objective --a 0.004 --b 0.002 --out-dir results/cost_aware` |
| Held-out evaluation | `sbatch jobs/final_eval.sh` |
| Paired ROC comparison (DeLong + clustered bootstrap) | `python scripts/compare_roc.py --a <tiny_2 predictions> --b <center predictions> --a-name tiny_2 --b-name center --out-dir results/cost_aware` |

`scripts/compare_roc.py` also has a self-check that scores a single
prediction file, which should reproduce an already published number before
any new comparison is trusted:

```bash
python scripts/compare_roc.py --single <predictions_eval.npz>
```

Reproducing from scratch requires TUAB v3.0.1 under credentialed access.
After preprocessing, the split script regenerates identical patient-level
folds from the committed configuration and seed.

---

## Tests

```bash
pytest -v
```

The tests check the synthetic data layout, that EDF files are readable, that
channel names match TUH format, that labels are encoded correctly by
directory, and that preprocessing produces epochs of shape
`(n_epochs, 19, 2500)`. Continuous integration runs `flake8` and `pytest` on
every push.

---

## Documentation

API documentation is generated with Doxygen from the `@brief` / `@param`
comments in the source, and the generated HTML is committed under `doc/`.

Open `doc/html/index.html` in a browser to read it.

To regenerate:

```bash
sudo apt-get install -y doxygen    # or: brew install doxygen
doxygen Doxyfile
```

Settings live in `Doxyfile`; output goes to `doc/html/`.

---

## Project structure

```text
DeepLearning-EEG-Pipeline/
├── README.md
├── Doxyfile                          # API documentation settings
├── pyproject.toml                    # package + dependencies
├── requirements.txt                  # pip fallback
├── environment.yml                   # conda spec (cluster)
├── conftest.py                       # pytest path setup
├── .github/workflows/                # CI: flake8 + pytest
├── configs/
│   ├── preprocessing.yaml            # preprocessing parameters
│   ├── demo.yaml                     # CPU demo (tiny_2 architecture)
│   ├── baseline.yaml                 # cluster training config
│   ├── ablation_base.yaml            # base config for ablation runs
│   ├── ablation_*.json               # capacity ablation point sets
│   ├── cv.json                       # configurations for cross-validation
│   └── final_tiny2.json              # held-out run for the cost-selected model
├── data/                             # git-ignored; never committed
├── doc/html/                         # generated API documentation
├── jobs/                             # SLURM job scripts
├── outputs/                          # git-ignored: local run artifacts
├── results/                          # committed aggregate metrics and figures
│   ├── ablation/  cost_aware/  cv/  hpo/
│   └── figures/                      # committed plots only
├── scripts/                          # entry points and analysis tools
│   ├── create_sample_data.py         # synthetic EDF generator
│   ├── run_demo.py                   # end-to-end CPU demonstration
│   ├── demo_report.py                # demo performance + cost report
│   ├── make_splits.py                # patient-level split generation
│   ├── hpo.py                        # hyperparameter search
│   ├── seed_validate.py              # re-training across seeds
│   ├── analyze_ablation.py           # capacity ablation analysis
│   ├── measure_latency.py            # CPU inference timing
│   ├── cost_aware_select.py          # cost-aware selection objective
│   ├── compare_roc.py                # DeLong + patient-clustered bootstrap
│   ├── cross_validate.py             # 10-fold cross-validation runner
│   └── final_eval.py                 # held-out evaluation runner
├── src/eeg_cnn_lstm/
│   ├── models/
│   │   ├── model.py                  # CNN+LSTM architecture
│   │   └── train.py                  # training loop and runners
│   ├── preprocessing/preprocessing.py
│   └── utils/
│       ├── dataset.py                # dataset and dataloader factories
│       ├── metrics.py                # AUROC, partial AUC, bootstrap CI
│       ├── splits.py                 # patient-level split loaders
│       ├── stopping.py               # early stopping
│       └── search_space.py           # hyperparameter search space
└── tests/
```

---

## License and data use

Code in this repository is released for academic use. The TUH Abnormal EEG
Corpus is governed by its own data use agreement and is not redistributed
here; obtain it directly from Temple University.
