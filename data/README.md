# data/

**This folder is intentionally empty in version control.**

The project trains on the Temple University Hospital Abnormal EEG Corpus
(TUAB). That corpus cannot be redistributed here for two reasons:

1. **Data use agreement.** TUAB is released under a credentialed-access
   agreement with Temple University that prohibits redistribution. Access
   must be requested directly; see the Data section of the top-level
   `README.md`.
2. **Patient identifiers.** The artifacts derived from the corpus — segment
   arrays, manifest CSVs, split files, and prediction files — carry subject
   identifiers and original recording filenames, so they cannot be made
   public either.

Only code, configuration, and aggregate metrics are committed to this
repository.

## Populating this folder

Either obtain TUAB v3.0.1 under credentialed access and preprocess it:

```bash
python -m eeg_cnn_lstm.preprocessing.preprocessing \
  --input  <TUAB>/edf/train \
  --output data/processed
```

or generate the synthetic sample dataset, which requires no credentials and
is what the demonstration run uses:

```bash
python scripts/create_sample_data.py --n_normal 15 --n_abnormal 15
```

Either path produces:

```text
data/
├── raw/edf/{train,eval}/{normal,abnormal}/01_tcp_ar/   # EDF recordings
└── processed/
    ├── train/  eval/                                   # .npy segment arrays
    └── train_manifest.csv  eval_manifest.csv
```

Everything under `data/` except this file is git-ignored.
