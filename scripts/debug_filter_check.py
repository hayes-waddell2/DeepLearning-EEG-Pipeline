"""
@file debug_filter_check.py
@brief Visual check that the notch and high-pass filters do what they claim.

@details
Preprocessing is the one stage whose correctness cannot be confirmed from
a metric: a filter that is configured but silently not applied produces a
pipeline that still runs and still trains. This script plots the power
spectral density of a single recording before and after `filter_raw` so
the 60 Hz line-noise peak and the low-frequency drift can be seen to
disappear.

It is a manual diagnostic, not part of any automated run. Set `EDF_PATH`
to one recording in the local corpus before running; the corpus itself is
not distributed with this repository (see the Data Access section of
README.md).

Usage:

    python scripts/debug_filter_check.py

Writes `psd_before.png` and `psd_after.png` in the working directory.
"""

import matplotlib
import matplotlib.pyplot as plt
from eeg_cnn_lstm.preprocessing.preprocessing import load_edf, filter_raw

matplotlib.use("Agg")  # non-interactive backend for headless server

## @brief Recording to inspect. Set this to a local .edf before running.
EDF_PATH = "path/to/one/file.edf"

raw = load_edf(EDF_PATH)

fig_before, ax_before = plt.subplots()
raw.compute_psd(fmax=80).plot(axes=ax_before, show=False)
ax_before.set_title("PSD — Before filtering")
fig_before.savefig("psd_before.png", dpi=150)

filter_raw(raw)

fig_after, ax_after = plt.subplots()
raw.compute_psd(fmax=80).plot(axes=ax_after, show=False)
ax_after.set_title("PSD — After filtering")
fig_after.savefig("psd_after.png", dpi=150)

print("Saved psd_before.png and psd_after.png")
