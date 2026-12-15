#!/usr/bin/env python3
"""
@file run_demo.py
@brief Run the whole pipeline on synthetic data, on this machine's CPU.

@details

Six stages, one command, no cluster and no TUH corpus:

    1. generate synthetic EDF recordings in TUH directory layout
    2. preprocess the training split
    3. preprocess the held-out split
    4. train tiny_2 and score the held-out split
    5. measure inference cost on this CPU
    6. print performance and cost together

This is the cross-platform entry point, so it works the same from
PowerShell and from a shell; `scripts/run_demo.sh` just calls it.

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --normal 15 --abnormal 15
    python scripts/run_demo.py --keep-data     # skip regeneration
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RULE = "=" * 70


def banner(step, total, title):
    """
    @brief Print a stage header.
    @param step Index of the stage being started.
    @param total Total number of stages.
    @param title Short description of the stage.
    """
    print()
    print(RULE)
    print(f"  {step}/{total}  {title}")
    print(RULE, flush=True)


def run(cmd, quiet=False):
    """
    @brief Run one stage as a subprocess in the repository root.
    @param cmd Command vector to execute.
    @param quiet If true, capture output and print it only on failure.
    @return Wall-clock seconds the command took.
    @throws SystemExit If the command returns a non-zero status.
    """
    t0 = time.monotonic()
    if quiet:
        res = subprocess.run(
            cmd, cwd=REPO, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )
        if res.returncode != 0:
            print(res.stdout)
    else:
        res = subprocess.run(cmd, cwd=REPO)
    if res.returncode != 0:
        raise SystemExit(
            f"\nstage failed ({res.returncode}): {' '.join(cmd)}"
        )
    return time.monotonic() - t0


def main():
    """
    @brief Run the six demonstration stages in order and report timings.
    @return None. Writes run artifacts under the chosen run directory.
    """
    ap = argparse.ArgumentParser(
        description="End-to-end pipeline demonstration on synthetic data."
    )
    ap.add_argument("--normal", type=int, default=15)
    ap.add_argument("--abnormal", type=int, default=15)
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--points", default="configs/final_tiny2.json")
    ap.add_argument("--run-dir", default="outputs/demo")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument(
        "--keep-data",
        action="store_true",
        help="reuse data/ instead of regenerating it",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="show the preprocessing log instead of a summary",
    )
    args = ap.parse_args()

    py = [sys.executable]
    total = 6
    times = {}
    t_start = time.monotonic()

    banner(1, total, "Generate synthetic EDF recordings")
    if args.keep_data:
        print("  --keep-data: reusing the existing data/ directory")
        times["generate"] = 0.0
    else:
        for d in ("data/raw/edf", "data/processed", args.run_dir):
            shutil.rmtree(REPO / d, ignore_errors=True)
        times["generate"] = run(
            py + [
                "scripts/create_sample_data.py",
                "--n_normal", str(args.normal),
                "--n_abnormal", str(args.abnormal),
            ],
            quiet=not args.verbose,
        )
        n = (args.normal + args.abnormal) * 2
        print(f"  wrote {n} synthetic recordings in TUH layout")
    print(f"  [{times['generate']:.1f} s]")

    prep = py + ["-m", "eeg_cnn_lstm.preprocessing.preprocessing"]
    banner(2, total, "Preprocess the training split")
    if args.keep_data:
        print("  --keep-data: skipped")
        times["prep_train"] = 0.0
    else:
        times["prep_train"] = run(
            prep + [
                "--input", "data/raw/edf/train",
                "--output", "data/processed",
            ],
            quiet=not args.verbose,
        )
        print("  montage, notch, high-pass, resample, segment")
    print(f"  [{times['prep_train']:.1f} s]")

    banner(3, total, "Preprocess the held-out split")
    if args.keep_data:
        print("  --keep-data: skipped")
        times["prep_eval"] = 0.0
    else:
        times["prep_eval"] = run(
            prep + [
                "--input", "data/raw/edf/eval",
                "--output", "data/processed",
            ],
            quiet=not args.verbose,
        )
        print("  same steps, held-out recordings")
    print(f"  [{times['prep_eval']:.1f} s]")

    banner(4, total, "Train tiny_2 and score the held-out split")
    times["train"] = run(
        py + ["-m", "eeg_cnn_lstm.models.train", "--config", args.config]
    )
    print(f"  [{times['train']:.1f} s]")

    banner(5, total, "Measure inference cost on this CPU")
    times["latency"] = run(
        py + [
            "scripts/measure_latency.py",
            "--points", args.points,
            "--threads", "1",
            "--batch", "1",
            "--repeats", str(args.repeats),
            "--out", f"{args.run_dir}/latency_demo.json",
        ]
    )
    print(f"  [{times['latency']:.1f} s]")

    banner(6, total, "Results")
    run(
        py + [
            "scripts/demo_report.py",
            "--run-dir", args.run_dir,
            "--train-seconds", f"{times['train']:.1f}",
            "--prep-seconds",
            f"{times['prep_train'] + times['prep_eval']:.2f}",
        ]
    )

    elapsed = time.monotonic() - t_start
    print()
    print(f"  Whole pipeline: {elapsed:.1f} s on CPU.")
    print(f"  Report written to {args.run_dir}/demo_report.txt")
    print()


if __name__ == "__main__":
    main()
