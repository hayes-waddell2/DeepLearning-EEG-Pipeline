#!/usr/bin/env python3
"""
@file demo_report.py
@brief Render the demonstration run's results as one compact report.

@details

Reads what the demo wrote -- `benchmark.json` from the training run and
the latency file from `measure_latency.py` -- and prints performance
and cost side by side, which is the pairing the cost-aware selection
argument rests on.

The numbers come from synthetic recordings whose classes are separable
by construction, so the performance block is evidence that the pipeline
runs end to end, not evidence about the model. The report says so
rather than leaving it to be inferred.

Usage:
    python scripts/demo_report.py
    python scripts/demo_report.py --run-dir outputs/demo
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

BANNER = "=" * 70
RULE = "-" * 70


def read_json(path):
    """
    @brief Load a JSON file if it exists.
    @param path Path to the JSON file.
    @return Parsed object, or None when the file is absent.
    """
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def count_manifest(path):
    """
    @brief Summarize a preprocessing manifest.
    @param path Path to a manifest CSV.
    @return Tuple `(n_recordings, n_segments, n_abnormal)`, or None if
            the file is missing or lacks the expected columns.
    """
    p = Path(path)
    if not p.exists():
        return None
    rows = [r for r in p.read_text().splitlines() if r.strip()]
    if len(rows) < 2:
        return None
    header = [c.strip() for c in rows[0].split(",")]
    try:
        i_label = header.index("label")
        i_eps = header.index("n_epochs")
    except ValueError:
        return None
    n_rec = n_seg = n_abn = 0
    for row in rows[1:]:
        cells = row.split(",")
        n_rec += 1
        n_seg += int(cells[i_eps])
        n_abn += int(cells[i_label])
    return n_rec, n_seg, n_abn


def fmt(value, spec="{:.4f}", missing="n/a"):
    """
    @brief Format a value that may be absent.
    @param value The value to format.
    @param spec Format specification applied when the value is present.
    @param missing Text used when the value is None.
    @return Formatted string.
    """
    if value is None:
        return missing
    try:
        return spec.format(value)
    except (TypeError, ValueError):
        return str(value)


def pick_timing(latency, name):
    """
    @brief Pull the single-thread, batch-1 timing for one configuration.
    @param latency Parsed latency JSON, or None.
    @param name Configuration name to look for; None takes the first.
    @return Tuple `(record, timing)`, or None when unavailable.
    """
    if not latency:
        return None
    for rec in latency.get("records", []):
        if name is None or rec.get("name") == name:
            timings = rec.get("timings", {})
            for key in ("t1_b1",):
                if key in timings:
                    return rec, timings[key]
            if timings:
                return rec, list(timings.values())[0]
    return None


def main():
    """
    @brief Assemble and print the demonstration report.
    @return None. Also writes the report to a text file.
    @throws SystemExit If the training run's benchmark file is missing.
    """
    ap = argparse.ArgumentParser(
        description="Print the demo run's performance and cost."
    )
    ap.add_argument("--run-dir", default="outputs/demo")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--name", default="tiny_2")
    ap.add_argument(
        "--train-seconds",
        type=float,
        default=None,
        help="Wall-clock training time, passed in by run_demo",
    )
    ap.add_argument(
        "--prep-seconds",
        type=float,
        default=None,
        help="Wall-clock preprocessing time, passed in by run_demo",
    )
    ap.add_argument("--out", default=None, help="Also write to this file")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    bench = read_json(run_dir / "benchmark.json")
    latency = read_json(run_dir / "latency_demo.json")
    if bench is None:
        raise SystemExit(
            f"no benchmark.json in {run_dir}; run the training step first"
        )

    final = bench.get("final_eval", {}) or {}
    rec = final.get("recording_metrics", {}) or {}
    seg = final.get("segment_metrics", {}) or {}
    split = bench.get("split_info", {}) or {}
    timing = pick_timing(latency, args.name)

    lines = []

    def out(text=""):
        lines.append(text)

    out(BANNER)
    out("  EEG ABNORMALITY PIPELINE - END-TO-END DEMONSTRATION")
    out(BANNER)
    out()
    out("  SYNTHETIC DATA. The two classes are separable by")
    out("  construction, so the scores below say the pipeline ran, not")
    out("  that the model is good. Held-out results on the TUH corpus")
    out("  are in the report.")
    out()

    out(RULE)
    out("  ENVIRONMENT")
    out(RULE)
    out(f"  device                 {bench.get('device', 'n/a')}")
    out(f"  precision              {bench.get('amp_dtype', 'n/a')}")
    out(f"  machine                {platform.processor() or platform.machine()}")
    out(f"  python                 {platform.python_version()}")
    if latency:
        out(f"  torch                  {latency.get('torch', 'n/a')}")
    out("  cluster / GPU          not used")
    out()

    tr = count_manifest(Path(args.data_dir) / "train_manifest.csv")
    ev = count_manifest(Path(args.data_dir) / "eval_manifest.csv")
    out(RULE)
    out("  DATA  (raw EDF -> montage -> notch -> high-pass ->")
    out("         resample 250 Hz -> 10 s segments)")
    out(RULE)
    if tr:
        out(
            f"  train pool             {tr[0]} recordings, "
            f"{tr[1]} segments, {tr[2]} abnormal"
        )
    if ev:
        out(
            f"  held-out pool          {ev[0]} recordings, "
            f"{ev[1]} segments, {ev[2]} abnormal"
        )
    out(
        f"  split (grouped)        {split.get('train_recordings', '?')} train"
        f" / {split.get('val_recordings', '?')} validation recordings"
    )
    out(
        f"                         {split.get('train_subjects', '?')} train"
        f" / {split.get('val_subjects', '?')} validation subjects"
    )
    out("  segment shape          19 channels x 2500 samples")
    out()

    out(RULE)
    out("  MODEL  (the configuration chosen by the cost-aware rule)")
    out(RULE)
    out(f"  name                   {args.name}")
    out(f"  parameters             {bench.get('n_parameters', 0):,}")
    out(f"  selection metric       {bench.get('select_metric', 'n/a')}")
    out(f"  aggregator             {bench.get('aggregator', 'n/a')}")
    out()

    out(RULE)
    out("  PERFORMANCE  (held-out synthetic partition, recording level)")
    out(RULE)
    out(f"  recordings             {rec.get('n_recordings', 'n/a')}")
    out(f"  AUROC                  {fmt(rec.get('auc_roc'))}")
    out(f"  pAUC (TPR >= 0.90)     {fmt(rec.get('pauc_tpr0.9'))}")
    out(f"  sensitivity            {fmt(rec.get('sensitivity'))}")
    out(f"  specificity            {fmt(rec.get('specificity'))}")
    out(f"  accuracy               {fmt(rec.get('accuracy'))}")
    out(f"  segment-level AUROC    {fmt(seg.get('auc_roc'))}")
    out()

    out(RULE)
    out("  COST  (same CPU, 1 thread, batch 1)")
    out(RULE)
    if timing:
        point, t = timing
        out(f"  parameters             {point.get('n_parameters', 0):,}")
        out(
            f"  per segment            "
            f"{fmt(t.get('per_segment_ms'), '{:.2f}')} ms"
        )
        out(
            f"  per recording          "
            f"{fmt(t.get('per_recording_s'), '{:.3f}')} s  (median of "
            f"{latency.get('repeats', '?')})"
        )
        out(
            f"                         "
            f"{fmt(t.get('per_recording_mean_s'), '{:.3f}')} +/- "
            f"{fmt(t.get('per_recording_sd_s'), '{:.3f}')} s  (mean)"
        )
        out(
            f"  segments per recording {latency.get('segments_per_recording', '?')}"
            "  (20 min recording)"
        )
    else:
        out("  no latency file; run scripts/measure_latency.py")
    if args.train_seconds:
        out(f"  training wall clock    {args.train_seconds:.1f} s")
    out()

    # What the measured rates imply for a recording of realistic length.
    # The demo's recordings are 65 seconds; the corpus averages 274
    # segments, so the useful question is not how long the demo took but
    # how long one real recording would take at the rates just measured.
    if timing and args.prep_seconds and tr and ev:
        _, t = timing
        n_seg_total = tr[1] + ev[1]
        prep_rate = n_seg_total / args.prep_seconds
        seg_ms = t.get("per_segment_ms")
        n_seg_rec = (latency or {}).get("segments_per_recording", 274)
        if seg_ms and prep_rate > 0:
            infer_rate = 1000.0 / seg_ms
            prep_s = n_seg_rec / prep_rate
            infer_s = n_seg_rec * seg_ms / 1000.0
            total_s = prep_s + infer_s
            out(RULE)
            out("  PROJECTED THROUGHPUT  (one real 20-minute recording)")
            out(RULE)
            out(
                f"  preprocessing rate     {prep_rate:,.0f} segments/s"
                "   (measured here)"
            )
            out(
                f"  inference rate         {infer_rate:,.0f} segments/s"
                "   (1 thread, batch 1)"
            )
            out(
                f"  corpus average         {n_seg_rec} segments per"
                " recording"
            )
            out()
            out(f"  -> preprocess          {prep_s:5.1f} s")
            out(f"  -> score               {infer_s:5.1f} s")
            out(f"  -> end to end          {total_s:5.1f} s per recording")
            out()
            out(
                f"  50 recordings          {50 * total_s / 60:5.1f} min"
                "   (a clinic day, one core)"
            )
            out(
                f"  276 recordings         {276 * total_s / 60:5.1f} min"
                "   (the held-out partition)"
            )
            out()
            out("  Projected from 65-second synthetic recordings, so the")
            out("  preprocessing figure is conservative: per-file overhead")
            out("  amortizes better over a longer recording. One core; a")
            out("  real deployment would use more.")
            out()

    out(BANNER)
    out("  Every stage above ran on this machine, from raw EDF files to")
    out("  recording-level predictions, from one script.")
    out(BANNER)

    text = "\n".join(lines)
    print(text)
    out_path = args.out or (run_dir / "demo_report.txt")
    Path(out_path).write_text(text + "\n")


if __name__ == "__main__":
    main()
