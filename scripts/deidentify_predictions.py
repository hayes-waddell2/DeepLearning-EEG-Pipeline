#!/usr/bin/env python3
"""
@file deidentify_predictions.py
@brief Write de-identified copies of prediction files, then report what is
       safe to delete.

@details
The TUAB data use agreement requires the data to be deleted once the project
is finished. Model outputs are not the data, but the trainer writes them
alongside two identifying columns: `rec_subject_id`, which carries the
corpus's own patient identifiers, and `rec_filename`, whose TUH naming
encodes subject, session and token.

This script writes a copy of each prediction file with:

  * `rec_filename` dropped entirely,
  * `rec_subject_id` replaced by opaque labels assigned in order of first
    appearance (`p0000`, `p0001`, ...), with no mapping retained,
  * every model output kept byte-for-byte.

The pseudonyms matter. Simply deleting the subject column would make the
patient-clustered bootstrap impossible to recompute, because the clustering
needs to know which recordings came from one patient even though it never
needs to know which patient. Labels assigned by first appearance preserve
that grouping, are not reversible without the corpus, and stay consistent
across files whose rows are in the same manifest order, so paired
comparisons between two models still line up.

The key is left named `rec_subject_id` so that `compare_roc.py` and
`final_eval.py` read these files unchanged. A `deidentified` marker is
written into each file so the values are never mistaken for real
identifiers.

Nothing is deleted here. The script finishes by listing the paths that still
hold identifiers, for a separate and deliberate removal step.

Usage:

    R=/shared/rc/eeg-cnn-lstm/runs
    python scripts/deidentify_predictions.py --root $R --dry-run
    python scripts/deidentify_predictions.py --root $R \
        --out-dir /shared/rc/eeg-cnn-lstm/preserved
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

## @brief Keys that identify a patient or recording and must not be kept.
IDENTIFYING = ("rec_subject_id", "rec_filename")

## @brief Keys copied through unchanged when present.
KEEP = (
    "logits",
    "labels",
    "rec_idx",
    "rec_label",
    "rec_n_epochs",
)


def pseudonymize(subjects):
    """
    @brief Replace subject identifiers with opaque labels.

    @details
    Labels are assigned in order of first appearance, so the grouping
    structure survives and two files listing the same recordings in the
    same order receive the same labels. No mapping is returned or stored.

    @param subjects Array of subject identifiers, one per recording.
    @return Array of labels such as `p0000`, same shape and order.
    """
    seen: dict[str, str] = {}
    out = []
    for s in subjects:
        key = s.decode() if isinstance(s, bytes) else str(s)
        if key not in seen:
            seen[key] = f"p{len(seen):04d}"
        out.append(seen[key])
    return np.array(out, dtype="U8")


def summarize(path, arrays):
    """
    @brief Record counts and a checksum of the model outputs.

    @details
    The checksum is over the logits alone, so the de-identified copy can be
    shown to carry the same model output as the original without either
    file being present at the same time.

    @param path Source file.
    @param arrays Loaded arrays.
    @return Dict of provenance fields.
    """
    logits = np.asarray(arrays["logits"], dtype=np.float64).ravel()
    digest = hashlib.sha256(logits.tobytes()).hexdigest()[:16]
    rec_label = np.asarray(arrays["rec_label"]).ravel()
    return {
        "source": str(path),
        "n_segments": int(logits.size),
        "n_recordings": int(rec_label.size),
        "n_abnormal": int(rec_label.sum()),
        "logits_sha256_16": digest,
    }


def convert(src, dst, dry_run=False):
    """
    @brief Write one de-identified copy.

    @param src Source `predictions_*.npz`.
    @param dst Destination path.
    @param dry_run If true, report without writing.
    @return Provenance dict for the converted file.
    @throws KeyError If the file lacks the expected arrays.
    """
    with np.load(src, allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}

    missing = [k for k in ("logits", "rec_label") if k not in arrays]
    if missing:
        raise KeyError(f"{src}: missing {missing}")

    info = summarize(src, arrays)
    info["dropped"] = [k for k in IDENTIFYING if k in arrays]

    out = {k: arrays[k] for k in KEEP if k in arrays}
    if "rec_subject_id" in arrays:
        out["rec_subject_id"] = pseudonymize(arrays["rec_subject_id"])
        info["n_patients"] = int(np.unique(out["rec_subject_id"]).size)
    out["deidentified"] = np.array([True])

    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **out)
        info["written"] = str(dst)
    return info


def verify(original, deid):
    """
    @brief Confirm the copy carries identical model output.

    @param original Source file.
    @param deid De-identified copy.
    @return True when logits, labels and grouping sizes all agree.
    """
    with np.load(original, allow_pickle=False) as a, \
            np.load(deid, allow_pickle=False) as b:
        if not np.array_equal(a["logits"], b["logits"]):
            return False
        if not np.array_equal(a["rec_label"], b["rec_label"]):
            return False
        if "rec_subject_id" in a.files:
            na = np.unique(a["rec_subject_id"]).size
            nb = np.unique(b["rec_subject_id"]).size
            if na != nb:
                return False
    return True


def main():
    ap = argparse.ArgumentParser(
        description="De-identify prediction files before deleting the corpus."
    )
    ap.add_argument(
        "--root",
        required=True,
        help="Directory to search for predictions_*.npz",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Where to write copies; defaults to <root>/../preserved",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="List what would be converted and exit",
    )
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root.parent / "preserved"
    sources = sorted(root.rglob("predictions_*.npz"))
    if not sources:
        raise SystemExit(f"no predictions_*.npz under {root}")

    print(f"{len(sources)} prediction file(s) under {root}")
    if args.dry_run:
        print(f"would write copies under {out_dir}\n")

    records = []
    failures = []
    for src in sources:
        rel = src.relative_to(root)
        dst = out_dir / rel
        info = convert(src, dst, dry_run=args.dry_run)
        if not args.dry_run and not verify(src, dst):
            failures.append(str(src))
            info["verified"] = False
        else:
            info["verified"] = not args.dry_run
        records.append(info)
        pat = info.get("n_patients", "?")
        print(
            f"  {rel}  {info['n_recordings']} recordings, {pat} patients, "
            f"dropped {', '.join(info['dropped']) or 'nothing'}"
        )

    if failures:
        raise SystemExit(
            "verification FAILED for:\n  " + "\n  ".join(failures)
        )

    if not args.dry_run:
        manifest = out_dir / "deidentification_manifest.json"
        manifest.write_text(json.dumps(records, indent=2) + "\n")
        print(f"\nwrote {len(records)} copies under {out_dir}")
        print(f"provenance: {manifest}")
        print(
            "\nEvery copy verified: model outputs identical, identifiers "
            "removed."
        )

    print("\nStill holding identifiers, for the separate deletion step:")
    for src in sources:
        print(f"  {src}")


if __name__ == "__main__":
    main()
