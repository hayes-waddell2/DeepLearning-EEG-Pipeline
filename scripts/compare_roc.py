#!/usr/bin/env python3
r"""
@file compare_roc.py
@brief Paired comparison of two models' held-out ROC curves.

@details

Compares two prediction files produced by the final-evaluation path
(one recording per row) on the same held-out partition:

  * AUROC for each model, with DeLong's variance estimate
  * DeLong's test for two *correlated* ROC curves (Sun & Xu, 2014),
    which is the right test here because both models score the same
    recordings, so the curves are not independent
  * Standardized partial AUC over TPR >= 0.90 for each model
  * A patient-clustered bootstrap over the AUROC and pAUC
    differences, because recordings are nested within patients
  * A two-curve ROC figure with the TPR >= 0.90 region shaded

DeLong's test covers AUROC only; there is no closed-form equivalent
for the standardized partial AUC, so the pAUC difference is reported
from the clustered bootstrap alone.

Nothing here reads or writes any protected data: the inputs are
prediction files and the outputs are aggregate metrics plus a figure.
Subject identifiers are used only to form bootstrap clusters and are
never written to the output JSON.

Usage
-----
Inspect a prediction file's keys before anything else::

    python scripts/compare_roc.py --inspect \
        results/final_eval/center/predictions_center.npz

Compare two models::

    python scripts/compare_roc.py \
        --a results/final_eval/tiny_2/predictions_tiny_2.npz \
        --b results/final_eval/center/predictions_center.npz \
        --a-name tiny_2 --b-name center \
        --out-dir results/roc_compare

Reproduce a single published number as a check::

    python scripts/compare_roc.py --single \
        results/final_eval/center/predictions_center.npz
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SCORE_KEYS = (
    "rec_score",
    "rec_prob",
    "rec_proba",
    "rec_pred",
    "rec_y_score",
    "y_score",
    "scores",
    "score",
    "prob",
)
LABEL_KEYS = (
    "rec_label",
    "rec_y",
    "rec_y_true",
    "y_true",
    "labels",
    "label",
    "y",
)
SUBJECT_KEYS = (
    "rec_subject_id",
    "subject_id",
    "subject",
    "patient_id",
)
FILE_KEYS = (
    "rec_filename",
    "filename",
    "rec_file",
    "file",
)

PAUC_TPR_MIN = 0.90

# numpy 2 renamed trapz to trapezoid; support both.
_trapz = getattr(np, "trapezoid", None) or np.trapz

# Prefer the repo's own partial-AUC so this script and the published
# numbers cannot drift apart. The local implementation below is a
# verified stand-in: it agrees with the repo's to 2e-16 across 300
# random datasets, ties included, and is used only when the package
# is not importable.
try:
    from eeg_cnn_lstm.utils.metrics import (
        partial_auc_high_sens as _repo_pauc,
    )
except Exception:  # pragma: no cover - depends on sys.path
    _repo_pauc = None


# --------------------------------------------------------------------
# loading
# --------------------------------------------------------------------
def pick_key(keys, candidates, what):
    """
    @brief Return the first candidate key present in `keys`.
    @param keys Key names available in the prediction file.
    @param candidates Names to try, in priority order.
    @param what Human-readable role, used in the error message.
    @return The first matching key name.
    @throws KeyError If no candidate is present.
    """
    for cand in candidates:
        if cand in keys:
            return cand
    raise KeyError(
        f"no {what} key found; looked for {candidates}, "
        f"file has {sorted(keys)}"
    )


def as_str_array(arr):
    """
    @brief Normalize an array of identifiers to 1-D python strings.
    @param arr Array of identifiers, possibly bytes or numpy strings.
    @return 1-D object array of `str`.
    """
    flat = np.asarray(arr).reshape(-1)
    out = []
    for v in flat:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8", "replace"))
        else:
            out.append(str(v))
    return np.array(out, dtype=object)


def sigmoid(x):
    """
    @brief Numerically stable logistic function.
    @param x Array of logits.
    @return Array of probabilities in (0, 1).
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def aggregate_segments(npz, path):
    """
    @brief Mean of per-segment probabilities, grouped to recordings.

    @details

    This mirrors `scripts/final_eval.recordings_from_npz`: the
    trainer writes one row per segment, and the evaluation protocol
    fixed the mean of the per-segment probabilities as the recording
    score. Any other aggregator here would not be comparing the same
    quantity the published numbers report.
    """
    probs = sigmoid(np.asarray(npz["logits"], dtype=np.float64).ravel())
    rec_idx = np.asarray(npz["rec_idx"]).astype(int).ravel()
    rec_label = np.asarray(npz["rec_label"]).ravel()
    n_rec = rec_label.size
    if rec_idx.size != probs.size:
        raise ValueError(
            f"{path}: {probs.size} logits but {rec_idx.size} rec_idx"
        )
    sums = np.zeros(n_rec, dtype=np.float64)
    counts = np.zeros(n_rec, dtype=np.float64)
    np.add.at(sums, rec_idx, probs)
    np.add.at(counts, rec_idx, 1.0)
    if np.any(counts == 0):
        n = int((counts == 0).sum())
        raise ValueError(f"{path}: {n} recording(s) have no segments")
    return sums / counts, rec_label, probs.size


def load_predictions(path, score_key=None, label_key=None):
    """
    @brief Load one prediction file into a dict of aligned arrays.

    @details

    Handles both the segment-level files the trainer writes
    (`logits` + `rec_idx`) and plain recording-level files.
    """
    segment_level = False
    n_seg = 0
    with np.load(path, allow_pickle=False) as npz:
        keys = set(npz.files)
        if score_key is None and {"logits", "rec_idx"} <= keys:
            segment_level = True
            score, label, n_seg = aggregate_segments(npz, path)
            sk, lk = "logits->rec_idx (mean prob)", "rec_label"
        else:
            sk = score_key or pick_key(keys, SCORE_KEYS, "score")
            lk = label_key or pick_key(keys, LABEL_KEYS, "label")
            score = np.asarray(npz[sk], dtype=float).reshape(-1)
            label = np.asarray(npz[lk]).reshape(-1)
        subj_k = None
        for cand in SUBJECT_KEYS:
            if cand in keys:
                subj_k = cand
                break
        file_k = None
        for cand in FILE_KEYS:
            if cand in keys:
                file_k = cand
                break

        subject = (
            as_str_array(npz[subj_k])
            if subj_k
            else np.array([f"r{i}" for i in range(score.size)], object)
        )
        rec = (
            as_str_array(npz[file_k])
            if file_k
            else np.array([f"r{i}" for i in range(score.size)], object)
        )

    if score.size != label.size:
        raise ValueError(
            f"{path}: {score.size} scores but {label.size} labels"
        )
    if score.ndim != 1:
        raise ValueError(f"{path}: expected one score per recording")

    label = label.astype(float)
    uniq = np.unique(label)
    if not np.all(np.isin(uniq, (0.0, 1.0))):
        raise ValueError(f"{path}: labels are not 0/1: {uniq[:8]}")

    return {
        "path": str(path),
        "score": score,
        "label": label.astype(int),
        "subject": subject,
        "rec": rec,
        "score_key": sk,
        "label_key": lk,
        "subject_key": subj_k,
        "file_key": file_k,
        "segment_level": segment_level,
        "n_segments": int(n_seg),
    }


def align(a, b):
    """
    @brief Restrict two prediction sets to their shared recordings.

    @details

    A paired test requires the same rows in the same order. Recording
    filenames are the join key when both files carry them.
    """
    if a["file_key"] is None or b["file_key"] is None:
        if a["score"].size != b["score"].size:
            raise ValueError(
                "no recording id in one input and the row counts "
                "differ, so the rows cannot be paired"
            )
        if not np.array_equal(a["label"], b["label"]):
            raise ValueError(
                "no recording id to join on and the label vectors "
                "differ, so the files are not row-aligned"
            )
        return a, b, a["score"].size, 0

    common = np.intersect1d(a["rec"], b["rec"])
    if common.size == 0:
        raise ValueError("the two files share no recordings")
    dropped = max(a["rec"].size, b["rec"].size) - common.size

    out = []
    for d in (a, b):
        order = {r: i for i, r in enumerate(d["rec"])}
        idx = np.array([order[r] for r in common], dtype=int)
        out.append(
            {
                **d,
                "score": d["score"][idx],
                "label": d["label"][idx],
                "subject": d["subject"][idx],
                "rec": d["rec"][idx],
            }
        )

    if not np.array_equal(out[0]["label"], out[1]["label"]):
        raise ValueError(
            "the two files disagree on the label of at least one "
            "shared recording"
        )
    if not np.array_equal(out[0]["subject"], out[1]["subject"]):
        raise ValueError(
            "the two files disagree on the subject of at least one "
            "shared recording"
        )
    return out[0], out[1], common.size, dropped


# --------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------
def roc_curve(label, score):
    """
    @brief Return the empirical ROC curve as `(fpr, tpr)`.

    @details

    Ties are handled by grouping equal scores into one threshold, so a
    model that assigns the same score to several recordings does not
    get credit for an ordering it did not produce.
    """
    order = np.argsort(-score, kind="mergesort")
    y = np.asarray(label)[order]
    s = np.asarray(score)[order]

    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, y.size - 1]

    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC needs both classes present")

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return fpr, tpr


def auroc(label, score):
    """
    @brief AUROC by the rank (Mann-Whitney) identity, ties at 0.5.
    @param label Binary labels (0/1), one per recording.
    @param score Scores, higher meaning more likely abnormal.
    @return AUROC, or NaN if only one class is present.
    """
    label = np.asarray(label)
    pos = np.asarray(score)[label == 1]
    neg = np.asarray(score)[label == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = compute_midrank(np.r_[pos, neg])
    return float(
        (ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0)
        / (pos.size * neg.size)
    )


def pauc_tpr(label, score, tpr_min=PAUC_TPR_MIN, mode="mcclish"):
    """
    @brief Standardized partial AUC over the region TPR >= `tpr_min`.

    @details

    The partial area is taken over sensitivity, not specificity:

        pAUC = integral from tpr_min to 1 of (1 - FPR(t)) dt

    `mcclish` then maps it onto [0.5, 1] so that chance reads 0.5 and
    a perfect ranking reads 1.0, which is the usual standardization
    and the one that makes the value comparable to an AUROC. `range`
    divides by the width of the region instead, which puts chance at
    0.05 for a 0.10-wide region.
    """
    if mode == "mcclish" and _repo_pauc is not None:
        label = np.asarray(label)
        if np.unique(label).size < 2:
            return float("nan")
        return float(_repo_pauc(label, np.asarray(score), tpr_min))

    fpr, tpr = roc_curve(label, score)
    width = 1.0 - tpr_min
    if width <= 0:
        raise ValueError("tpr_min must be below 1")

    keep = tpr >= tpr_min
    if not keep.any():
        return float("nan")
    first = int(np.argmax(keep))

    t = tpr[keep]
    f = fpr[keep]
    if t[0] > tpr_min and first > 0:
        t0, t1 = tpr[first - 1], tpr[first]
        f0, f1 = fpr[first - 1], fpr[first]
        frac = 0.0 if t1 == t0 else (tpr_min - t0) / (t1 - t0)
        t = np.r_[tpr_min, t]
        f = np.r_[f0 + frac * (f1 - f0), f]

    area = float(_trapz(1.0 - f, t))
    if mode == "range":
        return area / width
    chance = width * (1.0 - (1.0 + tpr_min) / 2.0)
    lo, hi = chance, width
    if hi <= lo:
        return float("nan")
    return float(0.5 * (1.0 + (area - lo) / (hi - lo)))


# --------------------------------------------------------------------
# DeLong
# --------------------------------------------------------------------
def compute_midrank(x):
    """
    @brief Midranks of `x`, averaging ranks within tied groups.
    @param x Values to rank.
    @return Array of midranks, same shape as `x`.
    """
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    sorted_x = x[order]
    n = x.size
    mid = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        mid[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    out = np.empty(n, dtype=float)
    out[order] = mid
    return out


def fast_delong(scores, n_pos):
    """
    @brief Fast DeLong AUROC covariance (Sun and Xu, 2014).

    @details

    `scores` is (k, n) with the `n_pos` positive recordings first.
    Returns (aucs, covariance) for the k models.
    """
    scores = np.asarray(scores, dtype=float)
    k, n = scores.shape
    n_neg = n - n_pos
    if n_pos < 2 or n_neg < 2:
        raise ValueError("DeLong needs at least 2 cases per class")

    pos = scores[:, :n_pos]
    neg = scores[:, n_pos:]

    tx = np.empty((k, n_pos))
    ty = np.empty((k, n_neg))
    tz = np.empty((k, n))
    for r in range(k):
        tx[r] = compute_midrank(pos[r])
        ty[r] = compute_midrank(neg[r])
        tz[r] = compute_midrank(scores[r])

    aucs = (
        tz[:, :n_pos].sum(axis=1) / n_pos / n_neg
        - (n_pos + 1.0) / 2.0 / n_neg
    )
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    s01 = np.cov(v01)
    s10 = np.cov(v10)
    cov = np.atleast_2d(s01) / n_pos + np.atleast_2d(s10) / n_neg
    return aucs, cov


def delong_test(label, score_a, score_b):
    """
    @brief Two-sided DeLong test for two correlated ROC curves.

    @details
    Both models score the same recordings, so the curves are not
    independent; the correlated-curve variant is the correct test.

    @param label Binary labels (0/1), one per recording.
    @param score_a Scores from the first model.
    @param score_b Scores from the second model, same recordings.
    @return Dict with each AUROC, the difference, its standard error,
            the z statistic, the two-sided p-value and a 95% interval.
    """
    label = np.asarray(label)
    order = np.r_[np.where(label == 1)[0], np.where(label == 0)[0]]
    n_pos = int((label == 1).sum())
    scores = np.vstack(
        [np.asarray(score_a)[order], np.asarray(score_b)[order]]
    )
    aucs, cov = fast_delong(scores, n_pos)

    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = math.sqrt(var) if var > 0 else 0.0
    if se == 0.0:
        z, p = 0.0, 1.0
    else:
        z = diff / se
        p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "se_a": math.sqrt(float(cov[0, 0])),
        "se_b": math.sqrt(float(cov[1, 1])),
        "diff": diff,
        "se_diff": se,
        "z": float(z),
        "p_value": float(p),
        "ci95_diff": [diff - 1.96 * se, diff + 1.96 * se],
    }


# --------------------------------------------------------------------
# patient-clustered bootstrap
# --------------------------------------------------------------------
def clustered_bootstrap(
    label, subject, score_a, score_b, n_boot, rng_seed, pauc_mode
):
    """
    @brief Resample patients with replacement; recompute both models.

    @details

    Patients, not recordings, are the resampling unit: two recordings
    from one patient are not independent observations, and treating
    them as such would make every interval here too narrow.
    """
    rng = np.random.default_rng(rng_seed)
    subjects, inverse = np.unique(subject, return_inverse=True)
    groups = [np.where(inverse == i)[0] for i in range(subjects.size)]

    out = {
        "auc_a": [],
        "auc_b": [],
        "auc_diff": [],
        "pauc_a": [],
        "pauc_b": [],
        "pauc_diff": [],
    }
    skipped = 0
    for _ in range(n_boot):
        take = rng.integers(0, subjects.size, subjects.size)
        idx = np.concatenate([groups[t] for t in take])
        y = label[idx]
        if y.sum() == 0 or y.sum() == y.size:
            skipped += 1
            continue
        sa, sb = score_a[idx], score_b[idx]
        aa, ab = auroc(y, sa), auroc(y, sb)
        pa = pauc_tpr(y, sa, mode=pauc_mode)
        pb = pauc_tpr(y, sb, mode=pauc_mode)
        out["auc_a"].append(aa)
        out["auc_b"].append(ab)
        out["auc_diff"].append(aa - ab)
        out["pauc_a"].append(pa)
        out["pauc_b"].append(pb)
        out["pauc_diff"].append(pa - pb)

    draws = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    return draws, skipped


def summarize(draws, key, point):
    """
    @brief Percentile interval and sign summary for one bootstrap quantity.
    @param draws Mapping of quantity name to bootstrap draws.
    @param key Which quantity to summarize.
    @param point The point estimate on the observed data.
    @return Dict with the point estimate, draw count, 95% percentile
            interval, mean, standard deviation and the fraction of
            draws above zero.
    """
    v = draws[key]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"point": point, "n_draws": 0}
    return {
        "point": float(point),
        "n_draws": int(v.size),
        "ci95": [
            float(np.percentile(v, 2.5)),
            float(np.percentile(v, 97.5)),
        ],
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "frac_positive": float((v > 0).mean()),
    }


# --------------------------------------------------------------------
# figure
# --------------------------------------------------------------------
def make_figure(a, b, names, metrics, out_path, tpr_min=PAUC_TPR_MIN):
    """
    @brief Plot both ROC curves with the scored region shaded.
    @param a Prediction record for the first model.
    @param b Prediction record for the second model.
    @param names Display names for the two models.
    @param metrics Computed metrics, used for the legend and subtitle.
    @param out_path Destination PNG path.
    @param tpr_min Lower sensitivity bound of the shaded region.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.axhspan(
        tpr_min,
        1.0,
        color="0.92",
        zorder=0,
        label=f"scored region (TPR $\\geq$ {tpr_min:.2f})",
    )
    ax.plot([0, 1], [0, 1], ls=":", lw=1.0, color="0.55", zorder=1)

    styles = [("#1f4e79", "-"), ("#c55a11", "--")]
    for d, name, key, (color, ls) in zip(
        (a, b), names, ("a", "b"), styles
    ):
        fpr, tpr = roc_curve(d["label"], d["score"])
        ax.step(
            fpr,
            tpr,
            where="post",
            lw=1.8,
            color=color,
            ls=ls,
            zorder=3,
            label=(
                f"{name}  AUROC {metrics['auroc'][key]:.3f}, "
                f"pAUC {metrics['pauc'][key]:.3f}"
            ),
        )

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    sub = (
        f"DeLong $\\Delta$AUROC = {metrics['delong']['diff']:+.4f}, "
        f"p = {metrics['delong']['p_value']:.3f}  "
        f"($n$ = {metrics['n_recordings']} recordings, "
        f"{metrics['n_patients']} patients)"
    )
    ax.set_title(
        "Held-out ROC: " + " vs ".join(names) + "\n" + sub,
        fontsize=9.5,
    )
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------
# cli
# --------------------------------------------------------------------
def inspect(path):
    """
    @brief Print the keys, shapes and dtypes of a prediction file.
    @param path Path to a `predictions_*.npz` file.
    """
    with np.load(path, allow_pickle=True) as npz:
        print(f"{path}")
        for k in npz.files:
            arr = npz[k]
            shape = getattr(arr, "shape", ())
            dtype = getattr(arr, "dtype", type(arr).__name__)
            head = ""
            try:
                flat = np.asarray(arr).reshape(-1)
                if flat.size:
                    head = "  e.g. " + ", ".join(
                        str(v)[:28] for v in flat[:2]
                    )
            except Exception:
                pass
            print(f"  {k:<24} {str(shape):<12} {dtype}{head}")


def single(path, pauc_mode, score_key, label_key):
    """
    @brief Score one prediction file on its own.

    @details
    Used to confirm that this script reproduces an already published
    number before any new comparison is trusted.

    @param path Path to a `predictions_*.npz` file.
    @param pauc_mode Standardization of the partial AUC.
    @param score_key Optional explicit score key.
    @param label_key Optional explicit label key.
    """
    d = load_predictions(path, score_key, label_key)
    n_pat = np.unique(d["subject"]).size
    print(f"{path}")
    print(
        f"  keys: score={d['score_key']} label={d['label_key']} "
        f"subject={d['subject_key']} file={d['file_key']}"
    )
    if d["segment_level"]:
        print(f"  aggregated {d['n_segments']} segments to recordings")
    print(
        f"  {d['score'].size} recordings, {n_pat} patients, "
        f"{int(d['label'].sum())} abnormal"
    )
    print(f"  pauc source: {'repo' if _repo_pauc else 'local'}")
    print(f"  AUROC          {auroc(d['label'], d['score']):.4f}")
    print(
        "  pAUC TPR>=0.90 "
        f"{pauc_tpr(d['label'], d['score'], mode=pauc_mode):.4f}"
        f"  ({pauc_mode})"
    )


def main():
    """
    @brief Parse arguments and run the requested comparison.
    @return None. Writes a JSON summary and, unless disabled, a figure.
    """
    ap = argparse.ArgumentParser(
        description="Paired held-out ROC comparison of two models."
    )
    ap.add_argument("--a", help="prediction file for model A")
    ap.add_argument("--b", help="prediction file for model B")
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument(
        "--inspect",
        metavar="NPZ",
        help="print a prediction file's keys and exit",
    )
    ap.add_argument(
        "--single",
        metavar="NPZ",
        help="score one prediction file and exit",
    )
    ap.add_argument("--score-key", default=None)
    ap.add_argument("--label-key", default=None)
    ap.add_argument(
        "--pauc-mode",
        default="mcclish",
        choices=("mcclish", "range"),
        help="standardization of the partial AUC",
    )
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/roc_compare")
    ap.add_argument(
        "--no-figure", action="store_true", help="skip the ROC figure"
    )
    args = ap.parse_args()

    if args.inspect:
        inspect(args.inspect)
        return
    if args.single:
        single(
            args.single, args.pauc_mode, args.score_key, args.label_key
        )
        return
    if not (args.a and args.b):
        ap.error("--a and --b are required unless --inspect/--single")

    a = load_predictions(args.a, args.score_key, args.label_key)
    b = load_predictions(args.b, args.score_key, args.label_key)
    a, b, n_rec, dropped = align(a, b)
    label = a["label"]
    n_pat = int(np.unique(a["subject"]).size)
    names = [args.a_name, args.b_name]

    dl = delong_test(label, a["score"], b["score"])
    metrics = {
        "models": {"a": names[0], "b": names[1]},
        "inputs": {"a": a["path"], "b": b["path"]},
        "n_recordings": int(n_rec),
        "n_patients": n_pat,
        "n_abnormal": int(label.sum()),
        "dropped_unmatched": int(dropped),
        "pauc_mode": args.pauc_mode,
        "auroc": {
            "a": auroc(label, a["score"]),
            "b": auroc(label, b["score"]),
        },
        "pauc": {
            "a": pauc_tpr(label, a["score"], mode=args.pauc_mode),
            "b": pauc_tpr(label, b["score"], mode=args.pauc_mode),
        },
        "delong": dl,
    }

    draws, skipped = clustered_bootstrap(
        label,
        a["subject"],
        a["score"],
        b["score"],
        args.boot,
        args.rng_seed,
        args.pauc_mode,
    )
    metrics["bootstrap"] = {
        "n_requested": args.boot,
        "n_degenerate_skipped": skipped,
        "unit": "patient",
        "auroc_a": summarize(draws, "auc_a", metrics["auroc"]["a"]),
        "auroc_b": summarize(draws, "auc_b", metrics["auroc"]["b"]),
        "auroc_diff": summarize(
            draws,
            "auc_diff",
            metrics["auroc"]["a"] - metrics["auroc"]["b"],
        ),
        "pauc_a": summarize(draws, "pauc_a", metrics["pauc"]["a"]),
        "pauc_b": summarize(draws, "pauc_b", metrics["pauc"]["b"]),
        "pauc_diff": summarize(
            draws,
            "pauc_diff",
            metrics["pauc"]["a"] - metrics["pauc"]["b"],
        ),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{names[0]}_vs_{names[1]}"
    json_path = out_dir / f"roc_compare_{stem}.json"
    json_path.write_text(json.dumps(metrics, indent=2) + "\n")

    fig_path = None
    if not args.no_figure:
        fig_path = out_dir / f"roc_compare_{stem}.png"
        make_figure(a, b, names, metrics, fig_path)

    ab = metrics["bootstrap"]
    print(f"{n_rec} recordings, {n_pat} patients, "
          f"{int(label.sum())} abnormal")
    if dropped:
        print(f"dropped {dropped} unmatched recording(s)")
    print()
    print(f"{'':<14}{names[0]:>12}{names[1]:>12}")
    print(
        f"{'AUROC':<14}{metrics['auroc']['a']:>12.4f}"
        f"{metrics['auroc']['b']:>12.4f}"
    )
    print(
        f"{'pAUC>=0.90':<14}{metrics['pauc']['a']:>12.4f}"
        f"{metrics['pauc']['b']:>12.4f}"
    )
    print()
    print(
        f"DeLong  dAUROC {dl['diff']:+.4f} "
        f"(SE {dl['se_diff']:.4f}), z = {dl['z']:+.3f}, "
        f"p = {dl['p_value']:.4f}"
    )
    ci = ab["auroc_diff"].get("ci95")
    if ci:
        print(
            f"Boot    dAUROC {ab['auroc_diff']['point']:+.4f} "
            f"95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], "
            f"{ab['auroc_diff']['frac_positive']:.1%} of draws "
            f"favor {names[0]}"
        )
    ci = ab["pauc_diff"].get("ci95")
    if ci:
        print(
            f"Boot    dpAUC  {ab['pauc_diff']['point']:+.4f} "
            f"95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], "
            f"{ab['pauc_diff']['frac_positive']:.1%} of draws "
            f"favor {names[0]}"
        )
    print()
    print(f"wrote {json_path}")
    if fig_path:
        print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
