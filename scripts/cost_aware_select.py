"""
@file cost_aware_select.py
@brief Select a configuration on score and inference cost jointly.

@details
The capacity ablation measured a score for each architecture and the latency
profiler measured a cost for each. Selection so far has used only the score,
which is how a model ends up four times larger than it needs to be: the search
returns its maximum and nothing in the procedure asks what that maximum cost.

The rule implemented here is the cheapest configuration that is not
distinguishable from the best, where "not distinguishable" is the same two
one-sided tests and the same equivalence margin used for the seed validation.
Because both quantities are already measured, this runs in seconds and needs
no GPU.

A rule whose answer changes with a margin the analyst picked is a weak result,
so the margin sweep is part of the output rather than an afterthought.

Inputs. One or more ablation run files, each a flat JSON list of per-run
records carrying at least `name`, `seed`, `n_parameters`, and the scoring
metric. Runs are deduplicated by (name, seed), so overlapping sweeps can be
passed together and the file with more seeds for a configuration wins. Plus
one latency file as written by `measure_latency.py`, with a `records` list
whose entries carry `name`, `axis`, `n_parameters`, and `timings`.

Usage:
    python -m scripts.cost_aware_select \
        --runs    runs/ablation-small/runs_merged.json \
                  runs/ablation-decision/merged5.json \
        --latency runs/ablation-shape/latency_100_node.json \
        --out-dir runs/cost_aware
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats

## @brief Equivalence margin used for the seed validation, reused here.
DEFAULT_MARGIN = 0.01

## @brief Score given up to halve the latency, in metric units.
DEFAULT_A = 0.004

## @brief Score given up to halve the parameter count, in metric units.
DEFAULT_B = 0.002

## @brief Reference latency in milliseconds per recording.
DEFAULT_L0 = 2000.0

## @brief Reference parameter count.
DEFAULT_P0 = 500_000.0

## @brief Margins visited by the sweep.
SWEEP = [round(0.002 * i, 3) for i in range(1, 16)]

## @brief Default scoring metric; selection used pAUC over TPR >= 0.90.
DEFAULT_METRIC = "pauc_tpr0.9"

## @brief Per-recording cost keys accepted inside a timings block.
COST_KEYS = ("per_recording_mean_s", "per_recording_s", "seconds_per_recording")

## @brief Per-recording cost standard-deviation keys accepted.
COST_SD_KEYS = ("per_recording_sd_s", "per_recording_std_s")


def pick(record: dict, keys: tuple[str, ...]) -> Optional[float]:
    """
    @brief First present value among candidate keys.

    @param record Mapping to search.
    @param keys Candidate key names, most preferred first.
    @return The value as a float, or `None` if no key is present.
    """
    for k in keys:
        if k in record and record[k] is not None:
            return float(record[k])
    return None


def load_runs(paths: list[Path], metric: str) -> dict[str, dict]:
    """
    @brief Group per-run records into per-configuration statistics.

    @details
    Runs are deduplicated by `(name, seed)` so that overlapping sweeps can be
    passed together: the capacity sweep and the extra-seed decision runs share
    several configurations, and a configuration with five seeds is a better
    estimate than the same configuration with three. Later files win on a
    collision, so pass the richer file last.

    @param paths Ablation run files, each a flat list of run records.
    @param metric Key holding the score, e.g. `pauc_tpr0.9`.
    @return Mapping of configuration name to mean, sd, n, and parameter count.
    """
    by_key: dict[tuple[str, Any], dict] = {}
    for path in paths:
        runs = json.loads(path.read_text())
        if not isinstance(runs, list):
            raise ValueError(f"{path} is not a list of run records")
        for r in runs:
            if metric not in r or r[metric] is None:
                continue
            by_key[(r["name"], r.get("seed"))] = r

    grouped: dict[str, list[dict]] = {}
    for (name, _), r in by_key.items():
        grouped.setdefault(name, []).append(r)

    out: dict[str, dict] = {}
    for name, rs in grouped.items():
        vals = np.array([float(r[metric]) for r in rs], dtype=float)
        params = {int(r["n_parameters"]) for r in rs if r.get("n_parameters")}
        if len(params) > 1:
            print(f"WARNING: {name} has inconsistent parameter counts {params}")
        out[name] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else None,
            "n": int(vals.size),
            "params": float(next(iter(params))) if params else None,
            "seeds": sorted(r.get("seed") for r in rs),
        }
    return out


def parse_timing_key(key: Any) -> tuple[int, int]:
    """
    @brief Recover thread and batch counts from a timings key.

    @details
    `measure_latency.py` names its blocks `t<threads>_b<batch>`. A key that
    does not match returns `(-1, -1)` so it sorts last rather than being
    silently preferred.

    @param key The timings block key.
    @return Tuple `(threads, batch)`, each `-1` when unparseable.
    """
    m = re.fullmatch(r"t(\d+)_b(\d+)", str(key))
    if m:
        return int(m.group(1)), int(m.group(2))
    try:
        return -1, int(key)
    except (TypeError, ValueError):
        return -1, -1


def cost_from_timings(
    timings: Any, threads: Optional[int], batch: Optional[int]
) -> tuple[Optional[float], Optional[float], Optional[Any]]:
    """
    @brief Resolve one seconds-per-recording figure from a timings block.

    @details
    The deployment argument in this work is a single CPU core serving one
    recording at a time, so one thread and batch one is the default rather
    than the throughput-oriented largest batch. Selection is explicit so the
    number is reproducible; the chosen key is reported.

    @param timings The record's `timings` value.
    @param threads Thread count to select, or `None` for the smallest.
    @param batch Batch size to select, or `None` for the smallest.
    @return Tuple `(seconds per recording, its sd, the key used)`.
    """
    cands: list[tuple[Any, dict]] = []
    if isinstance(timings, dict):
        if any(str(k).startswith("per_recording") for k in timings):
            cands = [(None, timings)]
        else:
            cands = [(k, v) for k, v in timings.items() if isinstance(v, dict)]
    elif isinstance(timings, list):
        cands = [(d.get("batch"), d) for d in timings if isinstance(d, dict)]
    if not cands:
        return None, None, None

    if threads is not None:
        cands = [c for c in cands if parse_timing_key(c[0])[0] == threads] or cands
    if batch is not None:
        cands = [c for c in cands if parse_timing_key(c[0])[1] == batch] or cands
    key, block = min(cands, key=lambda c: parse_timing_key(c[0]))
    return pick(block, COST_KEYS), pick(block, COST_SD_KEYS), key


def load_latency(path: Path, threads: Optional[int],
                 batch: Optional[int]) -> tuple[dict[str, dict], dict]:
    """
    @brief Read per-configuration inference cost.

    @param path Latency JSON from `measure_latency.py`.
    @param threads Thread count to select.
    @param batch Batch size to select.
    @return Tuple `(mapping of name to cost record, file-level metadata)`.
    """
    blob = json.loads(path.read_text())
    recs = blob.get("records", blob)
    out: dict[str, dict] = {}
    used: set = set()
    for r in recs if isinstance(recs, list) else recs.values():
        c, sd, k = cost_from_timings(r.get("timings"), threads, batch)
        if c is None:
            continue
        used.add(k)
        out[r["name"]] = {"cost": c, "cost_sd": sd, "axis": r.get("axis", ""),
                          "params": r.get("n_parameters")}
    meta = {k: blob.get(k) for k in
            ("segments_per_recording", "threads", "repeats", "machine", "torch")}
    meta["batch_used"] = sorted(used, key=str)
    return out, meta


def load(run_paths: list[Path], latency_path: Path, metric: str,
         threads: Optional[int], batch: Optional[int]) -> tuple[dict[str, dict], dict]:
    """
    @brief Join scores and costs on configuration name.

    @param run_paths Ablation run files.
    @param latency_path Latency JSON.
    @param metric Scoring metric key.
    @param threads Thread count for the cost figure.
    @param batch Batch size for the cost figure.
    @return Tuple `(joined records, latency metadata)`.
    """
    sc = load_runs(run_paths, metric)
    lat, meta = load_latency(latency_path, threads, batch)

    joined: dict[str, dict] = {}
    dropped: list[str] = []
    for name, rec in sc.items():
        if name not in lat:
            dropped.append(name)
            continue
        joined[name] = {**rec, "cost": lat[name]["cost"],
                        "cost_sd": lat[name]["cost_sd"],
                        "axis": lat[name]["axis"],
                        "params": rec["params"] or lat[name]["params"]}
    only_lat = sorted(set(lat) - set(sc))
    if dropped:
        print(f"Dropped {len(dropped)} scored configuration(s) with no cost: "
              f"{', '.join(sorted(dropped))}")
    if only_lat:
        print(f"Timed but not scored ({len(only_lat)}): {', '.join(only_lat)}")
    return joined, meta


def pooled_sd(recs: dict[str, dict]) -> tuple[float, int]:
    """
    @brief Pool the within-configuration variance across configurations.

    @details
    Three seeds give two degrees of freedom per configuration, which is too
    few to estimate a variance on its own. Pooling assumes a common
    within-configuration variance, which is the same assumption the seed
    validation made.

    @param recs Joined records.
    @return Tuple `(pooled standard deviation, degrees of freedom)`.
    """
    num = 0.0
    df = 0
    for r in recs.values():
        if r["sd"] is None or r["n"] < 2:
            continue
        k = r["n"] - 1
        num += k * (r["sd"] ** 2)
        df += k
    if df == 0:
        raise ValueError("no configuration has an sd and n >= 2; cannot pool")
    return math.sqrt(num / df), df


def equivalent(
    best: dict, other: dict, sd_p: float, df: int, margin: float, alpha: float = 0.05
) -> bool:
    """
    @brief Two one-sided tests for equivalence against the best configuration.

    @details
    Equivalent when the whole $1 - 2\\alpha$ interval for the difference lies
    inside $(-\\text{margin}, +\\text{margin})$. This is a claim that any true
    difference is smaller than the margin, not a claim that the two are equal.

    @param best Record of the highest-scoring configuration.
    @param other Record of the candidate.
    @param sd_p Pooled within-configuration standard deviation.
    @param df Degrees of freedom of the pooled estimate.
    @param margin Equivalence margin.
    @param alpha One-sided significance level.
    @return `True` when the candidate is not distinguishable from the best.
    """
    n1 = max(best["n"], 1)
    n2 = max(other["n"], 1)
    se = sd_p * math.sqrt(1.0 / n1 + 1.0 / n2)
    if se == 0.0:
        return abs(best["mean"] - other["mean"]) < margin
    d = other["mean"] - best["mean"]
    t_crit = stats.t.ppf(1.0 - alpha, df)
    return (d + margin) / se > t_crit and (margin - d) / se > t_crit


def objective(
    recs: dict[str, dict], a: float, b: float, l0: float, p0: float
) -> dict[str, float]:
    r"""
    @brief Complexity-aware objective, score minus a penalty on cost.

    @details
    \f$J = m - a\log_2(L/L_0) - b\log_2(P/P_0)\f$, where \f$m\f$ is the
    score, \f$L\f$ the latency in milliseconds per recording and \f$P\f$ the
    parameter count. Because the penalty is logarithmic, halving a cost
    changes \f$J\f$ by exactly the corresponding coefficient, so \f$a\f$ and
    \f$b\f$ read directly as "the score I will give up to halve this".

    The reference values \f$L_0\f$ and \f$P_0\f$ shift every configuration by
    the same constant and therefore cannot change the ranking; they exist only
    to keep the printed numbers near the score's own scale.

    Unlike the band rule, this never refers to the best score, so it does not
    inherit the optimism in a maximum taken over noisy estimates.

    @param recs Joined records.
    @param a Score traded for halving latency.
    @param b Score traded for halving the parameter count.
    @param l0 Reference latency in milliseconds.
    @param p0 Reference parameter count.
    @return Mapping of configuration name to its objective value.
    """
    out: dict[str, float] = {}
    for name, r in recs.items():
        if not r.get("params"):
            continue
        lat_ms = r["cost"] * 1000.0
        out[name] = (
            r["mean"]
            - a * math.log2(lat_ms / l0)
            - b * math.log2(r["params"] / p0)
        )
    return out


def objective_table(
    recs: dict[str, dict], sd_p: float, dials: dict, boot: int, rng_seed: int = 0
) -> dict:
    """
    @brief Rank by the objective and attach the uncertainty the ranking hides.

    @details
    The penalty terms are fixed per configuration, so the seed spread in the
    score carries straight into J; the parameter count is exact and the
    latency contributes a term small enough to be dominated by the score but
    cheap enough to include. Comparing two configurations uses the pooled
    standard deviation rather than either one's own, for the same reason the
    capacity ablation did: four or five seeds give an unreliable individual
    variance.

    A point estimate of J says which configuration won without saying whether
    it would win again. The bootstrap answers that directly: draw each score
    from its sampling distribution, recompute J, and count how often each
    configuration comes out on top. A rule whose winner holds in 40% of draws
    is a different claim from one that holds in 95%.

    @param recs Joined records.
    @param sd_p Pooled within-configuration standard deviation.
    @param dials Mapping with `a`, `b`, `l0` and `p0`.
    @param boot Bootstrap draws; 0 disables.
    @param rng_seed Seed for the bootstrap, so the report is reproducible.
    @return Mapping with the ranking, per-point values and win frequencies.
    """
    j = objective(recs, dials["a"], dials["b"], dials["l0"], dials["p0"])
    names = sorted(j, key=lambda n: -j[n])

    sd_j: dict[str, float] = {}
    for n in names:
        r = recs[n]
        lat_var = 0.0
        if r.get("cost_sd"):
            lat_var = (dials["a"] * r["cost_sd"] / (r["cost"] * math.log(2.0))) ** 2
        sd_j[n] = math.sqrt(sd_p**2 + lat_var)

    wins: dict[str, int] = {n: 0 for n in names}
    if boot > 0:
        rng = np.random.default_rng(rng_seed)
        order = list(names)
        base = np.array([j[n] for n in order])
        se = np.array([sd_p / math.sqrt(max(recs[n]["n"], 1)) for n in order])
        draws = base + rng.normal(0.0, 1.0, size=(boot, len(order))) * se
        idx = draws.argmax(axis=1)
        for i in idx:
            wins[order[i]] += 1

    return {"J": j, "sd_J": sd_j, "ranked": names,
            "win_rate": {n: wins[n] / boot for n in names} if boot else None}


def breakeven(recs: dict[str, dict], dials: dict, ref: str) -> dict[str, float]:
    r"""
    @brief Exchange rate at which each configuration overtakes the reference.

    @details
    Choosing `a` and `b` outright reports a winner that is really a property of
    the numbers chosen. The inverse question avoids that: holding the ratio
    between the two dials fixed, at what multiple of the stated rate does a
    cheaper configuration draw level with the reference?

    Writing \f$\lambda\f$ for that multiple, two configurations tie when

    \f[ m_{ref} - m_i = \lambda\,[\,a_0(\Lambda_{ref}-\Lambda_i)
                                 + b_0(\Pi_{ref}-\Pi_i)\,] \f]

    with \f$\Lambda = \log_2(L/L_0)\f$ and \f$\Pi = \log_2(P/P_0)\f$. A
    small \f$\lambda\f$ means the cheaper model wins under almost any view of
    cost; a large one means preferring it requires valuing cost implausibly
    highly. The reader can then apply their own judgement instead of
    inheriting ours.

    @param recs Joined records.
    @param dials Mapping with `a`, `b`, `l0` and `p0`, giving the unit rate.
    @param ref Configuration to compare against.
    @return Mapping of name to its break-even multiple, omitting points that
            never overtake the reference.
    """
    if ref not in recs or not recs[ref].get("params"):
        return {}
    a0, b0 = dials["a"], dials["b"]
    lr = math.log2(recs[ref]["cost"] * 1000.0 / dials["l0"])
    pr = math.log2(recs[ref]["params"] / dials["p0"])

    out: dict[str, float] = {}
    for n, r in recs.items():
        if n == ref or not r.get("params"):
            continue
        den = (a0 * (lr - math.log2(r["cost"] * 1000.0 / dials["l0"]))
               + b0 * (pr - math.log2(r["params"] / dials["p0"])))
        if den <= 0:
            continue
        lam = (recs[ref]["mean"] - r["mean"]) / den
        out[n] = max(lam, 0.0)
    return out


def pareto(recs: dict[str, dict]) -> list[str]:
    """
    @brief Names on the score-versus-cost Pareto frontier.

    @param recs Joined records.
    @return Names not dominated on higher score and lower cost.
    """
    front = []
    for a, ra in recs.items():
        dominated = any(
            rb["mean"] >= ra["mean"]
            and rb["cost"] <= ra["cost"]
            and (rb["mean"] > ra["mean"] or rb["cost"] < ra["cost"])
            for b, rb in recs.items()
            if b != a
        )
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda n: recs[n]["cost"])


def select(
    recs: dict[str, dict], sd_p: float, df: int, margin, rule: str = "band"
) -> tuple[str, str, list[str]]:
    """
    @brief Apply the cost-aware rule at one margin.

    @details
    Two admission rules are available and they answer different questions.

    `band` admits a configuration whose mean is within `margin` of the best.
    This is descriptive and makes no inferential claim; it is the criterion
    behind the capacity result already reported, where six architectures fell
    within one pooled standard deviation of the selected model.

    `tost` admits only configurations for which two one-sided tests reject a
    difference larger than `margin`. With three seeds this is severely
    underpowered: the standard error of a difference is roughly `sd_p`, so no
    pair can be certified equivalent at a margin near `sd_p` regardless of how
    close the means are. An empty admission set under `tost` is therefore a
    statement about the seed budget, not about the architectures.

    @param recs Joined records.
    @param sd_p Pooled standard deviation.
    @param df Degrees of freedom.
    @param margin Equivalence margin in metric units, or, for the `objective`
                  rule, a mapping with keys `a`, `b`, `l0` and `p0`.
    @param rule One of `band`, `tost` or `objective`.
    @return Tuple `(best by score, cheapest admitted, all admitted names)`.
    """
    best = max(recs, key=lambda n: recs[n]["mean"])
    if rule == "objective":
        j = objective(recs, margin["a"], margin["b"], margin["l0"], margin["p0"])
        ranked = sorted(j, key=lambda n: -j[n])
        return best, ranked[0], ranked
    if rule == "tost":
        adm = [n for n in recs if equivalent(recs[best], recs[n], sd_p, df, margin)]
    else:
        top = recs[best]["mean"]
        adm = [n for n in recs if top - recs[n]["mean"] <= margin]
    if best not in adm:
        adm.append(best)
    chosen = min(adm, key=lambda n: recs[n]["cost"])
    return best, chosen, sorted(adm, key=lambda n: recs[n]["cost"])


def figure(recs: dict[str, dict], front: list[str], chosen: str, best: str,
           center: Optional[str], margin: float, out: Path) -> None:
    """
    @brief Plot the score-versus-cost plane with the frontier and selection.

    @param recs Joined records.
    @param front Pareto frontier names.
    @param chosen Configuration the rule selects.
    @param best Highest-scoring configuration.
    @param center Search-selected configuration, if known.
    @param margin Equivalence margin.
    @param out Destination PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    xs = [r["cost"] for r in recs.values()]
    ys = [r["mean"] for r in recs.values()]
    ax.scatter(xs, ys, s=26, facecolor="white", edgecolor="#555555",
               linewidth=1.0, zorder=3, label="configuration")

    top = recs[best]["mean"]
    ax.axhspan(top - margin, top, color="#157F4A", alpha=0.10, zorder=0)
    ax.axhline(top, color="#157F4A", linewidth=1.0, zorder=1)
    ax.axhline(top - margin, color="#157F4A", linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=1)

    fx = [recs[n]["cost"] for n in front]
    fy = [recs[n]["mean"] for n in front]
    ax.plot(fx, fy, color="#1F6FB2", linewidth=1.3, zorder=2,
            label="Pareto frontier")

    for name, color, label in ((chosen, "#157F4A", "cost-aware choice"),
                               (best, "#C0531F", "highest score"),
                               (center, "#6D55C4", "search-selected")):
        if name and name in recs:
            ax.scatter([recs[name]["cost"]], [recs[name]["mean"]], s=95,
                       facecolor=color, edgecolor="white", linewidth=1.3,
                       zorder=6, label=label)

    ax.set_xlabel("inference cost (s per recording, 1 CPU core)")
    ax.set_ylabel("pAUC (sensitivity $\\geq$ 0.90)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    """
    @brief CLI entrypoint.
    @param argv Argument vector, or `None` for `sys.argv`.
    @return Process exit code.
    """
    p = argparse.ArgumentParser(description="Cost-aware configuration selection.")
    p.add_argument("--runs", required=True, type=Path, nargs="+",
                   help="Ablation run files; later files win on (name, seed)")
    p.add_argument("--latency", required=True, type=Path)
    p.add_argument("--metric", nargs="+", default=[DEFAULT_METRIC],
                   help="Scoring metric(s). The first is primary; under the "
                        "objective rule every one listed gets its own table")
    p.add_argument("--boot", type=int, default=10000,
                   help="Draws for the selection-stability bootstrap")
    p.add_argument("--batch", type=int, default=1,
                   help="Batch size for the cost figure (default 1)")
    p.add_argument("--threads", type=int, default=1,
                   help="Thread count for the cost figure (default 1)")
    p.add_argument("--center", default="center",
                   help="Search-selected configuration")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--a", type=float, default=DEFAULT_A,
                   help="Score given up to halve latency (objective rule)")
    p.add_argument("--b", type=float, default=DEFAULT_B,
                   help="Score given up to halve parameters (objective rule)")
    p.add_argument("--l0", type=float, default=DEFAULT_L0,
                   help="Reference latency in ms; does not affect the ranking")
    p.add_argument("--p0", type=float, default=DEFAULT_P0,
                   help="Reference parameter count; does not affect the ranking")
    p.add_argument("--rule", choices=("band", "tost", "objective"), default="band",
                   help="band: within margin of the best mean (descriptive). "
                        "tost: two one-sided tests (inferential, needs seeds). "
                        "objective: maximise score minus a log penalty on cost")
    p.add_argument("--out-dir", type=Path, default=Path("runs/cost_aware"))
    p.add_argument("--inspect", action="store_true",
                   help="Print the joined table and exit")
    a = p.parse_args(argv)

    primary = a.metric[0]
    recs, meta = load(a.runs, a.latency, primary, a.threads, a.batch)
    if not recs:
        print("No configurations joined; check the input contract in the docstring.")
        return 1

    print(f"Latency: {meta.get('segments_per_recording')} segments/recording, "
          f"threads={meta.get('threads')}, repeats={meta.get('repeats')}, "
          f"batch={meta.get('batch_used')}")

    if a.inspect:
        print(f"\n{'configuration':<20}{'score':>8}{'sd':>8}{'n':>4}"
              f"{'params':>11}{'s/rec':>9}  seeds")
        for n in sorted(recs, key=lambda k: recs[k]["cost"]):
            r = recs[n]
            sd = f"{r['sd']:.3f}" if r["sd"] is not None else "--"
            pr = f"{int(r['params']):,}" if r["params"] else "--"
            print(f"{n:<20}{r['mean']:>8.3f}{sd:>8}{r['n']:>4}{pr:>11}"
                  f"{r['cost']:>9.3f}  {r.get('seeds')}")
        return 0

    sd_p, df = pooled_sd(recs)
    dials = {"a": a.a, "b": a.b, "l0": a.l0, "p0": a.p0}
    arg = dials if a.rule == "objective" else a.margin
    best, chosen, eq = select(recs, sd_p, df, arg, a.rule)
    if a.rule == "objective":
        chosen_alt, eq_alt, alt = None, [], None
    else:
        alt = "tost" if a.rule == "band" else "band"
        _, chosen_alt, eq_alt = select(recs, sd_p, df, a.margin, alt)
    front = pareto(recs)

    a.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Configurations joined: {len(recs)}")
    print(f"Pooled sd: {sd_p:.4f} on {df} df")
    if a.rule == "objective":
        print(f"Rule: objective   a={a.a} per halving of latency, "
              f"b={a.b} per halving of parameters")
        print(f"Reference: L0={a.l0:g} ms, P0={a.p0:g} parameters "
              f"(constant shift; cannot change the ranking)")
    else:
        print(f"Margin: {a.margin}   Rule: {a.rule}")
    print("=" * 72)

    def line(tag: str, name: str) -> None:
        r = recs[name]
        pr = f"{int(r['params']):,}" if r["params"] else "--"
        print(f"{tag:<22}{name:<22}{r['mean']:.3f}  {r['cost']:.3f} s  {pr:>11} par")

    line("Highest score", best)
    line("Cost-aware choice", chosen)
    if a.center and a.center in recs:
        line("Search-selected", a.center)
        c, s = recs[a.center], recs[chosen]
        print(f"\nAgainst the search-selected configuration: "
              f"{c['cost'] / s['cost']:.2f}x faster, "
              f"{s['mean'] - c['mean']:+.3f} pAUC"
              + (f", {c['params'] / s['params']:.1f}x fewer parameters"
                 if c["params"] and s["params"] else ""))

    obj_out = {}
    if a.rule == "objective":
        for mname in a.metric:
            recs_m, _ = load(a.runs, a.latency, mname, a.threads, a.batch)
            sd_m, df_m = pooled_sd(recs_m)
            tab = objective_table(recs_m, sd_m, dials, a.boot)
            obj_out[mname] = {**tab, "pooled_sd": sd_m, "df": df_m}

            print(f"\n--- {mname}: pooled sd {sd_m:.4f} on {df_m} df ---")
            print(f"  {'configuration':<20}{'J':>8}{'+/-':>7}{'score':>8}"
                  f"{'s/rec':>9}{'params':>11}{'wins':>7}")
            for n in tab["ranked"][:8]:
                pr = f"{int(recs_m[n]['params']):,}" if recs_m[n]["params"] else "--"
                wr = tab["win_rate"][n] if tab["win_rate"] else float("nan")
                print(f"  {n:<20}{tab['J'][n]:>8.4f}{tab['sd_J'][n]:>7.4f}"
                      f"{recs_m[n]['mean']:>8.4f}{recs_m[n]['cost']:>9.3f}"
                      f"{pr:>11}{wr:>6.0%}")
            if len(tab["ranked"]) > 8:
                print(f"  ... {len(tab['ranked']) - 8} more")

            top = tab["ranked"][0]
            if len(tab["ranked"]) > 1:
                second = tab["ranked"][1]
                gap = tab["J"][top] - tab["J"][second]
                se = sd_m * math.sqrt(
                    1.0 / max(recs_m[top]["n"], 1) + 1.0 / max(recs_m[second]["n"], 1)
                )
                print(f"\n  Winner {top} leads {second} by {gap:+.4f} J, "
                      f"against a standard error of {se:.4f} on that difference.")
                if gap < se:
                    print("  The lead is inside the noise: the ranking at the top "
                          "is not resolved by this many seeds.")
            if tab["win_rate"]:
                print(f"  {top} wins {tab['win_rate'][top]:.0%} of "
                      f"{a.boot:,} bootstrap draws.")

            ref = a.center if a.center in recs_m else tab["ranked"][0]
            be = breakeven(recs_m, dials, ref)
            if be:
                print(f"\n  Break-even against {ref}, as a multiple of "
                      f"a={dials['a']:g} / b={dials['b']:g}:")
                for n in sorted(be, key=lambda k: be[k])[:5]:
                    lam = be[n]
                    print(f"    {n:<20}lambda {lam:5.2f}  "
                          f"(a={dials['a'] * lam:.4f}, b={dials['b'] * lam:.4f})"
                          + ("  already ahead" if lam == 0.0 else ""))
                obj_out[mname]["breakeven"] = be
                obj_out[mname]["breakeven_ref"] = ref

        picks = {m: obj_out[m]["ranked"][0] for m in a.metric}
        if len(set(picks.values())) > 1:
            print("\n  The metrics disagree: " +
                  ", ".join(f"{m} picks {c}" for m, c in picks.items()) +
                  ".\n  The choice of metric is doing as much work as the "
                  "exchange rate.")
        elif len(picks) > 1:
            print(f"\n  Both metrics pick {next(iter(picks.values()))}.")
    alt_block = a.rule != "objective"
    if alt_block:
        print(f"\nAdmitted under '{a.rule}' ({len(eq)}):")
        for n in eq:
            print(f"  {n:<22}{recs[n]['mean']:.3f}  {recs[n]['cost']:.3f} s")
        print(f"\nAdmitted under '{alt}' ({len(eq_alt)}): "
              f"would select {chosen_alt}")
    if alt_block and alt == "tost" and len(eq_alt) <= 1:
        se = sd_p * math.sqrt(2.0 / max(recs[best]["n"], 1))
        print("  Two one-sided tests admit nothing beyond the best. With "
              f"{recs[best]['n']} seeds the standard error of a difference is "
              f"{se:.4f},\n  so no margin near the pooled sd ({sd_p:.4f}) can be "
              "certified. This is a limit of the seed\n  budget, not evidence "
              "that the architectures differ.")

    print(f"\nPareto frontier ({len(front)}):")
    for n in front:
        print(f"  {n:<22}{recs[n]['mean']:.3f}  {recs[n]['cost']:.3f} s")

    sweep = []
    if a.rule == "objective":
        # Both dials scale together: lambda = 0 is selection on score alone,
        # lambda = 1 the professor's stated exchange rate. Where the winner
        # changes is where the decision actually turns on the dial.
        print("\nExchange-rate sweep (a and b scaled together)")
        print(f"{'lambda':>8}{'a':>8}{'b':>8}{'selected':>22}"
              f"{'score':>9}{'s/rec':>9}")
        for lam in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
            d = {"a": a.a * lam, "b": a.b * lam, "l0": a.l0, "p0": a.p0}
            _, ch, _ = select(recs, sd_p, df, d, "objective")
            sweep.append({"lambda": lam, "a": d["a"], "b": d["b"],
                          "selected": ch, "score": recs[ch]["mean"],
                          "cost": recs[ch]["cost"]})
            print(f"{lam:>8.2f}{d['a']:>8.4f}{d['b']:>8.4f}{ch:>22}"
                  f"{recs[ch]['mean']:>9.3f}{recs[ch]['cost']:>9.3f}")
    else:
        print("\nMargin sweep")
        print(f"{'margin':>8}{'selected':>24}{'score':>9}{'s/rec':>9}{'n equiv':>9}")
        for m in SWEEP:
            _, ch, e = select(recs, sd_p, df, m, a.rule)
            sweep.append({"margin": m, "selected": ch, "score": recs[ch]["mean"],
                          "cost": recs[ch]["cost"], "n_equivalent": len(e)})
            print(f"{m:>8.3f}{ch:>24}{recs[ch]['mean']:>9.3f}"
                  f"{recs[ch]['cost']:>9.3f}{len(e):>9}")

    stable = len({s["selected"] for s in sweep})
    print(f"\nDistinct selections across the sweep: {stable}")

    out = {
        "pooled_sd": sd_p, "df": df, "margin": a.margin,
        "metric": primary, "metrics": a.metric,
        "latency_meta": meta, "rule": a.rule,
        "dials": dials if a.rule == "objective" else None,
        "objective": obj_out or None,
        "best": best, "selected": chosen, "center": a.center,
        "admitted": eq, "admitted_alt_rule": eq_alt,
        "selected_alt_rule": chosen_alt, "pareto": front, "sweep": sweep,
        "configs": recs,
    }
    (a.out_dir / "cost_aware.json").write_text(json.dumps(out, indent=2))
    figure(recs, front, chosen, best, a.center, a.margin,
           a.out_dir / "cost_vs_score.png")
    print(f"\nWrote {a.out_dir / 'cost_aware.json'}")
    print(f"Wrote {a.out_dir / 'cost_vs_score.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
