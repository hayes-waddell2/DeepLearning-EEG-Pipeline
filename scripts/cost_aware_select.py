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

Input contract. Two JSON files, each an object keyed by configuration name:

    scores.json   {"<name>": {"mean": float, "sd": float, "n": int,
                              "params": int, "axis": str}, ...}
    latency.json  {"<name>": {"per_recording_mean_s": float,
                              "per_recording_sd_s": float}, ...}

Both loaders tolerate a {"configs": {...}} or {"results": {...}} wrapper and
fall back to alternative key spellings; run with --inspect to see what was
parsed before trusting the result.

Usage:
    python -m scripts.cost_aware_select \
        --scores  runs/ablation/ablation_stats.json \
        --latency runs/latency/latency_100.json \
        --center  trial_0061 \
        --out-dir runs/cost_aware
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats

## @brief Equivalence margin used for the seed validation, reused here.
DEFAULT_MARGIN = 0.01

## @brief Margins visited by the sweep.
SWEEP = [round(0.002 * i, 3) for i in range(1, 16)]

## @brief Score keys accepted, in order of preference.
SCORE_KEYS = ("mean", "score_mean", "pauc_mean", "mean_score")

## @brief Score standard-deviation keys accepted.
SD_KEYS = ("sd", "std", "score_sd", "stdev")

## @brief Cost keys accepted.
COST_KEYS = ("per_recording_mean_s", "per_recording_s", "seconds_per_recording")

## @brief Cost standard-deviation keys accepted.
COST_SD_KEYS = ("per_recording_sd_s", "per_recording_std_s")

## @brief Parameter-count keys accepted.
PARAM_KEYS = ("params", "n_params", "parameter_count", "trainable_params")


def unwrap(blob: Any) -> dict:
    """
    @brief Return the configuration mapping from a possibly wrapped document.

    @param blob Parsed JSON document.
    @return Mapping of configuration name to its record.
    """
    if isinstance(blob, dict):
        for key in ("configs", "results", "stats", "entries"):
            inner = blob.get(key)
            if isinstance(inner, dict):
                return inner
        return blob
    raise ValueError("expected a JSON object at the top level")


def pick(record: dict, keys: tuple[str, ...]) -> Optional[float]:
    """
    @brief First present value among candidate keys.

    @param record One configuration's record.
    @param keys Candidate key names, most preferred first.
    @return The value, or `None` if no key is present.
    """
    for k in keys:
        if k in record and record[k] is not None:
            return float(record[k])
    return None


def load(scores_path: Path, latency_path: Path) -> dict[str, dict]:
    """
    @brief Join scores and costs on configuration name.

    @details
    A configuration missing from either file is dropped and counted, because a
    point with no cost cannot enter a cost-aware rule and silently treating it
    as free would be worse than excluding it.

    @param scores_path Ablation statistics JSON.
    @param latency_path Latency profiler JSON.
    @return Mapping of name to a record with score, sd, n, params, and cost.
    """
    sc = unwrap(json.loads(scores_path.read_text()))
    lat = unwrap(json.loads(latency_path.read_text()))

    joined: dict[str, dict] = {}
    dropped: list[str] = []
    for name, rec in sc.items():
        if not isinstance(rec, dict):
            continue
        mean = pick(rec, SCORE_KEYS)
        if mean is None or name not in lat or not isinstance(lat[name], dict):
            dropped.append(name)
            continue
        cost = pick(lat[name], COST_KEYS)
        if cost is None:
            dropped.append(name)
            continue
        joined[name] = {
            "mean": mean,
            "sd": pick(rec, SD_KEYS),
            "n": int(rec.get("n", 0) or 0),
            "params": pick(rec, PARAM_KEYS),
            "axis": rec.get("axis", ""),
            "cost": cost,
            "cost_sd": pick(lat[name], COST_SD_KEYS),
        }
    if dropped:
        print(f"Dropped {len(dropped)} configuration(s) with no joinable cost:")
        for d in sorted(dropped):
            print(f"  {d}")
    return joined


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
    recs: dict[str, dict], sd_p: float, df: int, margin: float, rule: str = "band"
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
    @param margin Equivalence margin, in pAUC units.
    @param rule Either `band` or `tost`.
    @return Tuple `(best by score, cheapest admitted, all admitted names)`.
    """
    best = max(recs, key=lambda n: recs[n]["mean"])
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
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--latency", required=True, type=Path)
    p.add_argument("--center", default=None, help="Search-selected configuration")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--rule", choices=("band", "tost"), default="band",
                   help="band: within margin of the best mean (descriptive). "
                        "tost: two one-sided tests (inferential, needs seeds)")
    p.add_argument("--out-dir", type=Path, default=Path("runs/cost_aware"))
    p.add_argument("--inspect", action="store_true",
                   help="Print the joined table and exit")
    a = p.parse_args(argv)

    recs = load(a.scores, a.latency)
    if not recs:
        print("No configurations joined; check the input contract in the docstring.")
        return 1

    if a.inspect:
        print(f"\n{'configuration':<24}{'score':>9}{'sd':>8}{'n':>4}"
              f"{'params':>11}{'s/rec':>9}")
        for n in sorted(recs, key=lambda k: recs[k]["cost"]):
            r = recs[n]
            sd = f"{r['sd']:.3f}" if r["sd"] is not None else "--"
            pr = f"{int(r['params']):,}" if r["params"] else "--"
            print(f"{n:<24}{r['mean']:>9.3f}{sd:>8}{r['n']:>4}{pr:>11}"
                  f"{r['cost']:>9.3f}")
        return 0

    sd_p, df = pooled_sd(recs)
    best, chosen, eq = select(recs, sd_p, df, a.margin, a.rule)
    _, chosen_alt, eq_alt = select(
        recs, sd_p, df, a.margin, "tost" if a.rule == "band" else "band")
    front = pareto(recs)

    a.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Configurations joined: {len(recs)}")
    print(f"Pooled sd: {sd_p:.4f} on {df} df")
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

    alt = "tost" if a.rule == "band" else "band"
    print(f"\nAdmitted under '{a.rule}' ({len(eq)}):")
    for n in eq:
        print(f"  {n:<22}{recs[n]['mean']:.3f}  {recs[n]['cost']:.3f} s")
    print(f"\nAdmitted under '{alt}' ({len(eq_alt)}): "
          f"would select {chosen_alt}")
    if alt == "tost" and len(eq_alt) <= 1:
        se = sd_p * math.sqrt(2.0 / max(recs[best]["n"], 1))
        print("  Two one-sided tests admit nothing beyond the best. With "
              f"{recs[best]['n']} seeds the standard error of a difference is "
              f"{se:.4f},\n  so no margin near the pooled sd ({sd_p:.4f}) can be "
              "certified. This is a limit of the seed\n  budget, not evidence "
              "that the architectures differ.")

    print(f"\nPareto frontier ({len(front)}):")
    for n in front:
        print(f"  {n:<22}{recs[n]['mean']:.3f}  {recs[n]['cost']:.3f} s")

    print("\nMargin sweep")
    print(f"{'margin':>8}{'selected':>24}{'score':>9}{'s/rec':>9}{'n equiv':>9}")
    sweep = []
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
        "rule": a.rule, "best": best, "selected": chosen, "center": a.center,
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
