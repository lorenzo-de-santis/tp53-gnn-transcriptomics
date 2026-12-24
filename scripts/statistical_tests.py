"""
statistical_tests.py
====================
Statistical comparison of GNN benchmark models against a null model.

For each model:
  - Wilcoxon signed-rank paired test: model grouped-F1 vs XGB null(perm) grouped-F1 across folds
  - Bonferroni correction across all models tested
  - Cohen's d effect size (model grouped F1 vs null grouped F1)
  - Leaky vs grouped drop magnitude

Output
------
  Results/stats_{task}.json          – machine-readable results
  Results/figures/grouped_significance_{task}.png  – bar chart with significance stars

Usage
-----
  python scripts/statistical_tests.py --json Results/real_benchmark_binary.json
  python scripts/statistical_tests.py --json Results/real_benchmark_binary.json --outdir Results/figures
"""

import argparse
import json
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

NULL_MODEL = "XGB null(perm)"


def _extract_f1(raw_regime):
    """Return fold-level F1 list regardless of whether raw stores a list or
    a dict with an 'f1' key (upgraded format).

    Parameters
    ----------
    raw_regime : list | dict
        Either ``[f1_fold0, f1_fold1, ...]`` (old format) or
        ``{"f1": [...], "auroc": [...]}`` (new format).

    Returns
    -------
    list[float]
    """
    if isinstance(raw_regime, dict):
        return list(raw_regime["f1"])
    return list(raw_regime)


def cohens_d(a, b):
    """Compute Cohen's d between two paired arrays.

    Uses pooled standard deviation.  When both arrays are constant (std == 0)
    returns 0.0 to avoid division-by-zero.

    Parameters
    ----------
    a, b : array-like
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    diff = a - b
    n = len(diff)
    if n < 2:
        return float("nan")
    sd_pool = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    if sd_pool == 0:
        return 0.0
    return float(np.mean(diff) / sd_pool)


def wilcoxon_p(a, b):
    """Paired Wilcoxon signed-rank test.

    Returns NaN when fewer than 3 observations or scipy is unavailable.

    Parameters
    ----------
    a, b : array-like
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if len(a) < 3:
        return float("nan")
    try:
        from scipy.stats import wilcoxon as _wilcoxon
        _, p = _wilcoxon(a, b, alternative="greater", zero_method="wilcox")
        return float(p)
    except ImportError:
        print("[WARN] scipy not available - Wilcoxon p-values will be NaN.", file=sys.stderr)
        return float("nan")
    except ValueError:
        return 1.0


def summary_mean_std(summary, model, regime, metric="f1"):
    """Read mean/std from either legacy tuple summaries or nested metric summaries."""
    item = summary.get(model, {}).get(regime)
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return float(item[0]), float(item[1])
    if isinstance(item, dict):
        value = item.get(metric)
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return float(value[0]), float(value[1])
        if isinstance(value, dict) and "mean" in value:
            return float(value["mean"]), float(value.get("std", 0.0))
    return None


def bonferroni(p_values):
    """Bonferroni correction: multiply each p by the number of non-NaN tests.

    Parameters
    ----------
    p_values : list[float]

    Returns
    -------
    list[float]  – corrected p-values, capped at 1.0; NaN preserved.
    """
    m = sum(1 for p in p_values if not math.isnan(p))
    corrected = []
    for p in p_values:
        if math.isnan(p):
            corrected.append(float("nan"))
        else:
            corrected.append(min(1.0, p * m))
    return corrected


def sig_stars(p_bonf):
    """Return significance star string for a Bonferroni-corrected p-value."""
    if math.isnan(p_bonf):
        return "?"
    if p_bonf < 0.01:
        return "**"
    if p_bonf < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# core analysis
# ---------------------------------------------------------------------------

def run_analysis(data):
    """Run the full statistical analysis.

    Parameters
    ----------
    data : dict
        Parsed benchmark JSON.

    Returns
    -------
    dict
        Keys: task, models (list of result dicts), null_mean, null_std.
    """
    task = data.get("args", {}).get("task", "unknown")
    raw = data["raw"]
    summary = data["summary"]

    # Null model fold-level grouped F1
    if NULL_MODEL not in raw:
        raise KeyError(f"Null model '{NULL_MODEL}' not found in raw results.")
    null_f1 = _extract_f1(raw[NULL_MODEL]["grouped"])
    null_arr = np.array(null_f1, dtype=float)
    null_mean = float(np.mean(null_arr))
    null_std = float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else 0.0

    # Collect models (excluding null itself)
    model_names = [m for m in raw if m != NULL_MODEL]

    # First pass: raw stats
    results = []
    raw_p_values = []
    for model in model_names:
        grp_f1 = _extract_f1(raw[model]["grouped"])
        lky_f1 = _extract_f1(raw[model]["leaky"])

        grp_arr = np.array(grp_f1, dtype=float)
        lky_arr = np.array(lky_f1, dtype=float)

        grp_mean = float(np.mean(grp_arr))
        grp_std = float(np.std(grp_arr, ddof=1)) if len(grp_arr) > 1 else 0.0
        lky_mean = float(np.mean(lky_arr))

        # Use summary mean/std if available (more reliable with ddof=0 vs ddof=1 edge cases)
        grouped_summary = summary_mean_std(summary, model, "grouped", metric="f1")
        leaky_summary = summary_mean_std(summary, model, "leaky", metric="f1")
        if grouped_summary is not None:
            grp_mean_s, grp_std_s = grouped_summary
        else:
            grp_mean_s, grp_std_s = grp_mean, grp_std
        if leaky_summary is not None:
            lky_mean_s, _ = leaky_summary
        else:
            lky_mean_s = lky_mean

        cd = cohens_d(grp_arr, null_arr)
        p_raw = wilcoxon_p(grp_arr, null_arr)
        drop = lky_mean_s - grp_mean_s

        results.append({
            "model": model,
            "grouped_mean": grp_mean_s,
            "grouped_std": grp_std_s,
            "leaky_mean": lky_mean_s,
            "leaky_grouped_drop": drop,
            "cohen_d": cd,
            "wilcoxon_p": p_raw,
            "bonferroni_p": float("nan"),  # filled below
            "sig": "?",
        })
        raw_p_values.append(p_raw)

    # Bonferroni correction
    corr = bonferroni(raw_p_values)
    for i, r in enumerate(results):
        r["bonferroni_p"] = corr[i]
        r["sig"] = sig_stars(corr[i])

    # Sort by grouped mean descending
    results.sort(key=lambda x: x["grouped_mean"], reverse=True)

    return {
        "task": task,
        "null_model": NULL_MODEL,
        "null_mean": null_mean,
        "null_std": null_std,
        "models": results,
    }


# ---------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------

def _fmt(v, decimals=4):
    """Format float, handling NaN."""
    if math.isnan(v):
        return "NaN"
    return f"{v:.{decimals}f}"


def print_table(analysis):
    """Print a clean ASCII summary table to stdout."""
    cols = [
        ("Model", 28),
        ("grp_mean", 9),
        ("grp_std", 8),
        ("null_mean", 9),
        ("cohen_d", 8),
        ("wilcox_p", 9),
        ("bonf_p", 9),
        ("sig", 4),
    ]
    sep = "+" + "+".join("-" * (w + 2) for _, w in cols) + "+"
    header = "|" + "|".join(
        f" {name:<{w}} " for name, w in cols
    ) + "|"

    null_mean = analysis["null_mean"]

    print()
    print(f"  Task: {analysis['task'].upper()}   Null model: {NULL_MODEL}   null_mean={null_mean:.4f}")
    print(sep)
    print(header)
    print(sep)
    for r in analysis["models"]:
        row_vals = [
            r["model"][:28],
            _fmt(r["grouped_mean"]),
            _fmt(r["grouped_std"]),
            _fmt(null_mean),
            _fmt(r["cohen_d"]),
            _fmt(r["wilcoxon_p"]),
            _fmt(r["bonferroni_p"]),
            r["sig"],
        ]
        widths = [w for _, w in cols]
        row = "|" + "|".join(
            f" {v:<{w}} " for v, w in zip(row_vals, widths)
        ) + "|"
        print(row)
    print(sep)
    print()


def make_markdown_table(analysis):
    """Return a Markdown table string."""
    null_mean = analysis["null_mean"]
    lines = []
    lines.append(f"**Task**: {analysis['task']}  |  **Null model**: {NULL_MODEL}  |  **null_mean**: {null_mean:.4f}")
    lines.append("")
    header = "| Model | grp_mean | grp_std | null_mean | cohen_d | wilcox_p | bonf_p | sig |"
    lines.append(header)
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in analysis["models"]:
        lines.append(
            f"| {r['model']} | {_fmt(r['grouped_mean'])} | {_fmt(r['grouped_std'])} "
            f"| {_fmt(null_mean)} | {_fmt(r['cohen_d'])} | {_fmt(r['wilcoxon_p'])} "
            f"| {_fmt(r['bonferroni_p'])} | {r['sig']} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

def make_figure(analysis, outdir):
    """Save a horizontal bar chart sorted by grouped F1.

    Parameters
    ----------
    analysis : dict  – output of run_analysis
    outdir   : str   – directory to write figure into
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    models = analysis["models"]  # already sorted by grouped_mean desc
    task = analysis["task"]
    null_mean = analysis["null_mean"]
    null_std = analysis["null_std"]

    names = [r["model"] for r in models]
    means = np.array([r["grouped_mean"] for r in models])
    stds = np.array([r["grouped_std"] for r in models])
    sigs = [r["sig"] for r in models]

    n = len(names)
    y_pos = np.arange(n)

    # Colors: significant models get accent colour
    bar_colors = []
    for s in sigs:
        if s == "**":
            bar_colors.append("#2ecc71")   # green
        elif s == "*":
            bar_colors.append("#f39c12")   # orange
        else:
            bar_colors.append("#5d8aa8")   # steel blue

    fig, ax = plt.subplots(figsize=(9, max(4, 0.55 * n + 1.5)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        align="center",
        color=bar_colors,
        ecolor="#cccccc",
        capsize=4,
        height=0.6,
        error_kw={"linewidth": 1.2},
    )

    # Null model band
    ax.axvline(null_mean, color="#e74c3c", linewidth=1.8, linestyle="--", label=f"Null mean ({null_mean:.3f})")
    ax.axvspan(
        null_mean - null_std,
        null_mean + null_std,
        alpha=0.12,
        color="#e74c3c",
        label=f"Null ±1 SD",
    )

    # Significance stars
    for i, (mean, sig) in enumerate(zip(means, sigs)):
        if sig in ("*", "**"):
            ax.text(
                mean + (stds[i] if not math.isnan(stds[i]) else 0) + 0.005,
                i,
                sig,
                va="center",
                ha="left",
                fontsize=13,
                color="#f1c40f",
                fontweight="bold",
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, color="#e0e0e0", fontsize=9)
    ax.set_xlabel("Grouped macro-F1", color="#e0e0e0", fontsize=11)
    ax.set_title(
        f"Grouped F1 vs Null — {task.upper()} task\n(Bonferroni corrected, ** p<0.01, * p<0.05)",
        color="#ffffff",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")

    # Legend
    legend_patches = [
        mpatches.Patch(color="#2ecc71", label="** p<0.01"),
        mpatches.Patch(color="#f39c12", label="*  p<0.05"),
        mpatches.Patch(color="#5d8aa8", label="ns"),
        plt.Line2D([0], [0], color="#e74c3c", linewidth=1.8, linestyle="--", label=f"Null ({null_mean:.3f})"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower right",
        framealpha=0.25,
        labelcolor="#e0e0e0",
        facecolor="#1a1a2e",
        edgecolor="#444466",
        fontsize=9,
    )

    ax.invert_yaxis()   # highest F1 at top
    ax.set_xlim(left=0)

    plt.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    figpath = os.path.join(outdir, f"grouped_significance_{task}.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return figpath


# ---------------------------------------------------------------------------
# fold-metrics adapter (consolidated binary-strong multi-dataset runner)
# ---------------------------------------------------------------------------

def analyze_fold_metrics(csv_path, baseline="xgboost", metric="line_auroc"):
    """Paired stats from a `fold_metrics.csv` (scripts/run_binary_strong.py).

    Pairs each model against ``baseline`` on matching (seed, fold) cells and runs a
    paired Wilcoxon signed-rank test, Bonferroni correction across models, and
    Cohen's d. ``metric`` defaults to ``line_auroc`` (the independent-unit metric).
    """
    import csv as _csv

    rows = []
    with open(csv_path, newline="") as fh:
        for r in _csv.DictReader(fh):
            rows.append(r)
    if not rows:
        raise ValueError(f"no rows in {csv_path}")

    def key(r):
        return (r.get("seed"), r.get("fold"))

    by_model = {}
    for r in rows:
        v = r.get(metric, "")
        try:
            val = float(v)
        except (TypeError, ValueError):
            val = float("nan")
        by_model.setdefault(r["model"], {})[key(r)] = val

    if baseline not in by_model:
        raise KeyError(f"baseline '{baseline}' not in models: {sorted(by_model)}")
    base = by_model[baseline]

    results, raw_p = [], []
    for model, vals in by_model.items():
        if model == baseline:
            continue
        common = sorted(set(vals) & set(base))
        a = np.array([vals[k] for k in common], dtype=float)
        b = np.array([base[k] for k in common], dtype=float)
        mask = ~(np.isnan(a) | np.isnan(b))
        a, b = a[mask], b[mask]
        p = wilcoxon_p(a, b)
        results.append({
            "model": model,
            "metric": metric,
            "n_pairs": int(len(a)),
            "model_mean": float(np.mean(a)) if len(a) else float("nan"),
            "baseline_mean": float(np.mean(b)) if len(b) else float("nan"),
            "mean_diff": float(np.mean(a - b)) if len(a) else float("nan"),
            "cohen_d": cohens_d(a, b),
            "wilcoxon_p": p,
            "bonferroni_p": float("nan"),
            "sig": "?",
        })
        raw_p.append(p)
    for r, pc in zip(results, bonferroni(raw_p)):
        r["bonferroni_p"] = pc
        r["sig"] = sig_stars(pc)
    results.sort(key=lambda x: (x["model_mean"] if not math.isnan(x["model_mean"]) else -1), reverse=True)
    return {"source": csv_path, "baseline": baseline, "metric": metric, "models": results}


def run_fold_metrics_mode(args):
    analysis = analyze_fold_metrics(args.fold_metrics, baseline=args.baseline, metric=args.metric)
    print(f"\n  Paired vs baseline='{analysis['baseline']}' on metric='{analysis['metric']}'")
    print(f"  {'model':28s} {'n':>3s} {'model':>8s} {'base':>8s} {'diff':>8s} {'cohen_d':>8s} {'bonf_p':>8s} sig")
    for r in analysis["models"]:
        print(f"  {r['model'][:28]:28s} {r['n_pairs']:3d} {_fmt(r['model_mean']):>8} "
              f"{_fmt(r['baseline_mean']):>8} {_fmt(r['mean_diff']):>8} {_fmt(r['cohen_d']):>8} "
              f"{_fmt(r['bonferroni_p']):>8} {r['sig']}")
    outdir = os.path.dirname(os.path.abspath(args.fold_metrics))
    out = os.path.join(outdir, f"stats_paired_{analysis['metric']}.json")

    def _clean(o):
        if isinstance(o, float) and math.isnan(o):
            return None
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        return o

    with open(out, "w", encoding="utf-8") as fh:
        json.dump(_clean(analysis), fh, indent=2)
    print(f"[OK] paired stats saved: {out}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Statistical tests: GNN benchmark models vs null model."
    )
    parser.add_argument(
        "--fold-metrics",
        default=None,
        help="Path to a fold_metrics.csv (binary-strong runner). Enables paired-vs-baseline mode.",
    )
    parser.add_argument("--baseline", default="xgboost", help="Baseline model name for paired mode.")
    parser.add_argument("--metric", default="line_auroc", help="Metric column for paired mode.")
    parser.add_argument(
        "--json",
        default="Results/real_benchmark_binary.json",
        help="Path to benchmark results JSON (output of run_real_benchmark.py).",
    )
    parser.add_argument(
        "--outdir",
        default="Results/figures",
        help="Directory to save figures.",
    )
    args = parser.parse_args()

    # Paired fold-metrics mode (consolidated binary-strong runner output)
    if args.fold_metrics:
        run_fold_metrics_mode(args)
        return

    # Load JSON
    json_path = args.json
    if not os.path.isabs(json_path):
        # Resolve relative to cwd
        json_path = os.path.join(os.getcwd(), json_path)
    if not os.path.isfile(json_path):
        print(f"[ERROR] JSON file not found: {json_path}", file=sys.stderr)
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    # Infer task from args key, fall back to filename
    task = data.get("args", {}).get("task", None)
    if task is None:
        basename = os.path.basename(json_path)
        task = basename.replace("real_benchmark_", "").replace(".json", "")

    # Run analysis
    analysis = run_analysis(data)

    # Print table
    print_table(analysis)

    # Save JSON
    results_dir = os.path.dirname(json_path)
    stats_path = os.path.join(results_dir, f"stats_{task}.json")

    # Convert NaN to None for JSON serialisation
    def _clean(obj):
        if isinstance(obj, float) and math.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(_clean(analysis), fh, indent=2)
    print(f"[OK] Stats JSON saved: {stats_path}")

    # Save Markdown table
    md = make_markdown_table(analysis)
    md_path = os.path.join(results_dir, f"stats_{task}.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"[OK] Markdown table saved: {md_path}")

    # Save figure
    try:
        figpath = make_figure(analysis, args.outdir)
        print(f"[OK] Figure saved: {figpath}")
    except ImportError as exc:
        print(f"[WARN] Could not generate figure ({exc}).", file=sys.stderr)

    print("\nDone.")


if __name__ == "__main__":
    main()
