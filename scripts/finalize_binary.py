#!/usr/bin/env python3
"""Assemble the final integrated comparison for a binary-strong run.

Reads a run directory produced by scripts/run_binary_strong.py and writes
RESULTS_BINARY_MULTIDATASET.md: one table comparing every model (GNNs + XGBoost)
on line-level metrics, plus the metadata confound oracles (dataset_source,
Cancer_type) averaged across folds, plus the chance reference. Also emits a
machine-readable results_binary_summary.json.

Usage:
  python scripts/finalize_binary.py --indir results/binary_multidataset_<jobid>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def load_oracles(indir: Path):
    """Average confound-oracle line-level metrics across all fold summaries."""
    acc = defaultdict(lambda: defaultdict(list))  # feature -> metric -> [values]
    for sp in indir.glob("folds/**/summary_metrics.json"):
        try:
            d = json.loads(sp.read_text())
        except Exception:
            continue
        oracles = d.get("split_summary", {}).get("confound_oracles", {})
        for feat, payload in oracles.items():
            line = payload.get("line_level", {})
            for m in ("auroc", "average_precision", "balanced_accuracy", "f1_macro"):
                v = line.get(m)
                if v is not None:
                    acc[feat][m].append(float(v))
    out = {}
    for feat, metrics in acc.items():
        out[feat] = {m: (float(np.mean(v)), float(np.std(v))) for m, v in metrics.items()}
    return out


def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


def bootstrap_ci(values, n_boot=5000, seed=0):
    """Fallback CI: percentile bootstrap over per-fold metric values.

    NOTE: this resamples fold means, which understates uncertainty (folds share
    lines across seeds). Prefer `line_bootstrap_ci` (resamples the independent unit
    — cell lines) whenever per-line predictions are available.
    """
    v = np.array([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _auc(y, s):
    """AUROC of positive==Mutant from labels y (str) and score s (P(Mutant))."""
    from sklearn.metrics import roc_auc_score
    yb = (np.asarray(y).astype(str) == "Mutant").astype(int)
    if yb.min() == yb.max():
        return float("nan")
    return float(roc_auc_score(yb, np.asarray(s, dtype=float)))


def line_bootstrap_ci(indir, model, n_boot=2000, seed=0):
    """Bootstrap AUROC CI by resampling the INDEPENDENT UNIT (cell lines).

    Pools per-line predictions across folds/seeds (averaging a line's P(Mutant)
    over its test appearances), then resamples the unique lines with replacement.
    Returns (point_auroc, lo, hi, n_lines) or None if per-line preds are missing.
    """
    files = list(Path(indir).glob(f"folds/**/{model}/line_level_predictions.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "prob_Mutant" not in df.columns or "canonical_cell_line" not in df.columns:
        return None
    per_line = df.groupby("canonical_cell_line").agg(
        y_true=("y_true", "first"), prob=("prob_Mutant", "mean")).reset_index()
    y = per_line["y_true"].to_numpy()
    s = per_line["prob"].to_numpy(dtype=float)
    n = len(per_line)
    point = _auc(y, s)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a = _auc(y[idx], s[idx])
        if not np.isnan(a):
            aucs.append(a)
    if len(aucs) < 50:
        return (point, float("nan"), float("nan"), n)
    return (point, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), n)


def kind_of(model):
    if model == "xgboost":
        return "baseline (XGB)"
    if model == "xgb_permnull":
        return "null (permuted)"
    if model.startswith("oracle:"):
        return "metadata-oracle"
    return "GNN"


def fold_values(indir, metric="line_auroc"):
    """Per-model list of fold-level metric values from fold_metrics.csv."""
    fm = pd.read_csv(indir / "fold_metrics.csv")
    out = {}
    for model, sub in fm.groupby("model"):
        out[model] = pd.to_numeric(sub[metric], errors="coerce").tolist()
    return out


def credibility_ladder(rows, summary, outpath):
    """Horizontal bar of line-level AUROC for every candidate on one axis:
    chance (0.5), permutation null, metadata oracles, XGBoost, and the GNNs —
    with line-level bootstrap CIs. The single figure a skeptical reviewer wants."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    rs = [r for r in rows if not np.isnan(r["line_auroc"][0])][::-1]  # worst at bottom
    names = [r["name"] for r in rs]
    means = np.array([r["line_auroc"][0] for r in rs])
    color = {"GNN": "#5d8aa8", "baseline (XGB)": "#e67e22",
             "null (permuted)": "#888888", "metadata-oracle": "#9b59b6"}
    colors = [color.get(r["kind"], "#5d8aa8") for r in rs]
    xerr = np.array([[max(m - (lo if not np.isnan(lo) else m), 0),
                      max((hi if not np.isnan(hi) else m) - m, 0)]
                     for r, m in zip(rs, means) for lo, hi in [r["line_auroc_ci"]]]).T

    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rs) + 1.5))
    fig.patch.set_facecolor("#1a1a2e"); ax.set_facecolor("#16213e")
    ax.barh(np.arange(len(rs)), means, xerr=xerr, color=colors, ecolor="#cccccc",
            capsize=3, height=0.62, error_kw={"linewidth": 1.1})
    ax.axvline(0.5, color="#e74c3c", ls="--", lw=1.6, label="chance (0.5)")
    null_row = next((r for r in rs if r["kind"] == "null (permuted)"), None)
    if null_row:
        ax.axvline(null_row["line_auroc"][0], color="#aaaaaa", ls=":", lw=1.4, label="permutation null")
    ax.set_yticks(np.arange(len(rs))); ax.set_yticklabels(names, color="#e0e0e0", fontsize=8)
    ax.set_xlabel("line-level AUROC (95% CI over cell lines)", color="#e0e0e0")
    ax.set_xlim(0.4, 1.0)
    ax.set_title(f"Credibility ladder — {summary.get('cells')} cells / "
                 f"{summary.get('n_groups')} lines", color="#fff", fontweight="bold")
    ax.tick_params(colors="#aaaaaa")
    for s in ax.spines.values():
        s.set_edgecolor("#444466")
    handles = [mpatches.Patch(color=c, label=k) for k, c in color.items()]
    ax.legend(handles=handles, loc="lower right", facecolor="#1a1a2e",
              edgecolor="#444466", labelcolor="#e0e0e0", fontsize=7)
    plt.tight_layout()
    fig.savefig(outpath, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--out", default="RESULTS_BINARY_MULTIDATASET.md")
    args = ap.parse_args()
    indir = Path(args.indir)

    agg = json.loads((indir / "aggregate_metrics.json").read_text())
    summary = json.loads((indir / "dataset_summary.json").read_text())
    oracles = load_oracles(indir)
    fvals = fold_values(indir, "line_auroc")

    rows = []
    for r in agg:
        lb = line_bootstrap_ci(indir, r["model"])           # resample lines (preferred)
        if lb is not None:
            _, lo, hi, n_lines = lb
            ci, ci_method, n_unit = (lo, hi), "lines", n_lines
        else:
            ci, ci_method, n_unit = bootstrap_ci(fvals.get(r["model"], [])), "folds", None
        rows.append({
            "name": r["model"],
            "kind": kind_of(r["model"]),
            "ci_method": ci_method,
            "n_lines": n_unit,
            "line_auroc": (r.get("line_auroc_mean", float("nan")), r.get("line_auroc_std", 0.0)),
            "line_auroc_ci": ci,
            "line_ap": (r.get("line_average_precision_mean", float("nan")), r.get("line_average_precision_std", 0.0)),
            "line_bacc": (r.get("line_balanced_accuracy_mean", float("nan")), r.get("line_balanced_accuracy_std", 0.0)),
            "line_f1": (r.get("line_f1_macro_mean", float("nan")), r.get("line_f1_macro_std", 0.0)),
        })
    for feat, m in oracles.items():
        rows.append({
            "name": f"oracle:{feat}",
            "kind": "metadata-oracle",
            "ci_method": "n/a",
            "n_lines": None,
            "line_auroc": m.get("auroc", (float("nan"), 0.0)),
            "line_auroc_ci": (float("nan"), float("nan")),
            "line_ap": m.get("average_precision", (float("nan"), 0.0)),
            "line_bacc": m.get("balanced_accuracy", (float("nan"), 0.0)),
            "line_f1": m.get("f1_macro", (float("nan"), 0.0)),
        })
    rows.sort(key=lambda r: (r["line_auroc"][0] if not np.isnan(r["line_auroc"][0]) else -1), reverse=True)

    lines = [
        "# Final Binary Comparison — multi-dataset TP53 (WT vs Mutant, grouped CV)",
        "",
        f"- run dir: `{indir.as_posix()}`",
        f"- cells: {summary.get('cells')}  |  groups ({summary.get('group_col')}): {summary.get('n_groups')}  "
        f"|  genes: {summary.get('genes')}",
        f"- dataset sources: {', '.join(summary.get('dataset_sources', []))}",
        f"- classes: {', '.join(summary.get('classes', []))}",
        "",
        "All metrics are **line-level** (predicted probabilities averaged per `canonical_cell_line`,",
        "the independent biological unit), mean ± std across folds×seeds. Chance AUROC = 0.500.",
        "",
        "| model | kind | line AUROC | 95% CI | CI unit | line AP | line bAcc | line macro F1 |",
        "| --- | --- | ---: | ---: | :-: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lo, hi = r["line_auroc_ci"]
        ci = "—" if np.isnan(lo) else f"[{lo:.3f}, {hi:.3f}]"
        unit = r.get("ci_method", "folds")
        if unit == "lines" and r.get("n_lines"):
            unit = f"{r['n_lines']} lines"
        lines.append(f"| {r['name']} | {r['kind']} | {fmt(*r['line_auroc'])} | {ci} | {unit} | {fmt(*r['line_ap'])} "
                     f"| {fmt(*r['line_bacc'])} | {fmt(*r['line_f1'])} |")
    lines += [
        "",
        "## How to read this",
        "- **metadata oracles** predict the label from `dataset_source` / `Cancer_type` alone (fit on",
        "  train, evaluated on test). They bound how much apparent performance is explainable by",
        "  dataset/tissue structure rather than TP53 biology.",
        "- A model is only credible **above** both the chance line (0.5) and the metadata oracles.",
        "- XGBoost is the strong non-graph baseline; the GNN earns its place only if it matches/beats it.",
        "",
        "_Generated by scripts/finalize_binary.py. Paired stats: `scripts/statistical_tests.py "
        f"--fold-metrics {indir.as_posix()}/fold_metrics.csv`. Figures: `scripts/plot_binary_strong.py "
        f"--indir {indir.as_posix()}`._",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")

    json_out = indir / "results_binary_summary.json"
    json_out.write_text(json.dumps({"dataset": summary, "rows": rows, "oracles": oracles}, indent=2, default=list))
    fig_path = indir / "credibility_ladder.png"
    try:
        credibility_ladder(rows, summary, fig_path)
        print(f"[finalize] wrote credibility_ladder.png")
    except Exception as e:
        print(f"[finalize] ladder figure skipped ({type(e).__name__}: {e})")
    print(f"[finalize] wrote {args.out} and {json_out}")
    top = rows[0]
    print(f"[finalize] best by line AUROC: {top['name']} ({top['kind']}) "
          f"AUROC={top['line_auroc'][0]:.3f}")


if __name__ == "__main__":
    main()
