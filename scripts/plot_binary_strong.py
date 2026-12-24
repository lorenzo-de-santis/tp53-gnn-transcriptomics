#!/usr/bin/env python3
"""Plot figures from a binary-strong multi-dataset run directory.

Consumes the outputs of scripts/run_binary_strong.py:
  <indir>/fold_metrics.csv          (per seed,fold,model: line_* and test_* metrics + confusion_matrix)
  <indir>/aggregate_metrics.json    (per model: *_mean / *_std)
  <indir>/folds/.../predictions.csv (per fold,model cell-level predictions -> calibration)

Produces (in <indir>/figures by default):
  agg_line_auroc.png           line AUROC mean+/-std per model (baseline/oracle highlighted)
  line_vs_cell_auroc.png       independent-unit (line) vs cell-level AUROC
  per_model_confusion_<m>.png  summed confusion matrix across folds for top model
  calibration_<m>.png          reliability curve for the top model (pooled test cells)

Usage:
  python scripts/plot_binary_strong.py --indir results/binary_multidataset_<jobid>
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BG, PANEL, FG = "#1a1a2e", "#16213e", "#e0e0e0"


def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#aaaaaa")
    for s in ax.spines.values():
        s.set_edgecolor("#444466")


def bar_metric(agg, metric, outpath, title):
    rows = [r for r in agg if not np.isnan(r.get(f"{metric}_mean", float("nan")))]
    rows.sort(key=lambda r: r[f"{metric}_mean"])
    names = [r["model"] for r in rows]
    means = np.array([r[f"{metric}_mean"] for r in rows])
    stds = np.array([r.get(f"{metric}_std", 0.0) for r in rows])
    colors = ["#e67e22" if n == "xgboost" else ("#9b59b6" if "oracle" in n else "#5d8aa8") for n in names]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.55 * len(names) + 1.5)))
    fig.patch.set_facecolor(BG)
    ax.barh(np.arange(len(names)), means, xerr=stds, color=colors, ecolor="#cccccc", capsize=4, height=0.6)
    ax.axvline(0.5, color="#e74c3c", ls="--", lw=1.5, label="chance (0.5)")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, color=FG, fontsize=9)
    ax.set_xlabel(metric.replace("_", " "), color=FG)
    ax.set_title(title, color="#ffffff", fontweight="bold")
    ax.legend(facecolor=BG, edgecolor="#444466", labelcolor=FG, loc="lower right", fontsize=8)
    _style(ax)
    plt.tight_layout()
    fig.savefig(outpath, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def line_vs_cell(agg, outpath):
    rows = [r for r in agg if not np.isnan(r.get("line_auroc_mean", float("nan")))
            and not np.isnan(r.get("test_auroc_mean", float("nan")))]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    fig.patch.set_facecolor(BG)
    for r in rows:
        x, y = r["test_auroc_mean"], r["line_auroc_mean"]
        c = "#e67e22" if r["model"] == "xgboost" else "#5d8aa8"
        ax.scatter(x, y, s=70, color=c, edgecolor="#dddddd", zorder=3)
        ax.annotate(r["model"], (x, y), color=FG, fontsize=8, xytext=(4, 4), textcoords="offset points")
    lim = [0.3, 1.0]
    ax.plot(lim, lim, color="#888888", ls=":", lw=1)
    ax.axhline(0.5, color="#e74c3c", ls="--", lw=1)
    ax.axvline(0.5, color="#e74c3c", ls="--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("cell-level AUROC", color=FG)
    ax.set_ylabel("line-level AUROC (independent unit)", color=FG)
    ax.set_title("Line-level vs cell-level AUROC", color="#ffffff", fontweight="bold")
    _style(ax)
    plt.tight_layout()
    fig.savefig(outpath, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def confusion_fig(fold_df, model, classes, outpath):
    sub = fold_df[(fold_df["model"] == model) & fold_df["confusion_matrix"].notna()]
    if sub.empty:
        return False
    total = None
    for cm in sub["confusion_matrix"]:
        arr = np.array(ast.literal_eval(cm) if isinstance(cm, str) else cm, dtype=float)
        total = arr if total is None else total + arr
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    fig.patch.set_facecolor(BG)
    im = ax.imshow(total, cmap="magma")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, color=FG)
    ax.set_yticklabels(classes, color=FG)
    ax.set_xlabel("predicted", color=FG)
    ax.set_ylabel("true", color=FG)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(total[i, j]), ha="center", va="center",
                    color="#ffffff" if total[i, j] < total.max() / 2 else "#000000", fontsize=9)
    ax.set_title(f"Confusion (summed folds): {model}", color="#ffffff", fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig(outpath, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return True


def calibration_fig(indir, model, outpath, n_bins=10):
    preds = list(Path(indir).glob(f"folds/**/{model}/predictions.csv"))
    if not preds:
        return False
    frames = [pd.read_csv(p) for p in preds]
    df = pd.concat(frames, ignore_index=True)
    if "prob_Mutant" not in df.columns or "y_true" not in df.columns:
        return False
    p = df["prob_Mutant"].to_numpy(dtype=float)
    y = (df["y_true"].astype(str) == "Mutant").astype(int).to_numpy()
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    fig.patch.set_facecolor(BG)
    ax.plot([0, 1], [0, 1], ls=":", color="#888888", label="perfect")
    ax.plot(xs, ys, "-o", color="#2ecc71", label=model)
    ax.set_xlabel("mean predicted P(Mutant)", color=FG)
    ax.set_ylabel("observed fraction Mutant", color=FG)
    ax.set_title(f"Calibration (pooled test cells): {model}", color="#ffffff", fontweight="bold", fontsize=10)
    ax.legend(facecolor=BG, edgecolor="#444466", labelcolor=FG, fontsize=8)
    _style(ax)
    plt.tight_layout()
    fig.savefig(outpath, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True, help="a binary-strong run directory")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    indir = Path(args.indir)
    outdir = Path(args.outdir) if args.outdir else indir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    agg = json.loads((indir / "aggregate_metrics.json").read_text())
    fold_df = pd.read_csv(indir / "fold_metrics.csv")
    summary = json.loads((indir / "dataset_summary.json").read_text())
    classes = summary.get("classes", ["Mutant", "WT"])

    bar_metric(agg, "line_auroc", outdir / "agg_line_auroc.png", "Line-level AUROC by model (grouped CV)")
    bar_metric(agg, "line_average_precision", outdir / "agg_line_ap.png", "Line-level AP by model")
    line_vs_cell(agg, outdir / "line_vs_cell_auroc.png")

    top = max(agg, key=lambda r: r.get("line_auroc_mean", -1))["model"]
    made = []
    if confusion_fig(fold_df, top, classes, outdir / f"confusion_{top}.png"):
        made.append(f"confusion_{top}.png")
    if calibration_fig(indir, top, outdir / f"calibration_{top}.png"):
        made.append(f"calibration_{top}.png")

    print(f"[plot] wrote figures to {outdir} (top model={top}); extra={made}")


if __name__ == "__main__":
    main()
