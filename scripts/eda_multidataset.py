#!/usr/bin/env python3
"""Exploratory data analysis for the real multi-dataset TP53 table.

Loads data/processed/real_multidataset_target.tsv.gz and produces:
  * label-distribution charts (cells & cell lines per class, per dataset_source),
  * PCA explained-variance and PC1/PC2 plots,
  * target-gene Spearman correlation and graph degree/edge-weight diagnostics,
  * a UMAP (on a capped subsample) colored by dataset_source, Cancer_type,
    mutation_status, and the top-N cell lines -- the visual evidence of why a
    per-cell split leaks (cells cluster by line/dataset) and a grouped split is hard,
  * an EDA report (EDA_REPORT.md) with the key counts and a batch-structure note.

Usage:
  python scripts/eda_multidataset.py --outdir results/eda --max-cells 20000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from real_multidataset import gene_columns  # noqa: E402

# Keep EDA independent from the training stack. Importing the benchmark runner just
# for META_COLS pulls in torch/torch_geometric, which is unnecessary for plotting.
META_COLS = [
    "NAME",
    "Cell_line",
    "canonical_cell_line",
    "dataset_source",
    "Pool_ID",
    "Cancer_type",
    "mutation_status",
    "mutation_source",
    "tp53_variant_count",
    "tp53_variant_types",
    "tp53_protein_changes",
    "usable_single_label",
    "drop_reason",
    "n_cells",
]

BG, PANEL, FG = "#1a1a2e", "#16213e", "#e0e0e0"


def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#aaaaaa")
    for s in ax.spines.values():
        s.set_edgecolor("#444466")


def dist_charts(df, outdir):
    made = []
    for col, fname, title in [
        ("mutation_status", "dist_by_class.png", "Cells / cell lines per mutation_status"),
        ("dataset_source", "dist_by_source.png", "Cells / cell lines per dataset_source"),
        ("Cancer_type", "dist_by_cancer.png", "Cells per Cancer_type (top 15)"),
    ]:
        if col not in df.columns:
            continue
        cells = df.groupby(col).size().sort_values(ascending=False)
        lines = df.groupby(col)["canonical_cell_line"].nunique().reindex(cells.index)
        if col == "Cancer_type":
            cells = cells.head(15)
            lines = lines.reindex(cells.index)
        fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(cells) + 1)))
        fig.patch.set_facecolor(BG)
        y = np.arange(len(cells))
        ax.barh(y, cells.values, color="#5d8aa8", label="cells")
        for i, (c, l) in enumerate(zip(cells.values, lines.values)):
            ax.text(c, i, f"  {int(c)} ({int(l)} lines)", va="center", color=FG, fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(cells.index, color=FG, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, color="#ffffff", fontweight="bold")
        _style(ax)
        plt.tight_layout()
        fig.savefig(outdir / fname, dpi=150, facecolor=BG, bbox_inches="tight")
        plt.close(fig)
        made.append(fname)
    return made


def umap_figs(df, genes, outdir, max_cells, seed):
    try:
        import scanpy as sc
        import anndata as ad
    except Exception as e:  # pragma: no cover
        print(f"[eda] scanpy/anndata unavailable ({e}); skipping UMAP", flush=True)
        return []
    work = df
    if len(df) > max_cells:
        work = df.sample(max_cells, random_state=seed)
    X = work[genes].to_numpy(dtype=np.float32)
    adata = ad.AnnData(X=X, obs=work[[c for c in META_COLS if c in work.columns]].reset_index(drop=True))
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=30)
    sc.pp.neighbors(adata, n_neighbors=15)
    sc.tl.umap(adata)
    coords = adata.obsm["X_umap"]
    made = []
    for col in ["dataset_source", "Cancer_type", "mutation_status"]:
        if col not in adata.obs:
            continue
        cats = adata.obs[col].astype(str)
        uniq = sorted(cats.unique())
        if len(uniq) > 18:  # keep the legend readable: top categories + an "other" bucket
            top = cats.value_counts().head(18).index
            cats = cats.where(cats.isin(top), other="other")
            uniq = sorted(cats.unique())
        cmap = plt.get_cmap("tab20", max(len(uniq), 1))
        fig, ax = plt.subplots(figsize=(8.6, 6.2))
        fig.patch.set_facecolor(BG)
        for i, u in enumerate(uniq):
            m = (cats == u).to_numpy()
            ax.scatter(coords[m, 0], coords[m, 1], s=4, color=cmap(i), label=u, alpha=0.6, linewidths=0)
        ax.set_title(f"UMAP by {col}", color="#ffffff", fontweight="bold")
        ax.set_xlabel("UMAP1", color=FG)
        ax.set_ylabel("UMAP2", color=FG)
        # Always show the legend; place it OUTSIDE the axes (right) so it is never
        # dropped for high-cardinality columns (e.g. Cancer_type) nor occludes points.
        ncol = 2 if len(uniq) > 10 else 1
        ax.legend(markerscale=3, fontsize=7, facecolor=BG, edgecolor="#444466",
                  labelcolor=FG, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  ncol=ncol, framealpha=0.3, borderaxespad=0.0)
        _style(ax)
        plt.tight_layout()
        fname = f"umap_{col}.png"
        fig.savefig(outdir / fname, dpi=150, facecolor=BG, bbox_inches="tight")
        plt.close(fig)
        made.append(fname)
    return made


def pca_figs(df, genes, outdir, max_cells, seed):
    """PCA figures analogous to the thesis EDA, on the final target-gene table."""
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except Exception as e:  # pragma: no cover
        print(f"[eda] sklearn unavailable ({e}); skipping PCA", flush=True)
        return []

    work = df
    if len(work) > max_cells:
        work = work.sample(max_cells, random_state=seed)
    X = work[genes].to_numpy(dtype=np.float32)
    X = StandardScaler().fit_transform(X)
    n_comp = int(min(X.shape[0] - 1, X.shape[1]))
    if n_comp < 2:
        return []
    pca = PCA(n_components=n_comp, random_state=seed)
    coords = pca.fit_transform(X)
    ratio = pca.explained_variance_ratio_
    cum = np.cumsum(ratio)
    x = np.arange(1, len(ratio) + 1)
    made = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.patch.set_facecolor(BG)
    axes[0].plot(x, ratio, color="#e9c46a", lw=1.8)
    axes[0].set_yscale("log")
    axes[0].set_title("PCA explained variance ratio", color="#ffffff", fontweight="bold")
    axes[0].set_xlabel("Principal component", color=FG)
    axes[0].set_ylabel("Variance ratio (log)", color=FG)
    axes[1].plot(x, cum, color="#2a9d8f", lw=1.8)
    axes[1].axhline(0.8, color="#d1495b", ls="--", lw=1.2)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("PCA cumulative explained variance", color="#ffffff", fontweight="bold")
    axes[1].set_xlabel("Principal component", color=FG)
    axes[1].set_ylabel("Cumulative variance", color=FG)
    for ax in axes:
        _style(ax)
    plt.tight_layout()
    fname = "pca_explained_variance.png"
    fig.savefig(outdir / fname, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    made.append(fname)

    for col in ["dataset_source", "mutation_status"]:
        if col not in work.columns:
            continue
        cats = work[col].astype(str).reset_index(drop=True)
        uniq = sorted(cats.unique())
        cmap = plt.get_cmap("tab20", len(uniq))
        fig, ax = plt.subplots(figsize=(6.6, 5.6))
        fig.patch.set_facecolor(BG)
        for i, u in enumerate(uniq):
            m = (cats == u).to_numpy()
            ax.scatter(coords[m, 0], coords[m, 1], s=5, color=cmap(i), label=u, alpha=0.65, linewidths=0)
        ax.set_title(f"PCA PC1/PC2 by {col}", color="#ffffff", fontweight="bold")
        ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}%)", color=FG)
        ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}%)", color=FG)
        if len(uniq) <= 20:
            ax.legend(markerscale=3, fontsize=7, facecolor=BG, edgecolor="#444466",
                      labelcolor=FG, loc="best")
        _style(ax)
        plt.tight_layout()
        fname = f"pca_{col}.png"
        fig.savefig(outdir / fname, dpi=150, facecolor=BG, bbox_inches="tight")
        plt.close(fig)
        made.append(fname)
    return made


def correlation_graph_figs(df, genes, outdir, max_cells, seed, threshold=0.15):
    """Target-gene correlation and graph diagnostics for reporting graph construction."""
    try:
        from scipy.stats import rankdata
    except Exception as e:  # pragma: no cover
        print(f"[eda] scipy unavailable ({e}); skipping correlation graph diagnostics", flush=True)
        return []

    work = df
    if len(work) > max_cells:
        work = work.sample(max_cells, random_state=seed)
    X = work[genes].to_numpy(dtype=np.float32)
    Xr = np.apply_along_axis(rankdata, 0, X).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.corrcoef(Xr, rowvar=False)
    rho = np.nan_to_num(np.asarray(rho, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(rho, 0.0)
    iu = np.triu_indices(len(genes), k=1)
    vals = rho[iu]
    edge_mask = np.abs(vals) >= threshold
    edge_vals = vals[edge_mask]
    adj = np.abs(rho) >= threshold
    degree = adj.sum(axis=0)
    made = []

    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.patch.set_facecolor(BG)
    ax.hist(vals, bins=70, color="#5d8aa8", alpha=0.80)
    ax.axvline(threshold, color="#d1495b", ls="--", lw=1.2)
    ax.axvline(-threshold, color="#d1495b", ls="--", lw=1.2)
    ax.set_title("Spearman correlation distribution (target genes)", color="#ffffff", fontweight="bold")
    ax.set_xlabel("Gene-gene Spearman rho", color=FG)
    ax.set_ylabel("Pair count", color=FG)
    _style(ax)
    plt.tight_layout()
    fname = "correlation_distribution_target_genes.png"
    fig.savefig(outdir / fname, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    made.append(fname)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor(BG)
    axes[0].hist(edge_vals if len(edge_vals) else [0.0], bins=50, color="#e76f51", alpha=0.85)
    axes[0].set_title(f"Edge weights |rho| >= {threshold}", color="#ffffff", fontweight="bold")
    axes[0].set_xlabel("Signed edge weight", color=FG)
    axes[0].set_ylabel("Edge count", color=FG)
    axes[1].hist(degree, bins=30, color="#2a9d8f", alpha=0.85)
    axes[1].set_title("Graph degree distribution", color="#ffffff", fontweight="bold")
    axes[1].set_xlabel("Degree", color=FG)
    axes[1].set_ylabel("Gene count", color=FG)
    for ax in axes:
        _style(ax)
    plt.tight_layout()
    fname = "graph_edge_weight_degree.png"
    fig.savefig(outdir / fname, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    made.append(fname)
    return made


def write_report(df, genes, outdir, figs):
    lines = ["# Multi-Dataset EDA Report", ""]
    lines.append(f"- cells: {len(df)}")
    lines.append(f"- genes (features): {len(genes)}")
    lines.append(f"- canonical cell lines: {df['canonical_cell_line'].nunique()}")
    lines.append(f"- dataset sources: {', '.join(sorted(map(str, df['dataset_source'].unique())))}")
    lines.append("")
    lines.append("## mutation_status (cells / lines)")
    g = df.groupby("mutation_status").agg(cells=("NAME", "size"),
                                          lines=("canonical_cell_line", "nunique")).sort_values("cells", ascending=False)
    for cls, row in g.iterrows():
        lines.append(f"- {cls}: {int(row['cells'])} cells, {int(row['lines'])} lines")
    lines.append("")
    lines.append("## Batch / leakage note")
    lines.append("- Cells cluster strongly by cell line and dataset source (see `umap_dataset_source.png`).")
    lines.append("- Because the TP53 label is constant within a cell line, a per-cell split lets a model")
    lines.append("  recognize the line/cluster and recover the label without learning mutation biology.")
    lines.append("- The honest evaluation therefore groups by `canonical_cell_line` (leave-cell-lines-out).")
    lines.append("- PCA/UMAP figures are exploratory visualizations only; they are not used to fit")
    lines.append("  the benchmark model or graph.")
    lines.append("")
    lines.append("## Figures")
    for f in figs:
        lines.append(f"- `{f}`")
    (outdir / "EDA_REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/real_multidataset_target.tsv.gz")
    ap.add_argument("--outdir", default="results/eda")
    ap.add_argument("--max-cells", type=int, default=20000)
    ap.add_argument("--corr-threshold", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.max_cells = min(args.max_cells, 1500)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, sep="\t", compression="infer", low_memory=False)
    genes = gene_columns(df, META_COLS)
    print(f"[eda] {len(df)} cells x {len(genes)} genes, {df['canonical_cell_line'].nunique()} lines", flush=True)

    figs = dist_charts(df, outdir)
    figs += pca_figs(df, genes, outdir, args.max_cells, args.seed)
    figs += correlation_graph_figs(df, genes, outdir, args.max_cells, args.seed, args.corr_threshold)
    figs += umap_figs(df, genes, outdir, args.max_cells, args.seed)
    write_report(df, genes, outdir, figs)
    print(f"[eda] wrote {outdir} ({len(figs)} figures)", flush=True)


if __name__ == "__main__":
    main()
