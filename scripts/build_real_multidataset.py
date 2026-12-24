#!/usr/bin/env python3
"""Build the real Gambardella + SCP542 TP53 target-gene dataset.

Outputs a tabular cell x gene matrix with metadata columns kept explicit.  This
is intentionally separate from the original pipeline so the Gambardella-only
loader and historical scripts remain reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from real_multidataset import (  # noqa: E402
    build_cbioportal_tp53_label_table,
    canonical_cell_line,
    line_level_label_conflicts,
    load_fischer_targets,
    summarize_labels,
    task_frame,
    write_json,
)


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


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def export_scp542_if_needed(args) -> None:
    out = Path(args.scp542_target_tsv)
    if out.exists() and not args.force:
        return
    exporter = REPO / "scripts" / "export_scp542_target_expression.R"
    if not exporter.exists():
        raise FileNotFoundError(
            f"Missing {exporter}. It is required to rebuild {out}; keep the existing "
            "processed TSV or restore the SCP542 export script before forcing a rebuild."
        )
    cmd = [
        "Rscript",
        str(exporter),
        "--rds",
        args.scp542_rds,
        "--metadata",
        args.scp542_metadata,
        "--labels",
        args.scp542_labels,
        "--targets",
        args.targets,
        "--out",
        args.scp542_target_tsv,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO, check=True)


def load_ensembl_symbol_map(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    table = pd.read_csv(p, sep="\t")
    if not {"ensembl_id", "gene_symbol"}.issubset(table.columns):
        raise ValueError(f"{path} must contain ensembl_id and gene_symbol columns")
    table["ensembl_id"] = table["ensembl_id"].astype(str).str.split(".").str[0]
    table["gene_symbol"] = table["gene_symbol"].astype(str).str.upper()
    table = table[(table["ensembl_id"] != "") & (table["gene_symbol"] != "")]
    return dict(zip(table["ensembl_id"], table["gene_symbol"]))


def load_gambardella_target_frame(
    h5ad_path: str,
    targets: list[str],
    ensembl_symbol_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    import scanpy as sc

    print("Loading Gambardella:", h5ad_path)
    adata = sc.read_h5ad(h5ad_path)
    adata.var_names_make_unique()

    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
    elif "raw_counts" in adata.layers:
        adata.X = adata.layers["raw_counts"].copy()

    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.log1p(adata)

    ensembl_symbol_map = ensembl_symbol_map or {}
    selected_upper: list[str] = []
    selected_var: list[str] = []
    target_set = set(targets)

    # Gambardella stores Ensembl IDs as var_names.  Prefer the explicit
    # Ensembl->HGNC map when direct symbol matching is not possible.
    seen_symbols: set[str] = set()
    for var_name in map(str, adata.var_names):
        var_key = var_name.split(".")[0]
        symbol = ensembl_symbol_map.get(var_key, var_name).upper()
        if symbol in target_set and symbol not in seen_symbols:
            selected_upper.append(symbol)
            selected_var.append(var_name)
            seen_symbols.add(symbol)

    if not selected_var:
        raise RuntimeError("No Fischer target genes found in Gambardella h5ad var_names")

    sub = adata[:, selected_var].copy()
    X = _dense(sub.X).astype(np.float32, copy=False)
    df = pd.DataFrame(X, columns=selected_upper, index=sub.obs_names)

    obs = sub.obs.copy()
    if "Cell_line" not in obs.columns:
        raise KeyError("Gambardella h5ad missing obs['Cell_line']")
    label_col = "mutation_status" if "mutation_status" in obs.columns else "TP53_status"
    if label_col not in obs.columns:
        raise KeyError("Gambardella h5ad missing mutation_status/TP53_status")

    meta = pd.DataFrame(index=sub.obs_names)
    meta["NAME"] = sub.obs_names.astype(str)
    meta["Cell_line"] = obs["Cell_line"].astype(str).values
    meta["canonical_cell_line"] = meta["Cell_line"].map(canonical_cell_line)
    meta["dataset_source"] = "Gambardella_2022"
    meta["Pool_ID"] = "NA"
    meta["Cancer_type"] = "Breast Cancer"
    meta["mutation_status"] = obs[label_col].astype(str).values
    meta["mutation_source"] = "local_gambardella_tp53_h5ad"
    meta["tp53_variant_count"] = np.where(meta["mutation_status"].isin(["WT", "NOT_IN_CCLE"]), 0, 1)
    meta["tp53_variant_types"] = np.where(meta["mutation_status"].isin(["WT", "NOT_IN_CCLE"]), "", meta["mutation_status"])
    meta["tp53_protein_changes"] = obs["TP53_HGVSp"].astype(str).values if "TP53_HGVSp" in obs.columns else ""
    meta["usable_single_label"] = ~meta["mutation_status"].isin(["NOT_IN_CCLE", "MULTI_TP53", "nan"])
    meta["drop_reason"] = np.where(meta["usable_single_label"], "", "not usable as a single TP53 class")
    meta["n_cells"] = meta.groupby("Cell_line")["Cell_line"].transform("size").astype(int)

    out = pd.concat([meta.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    info = {
        "source": "Gambardella_2022",
        "n_cells": int(out.shape[0]),
        "n_cell_lines": int(out["canonical_cell_line"].nunique()),
        "n_target_genes_present": int(len(selected_upper)),
    }
    return out, info


def read_scp542_target_frame(path: str) -> tuple[pd.DataFrame, dict]:
    print("Loading SCP542 target matrix:", path)
    df = pd.read_csv(path, sep="\t", compression="infer", low_memory=False, keep_default_na=False)
    df["canonical_cell_line"] = df["canonical_cell_line"].astype(str).map(canonical_cell_line)
    df["dataset_source"] = "SCP542_CCLE"
    if "usable_single_label" in df.columns:
        df["usable_single_label"] = df["usable_single_label"].astype(str).str.lower().isin(["true", "1", "yes"])
    info = {
        "source": "SCP542_CCLE",
        "n_cells": int(df.shape[0]),
        "n_cell_lines": int(df["canonical_cell_line"].nunique()),
        "n_target_genes_present": int(len([c for c in df.columns if c not in META_COLS])),
    }
    return df, info


def write_markdown_report(path: Path, payload: dict) -> None:
    lines = [
        "# Real Multi-Dataset Build Report",
        "",
        "## Inputs",
    ]
    for item in payload["inputs"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## Dataset Summary",
    ]
    for ds in payload["dataset_summaries"]:
        lines.append(
            f"- {ds['source']}: {ds['n_cells']} cells, {ds['n_cell_lines']} canonical cell lines, "
            f"{ds['n_target_genes_present']} target genes present"
        )
    lines += [
        "",
        f"Combined matrix: {payload['combined']['n_cells']} cells x {payload['combined']['n_genes']} genes",
        f"Canonical cell lines: {payload['combined']['n_cell_lines']}",
        f"Dataset sources: {', '.join(payload['combined']['dataset_sources'])}",
        "",
        "## Label Summary",
    ]
    for cls, row in payload["label_summary"].items():
        lines.append(
            f"- {cls}: {row['n_cells']} cells, {row['n_cell_lines']} cell lines, "
            f"{row.get('n_dataset_sources', 0)} dataset source(s)"
        )
    if payload["conflicting_lines"]:
        lines += ["", "## Dropped Conflicting Canonical Lines"]
        for row in payload["conflicting_lines"]:
            lines.append(f"- {row['canonical_cell_line']}: labels={row['labels']}; sources={row['dataset_sources']}")
    lines += ["", "## Task Eligibility"]
    for task, audit in payload["task_audits"].items():
        classes = ", ".join(audit["classes"])
        lines.append(f"- {task}: {audit['usable_cells']} cells kept, {audit['dropped_cells']} dropped; classes: {classes}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gambardella-h5ad", default="data/gambardella_tp53.h5ad")
    parser.add_argument("--scp542-rds", default="CCLE_scRNAseq_github/CCLE_heterogeneity_Rfiles/CCLE_scRNAseq_CPM.RDS")
    parser.add_argument("--scp542-metadata", default="data/external/SCP542_Metadata.txt")
    parser.add_argument("--scp542-labels", default="data/external/scp542_tp53_labels_from_cbioportal.csv")
    parser.add_argument("--scp542-target-tsv", default="data/processed/scp542_target_expression.tsv.gz")
    parser.add_argument("--targets", default="data/external/fischer_p53_targets.txt")
    parser.add_argument("--ensembl-symbol-map", default="data/external/ensembl_hgnc_from_scp542_gene_locus.tsv")
    parser.add_argument("--out", default="data/processed/real_multidataset_target.tsv.gz")
    parser.add_argument("--summary-json", default="results/real_multidataset_build_summary.json")
    parser.add_argument("--report-md", default="REAL_MULTIDATASET_BUILD_REPORT.md")
    parser.add_argument("--join", choices=["inner"], default="inner")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    build_cbioportal_tp53_label_table(args.scp542_metadata, args.scp542_labels)
    export_scp542_if_needed(args)

    targets = load_fischer_targets(args.targets)
    ensembl_symbol_map = load_ensembl_symbol_map(args.ensembl_symbol_map)
    scp, scp_info = read_scp542_target_frame(args.scp542_target_tsv)
    gamb, gamb_info = load_gambardella_target_frame(args.gambardella_h5ad, targets, ensembl_symbol_map)

    scp_genes = [c for c in scp.columns if c not in META_COLS]
    gamb_genes = [c for c in gamb.columns if c not in META_COLS]
    common_genes = [g for g in targets if g in set(scp_genes) and g in set(gamb_genes)]
    if not common_genes:
        raise RuntimeError("No common target genes between SCP542 and Gambardella")
    print("Common target genes:", len(common_genes))

    scp = scp[META_COLS + common_genes]
    gamb = gamb[META_COLS + common_genes]
    combined = pd.concat([gamb, scp], axis=0, ignore_index=True)

    conflicts = line_level_label_conflicts(combined)
    if not conflicts.empty:
        bad = set(conflicts["canonical_cell_line"])
        combined["drop_reason"] = np.where(
            combined["canonical_cell_line"].isin(bad),
            "conflicting mutation labels across dataset sources",
            combined["drop_reason"].fillna(""),
        )
        combined = combined[~combined["canonical_cell_line"].isin(bad)].copy()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out, sep="\t", index=False, compression="infer")
    print("Wrote:", args.out, combined.shape)

    task_audits = {}
    for task in ["binary", "multi3", "multiclass"]:
        _, audit = task_frame(combined, task=task, min_lines_per_class=3)
        task_audits[task] = audit

    payload = {
        "inputs": [
            args.gambardella_h5ad,
            args.scp542_rds,
            args.scp542_metadata,
            args.scp542_labels,
            args.targets,
            args.ensembl_symbol_map,
        ],
        "dataset_summaries": [gamb_info, scp_info],
        "combined": {
            "path": args.out,
            "n_cells": int(combined.shape[0]),
            "n_genes": int(len(common_genes)),
            "n_cell_lines": int(combined["canonical_cell_line"].nunique()),
            "dataset_sources": sorted(map(str, combined["dataset_source"].unique())),
            "genes": common_genes,
        },
        "label_summary": summarize_labels(combined),
        "conflicting_lines": conflicts.to_dict(orient="records"),
        "task_audits": task_audits,
    }
    write_json(args.summary_json, payload)
    write_markdown_report(Path(args.report_md), payload)
    print("Wrote:", args.summary_json)
    print("Wrote:", args.report_md)


if __name__ == "__main__":
    main()
