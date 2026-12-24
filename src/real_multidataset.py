"""Utilities for the real multi-dataset TP53 mutation task.

This module keeps the original ``real_data.py`` Gambardella-only loader intact
and adds the plumbing needed for a leakage-aware Gambardella + SCP542/CCLE task.
Labels come from public cBioPortal CCLE TP53 mutation calls; SCP542 supplies the
single-cell expression and cell-line metadata.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
EXTERNAL_DIR = DATA_DIR / "external"
PROCESSED_DIR = DATA_DIR / "processed"

MUT_SUBTYPES = {
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Frame_Shift_Ins",
    "Frame_Shift_Del",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Splice_Region",
    "Silent",
    "Intron",
}

MULTI3_CLASSES = {"WT", "Missense_Mutation", "Nonsense_Mutation"}


def canonical_cell_line(value: str) -> str:
    """Return a cross-dataset cell-line key.

    CCLE sample IDs usually look like ``BT474_BREAST`` whereas Gambardella uses
    ``BT474``.  We drop the lineage suffix and normalize punctuation so duplicate
    lines cannot leak across datasets.
    """
    text = str(value).strip().upper()
    text = re.sub(r"_[A-Z0-9_]+$", "", text)
    return re.sub(r"[^A-Z0-9]", "", text)


def load_scp542_metadata(path: str | os.PathLike = EXTERNAL_DIR / "SCP542_Metadata.txt") -> pd.DataFrame:
    """Load SCP542 cell metadata downloaded from Single Cell Portal."""
    meta = pd.read_csv(path, sep="\t", skiprows=[1], low_memory=False, keep_default_na=False)
    meta["Cell_line"] = meta["Cell_line"].astype(str)
    meta["canonical_cell_line"] = meta["Cell_line"].map(canonical_cell_line)
    meta["dataset_source"] = "SCP542_CCLE"
    return meta


def _load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def build_cbioportal_tp53_label_table(
    scp_metadata_path: str | os.PathLike = EXTERNAL_DIR / "SCP542_Metadata.txt",
    out_csv: str | os.PathLike = EXTERNAL_DIR / "scp542_tp53_labels_from_cbioportal.csv",
) -> pd.DataFrame:
    """Build one TP53 label per SCP542 cell line from cBioPortal CCLE studies.

    Preference is given to ``ccle_broad_2019`` when a line is present in both
    studies.  A line with zero TP53 mutation rows in a cBioPortal sample list is
    labeled WT.  A line with multiple TP53 mutation classes is marked
    ``MULTI_TP53`` and excluded from single-label classification tasks.
    """
    meta = load_scp542_metadata(scp_metadata_path)
    scp_lines = sorted(meta["Cell_line"].unique())
    cell_counts = meta.groupby("Cell_line").size().rename("n_cells").reset_index()

    study_specs = [
        (
            "ccle_broad_2019",
            EXTERNAL_DIR / "cbioportal_ccle_broad_2019_all_sample_ids.json",
            EXTERNAL_DIR / "cbioportal_ccle_broad_2019_tp53_mutations.json",
        ),
        (
            "cellline_ccle_broad",
            EXTERNAL_DIR / "cbioportal_cellline_ccle_broad_all_sample_ids.json",
            EXTERNAL_DIR / "cbioportal_cellline_ccle_broad_tp53_mutations.json",
        ),
    ]
    samples_by_study: dict[str, set[str]] = {}
    mutations_by_study: dict[str, dict[str, list[dict]]] = {}
    for study, samples_path, muts_path in study_specs:
        samples_by_study[study] = set(_load_json(samples_path))
        by_sample: dict[str, list[dict]] = defaultdict(list)
        for row in _load_json(muts_path):
            by_sample[row["sampleId"]].append(row)
        mutations_by_study[study] = by_sample

    rows = []
    for line in scp_lines:
        if line in samples_by_study["ccle_broad_2019"]:
            study = "ccle_broad_2019"
        elif line in samples_by_study["cellline_ccle_broad"]:
            study = "cellline_ccle_broad"
        else:
            rows.append(
                {
                    "Cell_line": line,
                    "canonical_cell_line": canonical_cell_line(line),
                    "mutation_status": "NOT_IN_CCLE",
                    "mutation_source": "none",
                    "tp53_variant_count": 0,
                    "tp53_variant_types": "",
                    "tp53_protein_changes": "",
                    "usable_single_label": False,
                    "drop_reason": "not present in cBioPortal CCLE sample lists",
                }
            )
            continue

        muts = mutations_by_study[study].get(line, [])
        if not muts:
            status = "WT"
            usable = True
            reason = ""
        else:
            types = sorted({m.get("mutationType") or "UNKNOWN" for m in muts})
            if len(types) == 1:
                status = types[0]
                usable = True
                reason = ""
            else:
                status = "MULTI_TP53"
                usable = False
                reason = "multiple TP53 mutation classes: " + ",".join(types)

        rows.append(
            {
                "Cell_line": line,
                "canonical_cell_line": canonical_cell_line(line),
                "mutation_status": status,
                "mutation_source": study,
                "tp53_variant_count": len(muts),
                "tp53_variant_types": ";".join(sorted({m.get("mutationType") or "" for m in muts})),
                "tp53_protein_changes": ";".join(
                    sorted({m.get("proteinChange") or "" for m in muts if m.get("proteinChange")})
                ),
                "usable_single_label": usable,
                "drop_reason": reason,
            }
        )

    labels = pd.DataFrame(rows).merge(cell_counts, on="Cell_line", how="left")
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out_csv, index=False)
    return labels


def load_fischer_targets(path: str | os.PathLike = EXTERNAL_DIR / "fischer_p53_targets.txt") -> list[str]:
    """Load fixed Fischer p53 target genes as uppercase symbols."""
    with Path(path).open() as handle:
        genes = [line.strip().upper() for line in handle if line.strip()]
    # Keep order but remove duplicates.
    return list(dict.fromkeys(genes))


def summarize_labels(df: pd.DataFrame, label_col: str = "mutation_status") -> dict:
    """Summarize cells, cell lines, and dataset sources per class."""
    if df.empty:
        return {}
    source_col = "dataset_source" if "dataset_source" in df.columns else None
    grouped = df.groupby(label_col, dropna=False)
    out = {}
    for label, sub in grouped:
        row = {
            "n_cells": int(len(sub)),
            "n_cell_lines": int(sub["canonical_cell_line"].nunique()),
        }
        if source_col:
            row["n_dataset_sources"] = int(sub[source_col].nunique())
            row["dataset_sources"] = sorted(map(str, sub[source_col].unique()))
        out[str(label)] = row
    return out


def task_frame(
    df: pd.DataFrame,
    task: str,
    min_lines_per_class: int = 3,
    label_col: str = "mutation_status",
) -> tuple[pd.DataFrame, dict]:
    """Return a single-label classification frame and a task audit dict."""
    work = df.copy()
    initial = len(work)

    invalid = {"NOT_IN_CCLE", "MULTI_TP53", "UNKNOWN", "", "nan"}
    work[label_col] = work[label_col].astype(str)
    work = work[~work[label_col].isin(invalid)].copy()

    if task == "binary":
        work[label_col] = np.where(work[label_col] == "WT", "WT", "Mutant")
        allowed = {"WT", "Mutant"}
        drop_reason = "not WT or a usable TP53 mutation class"
    elif task == "multi3":
        allowed = MULTI3_CLASSES
        drop_reason = "not in {WT, Missense_Mutation, Nonsense_Mutation}"
        work = work[work[label_col].isin(allowed)].copy()
    elif task in {"multiclass", "extended"}:
        line_counts = work.groupby(label_col)["canonical_cell_line"].nunique()
        allowed = set(line_counts[line_counts >= min_lines_per_class].index)
        drop_reason = f"class has fewer than {min_lines_per_class} canonical cell lines"
        work = work[work[label_col].isin(allowed)].copy()
    else:
        raise ValueError(f"unknown task: {task}")

    classes = sorted(work[label_col].unique())
    audit = {
        "task": task,
        "initial_cells": int(initial),
        "usable_cells": int(len(work)),
        "dropped_cells": int(initial - len(work)),
        "classes": classes,
        "drop_reason": drop_reason,
        "class_summary": summarize_labels(work, label_col),
    }
    return work, audit


def write_json(path: str | os.PathLike, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def counter_to_dict(counter: Counter) -> dict[str, int]:
    return {str(k): int(v) for k, v in counter.items()}


def line_level_label_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """Return canonical cell lines with conflicting labels across datasets."""
    rows = []
    for line, sub in df.groupby("canonical_cell_line"):
        labels = sorted(set(map(str, sub["mutation_status"].dropna())))
        sources = sorted(set(map(str, sub.get("dataset_source", pd.Series(dtype=str)).dropna())))
        if len(labels) > 1:
            rows.append({"canonical_cell_line": line, "labels": ";".join(labels), "dataset_sources": ";".join(sources)})
    return pd.DataFrame(rows)


def gene_columns(df: pd.DataFrame, metadata_cols: Iterable[str]) -> list[str]:
    meta = set(metadata_cols)
    return [c for c in df.columns if c not in meta]
