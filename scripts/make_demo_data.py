#!/usr/bin/env python3
"""Generate a tiny synthetic table that follows the benchmark input schema.

The output is intended only for execution smoke tests. It has no biological
meaning and must not be used to assess model quality.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_demo(n_lines: int, cells_per_line: int, n_genes: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    gene_names = [f"DEMO_GENE_{i:03d}" for i in range(n_genes)]

    for line_idx in range(n_lines):
        label = "WT" if line_idx % 3 == 0 else "Missense_Mutation"
        line = f"DEMO_{line_idx:03d}"
        source = "demo_a" if line_idx % 2 == 0 else "demo_b"
        cancer = "demo_tissue_a" if line_idx % 4 < 2 else "demo_tissue_b"
        line_offset = rng.normal(0.0, 0.6, size=n_genes)
        if label != "WT":
            line_offset[: max(2, n_genes // 5)] += 0.5

        expression = rng.normal(line_offset, 1.0, size=(cells_per_line, n_genes))
        for cell_idx, vector in enumerate(expression):
            row = {
                "NAME": f"{line}_CELL_{cell_idx:03d}",
                "Cell_line": line,
                "canonical_cell_line": line,
                "dataset_source": source,
                "Pool_ID": "demo",
                "Cancer_type": cancer,
                "mutation_status": label,
                "mutation_source": "synthetic",
                "tp53_variant_count": 0 if label == "WT" else 1,
                "tp53_variant_types": "" if label == "WT" else label,
                "tp53_protein_changes": "",
                "usable_single_label": True,
                "drop_reason": "",
                "n_cells": cells_per_line,
            }
            row.update(dict(zip(gene_names, vector.astype(float))))
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/demo_tp53.tsv.gz")
    parser.add_argument("--lines", type=int, default=40)
    parser.add_argument("--cells-per-line", type=int, default=8)
    parser.add_argument("--genes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.lines < 20:
        raise ValueError("--lines must be at least 20 for grouped smoke tests")
    frame = build_demo(args.lines, args.cells_per_line, args.genes, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, sep="\t", index=False, compression="gzip")
    print(
        f"Wrote {out}: {len(frame)} cells, "
        f"{frame['canonical_cell_line'].nunique()} lines, {args.genes} genes"
    )


if __name__ == "__main__":
    main()
