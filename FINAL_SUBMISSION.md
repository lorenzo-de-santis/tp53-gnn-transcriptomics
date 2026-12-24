# Final GitHub Submission

This folder is the publication-ready version of the TP53 single-cell
transcriptomics benchmark.

## Publication scope

The submission keeps the final, defensible workflow:

- multi-dataset TP53 data integration;
- leave-cell-lines-out evaluation;
- train-only preprocessing and graph construction;
- GNN, sheaf, hypergraph, identity, and XGBoost comparisons;
- permutation, confound, transfer, tissue-stratum, and ablation controls;
- statistical uncertainty and explainability;
- final machine-readable results and selected figures.

Exploratory, obsolete, duplicated, machine-specific, and large intermediate
artifacts were intentionally removed.

## Data policy

No expression matrix is included. The repository provides source references,
expected schema, checksums for the processed table used in the reported run, and
the build code that is available. Users must obtain source data under the
original providers' terms.

## Result policy

Only compact aggregate artifacts needed to audit the claims are included:

- fold metrics;
- aggregate metrics;
- bootstrap and paired-test summaries;
- run manifests;
- selected publication figures.

Per-cell predictions and checkpoints can be regenerated and are excluded.

## Validation completed

- grouped-split regression tests;
- Python compilation of tracked source and scripts;
- CLI validation for the primary runner and static compilation of all runners;
- end-to-end CPU smoke execution on a generated synthetic dataset;
- JSON parse checks;
- Markdown link checks;
- large-file and secret scans;
- Git ignore verification;
- clean one-repository layout.
