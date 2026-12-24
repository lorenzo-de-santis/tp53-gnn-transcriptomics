# Methodology

## Scientific question

Can graph-based inductive bias improve TP53 WT-vs-Mutant classification from
single-cell expression when the model must generalize to cell lines it has never
seen?

## Why grouping is mandatory

TP53 status is assigned at the cell-line level. Thousands of cells may inherit
the same label from one line and share a strong line-specific expression
signature. A random cell split therefore places near-replicates in both train and
test sets and lets the model identify the cell line instead of learning mutation
biology.

All final splits are grouped by `canonical_cell_line`. Cross-dataset aliases are
canonicalized before splitting, and group disjointness is asserted in code.

## Feature space

The benchmark uses 324 genes from the curated Fischer p53 target panel. The
fixed biological panel avoids full-data highly-variable-gene selection and
supports harmonization across the two source studies.

## Fold protocol

For each of 3 seeds and 5 outer folds:

1. Hold out complete cell lines with `StratifiedGroupKFold`.
2. Carve a group-disjoint validation set from the remaining lines.
3. Fit z-score statistics on training cells only.
4. Build the gene graph using training cells only.
5. Use validation for early stopping and model selection.
6. Evaluate once on the outer held-out lines.
7. Average probabilities within each cell line for the primary metrics.

## Models

- GCN and weighted GCN
- GAT and GATv2
- GraphSAGE
- GIN
- graph Transformer
- identity/no-message-passing network
- signed sheaf network
- sheaf pooling
- hypergraph mean pooling
- hypergraph identity
- hypergraph-sheaf pooling
- XGBoost feature baseline

## Controls

- line-level label permutation;
- cancer-type and dataset-source oracles;
- leave-one-dataset-out transfer;
- within-breast evaluation;
- identity, random, topology-removal, and edge-sign ablations;
- bootstrap confidence intervals at the cell-line level;
- paired Wilcoxon tests with Bonferroni correction;
- SHAP and signed Integrated Gradients.

## Primary endpoint

Line-level AUROC is primary. Cell-level metrics are secondary because cells from
one line are not independent biological units.
