# Results and Interpretation

## Primary grouped benchmark

The capped binary task contains 36,686 cells from 206 canonical cell lines:
150 Mutant and 56 WT.

| Model | Line AUROC | 95% CI | Line AP |
|---|---:|---:|---:|
| Signed sheaf | 0.828 | 0.758-0.897 | 0.914 |
| Hypergraph identity | 0.826 | 0.765-0.897 | 0.911 |
| Identity GNN | 0.824 | 0.764-0.898 | 0.911 |
| XGBoost | 0.795 | 0.746-0.845 | 0.897 |
| Permutation null | 0.463 | 0.377-0.551 | - |

Across 15 paired folds, the signed-sheaf mean improvement over XGBoost is
0.033 AUROC. The uncorrected Wilcoxon p-value is 0.0042, but the
14-comparison Bonferroni-adjusted p-value is 0.0585. The improvement is therefore
not statistically significant under the pre-specified correction.

## What is supported

- Expression from the curated p53 panel contains learnable TP53-associated
  signal.
- The signal is well above the line-permuted null.
- Cancer-type and dataset-source alone do not reproduce the result.
- A similar signal remains in the within-breast analysis.
- Transfer to a held-out dataset remains above chance, although it is weaker.

## What is not supported

- A robust advantage from graph topology.
- A statistically significant improvement over XGBoost.
- A clinical-grade classifier.
- Reliable TP53 mutation-subtype classification from the available number of
  independent cell lines.

## Graph ablations

For the signed-sheaf family, shuffling edge signs barely changes AUROC. Removing
edges reduces performance by only about 0.02, while the identity network nearly
ties the best graph model. Standard message-passing networks perform worse,
typically around 0.60-0.66 line AUROC.

![Graph ablations](../results/figures/ablation_panel.png)

## Confounding and explainability

XGBoost attributions recover p53-axis genes including TP53, MDM2, BAX, SFN,
CDKN1A, and RPS27L. The top features are significantly enriched for p53 biology,
but roughly one third also predict cancer type and about 37% predict dataset
source. The learned signal is therefore a mixture of p53 biology and residual
lineage/protocol structure.

![SHAP top genes](../results/figures/shap_top_genes.png)

## Honest conclusion

Single-cell expression in the Fischer p53 panel predicts TP53 WT-vs-Mutant
status with a real but moderate line-level signal. The gene-graph structure does
not materially drive the result, and the available independent sample size is
insufficient for fine architectural or mutation-subtype claims.
