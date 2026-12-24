# Leakage-Controlled TP53 Classification from Single-Cell Transcriptomics

Final clean repository for a graph-learning benchmark on **TP53 WT-vs-Mutant
classification from single-cell RNA sequencing data**.

The project asks a deliberately narrow question: does a gene graph add useful
predictive signal beyond the expression features themselves when evaluation is
performed on **previously unseen cell lines**?

The answer is scientifically useful, even though it is not the answer originally
expected. Single-cell expression in the curated p53 panel contains a real,
moderate predictive signal, but the tested graph topology contributes little and
no graph model significantly outperforms a strong flat baseline.

> **Scope.** This is a research benchmark, not a diagnostic model or a
> clinical decision-support system.

![Credibility ladder](results/figures/credibility_ladder.png)

## Final Results

The primary benchmark uses 3 seeds x 5 grouped folds. The independent evaluation
unit is the cell line, not the individual cell.

| Model | Line-level AUROC | 95% CI | Interpretation |
|---|---:|---:|---|
| Signed sheaf network | **0.828** | 0.758-0.897 | Best individual graph model |
| Hypergraph identity | 0.826 | 0.765-0.897 | Higher-order representation without useful propagation |
| Identity GNN | 0.824 | 0.764-0.898 | No message passing; nearly ties the best model |
| XGBoost | 0.795 | 0.746-0.845 | Strong feature-only baseline |
| Message-passing GNNs | 0.60-0.66 | - | GCN, GAT, GraphSAGE, and related variants |
| Permutation null | 0.463 | 0.377-0.551 | Labels permuted across cell lines |

The signed-sheaf advantage over XGBoost is not significant after correction for
multiple model comparisons. Ablations also show that shuffling edge signs barely
changes performance and removing graph edges costs only about 0.02 AUROC.

## Dataset and Evaluation

The full data build integrates:

- 88,789 single cells from two public studies;
- 219 canonical cell lines before task-specific filtering;
- 324 genes from the curated Fischer p53 target panel;
- TP53 calls derived from CCLE/cBioPortal;
- 36,686 cells and 206 cell lines in the capped final binary benchmark.

Every outer fold is grouped by `canonical_cell_line`. Standardization and graph
construction are fitted on training cells only. Validation and test cell lines
are disjoint from training, and line-level metrics are treated as primary.

Additional stress tests include:

- leave-one-dataset-out transfer;
- a within-breast single-tissue analysis;
- dataset-source and cancer-type confound oracles;
- label-permutation controls;
- graph topology and edge-sign ablations;
- bootstrap confidence intervals and corrected paired comparisons;
- SHAP and Integrated Gradients explainability.

See [Methodology](docs/METHODOLOGY.md), [Results](docs/RESULTS.md), and
[Data availability](data/README.md) for details.

## Repository Structure

```text
.
├── .github/workflows/       # lightweight regression tests
├── configs/                 # selected final and HPO configurations
├── data/                    # schema and acquisition instructions; no raw data
├── docs/                    # methodology, results, reproducibility, report
├── hpc/                     # portable SLURM entry points
├── presentation/            # final project presentation
├── results/
│   ├── grouped_cv/          # primary 3-seed x 5-fold result summaries
│   ├── lodo/                # leave-one-dataset-out summaries
│   ├── within_breast/       # single-tissue sensitivity analysis
│   └── figures/             # selected report-ready figures
├── scripts/                 # build, train, HPO, explain, plot, and statistics
├── src/                     # models, batching, metrics, and split utilities
├── tests/                   # leakage regression tests
└── requirements.txt
```

## Included Content

- Final leakage-controlled binary benchmark runner.
- GCN, GAT, GraphSAGE, GIN, Transformer, hypergraph, identity, and signed-sheaf
  architectures.
- Train-only preprocessing and graph construction.
- Fixed-graph GPU batching for large cell-by-gene matrices.
- XGBoost and permutation-null baselines.
- HPO, explainability, plotting, ensemble, and statistical-analysis scripts.
- Reproducibility manifests, aggregate metrics, fold metrics, figures, slides,
  and a technical report.
- Synthetic demo-data generator and automated grouped-split tests.

## Excluded Content

The following are intentionally not versioned:

- raw or processed transcriptomic matrices;
- downloaded CCLE/cBioPortal payloads;
- model checkpoints and Optuna databases;
- per-cell predictions and large fold artifacts;
- SLURM logs, caches, temporary archives, and local paths;
- exploratory or superseded pipelines.

These files are large, derived from third-party resources, or unnecessary for
reviewing and reproducing the final methodology.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch Geometric extensions must match the installed PyTorch and CUDA versions.
For GPU runs, install the appropriate PyTorch/PyG wheels for the target machine
before installing the remaining packages.

For a CUDA-enabled Conda environment:

```bash
conda env create -f environment.yml
conda activate tp53-gnn
```

For the lightweight split tests only:

```bash
python -m pip install -r requirements-ci.txt
python -m pytest
```

## Synthetic Smoke Test

Generate a small scRNA-seq-like table with line-level labels:

```bash
python scripts/make_demo_data.py
```

Then exercise the final runner:

```bash
python scripts/run_binary_strong.py \
  --data data/demo_tp53.tsv.gz \
  --task binary \
  --group-col canonical_cell_line \
  --models identity_gnn \
  --no-xgboost \
  --device cpu \
  --smoke \
  --outdir results/demo_smoke
```

The demo checks execution only. Its metrics have no biological meaning.

## Reproducing the Primary Benchmark

After building `data/processed/real_multidataset_target.tsv.gz`, run:

```bash
python scripts/run_binary_strong.py \
  --data data/processed/real_multidataset_target.tsv.gz \
  --task binary \
  --group-col canonical_cell_line \
  --seeds 42,123,777 \
  --folds 5 \
  --graph-mode spearman_signed \
  --graph-max-cells 40000 \
  --max-cells-per-line 200 \
  --epochs 100 \
  --patience 20 \
  --hidden 128 \
  --batch-size 1024 \
  --permute-null \
  --models "gcn_meanpool,gcn_weighted_meanpool,gat_meanpool,gatv2_meanpool,sage_meanpool,gin_meanpool,transformer_meanpool,identity_gnn,signed_sheaf,hyper_meanpool,hypergraph_identity,sheafpool_net,hypergraph_sheafpool" \
  --outdir results/binary_multidataset
```

The reported run used an NVIDIA A100 80 GB MIG partition. Exact arguments,
versions, hashes, and timestamps are stored in
[`results/grouped_cv/manifest.json`](results/grouped_cv/manifest.json).

On SLURM:

```bash
PROJECT_ROOT="$PWD" sbatch hpc/run_binary_multidataset.sbatch
```

See [Reproducibility](docs/REPRODUCIBILITY.md) for the complete sequence.
The pre-publication checks are recorded in
[Submission validation](docs/VALIDATION.md).

## Main Scientific Conclusion

The honest evaluation changes the interpretation of the project:

1. TP53-associated expression signal is real and survives multiple controls.
2. Generalization across laboratories is weaker than pooled grouped CV.
3. The graph structure does not provide a robust advantage over the features.
4. Roughly one third of the most predictive genes also encode lineage or dataset
   structure.
5. The result is promising but underpowered and is not clinical-grade.

## Reports and Presentation

- [Technical report](docs/technical_report.pdf)
- [Final presentation](presentation/TP53_GNN_benchmark_slides.pdf)
- [Machine-readable grouped-CV results](results/grouped_cv/)

## Attribution

This repository is a leakage-controlled extension and audit of the original
[`scRNAseq-GNN-binary-tp53`](https://github.com/tommasoravasio/scRNAseq-GNN-binary-tp53)
project. The original MIT copyright notice is retained in
[`LICENSE`](LICENSE). The benchmark redesign, multi-dataset evaluation,
controls, ablations, and final analysis were developed by Lorenzo De Santis.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
