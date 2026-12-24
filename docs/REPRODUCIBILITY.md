# Reproducibility Guide

## 1. Environment

Create a clean Python environment and install the PyTorch build appropriate for
the machine. Then install `requirements.txt`.

The reported HPC run used:

```text
GPU: NVIDIA A100 80GB PCIe, MIG 4g.40gb
PyTorch: 2.11.0+cu130
Seeds: 42, 123, 777
Outer folds: 5
```

The included `requirements.txt` is a nominal NumPy-1 compatible environment;
the result manifest records the newer cluster stack used for the final run.

## 2. Validate the split logic

```bash
python -m pip install -r requirements-ci.txt
python -m pytest
```

These tests use synthetic data and assert:

- zero line overlap across train, validation, and test;
- complete outer-fold test coverage;
- removal of the grouping key from model features;
- correct line-level split summaries.

## 3. Prepare data

Follow [`data/README.md`](../data/README.md). Verify the processed table:

```bash
shasum -a 256 data/processed/real_multidataset_target.tsv.gz
```

Expected SHA-256:

```text
ce162ea9e2e86ac31d126fe39a82543a927e6ec54cb8dafcd5aa0dce787c0de9
```

## 4. Run the primary benchmark

Use the command in the root README or:

```bash
PROJECT_ROOT="$PWD" sbatch hpc/run_binary_multidataset.sbatch
```

The runner writes:

- `config.json`;
- `manifest.json`;
- `dataset_summary.json`;
- `fold_metrics.csv`;
- `aggregate_metrics.json`;
- per-fold split, graph, metric, and prediction artifacts.

## 5. Run sensitivity analyses

Leave one dataset out:

```bash
python scripts/run_binary_strong.py \
  --split-mode lodo \
  --models "gcn_meanpool,signed_sheaf,hypergraph_sheafpool,identity_gnn" \
  --seeds 42,123 \
  --outdir results/lodo
```

Within breast cancer:

```bash
python scripts/run_binary_strong.py \
  --filter-col Cancer_type \
  --filter-value "Breast Cancer" \
  --models "gcn_meanpool,signed_sheaf,hypergraph_sheafpool,identity_gnn" \
  --seeds 42,123,777 \
  --outdir results/within_breast
```

## 6. Finalize statistics and figures

```bash
python scripts/finalize_binary.py --help
python scripts/statistical_tests.py --help
python scripts/plot_binary_strong.py --help
python scripts/explain_binary_strong.py --help
```

Run manifests and compact outputs from the reported execution are retained in
`results/`.

## Determinism limits

Seeds are fixed across Python, NumPy, and PyTorch where supported. Exact floating
point parity is not guaranteed across PyTorch, CUDA, GPU, PyG, and XGBoost
versions. The expected scientific conclusion should be stable even when the last
decimal digits differ.
