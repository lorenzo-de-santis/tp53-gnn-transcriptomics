#!/bin/bash
# =============================================================================
# Honest leakage-free BINARY (WT vs Mutant) TP53 benchmark on the real
# multi-dataset table (Gambardella 2022 + SCP542/CCLE), grouped by canonical
# cell line. GPU-enabled when the cluster grants a GPU.
#
#   smoke gate:  SMOKE=1 sbatch hpc/run_binary_multidataset.sbatch
#   real run:    sbatch hpc/run_binary_multidataset.sbatch
# =============================================================================
#SBATCH --job-name=binmd
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00

set -uo pipefail
module purge 2>/dev/null || true
module load miniconda3 2>/dev/null || true
eval "$(conda shell.bash hook)" 2>/dev/null || true
conda activate "${CONDA_ENV:-venv-tsgnn}" 2>/dev/null || true

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs results

DATA="${DATA_PATH:-data/processed/real_multidataset_target.tsv.gz}"
echo "[job] start $(date -Is) host=$(hostname) python=$(which python) job=${SLURM_JOB_ID:-local}"
echo "[job] data=$DATA exists=$(test -f $DATA && echo yes || echo NO)"

if [ "${SMOKE:-0}" = "1" ]; then
  echo "[job] SMOKE run"
  python -u scripts/run_binary_strong.py --smoke --task binary \
    --data "$DATA" --group-col canonical_cell_line \
    --models "hypergraph_sheafpool,gcn_meanpool" \
    --outdir "results/binary_smoke_${SLURM_JOB_ID:-local}"
else
  echo "[job] REAL binary run"
  python -u scripts/run_binary_strong.py --task binary \
    --data "$DATA" --group-col canonical_cell_line \
    --seeds 42,123,777 --folds 5 \
    --graph-mode spearman_signed --graph-max-cells 40000 \
    --max-cells-per-line 200 \
    --epochs 120 --patience 20 --hidden 128 --batch-size 256 \
    --models "gcn_meanpool,gcn_weighted_meanpool,gat_meanpool,gatv2_meanpool,sage_meanpool,gin_meanpool,transformer_meanpool,identity_gnn,signed_sheaf,hyper_meanpool,hypergraph_identity,sheafpool_net,hypergraph_sheafpool" \
    --outdir "results/binary_multidataset_${SLURM_JOB_ID:-local}"
fi
echo "[job] DONE $(date -Is)"
