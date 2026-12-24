#!/bin/bash
# Multi-dataset EDA: UMAP + QC + label distributions on the 88k real table (CPU).
#   sbatch hpc/run_eda.sbatch
#SBATCH --job-name=eda_md
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00

set -uo pipefail
module purge 2>/dev/null || true
module load miniconda3 2>/dev/null || true
eval "$(conda shell.bash hook)" 2>/dev/null || true
conda activate "${CONDA_ENV:-venv-tsgnn}" 2>/dev/null || true
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs results
echo "[eda] start $(date -Is) host=$(hostname)"
python -u scripts/eda_multidataset.py \
  --data "${DATA_PATH:-data/processed/real_multidataset_target.tsv.gz}" \
  --max-cells 25000 --outdir results/eda
echo "[eda] DONE $(date -Is)"
