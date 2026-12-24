#!/bin/bash
# Honest hyperparameter search for binary multi-dataset TP53 (GPU-enabled).
# Test lines held out before HPO; objective = val line-AUROC. SMOKE=1 for a fast check.
#   sbatch hpc/run_hpo_binary.sbatch
#SBATCH --job-name=hpo_bin
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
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
echo "[hpo] start $(date -Is) host=$(hostname)"
if [ "${SMOKE:-0}" = "1" ]; then
  python -u scripts/run_hpo_binary.py \
    --data "${DATA_PATH:-data/processed/real_multidataset_target.tsv.gz}" \
    --smoke --outdir "results/hpo_binary_smoke_${SLURM_JOB_ID:-local}"
else
  python -u scripts/run_hpo_binary.py \
    --data "${DATA_PATH:-data/processed/real_multidataset_target.tsv.gz}" \
    --trials 30 --inner-folds 3 --epochs 80 --patience 15 \
    --max-cells-per-line 200 --graph-max-cells 40000 \
    --search-space configs/hpo_binary_search_space.json \
    --outdir results/hpo_binary
fi
echo "[hpo] DONE $(date -Is)"
