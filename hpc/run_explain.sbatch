#!/bin/bash
# Explainability on the consolidated binary multi-dataset model (GPU-enabled).
# Picks up results/hpo_binary/best_params.json if present (run after HPO).
#   sbatch hpc/run_explain.sbatch
#SBATCH --job-name=explain
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00

set -uo pipefail
module purge 2>/dev/null || true
module load miniconda3 2>/dev/null || true
eval "$(conda shell.bash hook)" 2>/dev/null || true
conda activate "${CONDA_ENV:-venv-tsgnn}" 2>/dev/null || true
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p logs results
echo "[explain] start $(date -Is) host=$(hostname)"
python -u scripts/explain_binary_strong.py \
  --data "${DATA_PATH:-data/processed/real_multidataset_target.tsv.gz}" \
  --model "${EXPLAIN_MODEL:-signed_sheaf}" \
  ${EXPLAIN_IGNORE_HPO:+--ignore-hpo} \
  --epochs 80 --patience 15 --ig-cells 3000 --topk 30 \
  --max-cells-per-line 200 --graph-max-cells 40000 \
  --outdir "${EXPLAIN_OUTDIR:-results/explain_binary}"
echo "[explain] DONE $(date -Is)"
