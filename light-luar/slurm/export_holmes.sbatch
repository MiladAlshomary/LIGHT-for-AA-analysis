#!/bin/bash
#SBATCH --job-name=export-holmes
#SBATCH --account=aip-cfwelch
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Exports trained checkpoints for Holmes probing (scripts/export_holmes_model.py --verify) into
# $LIGHT_DATA/holmes/models/<experiment_id>.
# Usage (from light-luar/): sbatch slurm/export_holmes.sbatch <experiment_id> [experiment_id ...]

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
activate_venv "$VENV"
export PYTHONPATH="$LUAR:$LUAR/src:${PYTHONPATH:-}"
cd "$LUAR"
for EXPERIMENT_ID in "$@"; do
    CHECKPOINT=$(ls "$LIGHT_DATA"/output/"$EXPERIMENT_ID"/lightning_logs/version_0/checkpoints/*.ckpt | head -1)
    echo "[export] $EXPERIMENT_ID from $CHECKPOINT"
    python scripts/export_holmes_model.py "$CHECKPOINT" "$LIGHT_DATA/holmes/models/$EXPERIMENT_ID" --verify
done
