#!/bin/bash
#SBATCH --job-name=light-luar-train
#SBATCH --account=aip-cfwelch
#SBATCH --time=12:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Trains one Table 1 model (RoBERTa / paraphrase-distilroberta backbone).
#
# Usage (from light-luar/):
#   sbatch --job-name=train-amazon_light slurm/train.sbatch <dataset_name> <approach> <experiment_id> [extra main.py args...]
#   e.g. sbatch slurm/train.sbatch raw_amazon multiluar amazon_light
#        sbatch slurm/train.sbatch raw_amazon baseline  amazon_luar
# slurm/submit_table1.sh submits all six runs plus their evaluations.
#
# Hyperparameters follow Section 4 / Appendix A.1 of the paper: 20 epochs,
# validation every 5 epochs, batch of 84 authors, 16 excerpts of 32 tokens, one GPU.
#
# Compute nodes have no internet access, so cache the backbone on a login node first:
#   bash slurm/setup_envs.sh   (builds the venvs and fills $HF_HOME; see slurm/env.sh)

set -euo pipefail

DATASET=$1; APPROACH=$2; EXPERIMENT_ID=$3; shift 3

# --- Environment setup (paths, venv, HF cache: see slurm/env.sh) -----------
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
activate_venv "$VENV"
# main.py imports `arguments`/`models` (src/) while the models import `src.*` (light-luar/).
export PYTHONPATH="$LUAR:$LUAR/src:${PYTHONPATH:-}"
# --------------------------------------------------------------------------

cd "$LUAR"
mkdir -p logs

echo "[train] $EXPERIMENT_ID: dataset=$DATASET approach=$APPROACH on $(hostname) at $(date -Is)"

srun python src/main.py \
    --dataset_name "$DATASET" \
    --approach "$APPROACH" \
    --experiment_id "$EXPERIMENT_ID" \
    --model_type roberta \
    --do_learn --validate \
    --num_epoch 20 --validate_every 5 \
    --batch_size 84 \
    --episode_length 16 --token_max_length 32 \
    --num_workers 6 \
    --gpus 0 \
    "$@"
