#!/bin/bash
#SBATCH --job-name=light-luar-eval
#SBATCH --account=def-cfwelch
#SBATCH --time=6:00:00
# Inference only: peak GPU memory measured at ~5.8GB (Reddit, LIGHT-LUAR), so a 20GB MIG slice is enough.
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Evaluates one trained model on the test split of every dataset that has been
# preprocessed (in- and out-of-domain columns of Table 1). Results go to
# <output_path>/<experiment_id>/results/test_<dataset>.json and experiments.log.
#
# Usage (from light-luar/):
#   sbatch slurm/evaluate.sbatch <approach> <experiment_id> [dataset ...]
#   e.g. sbatch slurm/evaluate.sbatch multiluar amazon_light
# Extra main.py arguments can be passed through the environment, e.g.
#   EVAL_EXTRA_ARGS="--suffix .bug" sbatch slurm/evaluate.sbatch baseline fanfic_luar pan_paragraph
#
# Evaluation must run on a single GPU: under DDP each rank would only rank its
# own shard of the queries/targets.

set -euo pipefail

APPROACH=$1; EXPERIMENT_ID=$2; shift 2
DATASETS=("$@")
[[ ${#DATASETS[@]} -gt 0 ]] || DATASETS=(raw_all raw_amazon pan_paragraph)

REPO=/scratch/alshomam/LIGHT-for-AA-analysis
LUAR=$REPO/light-luar
DATA=/scratch/alshomam/LIGHT-for-AA-analysis/LIGHT-data/processed

# --- Environment setup --------------------------------------------------
source "$REPO/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$LUAR:$LUAR/src:${PYTHONPATH:-}"
# --------------------------------------------------------------------------

# --- Hugging Face ----------------------------------------------------------
export HF_HOME=/scratch/alshomam/hf-cache
export HF_HUB_OFFLINE=1
# --------------------------------------------------------------------------

cd "$LUAR"
mkdir -p logs

for DATASET in "${DATASETS[@]}"; do
    if [[ ! -d "$DATA/$DATASET" ]]; then
        echo "[eval] skipping $DATASET: $DATA/$DATASET does not exist" >&2
        continue
    fi
    echo "[eval] $EXPERIMENT_ID on $DATASET at $(date -Is)"
    srun python src/main.py \
        --dataset_name "$DATASET" \
        --approach "$APPROACH" \
        --experiment_id "$EXPERIMENT_ID" \
        --model_type roberta \
        --evaluate --load_checkpoint \
        --batch_size 84 \
        --episode_length 16 --token_max_length 32 \
        --num_workers 10 \
        --gpus 0 \
        ${EVAL_EXTRA_ARGS:-}
done
