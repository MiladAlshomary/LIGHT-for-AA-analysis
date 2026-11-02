#!/bin/bash
#SBATCH --job-name=light-luar-smoke
#SBATCH --account=def-cfwelch
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# End-to-end check of train -> checkpoint -> evaluate on a few hundred authors
# (--sanity subsamples the dataset and evaluates on training authors).
# Usage (from light-luar/): sbatch slurm/smoke_test.sbatch [dataset_name]

set -euo pipefail

DATASET=${1:-pan_paragraph}

REPO=/scratch/alshomam/LIGHT-for-AA-analysis
LUAR=$REPO/light-luar
source "$REPO/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$LUAR:$LUAR/src:${PYTHONPATH:-}"
export HF_HOME=/scratch/alshomam/hf-cache
export HF_HUB_OFFLINE=1

cd "$LUAR"
mkdir -p logs

COMMON=(--dataset_name "$DATASET" --model_type roberta --batch_size 84 --episode_length 16
        --token_max_length 32 --num_workers 10 --gpus 0 --sanity 400)
for APPROACH in multiluar baseline; do
    EXP="smoke_${DATASET}_${APPROACH}"
    rm -rf "/scratch/alshomam/LIGHT-for-AA-analysis/LIGHT-data/output/$EXP"
    srun python src/main.py "${COMMON[@]}" --approach "$APPROACH" --experiment_id "$EXP" \
        --do_learn --validate --num_epoch 2 --validate_every 1
    srun python src/main.py "${COMMON[@]}" --approach "$APPROACH" --experiment_id "$EXP" \
        --evaluate --load_checkpoint
    cat "/scratch/alshomam/LIGHT-for-AA-analysis/LIGHT-data/output/$EXP/results/test_$DATASET.json"
done
