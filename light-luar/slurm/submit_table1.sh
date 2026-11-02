#!/bin/bash
# Submits the LUAR half of Table 1: {LIGHT-LUAR, LUAR} x {Reddit, Amazon, Fanfic}
# training runs, each followed (afterok) by an evaluation on all three test sets.
#
# Usage (from light-luar/):  ./slurm/submit_table1.sh [raw_all] [raw_amazon] [pan_paragraph]
# With no arguments, submits every training dataset that has been preprocessed.
# Collect the results with:  python scripts/collect_table1.py

set -euo pipefail
cd "$(dirname "$0")/.."

DATA=/scratch/alshomam/LIGHT-for-AA-analysis/LIGHT-data/processed

declare -A SHORT=([raw_all]=reddit [raw_amazon]=amazon [pan_paragraph]=fanfic)
# Wall-clock per training run; the paper reports ~1h/epoch (Reddit), 11min (Fanfic), 5min (Amazon) on an A100.
declare -A TRAIN_TIME=([raw_all]=1-12:00:00 [raw_amazon]=12:00:00 [pan_paragraph]=12:00:00)
# Amazon train.jsonl is ~9GB and is held in a pandas frame by every dataloader worker.
declare -A TRAIN_MEM=([raw_all]=128G [raw_amazon]=256G [pan_paragraph]=128G)

DATASETS=("$@")
if [[ ${#DATASETS[@]} -eq 0 ]]; then
    for d in raw_all raw_amazon pan_paragraph; do
        [[ -d "$DATA/$d" ]] && DATASETS+=("$d")
    done
fi

mkdir -p logs
for DATASET in "${DATASETS[@]}"; do
    for APPROACH in multiluar baseline; do
        [[ $APPROACH == multiluar ]] && TAG=light || TAG=luar
        EXP="${SHORT[$DATASET]}_${TAG}"
        TRAIN_JOB=$(sbatch --parsable --job-name="train-$EXP" --time="${TRAIN_TIME[$DATASET]}" --mem="${TRAIN_MEM[$DATASET]}" \
            slurm/train.sbatch "$DATASET" "$APPROACH" "$EXP")
        EVAL_JOB=$(sbatch --parsable --job-name="eval-$EXP" --dependency=afterok:"$TRAIN_JOB" --mem=192G \
            slurm/evaluate.sbatch "$APPROACH" "$EXP")
        echo "$EXP: train=$TRAIN_JOB eval=$EVAL_JOB"
    done
done
