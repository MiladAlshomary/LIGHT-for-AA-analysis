#!/bin/bash
#SBATCH --job-name=test-layer-opts
#SBATCH --account=def-cfwelch
#SBATCH --time=1:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Unit checks of --layer_grad_scale / --layer_lr_decay, then a 2-epoch --sanity training run per option.
set -euo pipefail
REPO=/scratch/alshomam/LIGHT-for-AA-analysis
LUAR=$REPO/light-luar
source "$REPO/.venv/bin/activate"
export PYTHONUNBUFFERED=1 PYTHONPATH="$LUAR:$LUAR/src:${PYTHONPATH:-}" HF_HOME=/scratch/alshomam/hf-cache HF_HUB_OFFLINE=1
cd "$LUAR"
python scripts/test_layer_training_options.py
COMMON=(--dataset_name raw_amazon --model_type roberta --batch_size 84 --episode_length 16
        --token_max_length 32 --num_workers 10 --gpus 0 --sanity 400 --approach multiluar)
for OPT in "--layer_grad_scale 0" "--layer_lr_decay 0.8"; do
    EXP="smoke_layeropt_$(echo $OPT | tr -d ' -')"
    rm -rf "$REPO/LIGHT-data/output/$EXP"
    srun python src/main.py "${COMMON[@]}" $OPT --experiment_id "$EXP" --do_learn --validate --num_epoch 2 --validate_every 1
    srun python src/main.py "${COMMON[@]}" $OPT --experiment_id "$EXP" --evaluate --load_checkpoint
    cat "$REPO/LIGHT-data/output/$EXP/results/test_raw_amazon.json"; echo
done
