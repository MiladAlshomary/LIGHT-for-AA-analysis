#!/bin/bash
#SBATCH --job-name=light-luar-holmes
#SBATCH --account=aip-cfwelch
#SBATCH --time=12:00:00
# Encoding is the only GPU step (a few hundred short sentences per task); the linear probes run on CPU.
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-7
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Probes one model layer with FlashHolmes (paper Section 6.1, Figures 2-3), using the
# paper's holmes_evaluation_code: sentence-level tasks only, linear probe, seeds 0-4.
# Array task 0 is the LUAR baseline's output; tasks 1-7 are LIGHT-LUAR layers 0-6.
# Models must first be exported with scripts/export_holmes_model.py.
#
# Usage (from light-luar/):
#   sbatch slurm/holmes.sbatch <luar_experiment_id> <light_experiment_id>
#   e.g. sbatch slurm/holmes.sbatch reddit_luar reddit_light
# To (re)run only some probing datasets, list their folder names in IN_FILTERS, e.g.
#   IN_FILTERS="next-sentence-prediction bridging-sentence" sbatch ... slurm/holmes.sbatch reddit_luar reddit_light
# Other datasets' dumps/results are kept, and the gathered results CSV is rebuilt from all of them.
# Set TOKEN_TASKS=1 to also probe the token/span-level tasks (skipped by default, as in the paper's code).
# Results: LIGHT-data/holmes/runs/<experiment_id>/layer_<k>/results/results_flash-holmes.csv,
# summarised against the paper by scripts/collect_holmes.py.

set -euo pipefail

LUAR_EXPERIMENT_ID=$1; LIGHT_EXPERIMENT_ID=$2

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
HOLMES=$LIGHT_DATA/holmes

if [[ $SLURM_ARRAY_TASK_ID -eq 0 ]]; then
    EXPERIMENT_ID=$LUAR_EXPERIMENT_ID; MODEL_NAME=luar; LAYER=0
else
    EXPERIMENT_ID=$LIGHT_EXPERIMENT_ID; MODEL_NAME=multi-luar; LAYER=$((SLURM_ARRAY_TASK_ID - 1))
fi
# HOLMES_RUNS overrides where dumps/results go (e.g. for test runs).
RUN=${HOLMES_RUNS:-$HOLMES/runs}/$EXPERIMENT_ID/layer_$LAYER

# --- Environment setup --------------------------------------------------
# Separate venv pinned to the Holmes requirements (pytorch_lightning 1.5, torchmetrics 0.6).
activate_venv "$VENV_HOLMES" "$PYTHON_MODULE_HOLMES"
export LUAR_MODEL_PATH=$HOLMES/models/$EXPERIMENT_ID
# Keep ray (imported by the probing code) off the shared /tmp.
export RAY_TMPDIR=${SLURM_TMPDIR:-/tmp}
# --------------------------------------------------------------------------

echo "[holmes] $EXPERIMENT_ID ($MODEL_NAME) layer $LAYER at $(date -Is)"
cd "$REPO/holmes_evaluation_code"
run_investigate() {
    python3 investigate.py \
        --model_name "$MODEL_NAME" \
        --layer "$LAYER" \
        --version flash-holmes \
        --data_folder "$HOLMES/data" \
        --dump_folder "$RUN/dumps" \
        --result_folder "$RUN/results" \
        --seeds 0,1,2,3,4 \
        --run_probe True --run_mdl_probe False \
        --num_hidden_layers 0 \
        --encoding_batch_size 10 \
        ${TOKEN_TASKS:+--include_token_tasks} \
        "$@"
}
if [[ -n "${IN_FILTERS:-}" ]]; then
    for FILTER in $IN_FILTERS; do run_investigate --in_filter "$FILTER"; done
else
    run_investigate
fi
echo "[holmes] done at $(date -Is)"
