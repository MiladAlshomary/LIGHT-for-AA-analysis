#!/bin/bash
#SBATCH --job-name=light-luar-preprocess
#SBATCH --account=aip-cfwelch
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Builds the processed datasets under $LIGHT_DATA/processed (see slurm/env.sh).
#
# Usage (from light-luar/):
#   sbatch --job-name=preprocess-amazon slurm/preprocess.sbatch amazon
#   sbatch --job-name=preprocess-fanfic --time=3:00:00 --mem=64G slurm/preprocess.sbatch fanfic
#
# Download the raw data on a login node first (compute nodes have no internet):
#   amazon: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/All_Amazon_Review.json.gz
#           -> $LIGHT_DATA/downloads/amazon/
#   fanfic: https://zenodo.org/records/3724096 (pan20-authorship-verification-training-large.zip),
#           unzipped into $LIGHT_DATA/downloads/pan20/

set -euo pipefail

WHICH=$1; shift

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
DOWNLOADS=$LIGHT_DATA/downloads
PROCESSED=$LIGHT_DATA/processed

activate_venv "$VENV"

cd "$REPO/light-luar"
mkdir -p logs

case "$WHICH" in
    amazon) bash scripts/preprocess_amazon_data.sh "$DOWNLOADS/amazon" "$PROCESSED" ;;
    fanfic) bash scripts/preprocess_fanfiction_data.sh "$DOWNLOADS/pan20/pan20-authorship-verification-training-large" "$PROCESSED" "$@" ;;
    *) echo "unknown dataset '$WHICH' (expected amazon or fanfic)" >&2; exit 1 ;;
esac
