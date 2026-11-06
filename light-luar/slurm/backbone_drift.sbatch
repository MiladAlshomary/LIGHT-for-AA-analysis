#!/bin/bash
#SBATCH --job-name=backbone-drift
#SBATCH --account=def-cfwelch
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Per-layer change of the trained backbones vs the original paraphrase-distilroberta (CPU only).
set -euo pipefail
source /scratch/alshomam/LIGHT-for-AA-analysis/.venv-holmes/bin/activate
export HF_HOME=/scratch/alshomam/hf-cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd /scratch/alshomam/LIGHT-for-AA-analysis/light-luar
python scripts/backbone_drift.py "$@"
