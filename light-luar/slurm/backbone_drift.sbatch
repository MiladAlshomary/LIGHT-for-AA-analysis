#!/bin/bash
#SBATCH --job-name=backbone-drift
#SBATCH --account=aip-cfwelch
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Per-layer change of the trained backbones vs the original paraphrase-distilroberta (CPU only).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
activate_venv "$VENV_HOLMES" "$PYTHON_MODULE_HOLMES"
cd "$LUAR"
python scripts/backbone_drift.py "$@"
