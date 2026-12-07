#!/bin/bash
# One-time setup on a LOGIN node (compute nodes have no internet):
#   1. builds $VENV        from requirements.cluster.txt (training / evaluation / preprocessing)
#   2. builds $VENV_HOLMES from requirements.holmes.txt  (holmes.sbatch, backbone_drift.sbatch)
#   3. downloads the paraphrase-distilroberta backbone into $HF_HOME
# Paths come from slurm/env.sh. Re-running skips venvs that already exist (pass --force to rebuild).
#
# Usage (from light-luar/):  bash slurm/setup_envs.sh [--force] [main|holmes|cache ...]

set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh

FORCE=0; STEPS=()
for a in "$@"; do [[ $a == --force ]] && FORCE=1 || STEPS+=("$a"); done
[[ ${#STEPS[@]} -gt 0 ]] || STEPS=(main holmes cache)

build_venv() {  # <venv dir> <python module> <requirements file>
    local venv=$1 pymod=$2 req=$3
    if [[ -d $venv && $FORCE -eq 0 ]]; then
        echo "[setup] $venv exists, skipping (use --force to rebuild)"; return
    fi
    rm -rf "$venv"
    module load StdEnv/2023 "$pymod"
    echo "[setup] building $venv with $(python --version) from $req"
    virtualenv --no-download "$venv"
    # Alliance pip config: compiled packages come from the wheelhouse (PyPI manylinux wheels are
    # refused and would be built from source); pure-Python pins still come from PyPI.
    # pip<24.1: pytorch-lightning 1.5.10 (holmes env) has metadata that newer pip rejects.
    "$venv/bin/pip" install --no-cache-dir -U "pip<24.1"
    "$venv/bin/pip" install --no-cache-dir -r "$req"
}

for STEP in "${STEPS[@]}"; do
    case $STEP in
        main)   build_venv "$VENV" "$PYTHON_MODULE" requirements.cluster.txt ;;
        holmes) build_venv "$VENV_HOLMES" "$PYTHON_MODULE_HOLMES" requirements.holmes.txt ;;
        cache)
            mkdir -p "$HF_HOME"
            activate_venv "$VENV"
            HF_HUB_OFFLINE=0 python -c "
from transformers import AutoModel, AutoTokenizer
name = 'sentence-transformers/paraphrase-distilroberta-base-v1'
AutoModel.from_pretrained(name); AutoTokenizer.from_pretrained(name)
print('[setup] cached', name, 'in $HF_HOME')"
            deactivate ;;
        *) echo "unknown step '$STEP' (expected main, holmes or cache)" >&2; exit 1 ;;
    esac
done
