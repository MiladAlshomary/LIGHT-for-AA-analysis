# Site settings shared by every script in slurm/ (currently: Alliance Killarney).
# Sourced as:  source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"   (so submit from light-luar/)
# To move to another cluster, edit this file and the #SBATCH --account lines only.
# Any variable below can be overridden from the environment at submit time.

# Code checkout and data (LIGHT-data holds downloads/, processed/, output/, holmes/).
export REPO=${REPO:-/project/6123602/alshomam/code/LIGHT-for-AA-analysis}
export LUAR=$REPO/light-luar
export LIGHT_DATA=${LIGHT_DATA:-$REPO/LIGHT-data}

# Python: venvs are built by slurm/setup_envs.sh on a login node.
export PYTHON_MODULE=${PYTHON_MODULE:-python/3.11}
export PYTHON_MODULE_HOLMES=${PYTHON_MODULE_HOLMES:-python/3.10}
export VENV=${VENV:-$REPO/.venv}
export VENV_HOLMES=${VENV_HOLMES:-$REPO/.venv-holmes}

# Hugging Face cache. Compute nodes have no internet, so populate it from a login node
# (setup_envs.sh does this) and run offline in jobs.
export HF_HOME=${HF_HOME:-/scratch/$USER/hf-cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

export PYTHONUNBUFFERED=1

# Usage: activate_venv <venv dir> [python module it was built with, default $PYTHON_MODULE]
activate_venv() {
    module load StdEnv/2023 "${2:-$PYTHON_MODULE}" >/dev/null 2>&1 || true
    if [[ ! -f "$1/bin/activate" ]]; then
        echo "venv $1 not found; run 'bash slurm/setup_envs.sh' on a login node first" >&2
        return 1
    fi
    # shellcheck disable=SC1091
    source "$1/bin/activate"
}
