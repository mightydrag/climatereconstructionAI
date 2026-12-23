#!/bin/bash
# ============================================================================
# Step 6 with everything it needs: runs 6_apply_mpi_qdm.py on a compute node
# (srun) with cdo and the crai environment loaded. Same arguments:
#
#   ./6_srun_apply_mpi.sh EVAL_CONFIG --historical
#   ./6_srun_apply_mpi.sh EVAL_CONFIG --ssp ssp370 --years 2071-2100
#   ./6_srun_apply_mpi.sh EVAL_CONFIG --historical --dry-run
#
# The output appears in the terminal; keep it open until the inference jobs are
# submitted (or start it in tmux). The inference itself runs in separate GPU jobs.
#
# Settings (environment, optional):
#   GPU_TIME        time limit of each inference job  (default: 02:00:00)
#   MODEL_NAMES     checkpoint for the inference       (default: best)
#   SRUN_ACCOUNT    (uo1075)     SRUN_PARTITION (shared)
#   SRUN_CPUS       (8) = parallel cdo processes
#   SRUN_MEM        (32G)        SRUN_TIME      (02:00:00)
#   ENV_NAME        conda / mamba environment          (default: crai)
# ============================================================================
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$1" != "--on-node" ]; then
    case "${1:-}" in
        ""|-h|--help) sed -n '3,/^# =====/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    esac
    exec srun --job-name=mpi-step6 --account="${SRUN_ACCOUNT:-uo1075}" \
        --partition="${SRUN_PARTITION:-shared}" --ntasks=1 \
        --cpus-per-task="${SRUN_CPUS:-8}" --mem="${SRUN_MEM:-32G}" \
        --time="${SRUN_TIME:-02:00:00}" --unbuffered \
        bash "$HERE/6_srun_apply_mpi.sh" --on-node "$@"
fi
shift

# ---- on the compute node: environment as in qdm-mpige.sh --------------------
type module >/dev/null 2>&1 || source /etc/profile
source ~/.bashrc || true
ENV_NAME="${ENV_NAME:-crai}"
if ! mamba activate "$ENV_NAME" 2>/dev/null; then
    MAMBA_ROOT="${MAMBA_ROOT:-$HOME/miniforge3}"
    source "$MAMBA_ROOT/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
fi
module load cdo
unset LD_LIBRARY_PATH           # the conda libraries break the cdo binary
command -v cdo >/dev/null || { echo "ERROR: cdo not found after 'module load cdo'" >&2; exit 1; }
echo "node $(hostname): $(command -v cdo), $(command -v python3)"

export PYTHONUNBUFFERED=1
export SBATCH_TIMELIMIT="${GPU_TIME:-${SBATCH_TIMELIMIT:-02:00:00}}"   # read by sbatch
exec python3 "$HERE/6_apply_mpi_qdm.py" "$@"
