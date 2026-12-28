#!/bin/bash
# ============================================================================
# 4e_spi.py on a compute node (srun, CPU only). Same arguments:
#
#   ./4e_srun_spi.sh EVAL_CONFIG --years 2020-2025
#
# Settings (environment, optional):
#   SRUN_ACCOUNT (uo1075)   SRUN_PARTITION (shared)   SRUN_CPUS (8)
#   SRUN_MEM     (48G)      SRUN_TIME      (03:00:00)
#   ENV_NAME     conda / mamba environment (default: crai)
# ============================================================================
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$1" != "--on-node" ]; then
    case "${1:-}" in
        ""|-h|--help) sed -n '3,/^# =====/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    esac
    exec srun --job-name=spi --account="${SRUN_ACCOUNT:-uo1075}" \
        --partition="${SRUN_PARTITION:-shared}" --ntasks=1 \
        --cpus-per-task="${SRUN_CPUS:-8}" --mem="${SRUN_MEM:-48G}" \
        --time="${SRUN_TIME:-03:00:00}" --unbuffered \
        bash "$HERE/4e_srun_spi.sh" --on-node "$@"
fi
shift

type module >/dev/null 2>&1 || source /etc/profile
source ~/.bashrc || true
ENV_NAME="${ENV_NAME:-crai}"
if ! mamba activate "$ENV_NAME" 2>/dev/null; then
    MAMBA_ROOT="${MAMBA_ROOT:-$HOME/miniforge3}"
    source "$MAMBA_ROOT/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
fi
export PYTHONUNBUFFERED=1
exec python3 "$HERE/4e_spi.py" "$@"
