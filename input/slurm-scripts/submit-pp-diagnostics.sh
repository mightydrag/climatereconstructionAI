#!/bin/bash
# ============================================================================
# Submit PP diagnostics (raw + QDM-corrected MPI-GE vs ERA5) as a slurm job.
#
# Only --vars and --period are required; all file paths are resolved from
# climatereconstructionai/variables.py and the standard directory layout.
#
# Usage:
#   ./submit-pp-diagnostics.sh [SBATCH OPTIONS --] --vars LIST --period YYYY-YYYY [OPTIONS]
#
#   --vars LIST      variables.py keys (comma-separated), e.g.
#                      t2m,tp,t850,rh700,u500,q850,z500
#   --period PERIOD  calibration period, e.g. 1985-2014
#   --reg REG        region of the 2deg files          (default: ger)
#   --out-dir DIR    output directory                  (default: pp_diagnostics_output)
#   --maps           also write per-cell coverage maps (NetCDF)
#   --no-plots       skip the QDM effect plots
#
#   ./submit-pp-diagnostics.sh --vars t2m,tp,t850,rh700,u500,q850,z500 --period 1985-2014
#   ./submit-pp-diagnostics.sh -t 04:00:00 --mem=16G -- --vars t2m,tp --period 1985-2014 --reg ger32
#
# Settings (environment, all optional):
#   ERA5_ROOT   ERA5 2deg product root   (default: /work/uo1075/u244085/era5_data)
#   MPI_ROOT    raw MPI root             (default: /work/uo1075/u244085/mpige_2deg)
#   QDM_ROOT    QDM-corrected MPI root   (default: /work/uo1075/u244085/mpige_2deg_qdm)
#   REG         region                   (default: ger)
#   ENV_NAME    conda/mamba environment  (default: crai)
#   PP_JOB_PREFIX   job/log name prefix  (default: pp-diagnostics)
#   PP_LOG_DIR      log directory        (default: pp_slurm_output next to this script)
#   PP_SUBMIT_DRY=1 only print the sbatch command, submit nothing
# ============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LOG_DIR="${PP_LOG_DIR:-$HERE/pp_slurm_output}"
PREFIX="${PP_JOB_PREFIX:-pp-diagnostics}"

usage() {
    sed -n '/^# Usage:/,/^# Settings/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed '$d' >&2
    exit 2
}

# ---- split: sbatch options -- script options -------------------------------
SBATCH_OPTS=()
ARGS=("$@")
for i in "${!ARGS[@]}"; do
    if [ "${ARGS[$i]}" = "--" ]; then
        SBATCH_OPTS=("${ARGS[@]:0:$i}")
        ARGS=("${ARGS[@]:$((i + 1))}")
        break
    fi
done
[ ${#ARGS[@]} -eq 0 ] && usage
case "${ARGS[0]}" in -h|--help) usage ;; esac

# ---- parse script options ---------------------------------------------------
VARS=""; PERIOD=""; REG="${REG:-ger}"; OUT_DIR="pp_diagnostics_output"
EXTRA_ARGS=()
n=${#ARGS[@]}; i=0
while [ $i -lt $n ]; do
    a="${ARGS[$i]}"
    case "$a" in
        --vars|--period|--reg|--out-dir)
            i=$((i + 1)); [ $i -lt $n ] || { echo "ERROR: $a needs a value" >&2; exit 2; }
            case "$a" in
                --vars)    VARS="${ARGS[$i]}" ;;
                --period)  PERIOD="${ARGS[$i]}" ;;
                --reg)     REG="${ARGS[$i]}" ;;
                --out-dir) OUT_DIR="${ARGS[$i]}" ;;
            esac ;;
        --maps|--no-plots)
            EXTRA_ARGS+=("$a") ;;
        *) echo "ERROR: unknown option '$a'" >&2; usage ;;
    esac
    i=$((i + 1))
done

[ -n "$VARS" ]   || { echo "ERROR: --vars is required" >&2; usage; }
[ -n "$PERIOD" ] || { echo "ERROR: --period is required" >&2; usage; }

# ---- job name, log names ----------------------------------------------------
TAG="${PERIOD}-${REG}"
VARS_SAFE="$(printf '%s' "$VARS" | tr ',' '-' | tr -c 'A-Za-z0-9._+=-' '_' | cut -c1-40)"
TAG="${TAG}-${VARS_SAFE}"
TAG="$(printf '%s' "$TAG" | tr -c 'A-Za-z0-9._+=-' '_')"
JOB_NAME="${PREFIX}-${TAG}"

mkdir -p "$LOG_DIR"

cmd=(sbatch
     --parsable
     --job-name="$JOB_NAME"
     --output="$LOG_DIR/${JOB_NAME}.o%j"
     --error="$LOG_DIR/${JOB_NAME}.e%j"
     --time="${PP_TIME:-02:00:00}"
     --mem="${PP_MEM:-16G}"
     --cpus-per-task="${PP_CPUS:-4}"
     ${SBATCH_OPTS[@]+"${SBATCH_OPTS[@]}"}
     --export="ALL,ERA5_ROOT=${ERA5_ROOT:-/work/uo1075/u244085/era5_data},MPI_ROOT=${MPI_ROOT:-/work/uo1075/u244085/mpige_2deg},QDM_ROOT=${QDM_ROOT:-/work/uo1075/u244085/mpige_2deg_qdm},REG=$REG,ENV_NAME=${ENV_NAME:-crai}"
     --wrap="cd $REPO && python3 -m climatereconstructionai.pp_diagnostics_auto --vars '$VARS' --period '$PERIOD' --reg '$REG' --out-dir '$OUT_DIR' ${EXTRA_ARGS[*]:-}")

echo "PP diagnostics"
echo "  vars     : $VARS"
echo "  period   : $PERIOD   region: $REG"
echo "  out-dir  : $OUT_DIR"
echo "  job name : $JOB_NAME"
echo "  logs     : $LOG_DIR/${JOB_NAME}.o<jobid> / .e<jobid>"
printf '  command  : '; printf '%q ' "${cmd[@]}"; echo

if [ "${PP_SUBMIT_DRY:-0}" = "1" ]; then
    echo "PP_SUBMIT_DRY=1 -- nothing submitted"
    exit 0
fi

jid="$("${cmd[@]}")"
echo "  submitted: job id $jid"
