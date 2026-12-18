#!/bin/bash
# ============================================================================
# Submit wrapper for the MPI-GE QDM pipeline. Chain:
#
#   submit-qdm-mpige.sh  ->  sbatch qdm-mpige.sh  ->  mpige_preprocess.py /
#                            climatereconstructionai.quantile_mapping.ensemble
#
# Names the job and its log files after the stage and settings; everything
# before "--" is passed unchanged to sbatch (time, memory, partition, account,
# dependency, ...).
#
# Usage:
#   ./submit-qdm-mpige.sh [SBATCH OPTIONS --] STAGE [STAGE OPTIONS]
#
#   STAGE            preprocess | fit | apply   (as in qdm-mpige.sh)
#   STAGE OPTIONS:
#     --ssp SSP        scenario experiment        (default: ssp370)
#     --cal YYYY-YYYY  calibration period       (default: 1985-2015)
#     --members M      member selection           (default: all)
#     --vars LIST      PRE_VARS config keys       (default: all of qdm-mpige.sh)
#     --era5-vars LIST ERA5-trained keys          (default: all, see ERA5_VARS=)
#     --experiment E   all MPI inputs of experiment(s) E of cerra_experiment_config.py
#                          (comma list / quoted wildcards, one box): sets --reg,
#                          --era5-vars, no --vars, and per-box folders mpi-ge_<reg>,
#                          qdm_mpige_<reg>, mpige_2deg_qdm_<reg> unless MPI / QDM /
#                          MPI_QDM are set. Use the same E for all three stages
#     --reg REG        region of the 2deg files  (default: ger)
#     --jobs N         parallel cdo processes   (default: 32)
#     --grid-from FILE 2deg remap-target file   (default: env GRID_FROM, else an
#                          ERA5/CERRA t2m 2deg file of HIST_START and REG)
#     --trace X        dry-day threshold, mm    (default: 0.1, see qdm-mpige.sh)
#     --bc METHOD      bias correction method   (default: qdm; mbcn = joint
#                          multivariate MBCn, output in MPI_MBCN, 64 GB
#                          unless --mem is given). Use the same one for fit and apply
#
#   ./submit-qdm-mpige.sh -t 04:00:00 --mem=5000 -- preprocess
#       job name : qdm-mpige-preprocess-ssp370-1985-2015-ger
#   ./submit-qdm-mpige.sh --dependency=afterok:12345 -- fit --ssp ssp370 --reg ger32
#       job name : qdm-mpige-fit-ssp370-1985-2015-ger32
#   ./submit-qdm-mpige.sh -- apply --cal 1985-2019 --members 1-10 --reg ger16
#       job name : qdm-mpige-apply-ssp370-1985-2019-ger16-m1-10
#
# Chain the stages with --dependency (sbatch option before --), using the job
# id printed by the previous submission:
#   jid1=$(./submit-qdm-mpige.sh --parsable -- preprocess)
#   jid2=$(./submit-qdm-mpige.sh --parsable --dependency=afterok:$jid1 -- fit)
#   ./submit-qdm-mpige.sh --dependency=afterok:$jid2 -- apply
#
# Settings (environment, all optional; sbatch exports the submitting
# environment, so they reach qdm-mpige.sh):
#   QDM_JOB_PREFIX    job / log name prefix  (default: qdm-mpige)
#   QDM_JOB_TAG       use this tag instead of the derived one
#   QDM_LOG_DIR       log directory (default: qdm_slurm_output next to this script)
#   QDM_SUBMIT_DRY=1  only print the sbatch command, submit nothing
#   WORK CERRA ERA5 MPI QDM MPI_QDM REG ...   as read by qdm-mpige.sh
# ============================================================================
set -euo pipefail
unset LD_LIBRARY_PATH
module load cdo
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="$HERE/qdm-mpige.sh"
LOG_DIR="${QDM_LOG_DIR:-$HERE/qdm_slurm_output}"
PREFIX="${QDM_JOB_PREFIX:-qdm-mpige}"

usage() {
    sed -n '/^# Usage:/,/^# Chain the stages/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed '$d' >&2
    exit 2
}

# ---- split: sbatch options -- stage and stage options ------------------------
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

STAGE="${ARGS[0]}"
case "$STAGE" in preprocess|fit|apply) ;; *) echo "ERROR: unknown stage '$STAGE' (preprocess|fit|apply)" >&2; usage ;; esac

# ---- stage options -----------------------------------------------------------
SSP="${SSP:-ssp370}"
CAL="${CAL:-1985-2015}"
MEMBERS="${MEMBERS:-all}"
EXPERIMENT=""; explicit=""
JOBS="${JOBS:-32}"
STAGE_ARGS=("${ARGS[@]:1}")
n=${#STAGE_ARGS[@]}; i=0
while [ $i -lt $n ]; do
    a="${STAGE_ARGS[$i]}"
    # skip stray blank args (e.g. a '\ ' line continuation leaves a literal space)
    [ -n "${a//[[:space:]]/}" ] || { i=$((i + 1)); continue; }
    case "$a" in
        --ssp|--cal|--members|--vars|--era5-vars|--experiment|--reg|--jobs|--grid-from|--trace|--bc)
            i=$((i + 1)); [ $i -lt $n ] || { echo "ERROR: $a needs a value" >&2; exit 2; }
            case "${STAGE_ARGS[$i]}" in
                --*) echo "ERROR: $a needs a value, got '${STAGE_ARGS[$i]}'" >&2; exit 2 ;;
            esac
            case "$a" in
                --ssp)       SSP="${STAGE_ARGS[$i]}" ;;
                --cal)       CAL="${STAGE_ARGS[$i]}" ;;
                --members)   MEMBERS="${STAGE_ARGS[$i]}" ;;
                --experiment) EXPERIMENT="${STAGE_ARGS[$i]}" ;;
                --vars)      explicit+=" $a"; export PRE_VARS="${STAGE_ARGS[$i]}" ;;
                --era5-vars) explicit+=" $a"; export ERA5_VARS="${STAGE_ARGS[$i]}" ;;
                --reg)       explicit+=" $a"; REG="${STAGE_ARGS[$i]}" ;;
                --jobs)      JOBS="${STAGE_ARGS[$i]}" ;;
                --grid-from) export GRID_FROM="${STAGE_ARGS[$i]}" ;;
                --trace)     export TRACE="${STAGE_ARGS[$i]}" ;;
                --bc)        export BC="${STAGE_ARGS[$i]}" ;;
            esac ;;
        *) echo "ERROR: unknown stage option '$a'" >&2; usage ;;
    esac
    i=$((i + 1))
done

if [ -n "$EXPERIMENT" ]; then
    [ -z "$explicit" ] || { echo "ERROR: --experiment sets the variables and region itself; drop$explicit" >&2; exit 2; }
    resolved="$(python3 "$HERE/../../notebooks/experiment_mpi_inputs.py" "$EXPERIMENT")" || exit 2
    read -r REG ERA5_VARS <<< "$resolved"
    PRE_VARS=""
    # the file names carry no region: one set of folders per box
    W=/work/uo1075/u244085
    MPI="${MPI:-$W/mpi-ge_$REG}"; QDM="${QDM:-$W/qdm_mpige_$REG}"
    MPI_QDM="${MPI_QDM:-$W/mpige_2deg_qdm_$REG}"
    MPI_MBCN="${MPI_MBCN:-$W/mpige_2deg_mbcn_$REG}"
    export PRE_VARS ERA5_VARS MPI QDM MPI_QDM MPI_MBCN
    echo "experiment $EXPERIMENT"
    echo "  variables: $ERA5_VARS"
    echo "  folders  : $MPI  $QDM  $([ "${BC:-qdm}" = mbcn ] && echo "$MPI_MBCN" || echo "$MPI_QDM")"
fi
REG="${REG:-ger}"
BC="${BC:-qdm}"
case "$BC" in qdm|mbcn) ;; *) echo "ERROR: unknown --bc '$BC' (qdm|mbcn)" >&2; exit 2 ;; esac
BC_MEM=()     # before SBATCH_OPTS in the command: a --mem given by the user wins
[ "$BC" = mbcn ] && [ "$STAGE" != preprocess ] && BC_MEM=(--mem=64G)

# the worker script reads these from the environment
export SSP CAL MEMBERS REG JOBS BC

# ---- tag, job name, log names ------------------------------------------------
if [ -n "${QDM_JOB_TAG:-}" ]; then
    tag="$QDM_JOB_TAG"
else
    tag="$STAGE-$SSP-$CAL-$REG"
    [ "$BC" != qdm ] && tag+="-$BC"
    [ "$MEMBERS" != "all" ] && tag+="-m${MEMBERS}"
fi
tag="$(printf '%s' "$tag" | tr -c 'A-Za-z0-9._+=-' '_')"
job_name="${PREFIX}-${tag}"

# ---- submission record -------------------------------------------------------
export QDM_SUBMIT_CMD="$(printf '%q ' "${BASH_SOURCE[0]}" "$@")"
export QDM_SUBMIT_SBATCH="${SBATCH_OPTS[*]:-}"
export QDM_SUBMIT_DIR="$(pwd)"
export QDM_SUBMIT_TIME="$(date '+%F %T')"
export QDM_SUBMIT_USER="${USER:-$(id -un)}"

cmd=(sbatch
     --parsable
     --job-name="$job_name"
     --output="$LOG_DIR/${job_name}.o%j"
     --error="$LOG_DIR/${job_name}.e%j"
     ${BC_MEM[@]+"${BC_MEM[@]}"}
     ${SBATCH_OPTS[@]+"${SBATCH_OPTS[@]}"}
     "$JOB_SCRIPT" "$STAGE")

echo "QDM MPI-GE ($STAGE)"
echo "  scenario : $SSP   calibration: $CAL   members: $MEMBERS   region: $REG"
echo "  job name : $job_name"
echo "  logs     : $LOG_DIR/${job_name}.o<jobid> / .e<jobid>"
[ ${#SBATCH_OPTS[@]} -gt 0 ] && echo "  sbatch   : ${SBATCH_OPTS[*]}"
printf '  command  : '; printf '%q ' "${cmd[@]}"; echo

if [ "${QDM_SUBMIT_DRY:-0}" = "1" ]; then
    echo "QDM_SUBMIT_DRY=1 -- nothing submitted"
    exit 0
fi

# run from the current directory: qdm-mpige.sh takes the repo root from
# SLURM_SUBMIT_DIR, and the logs from the submission directory
mkdir -p "$LOG_DIR"
jid="$("${cmd[@]}")"
echo "  submitted: job id $jid"
bc_opt=""; [ "$BC" = qdm ] || bc_opt=" --bc $BC"
case "$STAGE" in
    preprocess) echo "  next     : ./submit-qdm-mpige.sh --parsable --dependency=afterok:$jid -- fit$bc_opt" ;;
    fit)        echo "  next     : ./submit-qdm-mpige.sh --dependency=afterok:$jid -- apply$bc_opt" ;;
esac
