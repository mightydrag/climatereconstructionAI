#!/bin/bash
# ============================================================================
# Submit wrapper for the ERA5 preprocessing. Chain:
#
#   submit_pre_process_era5.sh  ->  sbatch slurm_pre_process_era5.sh  ->  pre_process_era5.py
#
# Names the job and its log files after the call, records the submission and
# passes every tool argument UNCHANGED to pre_process_era5.py.
#
# Usage:
#   ./submit_pre_process_era5.sh [SBATCH OPTIONS --] VAR|CODE <years> [tool options]
#
#   ./submit_pre_process_era5.sh q 1985-2025 --level 850 --no-005 --germany-only --regions ger16,ger32
#       job name : era5-q-lev850-1985-2025-ger16+ger32
#       logs     : era5_slurm_output/era5-q-lev850-1985-2025-ger16+ger32.o<jobid> / .e<jobid>
#   ./submit_pre_process_era5.sh 2t 1985-2025 --stat max --no-005
#       job name : era5-2t-max-1985-2025
#   ./submit_pre_process_era5.sh -t 08:00:00 --mem=120000 -- 2t 1940-2025 --land-only
#       everything before "--" goes to sbatch (time, memory, partition, ...)
#
# Tag = era5-<VAR>[-lev<L>][-<stat>][-<years>][-<regions> with --germany-only]
#       [-<n>h with --interval][-sub with --subdaily][-dry with --dry-run]
#
# Settings (environment, all optional):
#   ERA5_LOG_DIR       log directory          (default: era5_slurm_output next to this script)
#   ERA5_JOB_PREFIX    job / log name prefix  (default: era5)
#   ERA5_JOB_TAG       use this tag instead of the derived one
#   ERA5_SUBMIT_DRY=1  only print the sbatch command, submit nothing
# plus everything slurm_pre_process_era5.sh / pre_process_era5.py read
# (ERA5_BASE, ERA5_MAX_PARALLEL, ERA5_CDO_MODULE, ...): sbatch exports the
# submitting environment, so `ERA5_MAX_PARALLEL=4 ./submit_pre_process_era5.sh ...`
# reaches the job.
#
# The job log starts with the submission record (this command, directory,
# time, sbatch options), the job's resources, every argument and the exact
# python command line.
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="slurm_pre_process_era5.sh"
LOG_DIR="${ERA5_LOG_DIR:-$HERE/era5_slurm_output}"
PREFIX="${ERA5_JOB_PREFIX:-era5}"

usage() {
    sed -n '/^# Usage:/,/^# Tag =/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed '$d' >&2
    exit 2
}

# ---- split: sbatch options -- tool arguments ---------------------------------
SBATCH_OPTS=()
TOOL_ARGS=("$@")
for i in "${!TOOL_ARGS[@]}"; do
    if [ "${TOOL_ARGS[$i]}" = "--" ]; then
        SBATCH_OPTS=("${TOOL_ARGS[@]:0:$i}")
        TOOL_ARGS=("${TOOL_ARGS[@]:$((i + 1))}")
        break
    fi
done
[ ${#TOOL_ARGS[@]} -eq 0 ] && usage
case "${TOOL_ARGS[0]}" in -h|--help) usage ;; esac

# ---- read the tool arguments that make up the tag ----------------------------
# options of pre_process_era5.py that take a value (their value is no positional)
VALUE_OPTS=" --stat --interval --lsm --lsm-var --lsm-threshold --level --zip --swi-qm
             --swi-qm-cal --swi-qm-res --swi-qm-by --swi-ref-var --max-parallel
             --parallel-heavy --regions "
positional=(); level=""; stat=""; regions=""; ger_only=0; interval=""; subdaily=0; dry=0
n=${#TOOL_ARGS[@]}; i=0
while [ $i -lt $n ]; do
    a="${TOOL_ARGS[$i]}"
    case "$a" in
        --*=*) opt="${a%%=*}"; val="${a#*=}" ;;
        --*)   opt="$a"; val=""
               if [[ "$VALUE_OPTS" == *" $a "* ]] && [ $((i + 1)) -lt $n ]; then
                   i=$((i + 1)); val="${TOOL_ARGS[$i]}"
               fi ;;
        *)     positional+=("$a"); i=$((i + 1)); continue ;;
    esac
    case "$opt" in
        --level)        level="$val" ;;
        --stat)         stat="$val" ;;
        --regions)      regions="$val" ;;
        --germany-only) ger_only=1 ;;
        --interval)     interval="$val" ;;
        --subdaily)     subdaily=1 ;;
        --dry-run)      dry=1 ;;
    esac
    i=$((i + 1))
done
if [ ${#positional[@]} -lt 1 ]; then
    echo "ERROR: no VAR|CODE given" >&2
    usage
fi
var="${positional[0]}"
years="${positional[*]:1}"

# ---- tag, job name, log names ------------------------------------------------
if [ -n "${ERA5_JOB_TAG:-}" ]; then
    tag="$ERA5_JOB_TAG"
else
    tag="$var"
    [ -n "$level" ] && tag+="-lev${level//,/+}"
    [ -n "$stat" ] && [ "$stat" != "mean" ] && tag+="-$stat"
    [ -n "$years" ] && tag+="-$(echo "$years" | tr ' ,' '__')"
    if [ $ger_only -eq 1 ]; then
        tag+="-${regions:-default-regions}"
        tag="${tag//,/+}"
    fi
    [ -n "$interval" ] && tag+="-${interval}h"
    [ $subdaily -eq 1 ] && tag+="-sub"
    [ $dry -eq 1 ] && tag+="-dry"
fi
tag="$(printf '%s' "$tag" | tr -c 'A-Za-z0-9._+=-' '_')"
job_name="${PREFIX}-${tag}"

# ---- submission record, read by the job script into its log -----------------
export ERA5_SUBMIT_CMD="$(printf '%q ' "${BASH_SOURCE[0]}" "$@")"
export ERA5_SUBMIT_SBATCH="${SBATCH_OPTS[*]:-}"
export ERA5_SUBMIT_DIR="$(pwd)"
export ERA5_SUBMIT_TIME="$(date '+%F %T')"
export ERA5_SUBMIT_USER="${USER:-$(id -un)}"
export ERA5_SCRIPT_DIR="$HERE"

cmd=(sbatch
     --job-name="$job_name"
     --output="$LOG_DIR/${job_name}.o%j"
     --error="$LOG_DIR/${job_name}.e%j"
     ${SBATCH_OPTS[@]+"${SBATCH_OPTS[@]}"}
     "$JOB_SCRIPT" "${TOOL_ARGS[@]}")

echo "ERA5 preprocessing"
echo "  variable : $var${level:+ @ $level hPa}${stat:+ ($stat)}"
echo "  years    : ${years:-<none given>}"
[ $ger_only -eq 1 ] && echo "  regions  : ${regions:-default (ger,ger16,ger32)} (--germany-only)"
echo "  job name : $job_name"
echo "  logs     : $LOG_DIR/${job_name}.o<jobid> / .e<jobid>"
echo "  tool args: ${TOOL_ARGS[*]}"
[ ${#SBATCH_OPTS[@]} -gt 0 ] && echo "  sbatch   : ${SBATCH_OPTS[*]}"
printf '  command  : '; printf '%q ' "${cmd[@]}"; echo

if [ "${ERA5_SUBMIT_DRY:-0}" = "1" ]; then
    echo "ERA5_SUBMIT_DRY=1 -- nothing submitted"
    exit 0
fi

# the job script and the tool are found relative to the submit directory
mkdir -p "$LOG_DIR"
cd "$HERE"
"${cmd[@]}"
