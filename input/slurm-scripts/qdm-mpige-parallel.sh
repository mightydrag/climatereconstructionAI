#!/bin/bash
# Run qdm-mpige.sh with one job per variable, several variables at once.
#
# Run it on a login node from any folder (e.g. input/slurm-scripts/); it only
# submits jobs:
#
#   input/slurm-scripts/qdm-mpige-parallel.sh fit apply evaluate
#   PARALLEL=6 MEM=8G PRE_VARS=t2m,tp,relative_humidity \
#       input/slurm-scripts/qdm-mpige-parallel.sh fit apply evaluate
#   PRINT_ONLY=1 input/slurm-scripts/qdm-mpige-parallel.sh fit     # show, don't submit
#
# Every stage (fit, apply, evaluate) is a job array with one task per variable
# of PRE_VARS (default: the list in qdm-mpige.sh); at most PARALLEL tasks run at
# the same time. Task i of a stage starts as soon as task i of the previous
# stage succeeded (aftercorr), so t2m can be in "apply" while tp is still in
# "fit", and one failing variable does not stop the others.
#
# Every variable gets its own folder $QDM/<var>/ for its transfer functions and
# its evaluation, so run all stages of one setup with this script (or set
# QDM=$QDM/<var> when you run a single variable with qdm-mpige.sh). After
# "evaluate" a small job joins the per-variable summary.csv files into
# $QDM/evaluate_<ssp>_<EVAL>_summary.csv.
#
# "preprocess" may come first: it runs as one job with the resources in the
# header of qdm-mpige.sh (parallel cdo inside), and the arrays wait for it.
#
# Settings (environment variables):
#   PARALLEL    max. tasks running at once            default 4
#   MEM         memory per task                       default 7G  (~5G per variable)
#   CPUS        cores per task                        default 1   (the fit is serial)
#   PARTITION   partition of the array tasks          default shared  (compute
#               would give every task a whole node)
#   TIME        time limit per task                   default 04:00:00
#   ACCOUNT     project account                       default kd1418
#   LOGDIR      log folder                            default <repository>/logs
#   AFTER       job id the first stage waits for      optional
#   PRINT_ONLY  1: print the sbatch commands only
# Everything qdm-mpige.sh reads (PRE_VARS, SSP, CAL, EVAL, QDM, MPI, MPI_QDM, ...)
# is passed on to the jobs.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/qdm-mpige.sh"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"

if [ $# -eq 0 ]; then
    sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
for stage in "$@"; do
    case "$stage" in
        preprocess|fit|apply|evaluate) ;;
        *) echo "unknown stage: $stage (preprocess|fit|apply|evaluate)" >&2; exit 1 ;;
    esac
done

PARALLEL="${PARALLEL:-4}"
MEM="${MEM:-7G}"
CPUS="${CPUS:-1}"
PARTITION="${PARTITION:-shared}"
TIME="${TIME:-04:00:00}"
ACCOUNT="${ACCOUNT:-kd1418}"
LOGDIR="${LOGDIR:-$REPO/logs}"
mkdir -p "$LOGDIR"

mapfile -t VARS < <(bash "$SCRIPT" vars)
n=${#VARS[@]}
[ "$n" -gt 0 ] || { echo "no variables in PRE_VARS" >&2; exit 1; }

echo "$n variable(s), array index -> variable:"
for i in "${!VARS[@]}"; do
    printf "  %2d  %s\n" "$i" "${VARS[$i]}"
done
echo "at most $PARALLEL at once; per task $CPUS core(s), $MEM, $TIME on $PARTITION"
echo "logs: $LOGDIR/qdm-mpige_<stage>_<jobid>_<index>.out"

submit() {  # sbatch "$@", prints the job id
    if [ -n "${PRINT_ONLY:-}" ]; then
        printf 'sbatch' >&2
        printf ' %q' "$@" >&2
        printf '\n' >&2
        echo "JOB$((RANDOM % 1000))"
    else
        sbatch --parsable "$@" | cut -d';' -f1
    fi
}

prev="${AFTER:-}"
prev_is_array=""
eval_job=""
for stage in "$@"; do
    dep=()
    if [ -n "$prev" ]; then
        if [ -n "$prev_is_array" ] && [ "$stage" != preprocess ]; then
            dep=(--dependency="aftercorr:$prev")    # task i after task i
        else
            dep=(--dependency="afterok:$prev")
        fi
    fi
    if [ "$stage" = preprocess ]; then
        prev="$(submit ${dep[@]+"${dep[@]}"} --job-name=qdm-preprocess \
            --output="$LOGDIR/qdm-mpige_preprocess_%j.out" \
            --error="$LOGDIR/qdm-mpige_preprocess_%j.err" \
            "$SCRIPT" preprocess)"
        prev_is_array=""
    else
        prev="$(submit ${dep[@]+"${dep[@]}"} --array="0-$((n - 1))%$PARALLEL" \
            --partition="$PARTITION" --account="$ACCOUNT" --nodes=1 --ntasks=1 \
            --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
            --job-name="qdm-$stage" \
            --output="$LOGDIR/qdm-mpige_${stage}_%A_%a.out" \
            --error="$LOGDIR/qdm-mpige_${stage}_%A_%a.err" \
            --export=ALL,QDM_ARRAY=1 \
            "$SCRIPT" "$stage")"
        prev_is_array=1
        [ "$stage" = evaluate ] && eval_job="$prev"
    fi
    echo "$stage: job $prev"
done

if [ -n "$eval_job" ]; then
    # runs when every evaluate task has ended, also if some failed
    job="$(submit --dependency="afterany:$eval_job" --partition="$PARTITION" \
        --account="$ACCOUNT" --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=1G \
        --time=00:10:00 --job-name=qdm-collect \
        --output="$LOGDIR/qdm-mpige_collect_%j.out" \
        --error="$LOGDIR/qdm-mpige_collect_%j.err" \
        "$SCRIPT" collect)"
    echo "collect summaries: job $job"
fi
echo "check with: squeue -u \$USER   |   sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS"
