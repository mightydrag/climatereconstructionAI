#!/usr/bin/env bash
# submit-eval-mean-sample.sh -- the whole evaluation of a trained run, for every model:
#
#   job 1  inference (GPU): *_output.nc, *_sample.nc, ... in the run's data/ folder
#          (OVERWRITES the files there)
#   then, each only if job 1 has succeeded (cancelled by Slurm otherwise):
#   4a     runs with a sample (--write-sample, e.g. precipitation):
#              output (mean) -> analysis_mean/,  sample (one draw) -> analysis_sample/
#          other runs (e.g. VPD, soil moisture): output -> analysis/
#   SPI    precipitation runs only (4e_spi.py)  -> analysis_spi/
#
# Hurdle runs: --n-ensemble-members is set to 1 in the eval config, so *_output.nc is the
# exact mean of the distribution instead of the average of a few random draws.
#
# usage: submit-eval-mean-sample.sh [--no-inference] <eval config in input/levante>
#   --no-inference   only 4a and SPI, on the files that are already there
#   SPI=0            without the SPI job; SPI_ARGS="--min-rain 1": options for 4e_spi.py
#   SRUN_ACCOUNT, SRUN_PARTITION, SRUN_CPUS, SRUN_MEM, SRUN_TIME: SPI job, as in 4e_srun_spi.sh
#   QQ_STRIDE, FGC_BASELINE, EXTRA_ARGS, ... are passed on to 4a_submit_evaluation.sh
set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_DIR="${REPO_DIR:-$(cd "$SCRIPTS/../.." && pwd)}"

INFERENCE=1
if [ "${1:-}" = "--no-inference" ]; then INFERENCE=0; shift; fi
[ $# -eq 1 ] || { echo "usage: $0 [--no-inference] <eval config>" >&2; exit 1; }
CONFIG_FILE="$(basename "$1")"
CFG="$REPO_DIR/input/levante/$CONFIG_FILE"
[ -f "$CFG" ] || { echo "ERROR: config not found: $CFG" >&2; exit 1; }
get_cfg() { sed -n "s/^--$1[[:space:]][[:space:]]*\([^[:space:]]*\).*/\1/p" "$CFG" | head -1; }

# ---- job 1: inference ----
DEPENDENCY=""
if [ "$INFERENCE" = 1 ]; then
    if grep -q '^--hurdle-data-types[[:space:]]' "$CFG"; then
        if grep -q '^--n-ensemble-members[[:space:]]' "$CFG"; then
            sed -i 's/^--n-ensemble-members[[:space:]].*$/--n-ensemble-members 1/' "$CFG"
        else
            printf '\n--n-ensemble-members 1\n' >> "$CFG"
        fi
        echo "eval config: $(grep '^--n-ensemble-members' "$CFG")  ($CFG)"
    fi
    out="$(cd "$SCRIPTS" && bash ./submit-eval-cerra.sh "$CONFIG_FILE")"
    echo "$out"
    jid="$(sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' <<< "$out" | tail -1)"
    [ -n "$jid" ] || { echo "ERROR: no job id from the inference job, nothing else submitted" >&2; exit 1; }
    DEPENDENCY="afterok:$jid"
fi

# ---- 4a ----
if grep -q '^--write-sample' "$CFG"; then
    PAIRS="output:analysis_mean sample:analysis_sample"; SPI_SUFFIX=sample
else
    PAIRS="output:analysis"; SPI_SUFFIX=output
fi
for pair in $PAIRS; do
    NN_SUFFIX="${pair%%:*}" OUTPUT_SUBDIR="${pair##*:}" DEPENDENCY="$DEPENDENCY" \
        bash "$SCRIPTS/4a_submit_evaluation.sh" --args-file "$CFG"
done

# ---- SPI ----
case "$(get_cfg config-name)" in
    tp|tp_startday) ;;
    *) SPI=0 ;;
esac
if [ "${SPI:-1}" != 0 ]; then
    mkdir -p "$SCRIPTS/4a_eval_logs"
    ARGS=(--job-name="spi_$(get_cfg run-name)" --account="${SRUN_ACCOUNT:-uo1075}"
          --partition="${SRUN_PARTITION:-shared}" --ntasks=1
          --cpus-per-task="${SRUN_CPUS:-8}" --mem="${SRUN_MEM:-48G}"
          --time="${SRUN_TIME:-03:00:00}" --output="$SCRIPTS/4a_eval_logs/%x_%j.log")
    [ -z "$DEPENDENCY" ] || ARGS+=(--dependency="$DEPENDENCY" --kill-on-invalid-dep=yes)
    # --wrap: Slurm copies a submitted script elsewhere, 4e_srun_spi.sh needs its own folder
    printf -v CMD '%q ' bash "$SCRIPTS/4e_srun_spi.sh" --on-node "$CFG" \
        --years "$(get_cfg start-year)-$(get_cfg end-year)" --nn-suffix "$SPI_SUFFIX"
    echo "Submitting SPI job ..."
    sbatch "${ARGS[@]}" --wrap="$CMD${SPI_ARGS:-}"
fi
