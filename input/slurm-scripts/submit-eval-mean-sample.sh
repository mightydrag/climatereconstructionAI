#!/usr/bin/env bash
# submit-eval-mean-sample.sh -- evaluate the mean AND one random draw of a trained run.
#   1. hurdle runs: set --n-ensemble-members 1 in the eval config, so *_output.nc is the
#      exact mean of the distribution instead of the average of a few random draws
#   2. submit the inference (OVERWRITES the files in the run's data/ folder)
#   3. after it has succeeded: 4a for output -> analysis_mean/, sample -> analysis_sample/
#      (next to data/; an existing analysis/ folder is not touched)
#
# usage: submit-eval-mean-sample.sh [--no-inference] <eval config in input/levante>
#   --no-inference   only the 4a jobs, on the files that are already there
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
grep -q '^--write-sample' "$CFG" || {
    echo "ERROR: no --write-sample in $CFG, there is no sample file to evaluate" >&2; exit 1; }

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
    [ -n "$jid" ] || { echo "ERROR: no job id from the inference job, 4a not submitted" >&2; exit 1; }
    DEPENDENCY="afterok:$jid"
fi

for pair in output:analysis_mean sample:analysis_sample; do
    NN_SUFFIX="${pair%%:*}" OUTPUT_SUBDIR="${pair##*:}" DEPENDENCY="$DEPENDENCY" \
        bash "$SCRIPTS/4a_submit_evaluation.sh" --args-file "$CFG"
done
