#!/usr/bin/env bash
# ====================================================================
# run_focus_experiments.sh -- drive the focus experiments end to end
# ====================================================================
# Focus: dry soil (rzwc), low/long-term precipitation (tp hurdle),
# high VPD (vpd / t2m-td joint) -- the working set of
# notebooks/cerra_experiment_config.py, all on the asymmetric U-Net.
#
# MUST be run on levante (needs the /work data, the crai conda env and
# Slurm). From the repo root:
#
#   input/slurm-scripts/run_focus_experiments.sh configs   # regenerate configs + run map
#   input/slurm-scripts/run_focus_experiments.sh configs "tp-*"   # only matching experiments
#   input/slurm-scripts/run_focus_experiments.sh smoke     # submit the *-smoke training jobs
#   input/slurm-scripts/run_focus_experiments.sh train     # submit the training jobs
#   input/slurm-scripts/run_focus_experiments.sh wait      # block until the recorded jobs finish
#   input/slurm-scripts/run_focus_experiments.sh eval      # submit inference, then 4a (and SPI for tp)
#   input/slurm-scripts/run_focus_experiments.sh all       # configs + smoke + train
#
# The optional 2nd argument of `configs` selects the experiments (same syntax
# as notebooks/cerra_experiment_config.py: names, wildcards like "tp-*", "all";
# ablations need CERRA_OLD_EXPERIMENTS=1). Without it the working set of
# section 3 is used. The selection also flows through CERRA_SELECTED. (then wait+eval)
#
# The 4a analysis jobs run with the new metrics enabled by default
# (THR_FREQ=auto -> BFB0/BFA20/BFA25, AMS_METRICS=auto -> BDryAMS/BWetAMS/
# BColdAMS/BWarmAMS, BAC1 always, skill-threshold pass/fail from PR #165).
#
# State (run map + job ids) is kept in input/slurm-scripts/.focus_run_state/
# (not committed).
# ====================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPTS="$REPO_ROOT/input/slurm-scripts"
STATE_DIR="$SCRIPTS/.focus_run_state"
RUNS_TSV="$STATE_DIR/focus_runs.tsv"     # key <tab> train_file <tab> eval_file (non-smoke)
SMOKE_TSV="$STATE_DIR/focus_smoke.tsv"   # same for the *-smoke runs
JOBS_FILE="$STATE_DIR/jobids.txt"        # "stage key jobid"

STAGE="${1:-all}"
SELECTION="${2:-${CERRA_SELECTED:-}}"

mkdir -p "$STATE_DIR"

activate_env() {
    # same environment as slurm-train-crai.sh
    source ~/.bashrc
    mamba activate crai
}

submit_train() {  # $1 = train config file name; echoes the job id
    local out jid
    out="$("$SCRIPTS/submit-train-cerra.sh" "$1")"
    echo "$out"
    jid="$(echo "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+' | tail -1)"
    echo "${jid:-unknown}"
}

stage_configs() {
    activate_env
    cd "$REPO_ROOT"
    echo "=== regenerating experiment configs (selection: ${SELECTION:-<working set>}) ==="
    if [ -n "$SELECTION" ]; then
        python3 notebooks/cerra_experiment_config.py $SELECTION 2>&1 | tee "$STATE_DIR/configs.log" | tail -30
    else
        python3 notebooks/cerra_experiment_config.py 2>&1 | tee "$STATE_DIR/configs.log" | tail -30
    fi
    # parse the printed submit block: "# <key>" followed by the train/eval lines
    awk '
        /^# /            { key = substr($0, 3) }
        /submit-train-cerra\.sh/ { train = $NF }
        /submit-eval-mean-sample\.sh/  { if (key != "") { print key "\t" train "\t" $NF } }
    ' "$STATE_DIR/configs.log" > "$STATE_DIR/all_runs.tsv"
    grep -v -- "-smoke" "$STATE_DIR/all_runs.tsv" > "$RUNS_TSV" || true
    grep -- "-smoke"    "$STATE_DIR/all_runs.tsv" > "$SMOKE_TSV" || true
    echo "--- runs ---"; cat "$RUNS_TSV"; echo "--- smoke ---"; cat "$SMOKE_TSV"
}

submit_stage() {  # $1 = tsv file, $2 = stage label
    local tsv="$1" label="$2" key train eval jid
    [ -s "$tsv" ] || { echo "no runs in $tsv -- run the configs stage first"; return 1; }
    while IFS=$'\t' read -r key train eval; do
        if [ ! -f "$SCRIPTS/../levante/$train" ]; then
            echo "config missing: input/levante/$train -- run the configs stage first"
            continue
        fi
        jid="$(submit_train "$train")"
        echo "$label $key $jid" >> "$JOBS_FILE"
        echo ">>> submitted $label $key ($train) as job $jid"
    done < "$tsv"
}

stage_wait() {
    [ -s "$JOBS_FILE" ] || { echo "no recorded jobs"; return 0; }
    echo "waiting for: $(cut -d' ' -f3 "$JOBS_FILE" | tr '\n' ' ')"
    while read -r _ _ jid; do
        while squeue -j "$jid" -h -o "%T" 2>/dev/null | grep -q .; do
            sleep 60
        done
        echo "job $jid finished"
    done < "$JOBS_FILE"
}

stage_eval() {
    [ -s "$RUNS_TSV" ] || { echo "no runs in $RUNS_TSV -- run the configs stage first"; return 1; }
    local key train eval out jid failed=0
    while IFS=$'\t' read -r key train eval; do
        [ -f "$SCRIPTS/../levante/$eval" ] || { echo "missing $eval"; continue; }
        echo "=== eval for $key ==="
        # inference, then 4a (THR_FREQ=auto, AMS_METRICS=auto) and SPI, which wait for it
        out="$(bash "$SCRIPTS/submit-eval-mean-sample.sh" "$eval")" \
            || { echo "ERROR: evaluation of $key not (completely) submitted"; failed=1; }
        echo "$out"
        for jid in $(sed -n 's/.*Submitted batch job \([0-9][0-9]*\).*/\1/p' <<< "$out"); do
            echo "eval $key $jid" >> "$JOBS_FILE"
            echo ">>> submitted evaluation for $key as job $jid"
        done
    done < "$RUNS_TSV"
    return "$failed"
}

case "$STAGE" in
    configs) stage_configs ;;
    smoke)   stage_configs >/dev/null 2>&1 || true; submit_stage "$SMOKE_TSV" smoke ;;
    train)   [ -s "$RUNS_TSV" ] || stage_configs >/dev/null; submit_stage "$RUNS_TSV" train ;;
    wait)    stage_wait ;;
    eval)    stage_eval ;;
    all)     stage_configs; submit_stage "$SMOKE_TSV" smoke; submit_stage "$RUNS_TSV" train ;;
    *) echo "usage: $0 {configs|smoke|train|wait|eval|all}"; exit 1 ;;
esac
