#!/bin/bash
# slurm-eval-crai.sh — evaluation job; ALL run parameters are read from the
# config file passed via CONFIG_FILE (see submit-eval-cerra.sh).
#SBATCH -J crai-eval
#SBATCH -p gpu
#SBATCH --exclusive
#SBATCH --account=kd1418
#SBATCH --time=00:15:00
#SBATCH --mem=480G
#SBATCH --constraint a100_80
#SBATCH --mail-user=mats.militzer@studium.uni-hamburg.de
#SBATCH --mail-type=BEGIN,END,FAIL,TIMEOUT
#SBATCH --output=eval_slurm_output/%x.o%j
#SBATCH --error=eval_slurm_output/%x.e%j

source ~/.bashrc || true
set -euo pipefail
mamba activate crai

REPO_DIR="${REPO_DIR:-/work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions}"
cd "$REPO_DIR"

CONFIG_FILE="${CONFIG_FILE:?set CONFIG_FILE}"
CFG="./input/levante/$CONFIG_FILE"
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }

# get_cfg <key> [default] — value of "--<key> <value>" from the config;
# exits 1 if the key is missing and no default is given
get_cfg() {
    local v
    v=$(sed -n "s/^--$1[[:space:]]\\+\\(.*\\)$/\\1/p" "$CFG" | head -1 | tr -d '[:space:]')
    if [ -z "$v" ]; then
        if [ $# -ge 2 ]; then printf '%s' "$2"; return; fi
        echo "missing required --$1 in $CFG"; exit 1
    fi
    printf '%s' "$v"
}

# map_types <comma-separated CERRA short names> -> comma-separated folder keys,
# via the single variable table (climatereconstructionai/variables.py, stdlib-only)
map_types() { python3 "$REPO_DIR/climatereconstructionai/variables.py" keys "$1"; }

DT=$(get_cfg data-types)
N_TARGET=$(get_cfg n-target-data 1)
REG=$(get_cfg region ger)
START_YEAR=$(get_cfg start-year)
END_YEAR=$(get_cfg end-year)
# MODEL_NAMES env var overrides the config's --model-names (e.g.
# sbatch --export=ALL,CONFIG_FILE=...,MODEL_NAMES=20000)
MODEL_NAMES="${MODEL_NAMES:-$(get_cfg model-names best)}"
STATIC_TYPES=$(get_cfg static-vars orog)

DATA_TPL=$(get_cfg data-file-template)
TARGET_TPL=$(get_cfg target-file-template)
MASK_TPL=$(get_cfg mask-file-template)
STEADY_TPL=$(get_cfg steady-mask-file)

IFS=',' read -ra VARS <<< "$(map_types "$DT")"
n=${#VARS[@]}
TARGET_VARS=("${VARS[@]:$((n-N_TARGET))}")
TARGET_VAR="${TARGET_VARS[0]}"
INPUT_VARS=$(printf '%s ' "${VARS[@]:0:$((n-N_TARGET))}")

STATIC_VARS=$(map_types "$STATIC_TYPES" | tr ',' ' ')
if [ -n "$STATIC_VARS" ]; then
    STATIC_TPL=$(get_cfg static-file-template)
    STATIC_MASK_TPL=$(get_cfg static-mask-template)
else
    STATIC_TPL=""; STATIC_MASK_TPL=""
fi

subst() { echo "$1" | sed "s/{year}/$2/g; s/{var}/$3/g; s/{reg}/$REG/g"; }

# Explicit per-year file list written by notebooks/cerra_experiment_config.py
# into the run's evaluation directory
# (<evaluation-dirs>/<config-name>/<run-name>/eval_files.json; a list next to
# the eval config, <config>.files.json, is still read): the files of every test year
# in --data-types order, resolved exactly as for training (per-variable
# processing suffixes, ERA5 / native 2 deg inputs). Preferred over the generic
# templates above, which cannot describe those; configs without the list
# (older runs) keep using the templates.
EVAL_DIR="$(get_cfg evaluation-dirs ./evaluations/)"
FILE_LIST="${EVAL_DIR%/}/$(get_cfg config-name "")/$(get_cfg run-name "")/eval_files.json"
[ -f "$FILE_LIST" ] || FILE_LIST="${CFG%.txt}.files.json"
# flist <year> <key> -> comma-separated files (key: data, masks, targets, steady_masks)
flist() {
    python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
if sys.argv[2] not in d:
    sys.exit(3)
print(",".join(d[sys.argv[2]][sys.argv[3]]))' "$FILE_LIST" "$1" "$2"
}
# first_missing <comma-separated files> -> first file that does not exist
first_missing() {
    local f; local IFS=','
    for f in $1; do [ -f "$f" ] || { printf '%s' "$f"; return; }; done
}

echo "================ slurm job ==================="
echo "job id      : ${SLURM_JOB_ID:-none}"
echo "node(s)     : ${SLURM_NODELIST:-localhost}"
echo "config      : $CFG"
echo "years       : $START_YEAR..$END_YEAR"
echo "data-types  : $DT"
echo "INPUT_VARS  : $INPUT_VARS"
echo "TARGET_VAR  : $TARGET_VAR"
echo "STATIC_VARS : $STATIC_VARS"
echo "REG         : $REG"
echo "model-names : $MODEL_NAMES"
if [ -f "$FILE_LIST" ]; then echo "file list   : $FILE_LIST"
else echo "file list   : none (file templates of the config)"; fi
echo "=============================================="

# SKIP_EXISTING=1 (set by 6_apply_mpi_qdm.py): leave out years that are already
# finished with the same model, inputs and settings (see eval_year_state.py)
YEAR_STATE="$REPO_DIR/input/slurm-scripts/eval_year_state.py"

processed=0; failed=0; skipped=0; finished=0
for ((year=START_YEAR; year<=END_YEAR; year++)); do
    DATA_NAMES=""; XRDSS_PATHS=""; MASK_NAMES=""; STEADY_MASK=""; skip=0
    if [ -f "$FILE_LIST" ]; then
        if ! DATA_NAMES=$(flist "$year" data); then
            echo "=== SKIP $year: not in $FILE_LIST ==="
            skipped=$((skipped+1)); continue
        fi
        XRDSS_PATHS=$(flist "$year" targets)
        MASK_NAMES=$(flist "$year" masks)
        STEADY_MASK=$(flist "$year" steady_masks)
        miss=$(first_missing "$DATA_NAMES")
        [ -n "$miss" ] && { echo "=== SKIP $year: missing $miss ==="; skipped=$((skipped+1)); continue; }
        miss=$(first_missing "$MASK_NAMES,$STEADY_MASK")
        [ -n "$miss" ] && { echo "=== SKIP $year: missing mask $miss ==="; skipped=$((skipped+1)); continue; }
    else
        for v in $INPUT_VARS; do
            if [[ " $STATIC_VARS " == *" $v "* ]]; then f=$(subst "$STATIC_TPL" "" "$v")
            else f=$(subst "$DATA_TPL" "$year" "$v"); fi
            if [ ! -f "$f" ]; then echo "=== SKIP $year: missing $f ==="; skip=1; break; fi
            DATA_NAMES+="${f},"
        done
        for tv in "${TARGET_VARS[@]}"; do
            TARGET_FILE=$(subst "$TARGET_TPL" "$year" "$tv")
            if [ ! -f "$TARGET_FILE" ]; then
                echo "=== SKIP $year: missing $TARGET_FILE ==="; skip=1; break
            fi
            DATA_NAMES+="${TARGET_FILE},"
            XRDSS_PATHS+="${TARGET_FILE},"
        done
        [ $skip -eq 1 ] && { skipped=$((skipped+1)); continue; }
        DATA_NAMES="${DATA_NAMES%,}"
        XRDSS_PATHS="${XRDSS_PATHS%,}"

        for v in $INPUT_VARS "${TARGET_VARS[@]}"; do
            if [[ " $STATIC_VARS " == *" $v "* ]]; then f=$(subst "$STATIC_MASK_TPL" "" "$v")
            else f=$(subst "$MASK_TPL" "$year" "$v"); fi
            if [ ! -f "$f" ]; then echo "=== SKIP $year: missing mask $f ==="; skip=1; break; fi
            MASK_NAMES+="${f},"
        done
        [ $skip -eq 1 ] && { skipped=$((skipped+1)); continue; }
        MASK_NAMES="${MASK_NAMES%,}"
        for tv in "${TARGET_VARS[@]}"; do
            STEADY_MASK+="$(subst "$STEADY_TPL" "" "$tv"),"
        done
        STEADY_MASK="${STEADY_MASK%,}"
    fi
    # one eval name per target variable: create_outputs writes target j to
    # eval_path[j], so all targets need their own entry or only the first
    # target is saved
    EVAL_NAMES=""
    for tv in "${TARGET_VARS[@]}"; do
        EVAL_NAMES+="cerra_dm_${tv}_${REG}_${year}_crai,"
    done
    EVAL_NAMES="${EVAL_NAMES%,}"

    N_TYPES=$(echo "$DT" | awk -F',' '{print NF}')
    N_NAMES=$(echo "$DATA_NAMES" | awk -F',' '{print NF}')
    if [ "$N_TYPES" -ne "$N_NAMES" ]; then
        echo "=== SKIP $year: $N_NAMES data names vs $N_TYPES data types in $CFG ==="
        skipped=$((skipped+1)); continue
    fi

    STATE=$(python3 "$YEAR_STATE" state "$CFG" "$MODEL_NAMES" \
            "$DATA_NAMES,$MASK_NAMES,$STEADY_MASK,$XRDSS_PATHS") || STATE=""
    if [ "${SKIP_EXISTING:-0}" = 1 ] && [ -n "$STATE" ] \
            && python3 "$YEAR_STATE" check "$CFG" "$year" "$STATE"; then
        echo "=== Year $year is already finished (--overwrite to repeat it) ==="
        finished=$((finished+1)); continue
    fi
    python3 "$YEAR_STATE" clear "$CFG" "$year" || true

    echo "=== Processing year $year ==="
    if python3 -m climatereconstructionai.evaluate \
        --load-from-file "$CFG" \
        --data-names "$DATA_NAMES" \
        --mask-names "$MASK_NAMES" \
        --steady-masks "$STEADY_MASK" \
        --xrdss-paths "$XRDSS_PATHS" \
        --eval-names "$EVAL_NAMES" \
        --model-names "$MODEL_NAMES"
    then
        echo "=== Completed year $year ==="
        processed=$((processed+1))
        [ -z "$STATE" ] || python3 "$YEAR_STATE" mark "$CFG" "$year" "$STATE" || true
    else
        echo "=== FAILED year $year (exit $?) ==="
        failed=$((failed+1))
    fi
done

echo "=============================================="
echo "Done: $processed evaluated, $failed failed, $skipped skipped, $finished already finished (years $START_YEAR..$END_YEAR)"
[ "$failed" -eq 0 ] || exit 1