#!/bin/bash
# ====================================================================
# job.sbatch — Slurm batch script
# ====================================================================
# Called by submit.sh. Input mode:
#   * ARGS_FILE set          -> config-file mode: analysis.py reads the
#                               variable, paths, years and mask from the
#                               arguments file itself.
#   * ARGS_FILE empty        -> manual mode: paths/years come from the
#                               exported variables below.
# All sbatch settings are passed by submit.sh as command-line options
# and override the #SBATCH directives (fallback defaults only).
# ====================================================================

#SBATCH --job-name=t2m_eval          # overridden by submit.sh
#SBATCH --partition=standard         # overridden by submit.sh
#SBATCH --time=01:00:00              # overridden by submit.sh
#SBATCH --cpus-per-task=8            # overridden by submit.sh
#SBATCH --mem=64G                     # overridden by submit.sh
#SBATCH --output=/dev/null           # overridden by submit.sh

source ~/.bashrc
#module load python3

mamba activate crai

set -euo pipefail

echo "=============================================================="
echo " Job ID        : ${SLURM_JOB_ID}"
echo " Job name      : ${SLURM_JOB_NAME}"
echo " Node          : ${SLURMD_NODENAME:-unknown}"
echo " CPUs          : ${SLURM_CPUS_PER_TASK:-1}"
echo " Args file     : ${ARGS_FILE:-<none, manual mode>}"
echo " Start time    : $(date)"
echo "=============================================================="

# ------------------------------------------------------------------
# Environment / modules (adjust to your cluster)
# NOTE: after `module purge`, check that your interpreter still exists
# (`python3` vs `python`) and that conda/mamba are reloaded if you need them.
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# Safety check: everything submit.sh exports must be present.
# In config-file mode only PYTHON_SCRIPT is required; in manual mode the
# data variables are required as well. OUTPUT_DIR is optional: empty ->
# the analysis script writes to the experiment's evaluation directory
# (<evaluation-dirs>/<config-name>/<run-name>/${OUTPUT_SUBDIR:-analysis}).
# ------------------------------------------------------------------
REQUIRED=(PYTHON_SCRIPT)
if [[ -z "${ARGS_FILE:-}" ]]; then
    REQUIRED+=(PATH_ORIGINAL PATH_NN VAR YEAR_MIN YEAR_MAX)
fi
for v in "${REQUIRED[@]}"; do
    if [[ -z "${!v:-}" ]]; then
        echo "ERROR: required variable '${v}' is not set." >&2
        echo "       Did you submit via submit.sh?" >&2
        exit 1
    fi
done

# optional metric switch (empty -> off)
DESEASONALIZE_FLAG=""
[[ "${DESEASONALIZE:-0}" == "1" ]] && DESEASONALIZE_FLAG="--deseasonalize"

# ------------------------------------------------------------------
# Input arguments: config file OR manual variables.
#
# --var-file / --mask-file / --mask-var are passed ONLY in manual mode:
# in config mode they would override the args file (--var-file forces
# the variable name and disables auto-detection; --mask-file overrides
# the --steady-masks entry of the args file).
#
# VAR_FILE_NN (variable name inside the NN output files, e.g.
# 'prediction' when the reference uses '2t') is valid in BOTH modes;
# empty -> auto-detected by analysis.py.
# ------------------------------------------------------------------
# get_cfg <key> — value of "--<key> <value>" from the args file (config mode)
get_cfg() {
    sed -n "s/^--$1[[:space:]]\+\(.*\)$/\1/p" "${ARGS_FILE}" | head -1
}

INPUT_ARGS=()
if [[ -n "${ARGS_FILE:-}" ]]; then
    INPUT_ARGS+=(--args-file "${ARGS_FILE}")
    # Target variables of the run: the last --n-target-data entries of
    # --data-types, mapped from short names to folder keys via the single
    # variable table (variables.py). Multi-target runs (e.g. vpd, whose
    # config-name is "t2max+t2min+dewpoint") yield several entries;
    # fallback: --config-name split on '+'. The analysis runs once per
    # target below (--var overrides --config-name inside the script).
    SCRIPT_DIR_LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "${SCRIPT_DIR_LOCAL}/../.." && pwd)"
    DT="$(get_cfg data-types)"
    NT="$(get_cfg n-target-data)"; NT="${NT:-1}"
    TARGET_VARS=()
    if [[ -n "${DT}" && -f "${REPO_ROOT}/climatereconstructionai/variables.py" ]]; then
        mapfile -t TARGET_VARS < <(python3 "${REPO_ROOT}/climatereconstructionai/variables.py" keys "${DT}" | tr ',' '\n' | tail -n "${NT}")
    fi
    if [[ ${#TARGET_VARS[@]} -eq 0 ]]; then
        CN="$(get_cfg config-name)"
        [[ -z "${CN}" ]] && { echo "ERROR: no --data-types/--config-name in ${ARGS_FILE}"; exit 1; }
        IFS='+' read -ra TARGET_VARS <<< "${CN}"
    fi
else
    INPUT_ARGS+=(--path-original "${PATH_ORIGINAL}")
    INPUT_ARGS+=(--path-nn "${PATH_NN}")
    INPUT_ARGS+=(--year-min "${YEAR_MIN}")
    INPUT_ARGS+=(--year-max "${YEAR_MAX}")
    [[ -n "${VAR_FILE:-}"  ]] && INPUT_ARGS+=(--var-file "${VAR_FILE}")
    [[ -n "${MASK_FILE:-}" ]] && INPUT_ARGS+=(--mask-file "${MASK_FILE}")
    [[ -n "${MASK_VAR:-}"  ]] && INPUT_ARGS+=(--mask-var "${MASK_VAR}")
    TARGET_VARS=("${VAR}")
fi

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "ERROR: Python script not found: ${PYTHON_SCRIPT}" >&2
    exit 1
fi

OUTPUT_ARGS=(--output-subdir "${OUTPUT_SUBDIR:-analysis}")
if [[ -n "${OUTPUT_DIR:-}" ]]; then
    mkdir -p "${OUTPUT_DIR}"
    OUTPUT_ARGS+=(--output-dir "${OUTPUT_DIR}")
fi

# ------------------------------------------------------------------
# Run the Python evaluation script
# MASK_VALUE / MASK_MODE apply in BOTH modes; the mask FILE is the
# --steady-masks entry of the args file (config mode) or MASK_FILE
# (manual mode only, see INPUT_ARGS above).
# File-name patterns (overridable via the environment, e.g. from
# submit.sh). Newest reference naming (see
# notebooks/pre_process_cerra_indv_years_with_sub.py and
# notebooks/cerra_experiment_config.py):
#   reference : cerra_dm_rzwc_2016_remapcon_s1bil_land_thr0.5_ger_01deg.nc
#             -> cerra_dm_{var}_{year}_{tag}_ger_{res}.nc
#   NN output : cerra_dm_rzwc_ger_2016_crai_output.nc
#             -> cerra_dm_{var}_ger_{year}_crai_output.nc
# {tag} = per-variable remap/land tag (rzwc: remapcon_s1bil_land_thr0.5,
#   others: remapcon_land_thr0.5), {res} = TARGET resolution (default 01deg;
#   a '2deg' in the run name is the INPUT resolution -> ..._ger_2deg.nc is
#   on a coarser grid than the NN output and will not align).
# (--file-pattern-ref is only used in manual mode; the reference files
#  in config mode come from the --test-names JSON of the args file.)
# ------------------------------------------------------------------
# NOTE: plain if-assignment, not ${VAR:-...}: a '}' inside the default would
# close the parameter expansion early and mangle the pattern
if [[ -z "${FILE_PATTERN_NN:-}" ]]; then
    # {nn}: output (mean) or sample (one random draw), see NN_SUFFIX below
    FILE_PATTERN_NN='cerra_dm_{var}_{reg}_{year}_crai_{nn}.nc'
fi
if [[ -z "${FILE_PATTERN_REF:-}" ]]; then
    FILE_PATTERN_REF='cerra_dm_{var}_{year}_{tag}_ger_{res}.nc'
fi

# one analysis run per target variable; outputs are named <var>_*, so all
# targets can share ${OUTPUT_DIR}
failed=0

# Derived VPD (--derive-vpd): on by itself when the targets of the run hold a
# complete set (t2max+t2min or t2m, plus dewpoint). VPD is evaluated ONCE per
# run, with the first temperature target, into <output dir>/vpd.
# DERIVE_VPD: auto (default) | 1 (always, with the first target) | 0 (off).
# An explicit --derive-vpd in EXTRA_ARGS wins.
has_target() { [[ " ${TARGET_VARS[*]} " == *" $1 "* ]]; }
VPD_TARGET=""
case "${DERIVE_VPD:-auto}" in
    auto)
        if has_target dewpoint; then
            if has_target t2max && has_target t2min; then VPD_TARGET="t2max"
            elif has_target t2m; then VPD_TARGET="t2m"; fi
        fi ;;
    1) VPD_TARGET="${TARGET_VARS[0]}" ;;
    0) ;;
    *) echo "ERROR: DERIVE_VPD must be auto, 1 or 0 (got '${DERIVE_VPD}')" >&2; exit 1 ;;
esac
[[ -n "${VPD_TARGET}" ]] && echo "Derived VPD   : evaluated with target ${VPD_TARGET}"

for tv in "${TARGET_VARS[@]}"; do
    echo "=== target variable: ${tv} ==="
    VPD_ARGS=()
    [[ "${tv}" == "${VPD_TARGET}" ]] && VPD_ARGS=(--derive-vpd 1)
    if ! python3 "${PYTHON_SCRIPT}" \
        "${INPUT_ARGS[@]}" \
        --var             "${tv}" \
        "${OUTPUT_ARGS[@]}" \
        --var-file-nn     "${VAR_FILE_NN:-}" \
        --file-pattern-nn  "${FILE_PATTERN_NN}" \
        --file-pattern-ref "${FILE_PATTERN_REF}" \
        --rename-nn       "${RENAME_NN:-}" \
        --quantiles       "${QUANTILES:-0.05,0.25,0.5,0.75,0.95}" \
        --quantile-stride "${QUANTILE_STRIDE:-1}" \
        --qq-stride       "${QQ_STRIDE:-10}" \
        --scale           "${SCALE:-1.0}" \
        --chunk-time      "${CHUNK_TIME:-30}" \
        --mask-value      "${MASK_VALUE:-1}" \
        --mask-mode       "${MASK_MODE:-keep}" \
        --point-radius-km "${POINT_RADIUS_KM:-0}" \
        --roc-quantiles   "${ROC_QUANTILES:-0.5,0.9,0.95,0.99}" \
        --fgc-baseline    "${FGC_BASELINE:-era5}" \
        --fgc-error       "${FGC_ERROR:-mae}" \
        --fgc-aggregate   "${FGC_AGGREGATE:-ratio-of-sums}" \
        --pct-bias-quantiles "${PCT_BIAS_QUANTILES:-0.02,0.5,0.98}" \
        --pct-bias-norm   "${PCT_BIAS_NORM:-mean}" \
        --rocss-quantiles "${ROCSS_QUANTILES-0.9}" \
        --wet-threshold   "${WET_THRESHOLD:-auto}" \
        --nn-suffix       "${NN_SUFFIX:-output}" \
        --brier-thresholds "${BRIER_THRESHOLDS:-hurdle,1,10,20}" \
        --hurdle-shift    "${HURDLE_SHIFT:-auto}" \
        --spell-days      "${SPELL_DAYS:-10}" \
        --spell-threshold "${SPELL_THRESHOLD:-auto}" \
        --thr-freq        "${THR_FREQ:-auto}" \
        --ams-metrics     "${AMS_METRICS:-auto}" \
        --seasonal \
        ${DESEASONALIZE_FLAG} \
        ${VPD_ARGS[@]+"${VPD_ARGS[@]}"} \
        ${EXTRA_ARGS:-}
    then
        echo "=== FAILED target ${tv} ==="
        failed=$((failed+1))
    fi
done

echo "=============================================================="
echo " Finished at : $(date)"
echo " Results in  : ${OUTPUT_DIR:-experiment evaluation dir/${OUTPUT_SUBDIR:-analysis} (see log)}"
echo " Targets     : ${TARGET_VARS[*]} (failed: ${failed})"
echo "=============================================================="
[ "${failed}" -eq 0 ] || exit 1