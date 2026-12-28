#!/usr/bin/env bash
# ====================================================================
# submit.sh — top-level launcher
# ====================================================================
# The ONLY file you edit day-to-day: it holds all the variables
# (job name, file locations, years, parameters, resources) and submits
# job.sbatch via sbatch, which in turn calls analysis.py.
#
# Usage:
#   ./submit.sh                                        # standard config file, if it exists
#   ./submit.sh --config NAME                          # NAME is looked up in the configs dir
#   ./submit.sh --config <path/to/file>                # any path is used as-is
#   ./submit.sh --config NAME --years 2016 2020        # config + overrides
#   ./submit.sh --args-file <eval args file>           # config-file mode: the analysis
#                                                      # script reads variable, paths,
#                                                      # reference files (per-variable
#                                                      # --test-names JSON) and mask from
#                                                      # the args file
#   ./submit.sh --config <eval args file with --test-names>   # same: --config of an
#                                                      # eval args file implies
#                                                      # config-file mode
#   ./submit.sh --no-config                            # ignore the standard config file
#   ./submit.sh --var t2m --data-tag <tag> --years 2016 2020   # classic mode
#
# The directory with your config files is set in CONFIG_DIR below;
# a bare ./submit.sh automatically uses
# ${CONFIG_DIR}/${DEFAULT_CONFIG_NAME} if that file exists.
#
# What the config file provides (all other entries are ignored):
#   VAR        <- --config-name (args-file mode) or the last entry of
#                 --data-types   (the evaluation variable)
#   DATA_TAG   <- --run-name
#   YEAR_MIN   <- --start-year
#   YEAR_MAX   <- --end-year
#   MASK_FILE  <- --steady-mask-file, with {var} (short name, e.g. "tp"),
#                 {reg} and {year} substituted
#
# With --args-file the job runs in CONFIG-FILE mode (ARGS_FILE is exported):
# 4a_slurm_evaluation.sh then passes --args-file to the analysis script
# instead of the manual paths/years, so the reference file names come from
# the --test-names JSON lists of the args file, not from FILE_PATTERN_REF.
#
# Command-line flags override the config file; the DEFAULT_* values
# below are used only when neither provides a value.
# ====================================================================

set -euo pipefail

# --------------------------------------------------------------------
# 1. DATA: variable, names and locations of the files
# --------------------------------------------------------------------
# Mapping: directory/short name  ->  variable name inside the files.
declare -A VAR_FILE_MAP=(
    ["t2m"]="2t"
    ["orography"]="orog"
    ["land_sea_mask"]="lsm"
    ["tp"]="tp"
    ["tp_startday"]="tp_startday"
    ["relative_humidity"]="2r"
    ["surface_pressure"]="sp"
    ["wind_speed"]="10si"
    ["wind_direction"]="10wdir"
    ["tciwv"]="tciwv"
    ["rzwc"]="vsw"
    ["u"]="u"
    ["v"]="v"
    ["mslp"]="msl"
    ["dewpoint"]="dewpoint"
    ["t2max"]="2tmax"
    ["t2min"]="2tmin"
    ["vpd"]="vpd"
    ["geopot700"]="z700"
    ["geopot500"]="z"
    ["z700"]="z700"
    ["z500"]="z500"
    ["z850"]="z850"
    ["rh850"]="rh850"
    ["t850"]="t850"
    ["u850"]="u850"
    ["v850"]="v850"
    ["rh700"]="rh700"
    ["t700"]="t700"
    ["u700"]="u700"
    ["v700"]="v700"
    ["dewpoint850"]="dewpoint850"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # folder of this script

list_known_vars() {  # print the VAR_FILE_MAP as "key -> file-var" lines (stderr)
    for key in "${!VAR_FILE_MAP[@]}"; do
        echo "  ${key} -> ${VAR_FILE_MAP[${key}]}" >&2
    done
}

# STANDARD DIRECTORY that holds your config files:
#   --config NAME  -> resolved to ${CONFIG_DIR}/NAME
#   ./submit.sh    -> automatically uses ${CONFIG_DIR}/${DEFAULT_CONFIG_NAME} if present
# Edit the CONFIG_DIR line to move the directory somewhere else
# (absolute paths work too, e.g. "/work/uo1075/u244085/.../configs").
CONFIG_DIR="${SCRIPT_DIR}/../levante"
DEFAULT_CONFIG_NAME="config.txt"
DEFAULT_CONFIG_FILE="${CONFIG_DIR}/${DEFAULT_CONFIG_NAME}"

# --------------------------------------------------------------------
# 1a. COMMAND-LINE ARGUMENTS (named flags, any order)
#     Empty string = "not set on the command line" -> config file wins
# --------------------------------------------------------------------
CONFIG_FILE=""
NO_CONFIG=""
ARGS_FILE=""
VAR=""
DATA_TAG=""
YEAR_MIN=""
YEAR_MAX=""
OUTPUT_DIR=""

# Defaults (used when neither the command line nor the config sets a value):
DEFAULT_VAR="t2m"
DEFAULT_DATA_TAG="cerra-germany-0.05x0.05-sorted"
DEFAULT_YEAR_MIN="2016"
DEFAULT_YEAR_MAX="2025"
DEFAULT_REGION="ger"

usage() {
    echo "Usage: $0 [--config FILE] [options]"
    echo ""
    echo "Options:"
    echo "  --config FILE     read VAR, DATA_TAG, years and mask from a config file"
    echo "                     (VAR = last entry of --data-types, DATA_TAG = --run-name)"
    echo "                     FILE may be a bare name (looked up in the configs"
    echo "                     directory) or any path"
    echo "  --args-file FILE  config-file mode: pass the reconstruction run's args"
    echo "                     file; the analysis script then reads variable, NN dir,"
    echo "                     reference files (last --test-names JSON) and mask"
    echo "                     from it (VAR = --config-name, DATA_TAG = --run-name)"
    echo "  --no-config       ignore the standard config file"
    echo "  --var NAME        variable to evaluate, one of: ${!VAR_FILE_MAP[*]}"
    echo "  --data-tag TAG    dataset tag of the NN reconstruction"
    echo "  --year-min YEAR   first year to evaluate"
    echo "  --year-max YEAR   last year to evaluate"
    echo "  --years Y1 Y2     shorthand for --year-min Y1 --year-max Y2"
    echo "  --output-dir DIR  write results to DIR instead of the experiment's"
    echo "                     evaluation dir (<evaluation-dirs>/<config-name>/"
    echo "                     <run-name>/analysis, next to the NN 'data' dir)"
    echo "  -h, --help        show this help"
    echo ""
    echo "Defaults:  --var ${DEFAULT_VAR}  --data-tag ${DEFAULT_DATA_TAG}  --years ${DEFAULT_YEAR_MIN} ${DEFAULT_YEAR_MAX}"
    echo ""
    echo "Configs directory: ${CONFIG_DIR}"
    echo "Standard config file (used automatically if present):"
    echo "  ${DEFAULT_CONFIG_FILE}"
    echo ""
    echo "Examples:"
    echo "  $0                                # uses the standard config file if present"
    echo "  $0 --config myconfig.txt"
    echo "  $0 --config myconfig.txt --years 2016 2020"
    echo "  $0 --var t2m --data-tag cerra-germany-0.05x0.05-sorted --years 2016 2020"
}

need_value() {  # need_value <flag> <caller-arg-count> <min-args> <hint>
    [[ "$2" -ge "$3" ]] || { echo "ERROR: $1 needs $4" >&2; usage >&2; exit 1; }
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config|-c)   need_value "$1" "$#" 2 "a value (FILE)";     CONFIG_FILE="$2"; shift 2 ;;
        --args-file|-a) need_value "$1" "$#" 2 "a value (FILE)";    ARGS_FILE="$2"; shift 2 ;;
        --no-config)   NO_CONFIG="1"; shift 1 ;;
        --var|-v)      need_value "$1" "$#" 2 "a value (NAME)";     VAR="$2"; shift 2 ;;
        --data-tag|-d) need_value "$1" "$#" 2 "a value (TAG)";      DATA_TAG="$2"; shift 2 ;;
        --year-min)    need_value "$1" "$#" 2 "a value (YEAR)";     YEAR_MIN="$2"; shift 2 ;;
        --year-max)    need_value "$1" "$#" 2 "a value (YEAR)";     YEAR_MAX="$2"; shift 2 ;;
        --years)       need_value "$1" "$#" 3 "two values (Y1 Y2)"; YEAR_MIN="$2"; YEAR_MAX="$3"; shift 3 ;;
        --output-dir|-o) need_value "$1" "$#" 2 "a value (DIR)";    OUTPUT_DIR="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "ERROR: unknown option '$1'" >&2; usage >&2; exit 1 ;;
    esac
done

# --------------------------------------------------------------------
# 1b. VALUES FROM THE CONFIG FILE
#     (only for the settings that were NOT given on the command line)
# --------------------------------------------------------------------
# Print the value of flag "$1" from the config file; "" if absent.
# Handles "--flag value" on one line, "--flag=value", and the value on
# the following line.
cfg_get() {
    tr '\n\r=' '   ' < "${CONFIG_FILE}" | tr -s ' ' | awk -v key="$1" '
        {
            n = split($0, t, " ")
            for (i = 1; i < n; i++)
                if (t[i] == key) { print t[i+1]; exit }
        }'
}

# --config FILE: an existing path (absolute or relative) is used as-is;
# a bare name is looked up in the configs directory.
if [[ -n "${CONFIG_FILE}" && ! -f "${CONFIG_FILE}" && -f "${CONFIG_DIR}/${CONFIG_FILE}" ]]; then
    CONFIG_FILE="${CONFIG_DIR}/${CONFIG_FILE}"
fi

# Neither --config nor --no-config given? Fall back to the STANDARD
# config file, but only if it actually exists.
if [[ -z "${CONFIG_FILE}" && -z "${NO_CONFIG}" && -f "${DEFAULT_CONFIG_FILE}" ]]; then
    CONFIG_FILE="${DEFAULT_CONFIG_FILE}"
fi

# --args-file FILE: same lookup rules as --config (bare name -> CONFIG_DIR).
# When given, the args file of the reconstruction run is used as the config
# source below (it carries --config-name / --run-name / --start-year /
# --end-year) and ARGS_FILE is exported -> the Slurm script runs the analysis
# in config-file mode (no manual paths/years/patterns needed).
if [[ -n "${ARGS_FILE}" && ! -f "${ARGS_FILE}" && -f "${CONFIG_DIR}/${ARGS_FILE}" ]]; then
    ARGS_FILE="${CONFIG_DIR}/${ARGS_FILE}"
fi
if [[ -n "${ARGS_FILE}" && ! -f "${ARGS_FILE}" ]]; then
    echo "ERROR: args file not found: ${ARGS_FILE}" >&2
    [[ "${ARGS_FILE}" != */* ]] && echo "       (also looked in: ${CONFIG_DIR}/)" >&2
    exit 1
fi
if [[ -n "${ARGS_FILE}" ]]; then
    CONFIG_FILE="${ARGS_FILE}"
fi

# --config pointing at an eval args file (one with --test-names): use it as
# ARGS_FILE too, so the job runs in config-file mode and the analysis reads
# the reference/coarse files from the JSON lists instead of name patterns.
if [[ -z "${ARGS_FILE}" && -n "${CONFIG_FILE}" && -f "${CONFIG_FILE}" ]] \
   && grep -q "^--test-names[[:space:]]" "${CONFIG_FILE}"; then
    ARGS_FILE="${CONFIG_FILE}"
fi

if [[ -n "${CONFIG_FILE}" ]]; then
    if [[ ! -f "${CONFIG_FILE}" ]]; then
        echo "ERROR: config file not found: ${CONFIG_FILE}" >&2
        [[ "${CONFIG_FILE}" != */* ]] && echo "       (also looked in: ${CONFIG_DIR}/)" >&2
        exit 1
    fi

    # cfg_set_if_unset <var-name> <config-key>: fill the variable from the
    # config file only when it was NOT given on the command line
    cfg_set_if_unset() {
        local var_name="$1" key="$2" v
        if [[ -z "${!var_name}" ]]; then
            v="$(cfg_get "${key}")"
            [[ -n "${v}" ]] && printf -v "${var_name}" '%s' "${v}"
        fi
    }

    # Evaluation variable: in args-file mode --config-name (the target
    # variable, e.g. rzwc); else LAST entry of --data-types (reverse lookup).
    # Multi-target runs use a '+'-joined config-name (e.g. "t2max+t2min+dewpoint");
    # 4a_slurm_evaluation.sh then analyzes every target, here only the first
    # one names the output/log directories.
    if [[ -z "${VAR}" && -n "${ARGS_FILE}" ]]; then
        v="$(cfg_get --config-name)"
        [[ -n "${v}" ]] && VAR="${v%%+*}"
    fi
    if [[ -z "${VAR}" ]]; then
        data_types="$(cfg_get --data-types)"
        if [[ -n "${data_types}" ]]; then
            var_file_cfg="${data_types##*,}"          # e.g. "tp"
            for key in "${!VAR_FILE_MAP[@]}"; do
                [[ "${VAR_FILE_MAP[${key}]}" == "${var_file_cfg}" ]] && { VAR="${key}"; break; }
            done
            if [[ -z "${VAR}" ]]; then
                echo "ERROR: the last --data-types entry '${var_file_cfg}' is not a known variable." >&2
                echo "       Known variables:" >&2
                list_known_vars
                exit 1
            fi
        fi
    fi

    cfg_set_if_unset DATA_TAG  --run-name
    cfg_set_if_unset YEAR_MIN  --start-year
    cfg_set_if_unset YEAR_MAX  --end-year
fi

# Final defaults (only used if neither CLI nor config provided a value)
VAR="${VAR:-${DEFAULT_VAR}}"
DATA_TAG="${DATA_TAG:-${DEFAULT_DATA_TAG}}"
YEAR_MIN="${YEAR_MIN:-${DEFAULT_YEAR_MIN}}"
YEAR_MAX="${YEAR_MAX:-${DEFAULT_YEAR_MAX}}"

VAR_FILE="${VAR_FILE_MAP[${VAR}]:-}"       # looked up from the map above

if [[ -z "${VAR_FILE}" ]]; then
    echo "ERROR: unknown VAR '${VAR}'. Known variables:" >&2
    list_known_vars
    exit 1
fi

PYTHON_SCRIPT="${SCRIPT_DIR}/4a_analysis_script.py"   # the Python code
SBATCH_SCRIPT="${SCRIPT_DIR}/4a_slurm_evaluation.sh"    # the Slurm script

PATH_ORIGINAL="/work/uo1075/u244085/cerra_data/${VAR}/"
PATH_NN="/work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions/evaluations/${VAR}/${DATA_TAG}/data/"

# Results (figures, NetCDF, stats) go to the experiment's evaluation
# directory, next to the NN 'data' dir:
#   <evaluation-dirs>/<config-name>/<run-name>/${OUTPUT_SUBDIR}/
# (config mode: from the args file; manual mode: PATH_NN/..). The analysis
# script resolves it; pass --output-dir DIR to write elsewhere,
# e.g. the old location "${SCRIPT_DIR}/results/${VAR}/${DATA_TAG}".
OUTPUT_SUBDIR="${OUTPUT_SUBDIR:-analysis}"
LOG_DIR="${SCRIPT_DIR}/4a_eval_logs"                # log folder (auto-created)

# Job name is composed automatically, or hardcode it here:
JOB_NAME="eval_${VAR}_${DATA_TAG}_${YEAR_MIN}-${YEAR_MAX}"

# --------------------------------------------------------------------
# 2. PARAMETERS FOR THE PYTHON SCRIPT
# --------------------------------------------------------------------
RENAME_NN=""                               # e.g. "longitude:lon,latitude:lat" if NN coords differ
QUANTILES="0.05,0.25,0.5,0.75,0.95"        # error quantiles per grid cell
QUANTILE_STRIDE="1"                         # time stride for quantile maps
QQ_STRIDE="${QQ_STRIDE:-1}"                 # time stride of the pooled samples: QQ plot, but
                                            #     also MAE, EV, R2, variance ratio, ROC and
                                            #     pooled FGC; 1 = all days, 10 = every 10th
SCALE="1.0"                                 # scale applied to bias/RMSE/quantile MAPS
CHUNK_TIME="30"                            # dask chunk size along time
DESEASONALIZE="1"                           # 1 = remove day-of-year climatology from both
                                            #     fields before computing EV/correlation
                                            #     (needs >= 2 years; adds a second pass)
POINT_RADIUS_KM="0"                         # Hamburg point stats: >0 pools them over ALL grid cells
                                            #     within this radius (km) of Hamburg;
                                            #     0 = only the nearest grid cell (e.g. 50)
ROC_QUANTILES="0.5,0.9,0.95,0.99"            # reference quantiles for the ROC/AUC/PSS
                                            #     exceedance analysis
FGC_BASELINE="${FGC_BASELINE:-era5}"        # fraction of gap closed vs: era5, coarse (CERRA
                                            #     at 2 deg), climatology or a file template
FGC_ERROR="mae"                             # fraction of gap closed: mae or mse
                                            #     (mse = training loss)
FGC_AGGREGATE="ratio-of-sums"               # ratio-of-sums = sum errors over all
                                            #     years, then divide (robust for dry
                                            #     cells); mean-of-ratios = old behaviour
PCT_BIAS_QUANTILES="0.02,0.5,0.98"          # percentile biases P_q(NN) - P_q(ref)
PCT_BIAS_NORM="mean"                        # mean = divide by the ref. mean (unitless);
                                            #     none = keep variable units (use for degC)
ROCSS_QUANTILES="0.9"                       # per-cell ROCSS events ref > P_q(ref); "" = off
WET_THRESHOLD="auto"                        # rain-frequency metrics: auto = precip only,
                                            #     1 mm/day; a number forces it; off = never
NN_SUFFIX="${NN_SUFFIX:-output}"            # output = mean; sample = one random draw
                                            #     (--write-sample); fair for spell stats
BRIER_THRESHOLDS="hurdle,1,10,20"           # Brier/reliability thresholds in mm/day;
                                            #     hurdle = the run's hurdle threshold
HURDLE_SHIFT="auto"                         # auto = attribute of *_hurdle_params.nc;
                                            #     1 for older --hurdle-shift runs
SPELL_DAYS="10"                             # long dry/wet spell length; 0 = off
SPELL_THRESHOLD="auto"                      # wet day; auto = 1 mm/day in the file unit
THR_FREQ="auto"                             # fixed-threshold day frequencies (VALUE
                                            #     BFB0/BFA20/BFA25): auto = temperature
                                            #     variables; off = never; or lt:0,ge:25
AMS_METRICS="auto"                          # VALUE AMS spells (BDryAMS/BWetAMS dry/wet,
                                            #     BColdAMS/BWarmAMS cold/warm); auto = on
                                            #     for precip and temperature, needs SPELL_DAYS > 0
DERIVE_VPD="${DERIVE_VPD:-auto}"            # VPD from the temperature + dewpoint targets:
                                            #     auto = when the run has both (once per
                                            #     run, results in <output dir>/vpd); 1 / 0
EXTRA_ARGS="${EXTRA_ARGS:-}"                # further options for the analysis script

# File-name patterns passed to the analysis script (overridable via the
# environment). Defaults = newest CERRA product naming:
#   reference : cerra_dm_{var}_{year}_{tag}_ger_{res}.nc  ({res} = target
#               resolution, default 01deg)
#               e.g. cerra_dm_rzwc_2016_remapcon_s1bil_land_thr0.5_ger_01deg.nc
#   NN output : cerra_dm_{var}_{reg}_{year}_crai_{nn}.nc  ({nn} = NN_SUFFIX)
# In args-file mode the reference files come from the last --test-names
# JSON of the args file, so FILE_PATTERN_REF is then unused.
# NOTE: plain if-assignment, not ${VAR:-...}: a '}' inside the default would
# close the parameter expansion early and mangle the pattern
if [[ -z "${FILE_PATTERN_NN:-}" ]]; then
    FILE_PATTERN_NN='cerra_dm_{var}_{reg}_{year}_crai_{nn}.nc'
fi
if [[ -z "${FILE_PATTERN_REF:-}" ]]; then
    FILE_PATTERN_REF='cerra_dm_{var}_{year}_{tag}_ger_{res}.nc'
fi

# --------------------------------------------------------------------
# 2b. OPTIONAL CELL MASK (NetCDF on the same or a similar lat/lon grid)
# --------------------------------------------------------------------
# Default mask (used without a config file). NOTE: this line uses ${VAR}
# (long name, e.g. t2m) and ${YEAR_MIN}; the config-file template below
# uses the SHORT name (e.g. 2t/tp) and its own year -> adjust if needed.
MASK_FILE="/work/uo1075/u244085/cerra_data/mask/cerra_dm_${VAR}_ger_${YEAR_MIN}_steady_mask.nc"
MASK_VAR=$VAR_FILE                               # empty = auto-detect (only variable in the file)
MASK_VALUE="0"                              # mask value that defines the selection
MASK_MODE="exclude"                            # "keep"    -> keep ONLY cells where mask == MASK_VALUE
                                            # "exclude" -> NaN the cells where mask == MASK_VALUE

# From the config file: use the --steady-mask-file template instead.
# {var} is replaced by the SHORT name (as in --data-types), {reg} by
# --region, and {year} (if present) by YEAR_MIN.
if [[ -n "${CONFIG_FILE}" ]]; then
    mask_tmpl="$(cfg_get --steady-mask-file)"
    if [[ -n "${mask_tmpl}" ]]; then
        region_cfg="$(cfg_get --region)"
        region_cfg="${region_cfg:-${DEFAULT_REGION}}"
        MASK_FILE="${mask_tmpl//\{var\}/${VAR}}"
        MASK_FILE="${MASK_FILE//\{reg\}/${region_cfg}}"
        MASK_FILE="${MASK_FILE//\{year\}/${YEAR_MIN}}"
    elif [[ -n "${ARGS_FILE}" ]]; then
        # args-file mode: show the mask the analysis script will take from
        # the args file (--steady-masks, first listed file); it is NOT passed
        # as --mask-file in this mode
        steady="$(cfg_get --steady-masks)"
        [[ -n "${steady}" ]] && MASK_FILE="${steady%%,*}"
    fi
fi

# --------------------------------------------------------------------
# 3. SLURM RESOURCE SETTINGS
# --------------------------------------------------------------------
PARTITION="compute"        # cluster partition
ACCOUNT="uo1075"                  # leave empty if your cluster needs none
TIME="02:00:00"             # walltime HH:MM:SS (5 years of quantiles take a while)
CPUS="8"                    # cpus per task (dask threads)
MEM="32G"                   # memory per node
MAIL_TYPE="START,END,FAIL"            # e.g. "END,FAIL"
MAIL_USER="mats.militzer@studium.uni-hamburg.de"                # your email, used only if

# --------------------------------------------------------------------
# 4. LOG FILES
# --------------------------------------------------------------------
mkdir -p "${LOG_DIR}"
if [[ -n "${OUTPUT_DIR}" ]]; then
    mkdir -p "${OUTPUT_DIR}"
fi
LOG_FILE="${LOG_DIR}/${JOB_NAME}_%j.log"    # %j -> Slurm job ID

# --------------------------------------------------------------------
# 5. EXPORT VARIABLES FOR job.sbatch
# --------------------------------------------------------------------
export PYTHON_SCRIPT PATH_ORIGINAL PATH_NN VAR VAR_FILE YEAR_MIN YEAR_MAX
export OUTPUT_DIR OUTPUT_SUBDIR RENAME_NN QUANTILES QUANTILE_STRIDE QQ_STRIDE SCALE CHUNK_TIME
export DESEASONALIZE POINT_RADIUS_KM ROC_QUANTILES
export FGC_BASELINE FGC_ERROR FGC_AGGREGATE PCT_BIAS_QUANTILES PCT_BIAS_NORM ROCSS_QUANTILES WET_THRESHOLD
export NN_SUFFIX BRIER_THRESHOLDS HURDLE_SHIFT SPELL_DAYS SPELL_THRESHOLD EXTRA_ARGS
export THR_FREQ AMS_METRICS DERIVE_VPD
export MASK_FILE MASK_VAR MASK_VALUE MASK_MODE
export ARGS_FILE FILE_PATTERN_NN FILE_PATTERN_REF

# --------------------------------------------------------------------
# 6. BUILD THE SBATCH COMMAND
# --------------------------------------------------------------------
SBATCH_ARGS=(
    --job-name="${JOB_NAME}"
    --partition="${PARTITION}"
    --time="${TIME}"
    --cpus-per-task="${CPUS}"
    --mem="${MEM}"
    --output="${LOG_FILE}"        # stdout AND stderr go to the same log
    --export=ALL
)

# Optional settings: only add them when they are actually set
[[ -n "${DEPENDENCY:-}" ]] && SBATCH_ARGS+=(--dependency="${DEPENDENCY}" --kill-on-invalid-dep=yes)   # e.g. afterok:<jobid>
[[ -n "${ACCOUNT}"   ]] && SBATCH_ARGS+=(--account="${ACCOUNT}")
[[ -n "${MAIL_TYPE}" && "${MAIL_TYPE}" != "NONE" ]] && SBATCH_ARGS+=(--mail-type="${MAIL_TYPE}")
[[ -n "${MAIL_USER}" && "${MAIL_TYPE}" != "NONE" ]] && SBATCH_ARGS+=(--mail-user="${MAIL_USER}")

# --------------------------------------------------------------------
# 7. SUBMIT
# --------------------------------------------------------------------
echo "Submitting job '${JOB_NAME}' ..."
if [[ -n "${CONFIG_FILE}" ]]; then
    echo "  Config file  : ${CONFIG_FILE}"
fi
[[ -n "${ARGS_FILE}" ]] && echo "  Args file    : ${ARGS_FILE} (config-file mode: reference files from its --test-names)"
echo "  Ref pattern  : ${FILE_PATTERN_REF}"
echo "  NN pattern   : ${FILE_PATTERN_NN}"
echo "  Reference dir : ${PATH_ORIGINAL}"
echo "  NN dir        : ${PATH_NN}"
echo "  Variable      : ${VAR} (internal name: ${VAR_FILE})"
echo "  Data tag      : ${DATA_TAG}"
echo "  Years         : ${YEAR_MIN}-${YEAR_MAX}"
echo "  Mask file     : ${MASK_FILE:-none}"
echo "  Output dir    : ${OUTPUT_DIR:-<experiment evaluation dir>/${OUTPUT_SUBDIR} (resolved by the analysis script, see log)}"
echo "  Log file      : ${LOG_DIR}/${JOB_NAME}_<jobid>.log"
echo ""

sbatch "${SBATCH_ARGS[@]}" "${SBATCH_SCRIPT}" "${DATA_TAG}"