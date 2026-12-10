#!/bin/bash
# MPI-GE (MPI-ESM1-2-LR, CMIP6) -> bias-corrected 2deg inputs, in three stages:
#
#   preprocess  cdo: members/years/levels, remap onto the 2deg CERRA grid,
#               units, CERRA names, rolling variables   (notebooks/mpige_preprocess.py)
#   fit         pooled QDM: historical EQM + scenario windows
#   apply       correct every member file
#   evaluate    raw and corrected members vs CERRA over EVAL (default: after CAL to 2025)
#
# Submit from the repository root or from input/slurm-scripts/ (then without the
# input/slurm-scripts/ prefix); logs go to <repository>/logs/ (create it once).
# Each stage after the previous one succeeded:
#
#   jid1=$(sbatch --parsable input/slurm-scripts/qdm-mpige.sh preprocess)
#   jid2=$(sbatch --parsable --dependency=afterok:$jid1 input/slurm-scripts/qdm-mpige.sh fit)
#   jid3=$(sbatch --parsable --dependency=afterok:$jid2 input/slurm-scripts/qdm-mpige.sh apply)
#   sbatch --dependency=afterok:$jid3 input/slurm-scripts/qdm-mpige.sh evaluate
#
# One variable per job, several at once on the shared partition:
#   input/slurm-scripts/qdm-mpige-parallel.sh fit apply evaluate
# (see that script; it submits this one as a job array).
#
# Settings can be overridden per submission, e.g.
#   SSP=ssp245 MEMBERS=1-10 sbatch input/slurm-scripts/qdm-mpige.sh preprocess
#   PRE_VARS=t2m,tp,tp_30dsum sbatch ...   (config keys; names come from the
#                                           shared table climatereconstructionai/variables.py)
# Run "DRY_RUN=1 bash input/slurm-scripts/qdm-mpige.sh preprocess" on a login
# node first to see the cdo commands (only the preprocess stage has a dry run).
# Start it with bash or sbatch, not sh (the script uses bash arrays and shopt).

#SBATCH -J qdm-mpige
#SBATCH -p compute
#SBATCH --account=kd1418
#SBATCH -c 32
#SBATCH --mem=5000
#SBATCH --time=04:00:00
#SBATCH --output=/work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions/logs/qdm-mpige_%j.out
#SBATCH --error=/work/uo1075/u244085/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions/logs/qdm-mpige_%j.err
#SBATCH --mail-user=mats.militzer@studium.uni-hamburg.de
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail

STAGE="${1:?usage: qdm-mpige.sh preprocess|fit|apply|evaluate|vars|collect}"

# ---- settings --------------------------------------------------------------
WORK=/work/uo1075/u244085
# repository root: the submit folder or one of its parents, so the script can be
# submitted from the repository root or from input/slurm-scripts/
find_repo() {
    local d="$1"
    while [ -n "$d" ] && [ "$d" != / ]; do
        [ -f "$d/climatereconstructionai/variables.py" ] && { echo "$d"; return 0; }
        d="$(dirname "$d")"
    done
    return 1
}
REPO="${REPO:-$(find_repo "${SLURM_SUBMIT_DIR:-$PWD}" \
    || echo "$WORK/trees_in_the_city/ML_downscaling/Physics-Informed-CNN-Reconstructions")}"
CERRA="${CERRA:-$WORK/cerra_data}"
MPI="${MPI:-$WORK/mpi-ge}"              # preprocessed (raw) MPI fields
QDM="${QDM:-$WORK/qdm_mpige}"               # fitted transfer functions
MPI_QDM="${MPI_QDM:-$WORK/mpige_2deg_qdm}"  # corrected MPI fields
SSP="${SSP:-ssp370}"
MEMBERS="${MEMBERS:-all}"
CAL="${CAL:-1985-2015}"                     # calibration period (hist + SSP years)
HIST_START="${CAL%-*}"
# evaluation period: by default the years after CAL up to 2025, so no
# evaluation year was seen by the fit (CAL=1985-2015 -> 2016-2025)
EVAL="${EVAL:-$(( ${CAL#*-} + 1 ))-2025}"
JOBS="${JOBS:-32}"                          # parallel cdo processes
MODEL=MPI-ESM1-2-LR

# 2deg CERRA reference; '*' folder because u/v live in uv/, the year pattern
# keeps t2m from matching t2m_10dmean
REF="$CERRA/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc"

# config keys (folder names) to process. Everything else -- CERRA names, folder
# keys, which variables are corrected multiplicatively -- comes from the shared
# table climatereconstructionai/variables.py
DEFAULT_VARS="t2m,t2max,t2min,dewpoint,relative_humidity,mslp,u,v,tp,t850,rh850,u850,v850,t700,rh700,u700,v700"
DEFAULT_VARS+=",tp_10dsum,tp_30dsum,t2m_10dmean,relative_humidity_10dmean"
PRE_VARS="${PRE_VARS:-$DEFAULT_VARS}"       # override the whole list, e.g. PRE_VARS=t2m,tp
TRACE=0.1                                   # mm (per day / per window)

# list the variables (used by qdm-mpige-parallel.sh; no environment needed)
if [ "$STAGE" = vars ]; then
    tr ',' '\n' <<< "$PRE_VARS" | sed '/^$/d'
    exit 0
fi

# join the per-variable evaluation summaries of qdm-mpige-parallel.sh
if [ "$STAGE" = collect ]; then
    out="$QDM/evaluate_${SSP}_${EVAL}_summary.csv"
    shopt -s nullglob
    files=("$QDM"/*/evaluate_"${SSP}"_"${EVAL}"/summary.csv)
    shopt -u nullglob
    [ ${#files[@]} -gt 0 ] || { echo "no summaries in $QDM/*/evaluate_${SSP}_${EVAL}/" >&2; exit 1; }
    awk 'FNR > 1 || NR == 1' "${files[@]}" > "$out"
    echo "joined ${#files[@]} variable summaries -> $out"
    exit 0
fi

# array task of qdm-mpige-parallel.sh: one variable of PRE_VARS per task, with
# its own QDM folder (each fit writes its own .npz files)
if [ -n "${QDM_ARRAY:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    mapfile -t _vars < <(tr ',' '\n' <<< "$PRE_VARS" | sed '/^$/d')
    PRE_VARS="${_vars[$SLURM_ARRAY_TASK_ID]:?no variable for array task $SLURM_ARRAY_TASK_ID}"
    QDM="$QDM/$PRE_VARS"
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    echo "array task $SLURM_ARRAY_TASK_ID: variable $PRE_VARS, QDM folder $QDM"
fi

HIST="$MPI/{key}/{key}_day_${MODEL}_historical_*.nc"
SCEN="$MPI/{key}/{key}_day_${MODEL}_${SSP}_*.nc"

# ---- environment -----------------------------------------------------------
# /etc/bashrc, ~/.bashrc and the conda/mamba hooks read unset variables
# (e.g. BASHRCSOURCED), which "set -u" turns into errors: relax it while loading
set +u
module load cdo
source ~/.bashrc
ENV_NAME="${ENV_NAME:-crai}"
if ! mamba activate "$ENV_NAME" 2>/dev/null; then
    # ~/.bashrc returns early in non-interactive shells: initialise mamba here
    MAMBA_ROOT="${MAMBA_ROOT:-$HOME/miniforge3}"
    if [ -f "$MAMBA_ROOT/etc/profile.d/conda.sh" ]; then
        source "$MAMBA_ROOT/etc/profile.d/conda.sh"
        conda activate "$ENV_NAME"
    else
        eval "$(mamba shell hook --shell bash)"
        mamba activate "$ENV_NAME"
    fi
fi
set -u
# the env's libstdc++ first: the system one in /lib64 lacks GLIBCXX_3.4.29
# (needed by libLerc, loaded via Pillow/torchvision)
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1       # progress lines appear in the log as they happen
cd "$REPO"
echo "stage=$STAGE ssp=$SSP calibration=$CAL members=$MEMBERS repo=$REPO"
VARTAB=climatereconstructionai/variables.py
FIT_VARS="$(python3 $VARTAB shorts "$PRE_VARS")"   # e.g. t2m -> 2t, mslp -> msl

case "$STAGE" in
preprocess)
    # one 2deg CERRA input file: remapping target (grid and region)
    # (2deg files are named like the 0.1deg ones with _2deg instead of _01deg)
    if [ -z "${GRID_FROM:-}" ]; then
        shopt -s nullglob
        grid_files=("$CERRA"/t2m/cerra_dm_t2m_"${HIST_START}"_*_ger_2deg.nc)
        shopt -u nullglob
        [ ${#grid_files[@]} -gt 0 ] || { echo "no 2deg CERRA t2m file for $HIST_START" >&2; exit 1; }
        GRID_FROM="${grid_files[0]}"
    fi
    echo "grid: $GRID_FROM"
    python3 notebooks/mpige_preprocess.py \
        --grid-from "$GRID_FROM" --out "$MPI" \
        --experiments "historical:${HIST_START}-2014" "${SSP}:2015-2100" \
        --vars "$PRE_VARS" --members "$MEMBERS" --jobs "$JOBS" \
        ${DRY_RUN:+--dry-run}
    ;;

fit)
    mkdir -p "$QDM"
    common=(--ref "$REF" --mod "$HIST,$SCEN" --vars "$FIT_VARS" --keys auto
            --ratio-vars auto --period "$CAL" --group-by-month
            --precip-trace "$TRACE" --time-floor D)
    # historical members: EQM on the calibration climate
    python3 -m climatereconstructionai.quantile_mapping.ensemble fit "${common[@]}" \
        --out "$QDM/qdm_hist.npz"
    # scenario: QDM in 30-year windows (2015-2044 ... 2071-2100)
    python3 -m climatereconstructionai.quantile_mapping.ensemble fit "${common[@]}" \
        --fut-mod "$SCEN" --fut-period 2015-2100 --window 30 --step 10 \
        --out "$QDM/qdm_${SSP}.npz"
    ;;

apply)
    IFS=, read -ra vars <<< "$FIT_VARS"
    pids=()
    for v in "${vars[@]}"; do       # one process per variable, in parallel
        key="$(python3 $VARTAB keys "$v")"   # output folder = config key, as for CERRA
        mkdir -p "$MPI_QDM/$key"
        (
          set -e
          python3 -m climatereconstructionai.quantile_mapping.ensemble apply \
              --qdm "$QDM/qdm_hist.npz" --mod "$HIST" --vars "$v" \
              --keys auto --out-dir "$MPI_QDM/$key"
          python3 -m climatereconstructionai.quantile_mapping.ensemble apply \
              --qdm "$QDM/qdm_${SSP}_windows.json" --mod "$SCEN" --vars "$v" \
              --keys auto --out-dir "$MPI_QDM/$key"
        ) > "qdm-mpige_apply_${v}_${SLURM_JOB_ID:-local}.log" 2>&1 &
        pids+=("$!:$v")
    done
    failed=0
    for p in "${pids[@]}"; do
        if ! wait "${p%%:*}"; then
            echo "apply FAILED for ${p#*:} (see qdm-mpige_apply_${p#*:}_*.log)" >&2
            failed=1
        fi
    done
    [ "$failed" -eq 0 ]
    ;;

evaluate)
    # raw vs corrected members against CERRA over EVAL; distributional, per grid cell
    out="$QDM/evaluate_${SSP}_${EVAL}"
    HIST_QDM="$MPI_QDM/{key}/{key}_day_${MODEL}_historical_*_qdm.nc"
    SCEN_QDM="$MPI_QDM/{key}/{key}_day_${MODEL}_${SSP}_*_qdm.nc"
    if [ "${EVAL%-*}" -ge 2015 ]; then      # scenario years only
        raw="$SCEN"; qdm="$SCEN_QDM"
    elif [ "${EVAL#*-}" -le 2014 ]; then    # historical years only
        raw="$HIST"; qdm="$HIST_QDM"
    else
        raw="$HIST,$SCEN"; qdm="$HIST_QDM,$SCEN_QDM"
    fi
    python3 -m climatereconstructionai.quantile_mapping.compare \
        --ref "$REF" --mod "raw=$raw" --mod "qdm=$qdm" \
        --vars "$FIT_VARS" --keys auto --ratio-vars auto --period "$EVAL" \
        --precip-trace "$TRACE" --time-floor D --out-dir "$out"
    ;;

*)
    echo "unknown stage: $STAGE (preprocess|fit|apply|evaluate|vars|collect)" >&2
    exit 1
    ;;
esac
echo "done: $STAGE"