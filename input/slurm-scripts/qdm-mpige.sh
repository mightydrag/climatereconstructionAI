#!/bin/bash
# MPI-GE (MPI-ESM1-2-LR, CMIP6) -> bias-corrected 2deg inputs, in three stages:
#
#   preprocess  cdo: members/years/levels, remap onto the 2deg CERRA grid,
#               units, CERRA names, rolling variables   (notebooks/mpige_preprocess.py)
#   fit         pooled QDM: historical EQM + scenario windows
#   apply       correct every member file
#
# Submit from the repository root, each stage after the previous one succeeded:
#
#   jid1=$(sbatch --parsable input/slurm-scripts/qdm-mpige.sh preprocess)
#   jid2=$(sbatch --parsable --dependency=afterok:$jid1 input/slurm-scripts/qdm-mpige.sh fit)
#   sbatch --dependency=afterok:$jid2 input/slurm-scripts/qdm-mpige.sh apply
#
# Settings can be overridden per submission, e.g.
#   SSP=ssp245 MEMBERS=1-10 sbatch input/slurm-scripts/qdm-mpige.sh preprocess
#   PRE_VARS=t2m,tp,tp_30dsum sbatch ...   (config keys; names come from the
#                                           shared table climatereconstructionai/variables.py;
#                                           PRE_VARS= for none, ERA5-only)
#   ERA5_VARS=q850,tp_era5 sbatch ...       inputs trained on ERA5, corrected against
#                                           ERA5 instead of CERRA (default: all keys
#                                           with an era5 source; ERA5_VARS= for none)
#   REG=ger16 sbatch ...                    region of the 2deg reference (default ger)
# Run "DRY_RUN=1 bash input/slurm-scripts/qdm-mpige.sh preprocess" on a login
# node first to see the cdo commands (only the preprocess stage has a dry run).
# Start it with bash or sbatch, not sh (the script uses bash arrays and shopt).

#SBATCH -J qdm-mpige
#SBATCH -p compute
#SBATCH --account=kd1418
#SBATCH -c 32
#SBATCH --mem=50000
#SBATCH --time=01:00:00
#SBATCH --output=logs/qdm-mpige_%j.out
#SBATCH --error=logs/qdm-mpige_%j.err
#SBATCH --mail-user=mats.militzer@studium.uni-hamburg.de
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
unset LD_LIBRARY_PATH
module load cdo
STAGE="${1:?usage: qdm-mpige.sh preprocess|fit|apply}"

# ---- settings --------------------------------------------------------------
WORK=/work/uo1075/u244085
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
CERRA="${CERRA:-$WORK/cerra_data}"
ERA5="${ERA5:-$WORK/era5_data}"            # pre_process_era5.py / shift_daily.py products
REG="${REG:-ger32}"                           # region of the 2deg reference files
MPI="${MPI:-$WORK/mpi-ge}"              # preprocessed (raw) MPI fields
QDM="${QDM:-$WORK/qdm_mpige}"               # fitted transfer functions
MPI_QDM="${MPI_QDM:-$WORK/mpige_2deg_qdm}"  # corrected MPI fields
SSP="${SSP:-ssp370}"
MEMBERS="${MEMBERS:-r*i1p1f1}"
CAL="${CAL:-1985-2015}"                     # calibration period (hist + SSP years)
HIST_START="${CAL%-*}"
JOBS="${JOBS:-32}"                          # parallel cdo processes
MODEL=MPI-ESM1-2-LR

# one 2deg CERRA input file: remapping target (grid and region)
# (2deg files are named like the 0.1deg ones with _2deg instead of _01deg)
if [ -z "${GRID_FROM:-}" ]; then
    shopt -s nullglob
    grid_files=("$ERA5"/2t/era5_dm_2t_"${HIST_START}"_*_"${REG}"_2deg.nc)
    shopt -u nullglob
    [ ${#grid_files[@]} -gt 0 ] || { echo "no 2deg CERRA t2m file for $HIST_START" >&2; exit 1; }
    GRID_FROM="${grid_files[0]}"
fi
# 2deg CERRA reference; '*' folder because u/v live in uv/, the year pattern
# keeps t2m from matching t2m_10dmean
# {var} (ERA5 short name: 2t, msl, ...), not {key}: --keys auto maps 2t -> t2m,
# the CERRA folder key, but the ERA5 files are named era5_dm_2t_..., in 2t/
REF="$ERA5/*/era5_dm_{var}_[12][0-9][0-9][0-9]_*_${REG}_2deg.nc"

# config keys (folder names) to process. Everything else -- CERRA names, folder
# keys, which variables are corrected multiplicatively -- comes from the shared
# table climatereconstructionai/variables.py
DEFAULT_VARS="t2m,t2max,t2min,dewpoint,relative_humidity,mslp,u,v,tp,t850,rh850,u850,v850,t700,rh700,u700,v700,t500,rh500,u500,v500,q850,q700,q500,z850,z700,z500"
#DEFAULT_VARS+=",tp_10dsum,tp_30dsum,t2m_10dmean,relative_humidity_10dmean"
# root-zone soil moisture (JSBACH mrsol over 0-1 m) and its memory windows,
# next-day predictors of the start-day precipitation runs (CERRA --leads 1)
#DEFAULT_VARS+=",rzwc,tp_7dsum,tp_90dsum,t2m_30dmean"
DEFAULT_VARS+=",rh850_lead1,u850_lead1,v850_lead1,mslp_lead1"
# Not here: inputs trained on ERA5 (q850, q850_lead1, *_era5, tp_era5_lag1/lead1)
# -> ERA5_VARS: fitted one by one against their ERA5 product (variables.py era5ref)
PRE_VARS="${PRE_VARS-$DEFAULT_VARS}"       # override the whole list, e.g. PRE_VARS=t2m,tp; empty = none
TRACE="${TRACE:-0.1}"                       # mm (per day / per window)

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
#LD_LIBRARY_PATH_PRE_CONDA="${LD_LIBRARY_PATH:-}"
#export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1       # progress lines appear in the log as they happen
cd "$REPO"
echo "stage=$STAGE ssp=$SSP calibration=$CAL members=$MEMBERS repo=$REPO"
VARTAB=climatereconstructionai/variables.py
FIT_VARS="$(python3 $VARTAB shorts "$PRE_VARS")"   # e.g. t2m -> 2t, mslp -> msl
# ERA5-trained inputs: "key short ncname glob" per line (unset = all of them)
ERA5_VARS="${ERA5_VARS-$(python3 $VARTAB era5keys)}"
ERA5_REFS="$( [ -n "$ERA5_VARS" ] && python3 $VARTAB era5ref "$ERA5" "$REG" "$ERA5_VARS" )"
ERA5_SHORTS="$(awk '{print $2}' <<< "$ERA5_REFS" | paste -sd, -)"
ALL_VARS="$PRE_VARS${ERA5_VARS:+${PRE_VARS:+,}$ERA5_VARS}"       # preprocess --vars
APPLY_VARS="$FIT_VARS${ERA5_SHORTS:+${FIT_VARS:+,}$ERA5_SHORTS}"  # apply loop
[ -n "$ALL_VARS" ] || { echo "PRE_VARS and ERA5_VARS are both empty -- nothing to do" >&2; exit 1; }
QDM_ERA5="$QDM/era5"                                 # their transfer functions

case "$STAGE" in
preprocess)
    # cdo is a spack binary: with the conda lib dir on LD_LIBRARY_PATH it loads
    # the env's libicuuc, which needs a newer GLIBCXX than spack's libstdc++
    # ("version `GLIBCXX_3.4.30' not found"). Run the cdo stage without it.
    echo "grid: $GRID_FROM"
    unset LD_LIBRARY_PATH
    #LD_LIBRARY_PATH="$LD_LIBRARY_PATH_PRE_CONDA" 
    python3 notebooks/mpige_preprocess.py \
        --grid-from "$GRID_FROM" --out "$MPI" \
        --experiments "historical:${HIST_START}-2014" "${SSP}:2015-2100" \
        --vars "$ALL_VARS" --members "$MEMBERS" --jobs "$JOBS" \
        ${DRY_RUN:+--dry-run}
    ;;

fit)
    #unset LD_LIBRARY_PATH
    mkdir -p "$QDM"
    # Every fit below is independent (variables, historical vs scenario): run
    # them as parallel processes, at most FIT_JOBS at a time. Memory per
    # process ~3 GB (historical) / ~5 GB (scenario, 50 members): FIT_JOBS x 5 GB
    # must fit into --mem. One log per fit: qdm-mpige_fit_<name>_<jobid>.log
    FIT_JOBS="${FIT_JOBS:-6}"
    fit_pids=()
    run_fit() {         # run_fit NAME ARGS... (background, throttled)
        local name="$1"; shift
        while [ "$(jobs -rp | wc -l)" -ge "$FIT_JOBS" ]; do wait -n || true; done
        echo "start fit: $name"
        python3 -m climatereconstructionai.quantile_mapping.ensemble fit "$@" \
            > "qdm-mpige_fit_${name}_${SLURM_JOB_ID:-local}.log" 2>&1 &
        fit_pids+=("$!:$name")
    }
    if [ -n "$FIT_VARS" ]; then
        common=(--ref "$REF" --mod "$HIST,$SCEN" --vars "$FIT_VARS" --keys auto
                --ratio-vars auto --period "$CAL" --group-by-month
                --precip-trace "$TRACE" --time-floor D)
        # historical members: EQM on the calibration climate
        run_fit hist "${common[@]}" --out "$QDM/qdm_hist.npz"
        # scenario: QDM in 30-year windows (2015-2044 ... 2071-2100)
        run_fit "$SSP" "${common[@]}" \
            --fut-mod "$SCEN" --fut-period 2015-2100 --window 30 --step 10 \
            --out "$QDM/qdm_${SSP}.npz"
    fi
    # ERA5-trained inputs: one fit per variable against its ERA5 product; the
    # dry-day trace only for precipitation (not for humidity, kg/kg)
    mkdir -p "$QDM_ERA5"
    while read -r key short name pat; do
        [ -n "$key" ] || continue
        echo "--- $key: reference $pat ($name)"
        tr=()
        case "$key" in tp*) tr=(--precip-trace "$TRACE") ;; esac
        e5=(--ref "$pat" --mod "$HIST,$SCEN" --vars "$short:$name" --keys auto
            --ratio-vars auto --period "$CAL" --group-by-month "${tr[@]}" --time-floor D)
        run_fit "hist_${key}" "${e5[@]}" --out "$QDM_ERA5/qdm_hist_${key}.npz"
        run_fit "${SSP}_${key}" "${e5[@]}" \
            --fut-mod "$SCEN" --fut-period 2015-2100 --window 30 --step 10 \
            --out "$QDM_ERA5/qdm_${SSP}_${key}.npz"
    done <<< "$ERA5_REFS"
    failed=0
    for p in "${fit_pids[@]}"; do
        if wait "${p%%:*}"; then
            echo "done fit: ${p#*:}"
        else
            echo "fit FAILED: ${p#*:} (see qdm-mpige_fit_${p#*:}_*.log)" >&2
            failed=1
        fi
    done
    [ "$failed" -eq 0 ]
    ;;

apply)
    IFS=, read -ra vars <<< "$APPLY_VARS"
    pids=()
    for v in "${vars[@]}"; do       # one process per variable, in parallel
        key="$(python3 $VARTAB keys "$v")"   # output folder = config key, as for CERRA
        mkdir -p "$MPI_QDM/$key"
        if [[ ",$ERA5_SHORTS," == *",$v,"* ]]; then     # trained on ERA5
            qh="$QDM_ERA5/qdm_hist_${key}.npz"; qs="$QDM_ERA5/qdm_${SSP}_${key}_windows.json"
        else
            qh="$QDM/qdm_hist.npz"; qs="$QDM/qdm_${SSP}_windows.json"
        fi
        (
          set -e
          python3 -m climatereconstructionai.quantile_mapping.ensemble apply \
              --qdm "$qh" --mod "$HIST" --vars "$v" \
              --keys auto --out-dir "$MPI_QDM/$key"
          python3 -m climatereconstructionai.quantile_mapping.ensemble apply \
              --qdm "$qs" --mod "$SCEN" --vars "$v" \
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

*)
    echo "unknown stage: $STAGE (preprocess|fit|apply)" >&2
    exit 1
    ;;
esac
echo "done: $STAGE"