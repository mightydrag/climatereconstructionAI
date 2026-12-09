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
# Run "DRY_RUN=1 bash input/slurm-scripts/qdm-mpige.sh preprocess" on a login
# node first to see the cdo commands (only the preprocess stage has a dry run).

#SBATCH -J qdm-mpige
#SBATCH -p compute
#SBATCH --account=kd1418
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=qdm-mpige_%j.out

set -euo pipefail

STAGE="${1:?usage: qdm-mpige.sh preprocess|fit|apply}"

# ---- settings --------------------------------------------------------------
WORK=/work/uo1075/u244085
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
CERRA="${CERRA:-$WORK/cerra_data}"
MPI="${MPI:-$WORK/mpige_2deg}"              # preprocessed (raw) MPI fields
QDM="${QDM:-$WORK/qdm_mpige}"               # fitted transfer functions
MPI_QDM="${MPI_QDM:-$WORK/mpige_2deg_qdm}"  # corrected MPI fields
SSP="${SSP:-ssp585}"
MEMBERS="${MEMBERS:-all}"
CAL="${CAL:-1996-2025}"                     # calibration period (hist + SSP years)
HIST_START="${CAL%-*}"
JOBS="${JOBS:-32}"                          # parallel cdo processes
MODEL=MPI-ESM1-2-LR

# one 2deg CERRA input file: remapping target (grid and region)
# (2deg files are named like the 0.1deg ones with _2deg instead of _01deg)
if [ -z "${GRID_FROM:-}" ]; then
    shopt -s nullglob
    grid_files=("$CERRA"/t2m/cerra_dm_t2m_"${HIST_START}"_*_ger_2deg.nc)
    shopt -u nullglob
    [ ${#grid_files[@]} -gt 0 ] || { echo "no 2deg CERRA t2m file for $HIST_START" >&2; exit 1; }
    GRID_FROM="${grid_files[0]}"
fi
# 2deg CERRA reference; '*' folder because u/v live in uv/, the year pattern
# keeps t2m from matching t2m_10dmean
REF="$CERRA/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc"

# config keys for the preprocessing ...
PRE_VARS="t2m,t2max,t2min,dewpoint,relative_humidity,mslp,u,v,tp"
PRE_VARS+=",tp_10dsum,tp_30dsum,t2m_10dmean,relative_humidity_10dmean"
# ... and the matching options of the fit (printed by the preprocessing)
FIT_VARS="2t,2tmax,2tmin,dewpoint,2r,msl,u,v,tp"
FIT_VARS+=",tp_10dsum,tp_30dsum,2t_10dmean,relative_humidity_10dmean"
FIT_KEYS="2t=t2m,2tmax=t2max,2tmin=t2min,2r=relative_humidity,msl=mslp"
FIT_KEYS+=",2t_10dmean=t2m_10dmean"
RATIO_VARS="tp_10dsum,tp_30dsum"
TRACE=0.1                                   # mm (per day / per window)

HIST="$MPI/{key}/{key}_day_${MODEL}_historical_*.nc"
SCEN="$MPI/{key}/{key}_day_${MODEL}_${SSP}_*.nc"

# ---- environment -----------------------------------------------------------
module load cdo
source ~/.bashrc
mamba activate crai
cd "$REPO"
echo "stage=$STAGE ssp=$SSP calibration=$CAL members=$MEMBERS repo=$REPO"

case "$STAGE" in
preprocess)
    echo "grid: $GRID_FROM"
    python3 notebooks/mpige_preprocess.py \
        --grid-from "$GRID_FROM" --out "$MPI" \
        --experiments "historical:${HIST_START}-2014" "${SSP}:2015-2100" \
        --vars "$PRE_VARS" --members "$MEMBERS" --jobs "$JOBS" \
        ${DRY_RUN:+--dry-run}
    ;;

fit)
    mkdir -p "$QDM"
    common=(--ref "$REF" --mod "$HIST,$SCEN" --vars "$FIT_VARS" --keys "$FIT_KEYS"
            --ratio-vars "$RATIO_VARS" --period "$CAL" --group-by-month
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
    IFS=, read -ra keymap <<< "$FIT_KEYS"
    pids=()
    for v in "${vars[@]}"; do       # one process per variable, in parallel
        key="$v"                    # output folder = config key, as for CERRA
        for kv in "${keymap[@]}"; do [ "${kv%%=*}" = "$v" ] && key="${kv#*=}"; done
        mkdir -p "$MPI_QDM/$key"
        (
          set -e
          python3 -m climatereconstructionai.quantile_mapping.ensemble apply \
              --qdm "$QDM/qdm_hist.npz" --mod "$HIST" --vars "$v" \
              --keys "$FIT_KEYS" --out-dir "$MPI_QDM/$key"
          python3 -m climatereconstructionai.quantile_mapping.ensemble apply \
              --qdm "$QDM/qdm_${SSP}_windows.json" --mod "$SCEN" --vars "$v" \
              --keys "$FIT_KEYS" --out-dir "$MPI_QDM/$key"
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
