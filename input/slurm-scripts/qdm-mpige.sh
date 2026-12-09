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
# Optional, after preprocess (mbcn) and after apply/mbcn (diagnostics):
#   sbatch input/slurm-scripts/qdm-mpige.sh mbcn
#   sbatch input/slurm-scripts/qdm-mpige.sh diagnostics
#
# Settings can be overridden per submission, e.g.
#   SSP=ssp245 MEMBERS=1-10 sbatch input/slurm-scripts/qdm-mpige.sh preprocess
#   PRE_VARS=t2m,tp,tp_30dsum sbatch ...   (config keys; names come from the
#                                           shared table climatereconstructionai/variables.py)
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

STAGE="${1:?usage: qdm-mpige.sh preprocess|fit|apply|mbcn|diagnostics}"

# ---- settings --------------------------------------------------------------
WORK=/work/uo1075/u244085
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
CERRA="${CERRA:-$WORK/cerra_data}"
MPI="${MPI:-$WORK/mpige_2deg}"              # preprocessed (raw) MPI fields
QDM="${QDM:-$WORK/qdm_mpige}"               # fitted transfer functions
MPI_QDM="${MPI_QDM:-$WORK/mpige_2deg_qdm}"  # corrected MPI fields (QDM)
MPI_MBCN="${MPI_MBCN:-$WORK/mpige_2deg_mbcn}" # corrected MPI fields (MBCn, optional)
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

# config keys (folder names) to process. Everything else -- CERRA names, folder
# keys, which variables are corrected multiplicatively -- comes from the shared
# table climatereconstructionai/variables.py
DEFAULT_VARS="t2m,t2max,t2min,dewpoint,relative_humidity,mslp,u,v,tp"
DEFAULT_VARS+=",tp_10dsum,tp_30dsum,t2m_10dmean,relative_humidity_10dmean"
PRE_VARS="${PRE_VARS:-$DEFAULT_VARS}"       # override the whole list, e.g. PRE_VARS=t2m,tp
TRACE=0.1                                   # mm (per day / per window)

# variables corrected TOGETHER by MBCn (config keys; daily core inputs)
MBCN_KEYS="${MBCN_KEYS:-t2m,t2max,t2min,dewpoint,relative_humidity,mslp,u,v,tp}"

HIST="$MPI/{key}/{key}_day_${MODEL}_historical_*.nc"
SCEN="$MPI/{key}/{key}_day_${MODEL}_${SSP}_*.nc"

# ---- environment -----------------------------------------------------------
module load cdo
source ~/.bashrc
mamba activate crai
cd "$REPO"
echo "stage=$STAGE ssp=$SSP calibration=$CAL members=$MEMBERS repo=$REPO"
VARTAB=climatereconstructionai/variables.py
FIT_VARS="$(python3 $VARTAB shorts "$PRE_VARS")"   # e.g. t2m -> 2t, mslp -> msl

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

mbcn)
    # optional: multivariate correction (Cannon 2018) of MBCN_KEYS together;
    # rolling variables stay with QDM. Two runs: calibration climate and the
    # scenario windows. Output: $MPI_MBCN/{hist,$SSP}/<key>/<key>_mbcn_<member>_<years>.nc
    MB_VARS="$(python3 $VARTAB shorts "$MBCN_KEYS")"
    common=(--ref "$REF" --mod "$HIST,$SCEN" --vars "$MB_VARS" --period "$CAL"
            --group-by-month --precip-trace "$TRACE" --time-floor D
            --n-escore 500 --jobs "$JOBS")
    python3 -m climatereconstructionai.quantile_mapping.mbcn run "${common[@]}" \
        --out-dir "$MPI_MBCN/hist"
    python3 -m climatereconstructionai.quantile_mapping.mbcn run "${common[@]}" \
        --fut-mod "$SCEN" --fut-period 2015-2100 --window 30 --step 10 \
        --out-dir "$MPI_MBCN/$SSP"
    ;;

diagnostics)
    # how well raw / QDM / MBCn reproduce CERRA's joint behaviour (calibration period)
    D_VARS="$(python3 $VARTAB shorts "${DIAG_KEYS:-$MBCN_KEYS}")"
    QDM_FILES="$MPI_QDM/{key}/{key}_day_${MODEL}_historical_*_qdm.nc,$MPI_QDM/{key}/{key}_day_${MODEL}_${SSP}_*_qdm.nc"
    sets=(--set raw="$HIST,$SCEN" --set qdm="$QDM_FILES")
    [ -d "$MPI_MBCN/hist" ] && sets+=(--set mbcn="$MPI_MBCN/hist/{key}/{key}_mbcn_*.nc")
    python3 -m climatereconstructionai.quantile_mapping.diagnostics compare \
        --ref "$REF" "${sets[@]}" --vars "$D_VARS" --period "$CAL" --time-floor D \
        --out "diagnostics_${SSP}_${CAL}.csv"
    ;;

*)
    echo "unknown stage: $STAGE (preprocess|fit|apply|mbcn|diagnostics)" >&2
    exit 1
    ;;
esac
echo "done: $STAGE"
