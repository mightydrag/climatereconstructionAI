#!/bin/bash
# ============================================================================
# Step 7: climate (unpaired) evaluation of the MPI-GE-driven run of an
# experiment, i.e. of the inference jobs submitted by 6_apply_mpi_qdm.py.
#
# A free-running MPI-GE member has its own weather, so the day-by-day 4a
# metrics are meaningless; this submits 4b_climate_evaluation.py (distribution
# metrics per season and member, gap closed against the coarse QDM input) for
# every member of the experiment's per-member run directories:
#
#   <ML_PATH>/evaluations/<config-name>/<run-name>/mpi-<exp>/<member>/data/
#       cerra_dm_<var>_<reg>_<year>_crai_<nn>.nc
#
# Usage:
#   ./7_evaluate_mpi.sh EVAL_CONFIG [options]
#   ./7_evaluate_mpi.sh EXPERIMENT  [options]
#
#   EVAL_CONFIG      eval config of the trained run, the same as in step 6
#                    (input/levante/eval-cnn-cerra-<run>.txt; recommended)
#   EXPERIMENT       experiment key of notebooks/cerra_experiment_config.py:
#                    the eval config of its current definition
#   --var KEY        target variable to evaluate (default: the experiment's
#                    config-name, i.e. its first target)
#   --ssp SSP        scenario of the MPI run (default: ssp370)
#   --historical     evaluate the historical run (default years 1985-2014)
#   --years Y1-Y2    NN years (default: scenario 2015-2100 / historical 1985-2014)
#   --members M      member numbers for 4b, e.g. 1-30 (default: 1-30)
#   --member-format FMT  member tag format (default 'r{}i1p1f1')
#   --ref hyras|cerra reference: HYRAS on the target grid (default) or the
#                    CERRA 0.1 deg target files of the experiment. HYRAS
#                    (notebooks/prepare_hyras.py) has t2m, t2max, t2min,
#                    dewpoint, tp and relative_humidity only
#   --ref-years Y1-Y2  reference years (default: --years). Required for a
#                    scenario run: neither HYRAS nor CERRA cover 2026-2100
#   --hyras-reg R    region tag of the HYRAS files (default: the experiment's)
#   --nn-suffix S    NN output: output|sample (default: sample if the
#                    experiment writes samples (--write-sample: hurdle and
#                    Gaussian heads) -- the fair one for distributional
#                    metrics, see the 4b docstring -- otherwise output)
#   --qdm-dir DIR    per-year QDM files (default: $WORK/mpige_2deg_qdm_<reg>/years),
#                    used as --coarse when the target has a QDM-corrected
#                    counterpart (<var>_era5 or <var>)
#   --mpi-dir DIR    raw 2deg MPI fields (default: $WORK/mpi-ge_<reg>); for
#                    precipitation the coarse input is the raw MPI precipitation
#                    tp/ in this folder (WORKFLOW_mpi_ge.md, section 6). Without
#                    a coarse input there is no gap closed
#   --point-radius-km R  Hamburg: all cells within R km (default 0: nearest cell)
#   --eval-config F  same as giving EVAL_CONFIG as first argument
#   --out-dir DIR    default <ML_PATH>/evaluations/<config>/<run>/mpi-<exp>/analysis_climate_<years>
#   --dry-run        print the sbatch command only
#
# Job script and logs: input/slurm-scripts/7_eval_log/
# ============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# fixed as in qdm-mpige.sh: a WORK already set in the shell can be another folder
WORK=/work/uo1075/u244085
ML_PATH="${ML_PATH:-$REPO}"          # step 6 writes to evaluations/ of this repository
MODEL="${MODEL:-MPI-ESM1-2-LR}"
HYRAS="${HYRAS:-$WORK/hyras_01deg}"
MEMBERS="1-30"
MEMBER_FORMAT='r{}i1p1f1'
SSP="ssp370"; HIST=0; YEARS=""; VAR=""; REF="hyras"; NN_SUFFIX=""; REF_YEARS=""; HYRAS_REG=""
QDM_DIR=""; MPI_DIR=""; RADIUS=0; OUT_DIR=""; DRY=0; EXP_NAME=""; EVAL_CFG_ARG=""

while [ $# -gt 0 ]; do
    case "$1" in
        --var) VAR="$2"; shift 2 ;;
        --ssp) SSP="$2"; shift 2 ;;
        --historical) HIST=1; shift ;;
        --years) YEARS="$2"; shift 2 ;;
        --members) MEMBERS="$2"; shift 2 ;;
        --member-format) MEMBER_FORMAT="$2"; shift 2 ;;
        --ref) REF="$2"; shift 2 ;;
        --ref-years) REF_YEARS="$2"; shift 2 ;;
        --hyras-reg) HYRAS_REG="$2"; shift 2 ;;
        --nn-suffix) NN_SUFFIX="$2"; shift 2 ;;
        --qdm-dir) QDM_DIR="$2"; shift 2 ;;
        --mpi-dir) MPI_DIR="$2"; shift 2 ;;
        --point-radius-km) RADIUS="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --eval-config) EVAL_CFG_ARG="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '3,/^# =====/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) if [ -z "$EXP_NAME" ]; then EXP_NAME="$1"; shift; else echo "ERROR: unknown argument '$1'" >&2; exit 2; fi ;;
    esac
done
case "$EXP_NAME" in *.txt) EVAL_CFG_ARG="${EVAL_CFG_ARG:-$EXP_NAME}" ;; esac
[ -n "$EXP_NAME$EVAL_CFG_ARG" ] || { echo "ERROR: EVAL_CONFIG (or EXPERIMENT) missing" >&2; sed -n '3,/^# =====/p' "${BASH_SOURCE[0]}" >&2; exit 2; }
MPIEXP="$([ "$HIST" = 1 ] && echo historical || echo "$SSP")"
[ -n "$YEARS" ] || YEARS=$([ "$HIST" = 1 ] && echo 1985-2014 || echo 2015-2100)
if [ -z "$REF_YEARS" ]; then
    if [ "$HIST" = 1 ]; then REF_YEARS="$YEARS"
    else
        echo "ERROR: --ref-years is required for a scenario run ($SSP $YEARS): the" \
             "$REF reference has no data after 2025 (e.g. --ref-years 1991-2020)" >&2
        exit 2
    fi
fi
case "$REF" in hyras|cerra) ;; *) echo "ERROR: --ref must be hyras or cerra" >&2; exit 2 ;; esac

# ---- the trained run: region, config-name, run-name, target ----------------
if [ -z "$EVAL_CFG_ARG" ]; then     # experiment name -> eval config of its current definition
    EVAL_CFG_ARG="$(python3 - "$REPO" "$EXP_NAME" <<'PY'
import fnmatch, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "notebooks"))
import cerra_experiment_config as cfg
key = sys.argv[2]
hits = fnmatch.filter(list(cfg.EXPERIMENTS), key)
if len(hits) != 1:
    sys.exit("ERROR: {!r} matches {} experiments; name exactly one, or pass the eval "
             "config of the trained run".format(key, len(hits)))
run = cfg.experiment_names(hits[0], cfg.EXPERIMENTS[hits[0]])[1]
print(os.path.join(sys.argv[1], "input", "levante", "eval-cnn-cerra-{}.txt".format(run[len("cerra-"):])))
PY
)" || exit 1
fi
RES="$(python3 "$REPO/notebooks/experiment_mpi_inputs.py" --run "$EVAL_CFG_ARG")" || exit 1
read -r REG CONFIG_NAME RUN_NAME TARGET_KEY EVAL_CFG <<< "$RES"
VAR="${VAR:-$TARGET_KEY}"
SHORT="$(python3 "$REPO/climatereconstructionai/variables.py" shorts "$VAR")"
QDM_DIR="${QDM_DIR:-$WORK/mpige_2deg_qdm_${REG}/years}"
Y1="${YEARS%-*}"; Y2="${YEARS#*-}"
OUT_DIR="${OUT_DIR:-$ML_PATH/evaluations/$CONFIG_NAME/$RUN_NAME/mpi-${MPIEXP}/analysis_climate_${YEARS}}"
TAG="${RUN_NAME#cerra-}"
# samples exist only for heads that draw them (--write-sample)
if [ -z "$NN_SUFFIX" ]; then
    if grep -q '^--write-sample' "$EVAL_CFG"; then NN_SUFFIX=sample; else NN_SUFFIX=output; fi
fi

# reference: HYRAS on the 0.1 deg grid, or the experiment's CERRA target files
if [ "$REF" = hyras ]; then
    # prepare_hyras.py: <out>/<key>/hyras_dm_<key>_<year>_<region>_<res>.nc,
    # variable inside named as in CERRA (= $SHORT)
    case "$VAR" in
        t2m|t2max|t2min|dewpoint|tp|relative_humidity) ;;
        *) echo "ERROR: no HYRAS field for $VAR (HYRAS: t2m, t2max, t2min, dewpoint," \
                "tp, relative_humidity); use --ref cerra" >&2; exit 2 ;;
    esac
    REF_PAT="$HYRAS/$VAR/hyras_dm_${VAR}_{year}_${HYRAS_REG:-$REG}_01deg.nc"
else
    tpl="$(sed -n "s/^--target-file-template[[:space:]]\+\(.*\)$/\1/p" "$EVAL_CFG")"
    [ -n "$tpl" ] || { echo "ERROR: no --target-file-template in eval-cnn-cerra-${TAG}.txt" >&2; exit 1; }
    REF_PAT="$(printf '%s' "$tpl" | sed "s/{var}/$SHORT/g; s/{reg}/$REG/g")"
fi
REF_VAR="$SHORT"

NN_PAT="$ML_PATH/evaluations/$CONFIG_NAME/${RUN_NAME}/mpi-${MPIEXP}/{member}/data/cerra_dm_${VAR}_${REG}_{year}_crai_${NN_SUFFIX}.nc"
# the QDM files hold the inputs: use the target's own corrected counterpart if
# the experiment has one (e.g. t2max -> t2max_era5); tp, rzwc, ... have none
COARSE_KEY=""
for k in "${VAR}_era5" "$VAR"; do
    if [ -d "$QDM_DIR/$k" ]; then COARSE_KEY="$k"; break; fi
done
COARSE_ARGS=()
if [ -n "$COARSE_KEY" ]; then
    COARSE_PAT="$QDM_DIR/$COARSE_KEY/${COARSE_KEY}_day_${MODEL}_${MPIEXP}_{member}_qdm_{year}.nc"
    COARSE_SHORT="$(python3 "$REPO/climatereconstructionai/variables.py" shorts "$COARSE_KEY")"
    COARSE_ARGS=(--coarse "$COARSE_PAT" --var-file-coarse "$COARSE_SHORT")
else
    COARSE_PAT="none (no QDM field for $VAR under $QDM_DIR: no gap closed)"
fi
# precipitation is no input of the network, so it has no corrected file: compare
# with the raw MPI precipitation (one file per member with all years)
case "$VAR" in tp|tp_startday)
    if [ -z "$COARSE_KEY" ]; then
        COARSE_PAT="${MPI_DIR:-$WORK/mpi-ge_$REG}/tp/tp_day_${MODEL}_${MPIEXP}_{member}_*.nc"
        if compgen -G "${COARSE_PAT/\{member\}/*}" >/dev/null; then
            COARSE_ARGS=(--coarse "$COARSE_PAT" --var-file-coarse tp)
        else
            COARSE_PAT="none ($COARSE_PAT not found: no gap closed)"
        fi
    fi ;;
esac
mtpl="$(sed -n "s/^--steady-mask-file[[:space:]]\+\(.*\)$/\1/p" "$EVAL_CFG")"
[ -n "$mtpl" ] || { echo "ERROR: no --steady-mask-file in eval-cnn-cerra-${TAG}.txt" >&2; exit 1; }
MASK_REL="$(printf '%s' "$mtpl" | sed "s/{var}/$VAR/g; s/{reg}/$REG/g; s/{year}/$Y1/g")"
MASK_FILE=""
for cand in "$MASK_REL" "$ML_PATH/data/masks/$MASK_REL" "$WORK/cerra_data/mask/$MASK_REL"; do
    if [ -f "$cand" ]; then MASK_FILE="$cand"; break; fi
done
[ -n "$MASK_FILE" ] || MASK_FILE="$ML_PATH/data/masks/$MASK_REL"   # default; the job log shows it

CMD=(python3 "$REPO/input/slurm-scripts/4b_climate_evaluation.py"
     --var "$VAR" --nn "$NN_PAT" --members "$MEMBERS" --member-format "$MEMBER_FORMAT"
     --var-file-nn "$SHORT" --ref "$REF_PAT" --var-file-ref "$REF_VAR"
     --ref-years "$REF_YEARS" ${COARSE_ARGS[@]+"${COARSE_ARGS[@]}"}
     --years "$YEARS" --mask-file "$MASK_FILE" --mask-var "$SHORT"
     --point-radius-km "$RADIUS"
     --out-dir "$OUT_DIR" --tag "${VAR}_mpi_${MPIEXP}")
CMDLINE="$(printf '%q ' "${CMD[@]}")"

echo "7_evaluate_mpi: $(basename "$EVAL_CFG")   mpi run: ${RUN_NAME}/mpi-${MPIEXP}/<member>"
echo "  var        : $VAR (file name $SHORT)   ref: $REF ($REF_VAR, years $REF_YEARS)"
echo "  nn         : $NN_PAT"
echo "  coarse     : $COARSE_PAT"
echo "  members    : $MEMBERS (format $MEMBER_FORMAT)   years: $YEARS"
echo "  mask       : $MASK_FILE"
echo "  out-dir    : $OUT_DIR"
echo "  command    : $CMDLINE"

# all NN and reference files must exist: report them here, not in the job
python3 - "$NN_PAT" "$YEARS" "$MEMBERS" "$MEMBER_FORMAT" "$REF_PAT" "$REF_YEARS" <<'PY' || exit 1
import os, sys
nn, years, members, fmt, ref, ref_years = sys.argv[1:]
def numbers(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out += range(int(a), int(b or a) + 1)
    return out
files = [nn.format(member=fmt.format(m), year=y) for m in numbers(members) for y in numbers(years)]
files += [ref.format(year=y) for y in numbers(ref_years)]
missing = [f for f in files if not os.path.isfile(f)]
if missing:
    print("ERROR: {} of {} files are missing:".format(len(missing), len(files)), file=sys.stderr)
    for f in missing[:12]:
        print("  " + f, file=sys.stderr)
    if len(missing) > 12:
        print("  ...", file=sys.stderr)
    print("Finish step 6 for these years and members, or change --years / --members / "
          "--ref-years.", file=sys.stderr)
    sys.exit(1)
PY

if [ "$DRY" = 1 ]; then echo "DRY RUN -- nothing submitted"; exit 0; fi

LOG_DIR="$REPO/input/slurm-scripts/7_eval_log"
mkdir -p "$LOG_DIR" "$OUT_DIR"
JOB="$LOG_DIR/7_eval_mpi_${VAR}_${MPIEXP}_${Y1}-${Y2}.sh"
cat > "$JOB" <<EOF
#!/bin/bash
#SBATCH -J 7-eval-mpi-${VAR}-${MPIEXP}
#SBATCH -p compute
#SBATCH --account=uo1075
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=$LOG_DIR/7_eval_mpi_${VAR}_${MPIEXP}_%j.out
#SBATCH --error=$LOG_DIR/7_eval_mpi_${VAR}_${MPIEXP}_%j.err
# /etc/bashrc and the mamba hooks read unset variables: set -u only afterwards
source ~/.bashrc || true
set -eo pipefail
mamba activate crai
set -u
cd "$REPO"
exec $CMDLINE
EOF
chmod +x "$JOB"
echo "job script : $JOB"
echo "logs       : $LOG_DIR/7_eval_mpi_${VAR}_${MPIEXP}_<jobid>.out / .err"
sbatch "$JOB"
