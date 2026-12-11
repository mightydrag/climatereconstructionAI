#!/bin/bash
# ============================================================================
# SLURM job script for pre_process_era5.py. Chain:
#
#   submit_pre_process_era5.sh  ->  sbatch slurm_pre_process_era5.sh  ->  pre_process_era5.py
#   (job name, log names,           (modules, logs every input,          (the work)
#    submission record)              runs the tool)
#
# Normally started through submit_pre_process_era5.sh, which names the job and
# its logs after the call (e.g. era5-q-lev850-1985-2025). It also works on its
# own (generic job/log names from the #SBATCH lines below):
#
#   sbatch slurm_pre_process_era5.sh VAR|CODE <years> [options]
#   sbatch slurm_pre_process_era5.sh 2t 1940-2025 --land-only
#   sbatch slurm_pre_process_era5.sh t 2000 --level 500
#   sbatch slurm_pre_process_era5.sh 2t 2020-2023 --germany-only --no-005 --no-lowres --land-only
#   sbatch slurm_pre_process_era5.sh 2t 2020 --subdaily --interval 3
#
# Every argument is passed to the python script UNCHANGED -- nothing is parsed
# here, so the job script never gets out of sync with the tool. At the start
# the log records the job (id, name, partition, cpus, memory, time limit), the
# submission (command, directory, time -- when submitted via the wrapper), the
# arguments one per line, the exact python command line, the ERA5_* settings
# and the tool versions.
#
# Output regions: by default the full Europe products (15W-35E, 34-72N) PLUS
# the regional crops of --regions (default ger,ger16,ger32 -- the same boxes as
# the CERRA script: ger 4-16E/46-56N, ger16 16x16 deg, ger32 32x32 deg Central
# Europe). --germany-only writes ONLY the regional crops, with values identical
# to a full run's crops:
#   sbatch slurm_pre_process_era5.sh 2t 1985-2025 --germany-only --regions ger16,ger32
#
# Job parameters below can be overridden at submission:
#   sbatch -J era5_2t -t 06:00:00 --mem=60000 --cpus-per-task=16 \
#          --mail-user=you@example.com slurm_pre_process_era5.sh 2t 1940-2025
#
# Parallelism: the python script runs one single-threaded cdo chain per year
# (it sets OMP_NUM_THREADS=1 itself) and caps the concurrent years at
# ERA5_MAX_PARALLEL (default 8). --cpus-per-task mainly reserves the node, so
# tune ERA5_MAX_PARALLEL (not cpus) to the size of the year set. The
# memory-heavy native-regrid steps can be capped separately INSIDE the tool:
#   sbatch --export=ALL,ERA5_MAX_PARALLEL=4 slurm_pre_process_era5.sh 2t 1940-2025 --parallel-heavy 2
#
# CDO version: the ERA5 ingest (reduced-Gaussian GRIB -> regular grid) is
# sensitive to the CDO 2.2.2 resource-handle bug (reshGetElem /
# grid_to_pointer, "list element not found"), so the NEWEST available CDO
# module is preferred here -- exact FULL module names first (Lmod on Levante
# sometimes fails to resolve short specs), then short specs, then the bare
# default. Pin a specific build with ERA5_CDO_MODULE (e.g.
# cdo/2.6.6-gcc-13.4.0): it is tried before everything else. The python tool
# keeps every cdo chain short and version-robust either way.
#
# Environment variables the tool reads: ERA5_POOL, ERA5_SET (E5 | ET),
# ERA5_BASE, ERA5_IN_MAIN, ERA5_IN_ALT, ERA5_GRID_DIR, ERA5_LSM_FILE,
# ERA5_NATIVE_REMAP, ERA5_MAX_PARALLEL, ERA5_CDO_MODULE --
# export them at submission (--export=ALL,<VAR>=...) or edit them below.
# ============================================================================
#SBATCH --job-name=era5_py          # override at submit (-J <name>)
#SBATCH --partition=compute
#SBATCH --time=02:00:00
#SBATCH --output=process_era5_%j_comment.log   # override at submit (-o/-e)
#SBATCH --error=process_era5_%j_error.log
#SBATCH --mail-type=START,END,FAIL   # add --mail-user=... at submit
#SBATCH --mail-user=mats.militzer@studium.uni-hamburg.de
#SBATCH --account=uo1075
#SBATCH --cpus-per-task=32
#SBATCH --mem=80000

# ---------------------------------------------------------------- modules --
unset LD_LIBRARY_PATH
if type module >/dev/null 2>&1; then      # (absent outside SLURM/HPC shells)
    module purge
    __cdo_loaded=0
    for __cv in \
        ${ERA5_CDO_MODULE:-} \
        cdo/2.6.6-gcc-13.4.0 cdo/2.6.0-gcc-11.2.0 \
        cdo/2.5.3-gcc-11.2.0 cdo/2.5.0-gcc-11.2.0 \
        cdo/2.4.3-gcc-11.2.0 cdo/2.4.0-gcc-11.2.0 cdo/2.3.0-gcc-11.2.0 \
        cdo/2.6.6 cdo/2.6.0 cdo/2.5.3 cdo/2.5.0 cdo/2.4.3 cdo/2.4.0 cdo/2.3.0
    do
        [ -z "$__cv" ] && continue
        if module load "$__cv" >/dev/null 2>&1; then __cdo_loaded=1; break; fi
    done
    if [ $__cdo_loaded -eq 1 ]; then
        echo "[NOTE] CDO module in use: $__cv"
    else
        module load cdo 2>/dev/null || true
        echo "[NOTE] no specific CDO version loadable -- using the module default (may be CDO 2.2.2)"
    fi
    module load nco netcdf-c              # ncwa/ncks/ncatted: axis cleanup
    # python: any python3 works; the netCDF4 python module is OPTIONAL
    # (only the axis cleanup uses it -- the tool skips it with a note when
    # absent). Load a python build that ships netCDF4 if you have one.
    module load python3 2>/dev/null || module load python 2>/dev/null || true
    unset __cv __cdo_loaded
fi

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
    echo "FATAL: no python interpreter found (load your python module above)" >&2
    exit 1
fi
PY="$(command -v python3 || command -v python)"

# ---------------------------------------------------------------- run it ---
# the tool lives next to this script; under SLURM $0 is a spooled copy, so use
# the directory the wrapper submitted from (it cd's there), else the cwd
SCRIPT_DIR="${ERA5_SCRIPT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
SCRIPT="$SCRIPT_DIR/pre_process_era5.py"
if [ ! -f "$SCRIPT" ]; then
    echo "FATAL: pre_process_era5.py not found" >&2
    echo "    expected: $SCRIPT (set ERA5_SCRIPT_DIR or submit from its directory)" >&2
    exit 1
fi
export ERA5_MAX_PARALLEL="${ERA5_MAX_PARALLEL:-8}"

ts() { date '+%F %T'; }
time_limit="?"
if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null 2>&1; then
    time_limit="$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null || echo '?')"
fi
echo "======================================================================"
echo "[$(ts)] ERA5 preprocessing job"
echo "  job        : ${SLURM_JOB_ID:-manual} '${SLURM_JOB_NAME:-}' on $(hostname)"
echo "  resources  : partition=${SLURM_JOB_PARTITION:-?} account=${SLURM_JOB_ACCOUNT:-?}" \
     "cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}M time_limit=${time_limit}"
echo "  submitted  : ${ERA5_SUBMIT_TIME:-?} by ${ERA5_SUBMIT_USER:-${USER:-?}}" \
     "from ${ERA5_SUBMIT_DIR:-${SLURM_SUBMIT_DIR:-?}}"
echo "  submit cmd : ${ERA5_SUBMIT_CMD:-<direct sbatch, no wrapper>}"
echo "  sbatch opts: ${ERA5_SUBMIT_SBATCH:-<none>}"
echo "  python     : $($PY --version 2>&1) [$PY]"
echo "  cdo        : $(command -v cdo >/dev/null 2>&1 && cdo -V 2>&1 | head -n 1 || echo 'NOT FOUND')"
echo "  script     : $SCRIPT"
echo "  git        : $(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')" \
     "$(git -C "$SCRIPT_DIR" status --porcelain -- pre_process_era5.py 2>/dev/null | grep -q . && echo '(pre_process_era5.py modified)')"
echo "  arguments  : $# given"
i=0
for a in "$@"; do
    i=$((i + 1))
    printf '    [%d] %s\n' "$i" "$a"
done
echo "  ERA5_* settings:"
env | grep '^ERA5_' | grep -v '^ERA5_SUBMIT_' | sort | sed 's/^/    /'
printf '  command    : '
printf '%q ' "$PY" "$SCRIPT" "$@"
echo
echo "======================================================================"

exec "$PY" "$SCRIPT" "$@"