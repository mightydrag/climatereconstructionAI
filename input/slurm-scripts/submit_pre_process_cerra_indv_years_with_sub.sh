#!/bin/bash
# ============================================================================
# SLURM wrapper for process_cerra.py. Every argument given to this script is
# passed to the python script UNCHANGED -- nothing is parsed or interpreted
# here, so the wrapper never gets out of sync with the tool:
#
#   sbatch submit_process_cerra.sh VAR [VAR_IN] <years> [options]
#   sbatch submit_process_cerra.sh soil_moisture 2020-2024 --depth-average --out-var rzwc
#   sbatch submit_process_cerra.sh --land-only --germany-only wind_speed 2020-2024
#   sbatch submit_process_cerra.sh --mask-only --land-only
#
# Job parameters below can be overridden at submission:
#   sbatch -J cerra_rzwc -t 06:00:00 --mem=60000 --cpus-per-task=16 \
#          --mail-user=you@example.com submit_process_cerra.sh soil_moisture \
#          2020-2024 --depth-average --out-var rzwc
#
# Parallelism: the python script runs one single-threaded cdo chain per year
# (it sets OMP_NUM_THREADS=1 itself) and caps the concurrent years at
# CERRA_MAX_PARALLEL (default 8). --cpus-per-task mainly reserves the node,
# so tune CERRA_MAX_PARALLEL (not cpus) to the size of the year set, e.g.
#   sbatch --export=ALL,CERRA_MAX_PARALLEL=4 submit_process_cerra.sh ...
# Environment variables the tool reads: CERRA_BASE, CERRA_IN_MAIN, CERRA_IN_ALT,
# CERRA_GRID_DIR, CERRA_MASK_DIR, CERRA_LSM_FILE, CERRA_MAX_PARALLEL --
# export them at submission (--export=ALL,<VAR>=...) or edit them below.
# ============================================================================
#SBATCH --job-name=cerra_py          # override at submit (-J <name>)
#SBATCH --partition=compute
#SBATCH --time=03:00:00
#SBATCH --output=./cerra_slurm_output/process_cerra_%j_comment.log   # override at submit (-o/-e)
#SBATCH --error=./cerra_slurm_output/process_cerra_%j_error.log
#SBATCH --mail-type=START,END,FAIL   # add --mail-user=... at submit
#SBATCH --account=uo1075
#SBATCH --cpus-per-task=32
#SBATCH --mem=150000

# ---------------------------------------------------------------- modules --
unset LD_LIBRARY_PATH
if type module >/dev/null 2>&1; then      # (absent outside SLURM/HPC shells)
    module purge
    module load cdo/2.6.6-gcc-13.4.0                       # processing
    module load nco netcdf-c              # ncwa/ncks/ncatted: axis cleanup
    module load python3 2>/dev/null || module load python 2>/dev/null || true
fi

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
    echo "FATAL: no python interpreter found (load your python module above)" >&2
    exit 1
fi
PY="$(command -v python3 || command -v python)"

# ---------------------------------------------------------------- run it ---
SCRIPT="./pre_process_cerra_indv_years_with_sub.py"
if [ ! -f "$SCRIPT" ]; then
    echo "FATAL: process_cerra.py not found next to this script" >&2
    echo "    expected: $SCRIPT" >&2
    exit 1
fi

echo "[$(date '+%F %T')] host   : $(hostname) (job ${SLURM_JOB_ID:-manual})"
echo "[$(date '+%F %T')] python : $($PY --version 2>&1) [$PY]"
echo "[$(date '+%F %T')] cdo    : $(cdo -V 2>&1 | head -n 1)"
echo "[$(date '+%F %T')] script : $SCRIPT"
echo "[$(date '+%F %T')] args   : $*"
export CERRA_MAX_PARALLEL="${CERRA_MAX_PARALLEL:-8}"

exec "$PY" "$SCRIPT" "$@"