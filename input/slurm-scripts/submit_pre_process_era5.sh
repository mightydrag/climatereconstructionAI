#!/bin/bash
# ============================================================================
# SLURM wrapper for process_era5.py (pre_process_era5_indv_years.py).
# Every argument given to this script is passed to the python script
# UNCHANGED -- nothing is parsed or interpreted here, so the wrapper never
# gets out of sync with the tool:
#
#   sbatch submit_process_era5.sh VAR|CODE <years> [options]
#   sbatch submit_process_era5.sh 2t 1940-2025 --land-only
#   sbatch submit_process_era5.sh t 2000 --level 500
#   sbatch submit_process_era5.sh 2t 2020-2023 --germany-only --no-005 --no-lowres --land-only
#   sbatch submit_process_era5.sh 2t 2020 --subdaily --interval 3
#
# Output regions: by default the full Europe products (15W-35E, 34-72N) PLUS
# the regional crops of --regions (default ger,ger16,ger32 -- the same boxes as
# the CERRA script: ger 4-16E/46-56N, ger16 16x16 deg, ger32 32x32 deg Central
# Europe). --germany-only writes ONLY the regional crops, with values identical
# to a full run's crops:
#   sbatch submit_process_era5.sh 2t 1985-2025 --germany-only --regions ger16,ger32
#
# Job parameters below can be overridden at submission:
#   sbatch -J era5_2t -t 06:00:00 --mem=60000 --cpus-per-task=16 \
#          --mail-user=you@example.com submit_process_era5.sh 2t 1940-2025
#
# Parallelism: the python script runs one single-threaded cdo chain per year
# (it sets OMP_NUM_THREADS=1 itself) and caps the concurrent years at
# ERA5_MAX_PARALLEL (default 8). --cpus-per-task mainly reserves the node, so
# tune ERA5_MAX_PARALLEL (not cpus) to the size of the year set. The
# memory-heavy native-regrid steps can be capped separately INSIDE the tool:
#   sbatch --export=ALL,ERA5_MAX_PARALLEL=4 submit_process_era5.sh 2t 1940-2025 --parallel-heavy 2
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
SCRIPT="./pre_process_era5.py"
if [ ! -f "$SCRIPT" ]; then
    echo "FATAL: process_era5.py not found next to this script" >&2
    echo "    expected: $SCRIPT" >&2
    exit 1
fi

echo "[$(date '+%F %T')] host   : $(hostname) (job ${SLURM_JOB_ID:-manual})"
echo "[$(date '+%F %T')] python : $($PY --version 2>&1) [$PY]"
echo "[$(date '+%F %T')] cdo    : $(cdo -V 2>&1 | head -n 1)"
echo "[$(date '+%F %T')] script : $SCRIPT"
echo "[$(date '+%F %T')] args   : $*"
export ERA5_MAX_PARALLEL="${ERA5_MAX_PARALLEL:-8}"

exec "$PY" "$SCRIPT" "$@"