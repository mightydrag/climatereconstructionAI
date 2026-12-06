#!/usr/bin/env python3
"""
CERRA subdaily -> daily means (+ optional subdaily / n-hourly / daily max / daily min) on 0.05, 1 and 2 deg,
plus a Germany crop.  Python port of pre_process_cerra_indv_years.sh.

    process_cerra.py VAR [VAR_IN] <years> [options]
    process_cerra.py VAR <years> --depth-average [--out-var rzwc]
    process_cerra.py rzwc soil_moisture <years> --out-var rzwc --step1-remapbil
                                   (ready daily z-mean files -> direct mode, step 1 bilinear)
    process_cerra.py --mask-only [options]          (VAR/years optional here)

    <years>   2020 | 2020 2021 | 2020,2022-2024   (ranges may be reversed)

OPTIONS
  positional
    VAR      output label: names the output dir $BASE/<VAR> and the product
             files (cerra_dm_<VAR>_<year>_<TAG>...). With direct processing
             (no derive option given) also the download file name component.
             In --mask-only runs only used for the per-variable mask copy.
    VAR_IN   download file name component; inputs are read from
             cerra_subdaily_<VAR_IN>_<year>_temporary.nc (default: VAR).
             Alternatively pass --var-in.
    <years>  one or more years (see above); missing output files are
             produced, complete ones are skipped. Years run in parallel
             (up to --max-parallel); combine options freely.

  derived variables -- mutually exclusive; conversion runs on the NATIVE
                     grid (step 0) before any remap or time averaging
    --uv-from SPD,DIR          u,v wind components from a speed+direction
                               pair (files cerra_subdaily_<SPD>/<DIR>_...;
                               expression from the in-file names via
                               VARCODE). Two output files per product, one
                               per component (u, v replace VAR in the name).
    --dewpoint-from RH,T       dew point from RH + temperature (output var
                               = VAR); Magnus formula, temperature unit
                               guessed from the value range.
    --vpd-from RH,T            vapour pressure deficit from RH + temperature
                               (output var = VAR, e.g. vpd):
                               VPD = es(T) * (1 - RH/100), es by the same
                               Magnus formula as --dewpoint-from
                               (6.1094 hPa * exp(17.625 Tc / (243.03 + Tc))).
                               Computed per input timestep on the input grid,
                               BEFORE remap and daily averaging (VPD is
                               nonlinear in T). RH clamped to [0, 100] %;
                               fraction RH (max <= 1.5) and degC/K temperature
                               are detected from the value range. With
                               --from-01deg the RH/T inputs are the processed
                               daily 0.1deg files.
    --vpd-unit kPa|hPa|Pa      unit of the --vpd-from output (default kPa);
                               written to the units attribute.
    --vpd-method subdaily|tminmax
                               subdaily (default): VPD per input timestep as
                               above, then averaged like any other variable.
                               tminmax: FAO-56 daily VPD from the daily Tmax/Tmin
                               of the input temperature:
                               es = [e(Tmax) + e(Tmin)] / 2, VPD = es - ea.
                               Daily products only (--interval rejected,
                               --subdaily skipped). Works with --from-01deg
                               (processed daily RH/T on 0.1deg; the daily
                               extremes are the values themselves).
    --vpd-rh minmax|mean       ea for --vpd-method tminmax: minmax (default)
                               = [e(Tmin)*RHmax + e(Tmax)*RHmin] / 200
                               (FAO-56 eq. 17); mean = RHmean/100 * es
                               (FAO-56 eq. 19).
    --depth-average            soil variables: average the depth layers into
                               ONE variable (per-layer extraction via
                               sellevidx -> weighted mean; also handles
                               swvl1..N-style per-layer variables).
    --depth-weights W1,W2,...  explicit layer weights for --depth-average.
                               Default: the standard soil weights
                               0.01,0.03,0.06,0.1,0.2,0.2,0.2,0.2 when the
                               input has 8 layers, else the depth bounds in
                               the file, else equal weights.
    --out-var NAME             field name for --depth-average output, or the
                               rename applied in direct mode (GRIB shortName
                               e.g. vsw -> NAME). Default: VAR.
    --shift-time SHIFT         shift the native input timestamps (step 0 chains
                               and step 1), e.g. --shift-time 1hour shifts
                               back one hour and undoes the +1h valid-time
                               offset of CERRA/CDS GRIB deliveries, so daily
                               means bucket days like the netCDF route.
                               Explicit sign: --shift-time=-1hour.
    --split-from PATTERN       if the per-year input file is missing,
                               extract YEAR from multi-year chunk files:
                               comma-separated PATTERN(s) with {year},
                               tried for YEAR, YEAR-1, YEAR+1 until a
                               chunk yields a complete year. A located
                               input that does not contain a clean year
                               (wrong step count or wrong years in its
                               time axis) is treated as a chunk
                               automatically: the right year is selected
                               from it.
    --split-shift SHIFT        -shifttime applied to the chunks BEFORE
                               -selyear, e.g. --split-shift 1hour (same
                               syntax as --shift-time). Do not also pass
                               --shift-time, or data is shifted twice.
    --from-01deg DIR           use ALREADY-PROCESSED daily files on the 0.1deg
                               grid as input instead of the native subdaily
                               downloads (pattern --from-01deg-pattern, default
                               cerra_dm_{name}_{year}_{tag}_01deg.nc, tokens
                               {name}/{year}/{tag}) -- e.g. processed tmin/tmax/
                               dewpoint to derive VPD from them. Step 1 becomes a
                               plain copy (no remap), products are written on the
                               0.1deg grid (_01deg and _ger_01deg), the coarse-grid
                               step is skipped. Not combinable with --split-from,
                               --static or --interval.

  temporal products
    --subdaily                 ALSO write outputs at the original subdaily
                               resolution (cerra_sub_*), same grids/crops;
                               Feb 29 dropped, so files match the daily ones
                               day by day. Skipped with a log note if the input
                               turns out to be daily (1 step/day): then the
                               subdaily product would just duplicate the
                               daily means.
    --daymax                   ALSO write daily maximum values (cdo daymax),
                               e.g. for precipitation; same grids/crops as
                               the daily means. Output files use the cerra_dm_
                               prefix and the variable label with a trailing
                               'm' stripped plus 'max' appended, and are
                               written to their OWN directory: VAR t2m ->
                               $BASE/t2max/cerra_dm_t2max_*, tp ->
                               $BASE/tpmax/cerra_dm_tpmax_* (the field name
                               inside the files is unchanged). Feb 29 is
                               dropped, so files match the dm ones day by
                               day. Skipped with a log note if the input is
                               already daily (1 step/day): the dx product
                               would then just duplicate the daily means.
    --daymin                   ALSO write daily minimum values (cdo daymin),
                               e.g. for temperature; same grids/crops, naming
                               rule and directory ('min' appended: VAR t2m ->
                               $BASE/t2min/cerra_dm_t2min_*) and skip rules
                               as --daymax.
    --interval HOURS           ALSO write aggregated n-hourly means
                               (cerra_<n>h_*); HOURS must be >= 2 and divide
                               24. Converted to real timesteps from the
                               input's steps/day (3-hourly input +
                               --interval 6 -> timselmean,2).

  grids and crops
    --germany-only             produce ONLY the Germany products (*_ger*):
                               the box 4-16E, 46-56N for 0.05deg, box+3deg
                               margin as coarse-remap source, so values
                               match a full-grid run exactly.
    --no-lowres                skip the 1deg/2deg products (and their crops).
    --01deg                    ALSO write products on a 0.1deg grid, on top of
                               the usual ones (cerra_*_01deg and _ger_01deg
                               variants of every product); needs
                               europe_01deg.txt in CERRA_GRID_DIR. Independent
                               of --no-lowres. Computed from the 0.05deg
                               product via remapcon/bil, like the other
                               coarse grids; the land mask is inherited.
    --remapbil                 bilinear interpolation instead of remapcon.
    --remapcon                 remapcon (default; --remapbil wins if both).
    --step1-remapbil           use remapbil ONLY for step 1 (native ->
                               0.05deg); the land mask and the coarse-grid
                               remaps (steps 3/4) keep the global remapcon
                               setting. Meant for inputs on projected/
                               curvilinear grids WITHOUT cell corners, where
                               remapcon aborts ('Source grid cell corner
                               coordinates missing!'). Product names and
                               the land-mask files carry the tag
                               remapcon_s1bil so mixed-method runs never
                               collide with pure-remapcon files.
    --land-only                keep land cells only: the 0.05deg land mask
                               (remapped land-sea mask, binarized at
                               --lsm-threshold) is applied to every product
                               with -ifthen; coarser grids and crops inherit
                               it. Product names carry _land_thr<t>. With
                               --orog-max an additional land+orography mask
                               FILE is created (never applied here; see
                               --orog-max); the products keep using the
                               pure land mask.
                               With --01deg / coarse grids enabled, a
                               binarized land mask file is ALSO written for
                               each of those grids (mask_land_..._01deg.nc
                               etc., for masking external data; the
                               pipeline's own coarse products inherit the
                               0.05deg mask via the remap).
    --mask-only                write/refresh the mask files (land and, with
                               --orog-max, land+orography; 0.05deg,
                               the enabled coarse grids and, with a VAR,
                               the per-variable copy) and exit; no data is
                               processed.
    --lsm <file>               land-sea mask file (--lsm >
                               CERRA_LSM_FILE > default under $BASE).
    --lsm-var <name|code>      variable in the mask file: name, GRIB code
                               (digits), or empty = first variable.
    --lsm-threshold <t>        land-fraction threshold (default 0.5).
    --orog <file>              orography file for mountain masking (default:
                               CERRA_OROG_FILE > $BASE/download/
                               cerra_subdaily_orography_2005_temporary.nc).
    --orog-var <name|code>     variable in the orography file: name, GRIB
                               code (digits), or empty = first variable.
    --orog-max <m>             CREATE a mask that also masks out
                               mountainous regions: cells with an elevation
                               ABOVE m meters are excluded. With --land-only
                               / --mask-only the land-sea criterion is
                               ANDed in (land AND orog <= m); without it
                               the orography mask is standalone. The mask
                               is NEVER applied to the products themselves
                               (--land-only keeps masking them with the
                               pure land mask): it is an artifact for
                               masking external data. Files:
                               mask_landorog_..._orogmax<m>... or
                               mask_orog_..._max<m>_..., plus _ger and
                               coarse-grid variants, and with a VAR the
                               per-variable copy
                               cerra_mask_<VAR>_..._orogmax<m>.nc. Product
                               names are unchanged.

  output and housekeeping
    --var-in <name>            same as the positional VAR_IN argument.
    --zip N                    netCDF4 deflate level 1-9 (default 4);
                               0 = fully uncompressed output.
    --keep-intermediate        keep the 0.05deg remapped intermediate after
                               the year completes (for later reuse by a
                               --germany-only or full run; removed by
                               default when the year succeeds).
    -f, --force                reprocess products AND rebuild all masks,
                               even if up to date.
    --force-data               reprocess ONLY the products (masks reused).
    --force-mask               rebuild ONLY the mask files (products reused;
                               combine with --mask-only to refresh masks
                               without touching any year).
    --dry-run                  print every cdo command each year would run;
                               execute, write and delete nothing.
    --max-parallel N           years processed at the same time
                               (default CERRA_MAX_PARALLEL or 8; each year
                               runs single-threaded cdo chains).
    --parallel-heavy N         at most N concurrent step-1 FULL-GRID remaps
                               (the memory-heavy operation), independent of
                               --max-parallel; 0 = unlimited. With
                               --max-parallel 4 --parallel-heavy 1 the cheap
                               steps 2-4 still run 4-way while only one big
                               remap is in flight -- the way to avoid OOM
                               kills when several remapcon weight
                               generations at once exceed the job memory.

  environment overrides
    CERRA_BASE, CERRA_IN_MAIN, CERRA_IN_ALT, CERRA_GRID_DIR (dir with
    europe_005deg/_1deg/_2deg.txt), CERRA_MASK_DIR, CERRA_LSM_FILE,
    CERRA_OROG_FILE, CERRA_MAX_PARALLEL; CERRA_ZIP and CERRA_DRY_RUN are
    normally managed by --zip / --dry-run. All inherit through
    sbatch --export=ALL,...

Differences to the bash version (all deliberate):
  * --interval is in HOURS and converted to timesteps from the real steps/day
    (3-hourly input + --interval 6 -> timselmean,2). Must divide 24.
  * Feb 29 is dropped and timestamps are sorted ONCE (step 1, native grid; the
    sort is skipped if the file is already monotonic). Product chains no longer sort.
  * Input variables are renamed to fixed names (spd, dir, rh, tk) before `expr`,
    so CERRA names like 2t / 10si / 10wdir work.
  * All outputs are written to <file>.part and renamed (atomic) -> no half-written
    masks or products after a time-limit kill or concurrent jobs.
  * Product tag carries the mask threshold: ..._remapcon_land_thr0.5.
  * Step 3/4 outputs have their own up-to-date checks.
  * Output is deflate-compressed netCDF4 (-z zip_4 by default; --zip N sets
    the level, --zip 0 writes uncompressed). Retries skip deterministic cdo errors.
  * RH is clamped to >= 0.01 % before ln().
  * --keep-intermediate keeps the 0.05deg intermediate (needed for a later reuse).
  * --daymax / --daymin add daily MAXIMUM / MINIMUM products (cdo daymax /
    daymin), e.g. for precipitation intensity or temperature; the files are
    named like the daily means but with the variable label suffixed and go
    to their own directories (VAR t2m -> $BASE/t2max/cerra_dm_t2max,
    $BASE/t2min/cerra_dm_t2min), same grids/crops/completion checks as the
    daily means, skipped when the input is already daily.
  * --depth-average (soil variables): the depth layers (e.g. volumetric soil
    moisture swvl1-4) are averaged into a SINGLE variable on the native grid
    (step 0), BEFORE any remap or temporal averaging -- raw layer values must
    never be interpolated or time-averaged first. Layer weights: the standard
    soil weights 0.01,0.03,0.06,0.1,0.2,0.2,0.2,0.2 (8 layers, sum 1)
    when the input has 8 layers, else the depth bounds in the file, else
    equal; --depth-weights overrides. --out-var renames the derived field
    (e.g. soil moisture -> rzwc). Both
    depth-axis files (one variable, layers extracted via sellevidx) and
    swvl1,swvl2,...-style per-layer variables are supported. Daily, n-hourly
    and subdaily means of the weighted column are then safe to
    compute (volumetric soil moisture is a linear, non-circular quantity).

Needs: cdo, NCO (ncwa, ncks, ncatted) and python with netCDF4 (axis cleanup).
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# CHANGES in this version (relative to the previous process_cerra.py):
#   1. NEW OPTIONS: --daymax / --daymin
#      ALSO write daily MAXIMUM / MINIMUM values, e.g. for precipitation
#      intensity / temperature. Same grids/crops/completion checks as the
#      daily means; Feb 29 dropped so the files match the dm ones day by day.
#      Skipped with a log note when the input is already daily (1 step/day),
#      because then the dx/dn products would duplicate the dm one.
#   2. NEW OPTION: --step1-remapbil
#      remapbil ONLY for step 1 (native -> 0.05deg). The land mask and the
#      coarse-grid remaps (steps 3/4) keep the global remapcon setting.
#      Product and mask file names carry the tag "remapcon_s1bil" so a
#      mixed-method run can never collide with nor be skipped as an existing
#      pure-remapcon product.
#   3. prepare_mask(): the 0.05deg land mask is generated with the STEP-1
#      method (cfg.remap_step1), so the mask matches how the data actually
#      arrive on the 0.05deg grid.
#   4. DETERMINISTIC now also matches CDO "Abort:" messages (incl. the
#      'Source grid cell corner coordinates missing!' abort) -> those fail
#      fast on attempt 1 instead of burning three identical retries.
#   5. cdo(): SIGABRT (signal 6) added to the kill-signal hints.
#   6. startup log line shows the step-1 remap method.
#   7. --split-from / --split-shift + automatic year selection: a located
#      per-year input that is really a multi-year chunk (implausible step
#      count or wrong years in its time axis) is healed by cutting YEAR out
#      with selyear; --split-from patterns stage years from chunk files
#      when the per-year file is missing. Unhealable years abort BEFORE
#      the expensive remap.
#   8. coarse-grid land masks: with --land-only / --mask-only a binarized
#      land mask is also written for every enabled coarse grid
#      (mask_land_..._01deg / _1deg / _2deg.nc).
#   9. --daymax / --daymin output NAMING changed: the products now use the
#      cerra_dm_ prefix and the variable label VAR with a trailing 'm'
#      stripped plus 'max' / 'min' appended (t2m -> cerra_dm_t2max_* /
#      cerra_dm_t2min_*, tp -> cerra_dm_tpmax_*), and they are written to
#      their OWN output directories $BASE/<VAR>max / $BASE/<VAR>min
#      (t2m -> $BASE/t2max / $BASE/t2min) instead of $BASE/<VAR>;
#      previously cerra_dx_<VAR>_* / cerra_dn_<VAR>_* under $BASE/<VAR>.
#      Only paths and file names changed -- the field name inside the files
#      is untouched, and the completion / reuse checks follow the new
#      locations (old cerra_dx_* / cerra_dn_* files are no longer detected).
#  10. NEW OPTION: --orog-max <m> (+ --orog FILE, --orog-var name|code):
#      CREATE a mask that also masks out mountainous regions (cells with an
#      elevation above m meters), as FILES for masking EXTERNAL data -- it
#      is NEVER applied to the pipeline's own products: --land-only keeps
#      masking them with the pure land mask and product names are unchanged.
#      With --land-only / --mask-only the land-sea criterion is ANDed in
#      (land AND orog <= m) -> mask_landorog_..._orogmax<m>_... files;
#      without it the orography mask is standalone -> mask_orog_... files.
#      _ger and coarse-grid variants are written too, plus (with a VAR) the
#      per-variable copy cerra_mask_<VAR>_..._orogmax<m>.nc.
# ---------------------------------------------------------------------------

import argparse
import multiprocessing
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

BOX = "4,16,46,56"      # Germany crop (4-16E, 46-56N)
GMCROP = "1,19,43,59"   # box + 3deg margin (source area for coarse remaps)

# file name -> in-file variable name; only used as fallback for the mask field name
VARCODE = {
    "t2m": "2t", "2m_temperature": "2t", "orography": "orog",
    "land_sea_mask": "lsm", "tp": "tp", "relative_humidity": "2r",
    "surface_pressure": "sp", "wind_speed": "10si", "wind_direction": "10wdir",
    "tciwv": "tciwv", "total_column_integrated_water_vapour": "tciwv",
}

# standard soil weights for --depth-average (8 layers, normalized: sum = 1)
STANDARD_SOIL_WEIGHTS = [0.01, 0.03, 0.06, 0.1, 0.2, 0.2, 0.2, 0.2]

ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
DETERMINISTIC = re.compile(
    r"(syntax|unknown operator|operator .*not found|too (few|many)|illegal|invalid|"
    r"unsupported|parse|cannot be assigned|not enough|abort|corner coordinates missing)", re.I)


# ------------------------------------------------------------------ helpers
def dry() -> bool:
    """Dry run: print every cdo command, execute nothing, write/delete nothing."""
    return os.environ.get("CERRA_DRY_RUN") == "1"


def zip_lvl() -> str:
    """cdo -z compression for nc4 output ('' = uncompressed), from CERRA_ZIP."""
    return os.environ.get("CERRA_ZIP", "zip_4")


def xname(var: str, sfx: str) -> str:
    """Variable label for the daymax/daymin product FILE names: a trailing
    'm' of VAR is stripped, then the suffix appended
    (t2m -> t2max / t2min, tp -> tpmax / tpmin).
    The field name inside the files is NOT affected."""
    return (var[:-1] if len(var) > 1 and var.endswith("m") else var) + sfx


_HEAVY_SEM = None         # module global: fork'ed year workers inherit it


def set_heavy_par(n: int) -> None:
    """Cap how many step-1 FULL-GRID remaps run at once (--parallel-heavy N)."""
    global _HEAVY_SEM
    if n and n > 0:
        _HEAVY_SEM = multiprocessing.Semaphore(n)


@contextmanager
def heavy_slot(pre: str = ""):
    """Gate for the memory-heavy step-1 remap; blocks (with a note) while all
    --parallel-heavy slots are taken. The semaphore is a module global set
    before the worker pool is created, so the fork'ed year processes share it."""
    if _HEAVY_SEM is None or dry():
        yield
        return
    waited = False
    while not _HEAVY_SEM.acquire(timeout=60):
        if not waited:
            log("   waiting for a free heavy-remap slot (--parallel-heavy)", pre)
            waited = True
    try:
        if waited:
            log("   heavy-remap slot acquired", pre)
        yield
    finally:
        _HEAVY_SEM.release()


_DRY_N = [0]    # commands printed so far in this process


def rm(p) -> None:
    if not dry():
        Path(p).unlink(missing_ok=True)


def mk(p) -> None:
    if not dry():
        Path(p).mkdir(parents=True, exist_ok=True)


def log(msg: str, pre: str = "") -> None:
    print(f"[{datetime.now():%F %T}] {pre + ' ' if pre else ''}{msg}", flush=True)


def issue(msg: str, pre: str = "") -> None:
    log(f"ISSUE: {msg}", pre)


def hsize(p: Path) -> str:
    try:
        n = Path(p).stat().st_size
    except OSError:
        return "?"
    for u in ("B", "K", "M", "G", "T"):
        if n < 1024 or u == "T":
            return f"{n:.0f}{u}" if u == "B" else f"{n:.1f}{u}"
        n /= 1024
    return "?"


def fmt_elapsed(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def die(msg: str, code: int = 1):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(code)


def expand_years(spec: str) -> list[int]:
    years: list[int] = []
    for part in re.split(r"[,\s]+", spec.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d{4})-(\d{4})", part)
        if m:
            a, b = int(m[1]), int(m[2])
            if a > b:
                a, b = b, a
            years += list(range(a, b + 1))
        elif re.fullmatch(r"\d{4}", part):
            years.append(int(part))
        else:
            die(f"cannot parse year spec '{part}'")
    return years


def is_leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def cdo_query(args: list) -> str:
    r = subprocess.run(["cdo", "-s", *map(str, args)], capture_output=True, text=True, env=ENV)
    return r.stdout if r.returncode == 0 else ""


def cdo_float(args: list) -> float | None:
    try:
        return float(cdo_query(args).split()[0])
    except (IndexError, ValueError):
        return None


def ntime(p: Path) -> int | None:
    try:
        return int(cdo_query(["ntime", p]).split()[0])
    except (IndexError, ValueError):
        return None


def nlevel(p: Path) -> int | None:
    try:
        return int(cdo_query(["nlevel", p]).split()[0])
    except (IndexError, ValueError):
        return None


def first_name(p: Path) -> str | None:
    n = cdo_query(["showname", p]).split()
    return n[0] if n else None


def is_sorted(p: Path) -> bool:
    ts = cdo_query(["showtimestamp", p]).split()
    return bool(ts) and ts == sorted(ts)


def complete_year_count(n: int, y: int) -> bool:
    """True if n timesteps form a whole number of days covering a year y (any steps/day)."""
    diy = 366 if is_leap(y) else 365
    return bool(n) and (n % diy == 0 or n % 365 == 0)


def time_span_years(p: Path) -> tuple | None:
    """(first, last) year present in the file's time axis, from cdo sinfo; None if unreadable."""
    ts = re.findall(r"(?:19|20)\d{2}-\d{2}-\d{2}", cdo_query(["sinfo", p]))
    return (int(ts[0][:4]), int(ts[-1][:4])) if ts else None


def parse_weights(spec: str) -> list:
    """'7,21,72,189' -> [7.0, 21.0, 72.0, 189.0]; [] if unusable."""
    try:
        w = [float(t) for t in spec.replace(" ", "").split(",") if t]
    except ValueError:
        return []
    return w if all(x > 0 for x in w) else []


def read_depth_bounds(src: Path, nlev: int) -> list:
    """Layer thicknesses from the depth coordinate's bounds, if present."""
    try:
        import netCDF4
        with netCDF4.Dataset(src) as ds:
            for v in ds.variables.values():
                b = v.getncattr("bounds") if "bounds" in v.ncattrs() else None
                if b and b in ds.variables and v.ndim == 1 and v.shape[0] == nlev:
                    bv = ds.variables[b]
                    if bv.ndim == 2 and bv.shape == (nlev, 2):
                        bnds = bv[:]
                        w = [float(bnds[i][1] - bnds[i][0]) for i in range(nlev)]
                        if all(x > 0 for x in w):
                            return w
    except Exception:
        pass
    return []


def magnus_e0(t_c):
    """Saturation vapour pressure e0(T) in hPa, Magnus form with the
    Alduchov & Eskridge (1996) coefficients, T in degC:
        e0(T) = 6.1094 * exp(17.625 * T / (243.03 + T))
    Same formula as --dewpoint-from and --vpd-from (differs from FAO-56's
    0.6108 kPa / 17.27 / 237.3 by < 0.5 %). Accepts numpy arrays."""
    import numpy as np
    t_c = np.asarray(t_c, dtype="f8")
    return 6.1094 * np.exp(17.625 * t_c / (243.03 + t_c))


def compute_vpd(rh, t, unit: str = "kPa", method: str = "subdaily",
                tmax=None, tmin=None, rhmax=None, rhmin=None, vpd_rh: str = "minmax"):
    """Vapour pressure deficit (VPD) from relative humidity and temperature.

    rh, t : array-like, relative humidity [%] and temperature; the temperature
        unit is detected from its range (min > 150 -> Kelvin, converted to degC;
        max < 60 -> degC). RH stored as a fraction (max <= 1.5) is scaled to
        percent and clamped to [0, 100] %, so VPD >= 0.
    unit : output unit, "kPa" (default), "hPa" or "Pa".
    method : "subdaily" (default) -> VPD = e0(T) * (1 - RH/100) per timestep;
        "tminmax" -> FAO-56 daily VPD from daily Tmax/Tmin (pass tmax/tmin, and
        rhmax/rhmin for vpd_rh="minmax" or the daily mean RH as rh for
        vpd_rh="mean"):  es = [e0(Tmax) + e0(Tmin)] / 2,
        ea = [e0(Tmin)*RHmax + e0(Tmax)*RHmin] / 200   (FAO-56 eq. 17, minmax)
        ea = RHmean/100 * es                            (FAO-56 eq. 19, mean)
        VPD = max(es - ea, 0).

    Returns a numpy array in `unit`. VPD is nonlinear in T, so with subdaily
    input compute it per timestep BEFORE any daily averaging or remap."""
    import numpy as np
    rh = np.asarray(rh, dtype="f8")
    t = np.asarray(t, dtype="f8")
    if t.size and t.min() > 150:          # Kelvin -> degC
        t = t - 273.15
    if rh.size and rh.max() <= 1.5:       # fraction -> percent
        rh = rh * 100.0
    rh = np.clip(rh, 0.0, 100.0)
    fac = {"kPa": 0.1, "hPa": 1.0, "Pa": 100.0}[unit]   # e0 is in hPa
    if method == "subdaily":
        return fac * magnus_e0(t) * (1.0 - rh / 100.0)
    if method == "tminmax":
        if tmax is None or tmin is None:
            raise ValueError("method='tminmax' needs tmax= and tmin=")
        tmax = np.asarray(tmax, dtype="f8")
        tmin = np.asarray(tmin, dtype="f8")
        if tmax.size and tmax.min() > 150:
            tmax, tmin = tmax - 273.15, tmin - 273.15
        es = 0.5 * (magnus_e0(tmax) + magnus_e0(tmin))
        if vpd_rh == "minmax":
            if rhmax is None or rhmin is None:
                raise ValueError("vpd_rh='minmax' needs rhmax= and rhmin=")
            rhmax = np.clip(np.asarray(rhmax, dtype="f8"), 0.0, 100.0)
            rhmin = np.clip(np.asarray(rhmin, dtype="f8"), 0.0, 100.0)
            ea = (magnus_e0(tmin) * rhmax + magnus_e0(tmax) * rhmin) / 200.0
        else:                              # FAO-56 eq. 19: ea = RHmean/100 * es
            ea = rh / 100.0 * es
        return fac * np.maximum(es - ea, 0.0)
    raise ValueError(f"unknown method '{method}' (subdaily | tminmax)")


def cdo(what: str, args: list, inputs: list, out: Path, pre: str = "", retries: int = 3) -> bool:
    """Run cdo, write atomically (out.part -> out), retry transient failures."""
    out = Path(out)
    part = out.with_name(out.name + ".part")
    cmd = ["cdo", "-s", "-f", "nc4"]
    z = zip_lvl()
    if z:
        cmd += ["-z", z]
    cmd += [*map(str, args), *map(str, inputs), str(part)]
    if dry():
        _DRY_N[0] += 1
        log(f"DRY: {what}: {shlex.join([*cmd[:-1], str(out)])}", pre)
        return True
    for i in range(1, retries + 1):
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
        if r.returncode == 0 and part.exists():
            os.replace(part, out)
            log(f"    {what} ok ({time.time() - t0:.0f}s)", pre)
            return True
        part.unlink(missing_ok=True)
        err = (r.stderr or r.stdout).strip()
        log(f"    {what} FAILED (attempt {i}/{retries}, exit code {r.returncode})", pre)
        if r.returncode < 0:                # killed by a signal: no cdo error message exists
            sig = -r.returncode
            hint = {
                6: "SIGABRT -- CDO abort (deterministic cdo error; find the 'cdo:' "
                   "message line above and fix the cause, a retry will not help)",
                9: "SIGKILL -- most likely the OOM killer "
                    "(check 'sacct MaxRSS', lower CERRA_MAX_PARALLEL or raise --mem)",
                11: "SIGSEGV -- segmentation fault "
                    "(try another cdo version, or '-L' with a non-thread-safe netCDF build)",
                15: "SIGTERM -- terminated from outside (job time limit? administrator?)",
                24: "SIGXCPU -- CPU time limit reached (ulimit/SLURM)",
            }.get(sig, f"signal {sig}")
            log(f"      killed by {hint}", pre)
        lines = err.splitlines()[-5:]
        for line in lines:
            log(f"      cdo: {line}", pre)
        if not lines:
            log("      cdo wrote no output -- if there is no 'cdo:' line above, "
                "the process was killed (see exit code) rather than failed an assertion", pre)
        if DETERMINISTIC.search(err):
            break                       # retrying a syntax error is pointless
        if i < retries:
            time.sleep(10 * i)
    return False


def run_tool(cmd: list) -> bool:
    return subprocess.run(list(map(str, cmd)), capture_output=True, text=True, env=ENV).returncode == 0


def clean_axes(path: Path, pre: str = "") -> None:
    """Keep only time/lat/lon + the data variable(s): drop singleton dims (height...),
    scalar ghost coordinates and dangling 'coordinates' attributes."""
    if dry():
        return
    try:
        import netCDF4
    except ImportError:
        log("      axis cleanup skipped (netCDF4 not available)", pre)
        return
    keep = re.compile(r"^(time|lat|lon|latitude|longitude|rlat|rlon|x|y|bnds|bounds|nv|vertices)")
    path = Path(path)
    tmp = path.with_name(path.name + ".ax.nc")
    changed = False
    for _ in range(4):
        with netCDF4.Dataset(path) as ds:
            names = set(ds.variables)
            dims = [n for n, d in ds.dimensions.items() if len(d) == 1 and not keep.match(n)]
            scalars = [n for n, v in ds.variables.items() if v.ndim == 0]
            dangling = [n for n, v in ds.variables.items()
                        if "coordinates" in v.ncattrs()
                        and any(r not in names for r in str(v.getncattr("coordinates")).split())]
        if not (dims or scalars or dangling):
            if not changed:
                log("      axes ok: time/lat/lon + variable only (nothing to clean)", pre)
            return
        stuck = False
        for d in dims:
            if run_tool(["ncwa", "-O", "-a", d, path, tmp]):
                os.replace(tmp, path); changed = True
                log(f"      dropped singleton dimension '{d}'", pre)
            else:
                tmp.unlink(missing_ok=True); stuck = True
                log(f"      WARNING: ncwa failed for '{d}'", pre)
        if scalars:
            if run_tool(["ncks", "-O", "-x", "-v", ",".join(scalars), path, tmp]):
                os.replace(tmp, path); changed = True
                log(f"      removed scalar coordinate variable(s): {' '.join(scalars)}", pre)
            else:
                tmp.unlink(missing_ok=True); stuck = True
                log("      WARNING: ncks failed", pre)
        for v in dangling:
            if run_tool(["ncatted", "-O", "-a", f"coordinates,{v},d", path, tmp]):
                os.replace(tmp, path); changed = True
            else:
                tmp.unlink(missing_ok=True)
        if stuck:
            return


# ------------------------------------------------------------------- config
@dataclass(frozen=True)
class Cfg:
    var: str
    var_in: str
    years: tuple
    base: Path
    in_dirs: tuple
    grid_dir: Path
    mask_dir: Path
    remap: str = "con"
    s1_bil: bool = False       # --step1-remapbil: remapbil ONLY for step 1 (native -> 0.05deg)
    land_only: bool = False
    mask_only: bool = False
    ger_only: bool = False
    with01: bool = False        # --01deg: extra 0.1deg target grid
    subdaily: bool = False
    daymax: bool = False        # --daymax: daily maximum product
    daymin: bool = False        # --daymin: daily minimum product
    interval_h: int = 0
    heavy_par: int = 0           # --parallel-heavy: cap for the big step-1 remap
    no_lowres: bool = False
    force_data: bool = False
    force_mask: bool = False
    keep_tmp: bool = False
    der_mode: str = ""          # "", "uv", "dp", "vpd"
    rv1: str = ""
    rv2: str = ""
    vpd_unit: str = "kPa"       # --vpd-unit: kPa | hPa | Pa
    vpd_method: str = "subdaily"  # --vpd-method: subdaily | tminmax
    vpd_rh: str = "minmax"      # --vpd-rh (tminmax only): minmax (FAO-56 eq. 17) | mean (eq. 19)

    @property
    def vpd_daily(self) -> bool:
        """--vpd-from with --vpd-method tminmax: VPD from daily Tmax/Tmin (daily output)"""
        return self.der_mode == "vpd" and self.vpd_method == "tminmax"
    depth_avg: bool = False     # --depth-average: soil layers -> single variable
    dw: str = ""                # explicit --depth-weights spec
    out_var: str = ""           # derived/renamed field name (default: var)
    out_var_exp: bool = False   # --out-var was given explicitly (enables direct-mode rename)
    shift: str = ""             # e.g. "-1hour": cdo -shifttime applied to the native input
    split_from: str = ""        # chunk pattern(s) with {year}: used when the per-year input file is missing
    split_shift: str = ""       # e.g. "-1hour": -shifttime applied to the chunk BEFORE -selyear
    lsm_file: Path = Path()
    lsm_var: str = ""
    lsm_thr: float = 0.5
    orog_file: Path = Path()
    orog_var: str = ""
    orog_max: float | None = None    # --orog-max: mask out cells ABOVE this elevation (m)
    proc_dir: Path | None = None     # --from-01deg: dir with processed daily 0.1deg input files
    proc_pattern: str = "cerra_dm_{name}_{year}_{tag}_01deg.nc"

    @property
    def proc_mode(self) -> bool:
        """--from-01deg: inputs are already-processed daily files on the 0.1deg
        grid; step 1 is a plain copy and products are written on the 0.1deg grid"""
        return self.proc_dir is not None

    @property
    def remap_step1(self) -> str:
        """remap method for step 1 (native grid -> 0.05deg). bil with --step1-remapbil,
        unless the global setting is already bilinear; then just the global setting.
        (The point: only step 1 touches the source grid, whose cell corners may be
        missing on projected/curvilinear netCDF inputs -- steps 3/4 remap FROM the
        0.05deg lonlat product and can always stay conservative.)"""
        return "bil" if (self.s1_bil and self.remap != "bil") else self.remap
    @property
    def remap_tag(self):
        t = f"remap{self.remap}"
        if self.remap_step1 != self.remap:
            t += "_s1bil"        # mixed method -> distinct tag, no collision with pure runs
        return t
    @property
    def land_tag(self): return f"_land_thr{self.lsm_thr:g}"
    @property
    def tag(self): return self.remap_tag + (self.land_tag if self.land_only else "")
    @property
    def orog_on(self) -> bool:
        """--orog-max given: orography-affected mask FILES are created (for
        masking external data); they are NEVER applied to the products"""
        return self.orog_max is not None
    @property
    def var_max(self) -> str:
        """file-name variable label of the --daymax product (t2m -> t2max)"""
        return xname(self.var, "max")
    @property
    def var_min(self) -> str:
        """file-name variable label of the --daymin product (t2m -> t2min)"""
        return xname(self.var, "min")
    @property
    def out_dir(self): return self.base / self.var if self.var else self.mask_dir
    @property
    def tmp_dir(self): return self.out_dir / "tmp_files"

    def out_dir_for(self, pid: str) -> Path:
        """output directory of a product: dm / sub / n-hourly products stay in
        $BASE/<VAR>; the daymax/daymin products get their OWN directories
        $BASE/<VAR>max / $BASE/<VAR>min (VAR t2m -> $BASE/t2max / $BASE/t2min)"""
        if pid == "dx":
            return self.base / self.var_max
        if pid == "dn":
            return self.base / self.var_min
        return self.out_dir
    @property
    def g005(self): return self.grid_dir / "europe_005deg.txt"
    @property
    def g01(self): return self.grid_dir / "europe_01deg.txt"
    @property
    def g1(self): return self.grid_dir / "europe_1deg.txt"
    @property
    def g2(self): return self.grid_dir / "europe_2deg.txt"

    def coarse_grids(self) -> list:
        """coarse target grids [(suffix, grid description), ...] enabled here"""
        out = [("_01deg", self.g01)] if self.with01 else []
        if not self.no_lowres:
            out += [("_1deg", self.g1), ("_2deg", self.g2)]
        return out
    @property
    def lsm_id(self): return re.sub(r"[^A-Za-z0-9._-]", "_", self.lsm_file.stem)
    @property
    def orog_id(self): return re.sub(r"[^A-Za-z0-9._-]", "_", self.orog_file.stem)
    @property
    def mask_stem(self) -> str:
        """base name of the land mask files (without the grid suffix), exactly
        as before --orog-max existed, so existing masks keep being reused"""
        return f"mask_land_{self.remap_tag}_thr{self.lsm_thr:g}_{self.lsm_id}"
    @property
    def mask005(self):
        return self.mask_dir / f"{self.mask_stem}_005deg.nc"
    def coarse_mask(self, suf: str) -> Path:
        """land mask on a coarse grid, e.g. mask_land_..._01deg.nc"""
        return self.mask_dir / f"{self.mask_stem}{suf}.nc"
    @property
    def orog_mask_stem(self) -> str:
        """base name of the orography-affected mask files (an artifact for
        masking EXTERNAL data; never applied to the pipeline's own products).
        With --land-only / --mask-only the land-sea criterion is ANDed in."""
        if self.land_only or self.mask_only:
            return (f"mask_landorog_{self.remap_tag}_thr{self.lsm_thr:g}"
                    f"_orogmax{self.orog_max:g}_{self.lsm_id}_{self.orog_id}")
        return f"mask_orog_{self.remap_tag}_max{self.orog_max:g}_{self.orog_id}"
    @property
    def orog_tag(self):
        """tag of the orography-affected mask in per-variable mask copies"""
        t = f"_land_thr{self.lsm_thr:g}" if (self.land_only or self.mask_only) else ""
        return f"{t}_orogmax{self.orog_max:g}"
    @property
    def orog_mask005(self):
        return self.mask_dir / f"{self.orog_mask_stem}_005deg.nc"
    @property
    def orog_mask_ger(self):
        return self.orog_mask005.with_name(self.orog_mask_stem + "_ger.nc")
    def orog_coarse_mask(self, suf: str) -> Path:
        """orography-affected mask on a coarse grid"""
        return self.mask_dir / f"{self.orog_mask_stem}{suf}.nc"
    @property
    def mask_ger(self): return self.mask005.with_name(self.mask005.stem + "_ger.nc")
    @property
    def mask_gm(self): return self.mask005.with_name(self.mask005.stem + "_germ.nc")
    @property
    def shift_args(self) -> list:
        """['-shifttime,X'] if --shift-time was given, else []"""
        return [f"-shifttime,{self.shift}"] if self.shift else []

    @property
    def split_patterns(self) -> list:
        """--split-from patterns, split on commas"""
        return [p.strip() for p in self.split_from.split(",") if p.strip()]


# --------------------------------------------------------------- land mask
def prepare_mask(cfg: Cfg) -> None:
    with_land = cfg.land_only or cfg.mask_only     # pure land mask; --land-only applies it to the products
    sel: list[str] = []
    if with_land:
        if cfg.lsm_var == "":
            v = first_name(cfg.lsm_file)
            sel = [f"-selname,{v}"] if v else []
            log(f"   mask variable: {v or '<first, showname failed>'}")
        elif not cfg.lsm_var.isdigit():
            sel = [f"-selname,{cfg.lsm_var}"]; log(f"   mask variable name: {cfg.lsm_var}")
        else:
            sel = [f"-selcode,{cfg.lsm_var}"]; log(f"   mask variable GRIB code: {cfg.lsm_var}")

    osel: list[str] = []
    if cfg.orog_on:
        if cfg.orog_var == "":
            ov = first_name(cfg.orog_file)
            osel = [f"-selname,{ov}"] if ov else []
            log(f"   orography variable: {ov or '<first, showname failed>'}")
        elif not cfg.orog_var.isdigit():
            osel = [f"-selname,{cfg.orog_var}"]; log(f"   orography variable name: {cfg.orog_var}")
        else:
            osel = [f"-selcode,{cfg.orog_var}"]; log(f"   orography variable GRIB code: {cfg.orog_var}")
        hi = None if dry() else cdo_float(["output", "-timmax", "-fldmax", *osel, cfg.orog_file])
        if hi is not None:
            log(f"   orography max: {hi:g} m")
            if hi > 9000:
                issue(f"orography max {hi:g} > 9000 -- really in meters?")
            if cfg.orog_max >= hi:
                issue(f"orography max {hi:g} m never exceeds the threshold {cfg.orog_max:g} m "
                      "-- no cell is masked out")

    # ---- pure land-sea mask (with --land-only this is the mask APPLIED to
    # the products; --mask-only refreshes the same files)
    if with_land:
        if not cfg.mask005.exists() or cfg.force_mask:
            # --step1-remapbil: the mask is built with the STEP-1 method, so it matches
            # how the data arrive on the 0.05deg grid (its name tracks remap_tag anyway)
            log(f"== preparing 0.05deg land mask (remap{cfg.remap_step1}, threshold {cfg.lsm_thr})")
            ok = cdo("land mask on 0.05deg grid",
                     [f"gec,{cfg.lsm_thr}", f"-remap{cfg.remap_step1},{cfg.g005}", "-seltimestep,1", *sel],
                     [cfg.lsm_file], cfg.mask005)
            if not ok:
                log(f"   variables in {cfg.lsm_file}: {cdo_query(['showname', cfg.lsm_file]).strip()}")
                die(f"no usable variable in land-sea mask {cfg.lsm_file}")
        else:
            log(f"== reusing existing 0.05deg land mask: {cfg.mask005}")

        if dry() and not cfg.mask005.exists():
            log("   DRY: mask sanity check skipped (mask file does not exist yet)")
        else:
            n = cdo_float(["output", "-fldsum", cfg.mask005])
            frac = cdo_float(["output", "-fldmean", cfg.mask005])      # binary mask -> mean = land fraction
            pct = 100 * frac if frac is not None else 0.0
            log(f"   land points: {n:.0f} ({pct:.1f} % of cells)" if n is not None else "   land points: ?")
            if not n or n <= 0:
                die("0.05deg land mask has no land points (threshold?)")
            if pct < 10 or pct > 60:
                issue(f"land fraction {pct:.1f} % looks implausible -- is the mask variable really the land-sea mask?")

        if not cfg.mask_ger.exists() or cfg.force_mask:
            if not cdo("Germany crop of land mask", [f"sellonlatbox,{BOX}"], [cfg.mask005], cfg.mask_ger):
                die("failed to write the Germany crop of the land mask")
        if cfg.ger_only and (not cfg.mask_gm.exists() or cfg.force_mask):
            if not cdo("margin crop of land mask", [f"sellonlatbox,{GMCROP}"], [cfg.mask005], cfg.mask_gm):
                die("failed to write the margin crop of the land mask")
        # coarse-grid land masks (--01deg / 1deg / 2deg): for masking EXTERNAL data on
        # those grids; the pipeline's own coarse products inherit the 0.05deg mask
        # because they are remapped from already-masked 0.05deg fields
        for suf, g in cfg.coarse_grids():
            mc = cfg.coarse_mask(suf)
            if not mc.exists() or cfg.force_mask:
                if not cdo(f"land mask on the {suf} grid",
                           [f"gec,{cfg.lsm_thr}", f"-remap{cfg.remap},{g}", "-seltimestep,1", *sel],
                           [cfg.lsm_file], mc):
                    die(f"failed to write the {suf} land mask")

    # ---- orography-affected mask (--orog-max): a mask FILE artifact for
    # masking EXTERNAL data -- it is NEVER applied to the pipeline's own
    # products (--land-only keeps masking them with the pure land mask).
    # With --land-only / --mask-only the land-sea criterion is ANDed in.
    if cfg.orog_on:
        kind = "land+orography" if with_land else "orography"
        if not cfg.orog_mask005.exists() or cfg.force_mask:
            if with_land:
                log(f"== preparing 0.05deg {kind} mask (remap{cfg.remap_step1}, "
                    f"land >= {cfg.lsm_thr:g}, orography <= {cfg.orog_max:g} m) "
                    "-- mask file only, NOT applied to the products")
                ok = cdo(f"{kind} mask on 0.05deg grid",
                         ["mul",                                     # land-bin AND orog-bin
                          f"gec,{cfg.lsm_thr}", f"-remap{cfg.remap_step1},{cfg.g005}", "-seltimestep,1", *sel,
                          f"lec,{cfg.orog_max:g}", f"-remap{cfg.remap_step1},{cfg.g005}", "-seltimestep,1", *osel],
                         [cfg.lsm_file, cfg.orog_file], cfg.orog_mask005)
            else:
                log(f"== preparing 0.05deg {kind} mask (remap{cfg.remap_step1}, "
                    f"elevation <= {cfg.orog_max:g} m) "
                    "-- mask file only, NOT applied to the products")
                ok = cdo(f"{kind} mask on 0.05deg grid",
                         [f"lec,{cfg.orog_max:g}", f"-remap{cfg.remap_step1},{cfg.g005}",
                          "-seltimestep,1", *osel],
                         [cfg.orog_file], cfg.orog_mask005)
            if not ok:
                log(f"   variables in {cfg.orog_file}: {cdo_query(['showname', cfg.orog_file]).strip()}")
                die(f"no usable variable in orography file {cfg.orog_file}")
        else:
            log(f"== reusing existing 0.05deg {kind} mask: {cfg.orog_mask005}")

        if dry() and not cfg.orog_mask005.exists():
            log("   DRY: orography mask sanity check skipped (mask file does not exist yet)")
        else:
            n = cdo_float(["output", "-fldsum", cfg.orog_mask005])
            frac = cdo_float(["output", "-fldmean", cfg.orog_mask005])
            pct = 100 * frac if frac is not None else 0.0
            log(f"   {kind} points: {n:.0f} ({pct:.1f} % of cells)" if n is not None
                else f"   {kind} points: ?")
            if not n or n <= 0:
                die(f"0.05deg {kind} mask has no points (threshold?)")

        if not cfg.orog_mask_ger.exists() or cfg.force_mask:
            if not cdo(f"Germany crop of the {kind} mask", [f"sellonlatbox,{BOX}"],
                       [cfg.orog_mask005], cfg.orog_mask_ger):
                die("failed to write the Germany crop of the orography mask")
        # coarse-grid copies: binarized remaps of the 0.05deg mask
        for suf, g in cfg.coarse_grids():
            mc = cfg.orog_coarse_mask(suf)
            if not mc.exists() or cfg.force_mask:
                if not cdo(f"{kind} mask on the {suf} grid",
                           ["gec,0.5", f"-remap{cfg.remap},{g}"], [cfg.orog_mask005], mc):
                    die(f"failed to write the {suf} orography mask")

    # ---- summary of everything that exists now
    files: list[Path] = []
    if with_land:
        files += [cfg.mask005, cfg.mask_ger]
        files += [cfg.coarse_mask(s) for s, _ in cfg.coarse_grids()]
        if cfg.ger_only:
            files.append(cfg.mask_gm)
    if cfg.orog_on:
        files += [cfg.orog_mask005, cfg.orog_mask_ger]
        files += [cfg.orog_coarse_mask(s) for s, _ in cfg.coarse_grids()]
    for p in files:
        log(f"     {hsize(p)}  {p}")


def write_var_mask(cfg: Cfg, mask005: Path = None, vtag: str = None) -> None:
    """Copy of a mask file whose field is renamed to the variable's own name(s).
    Defaults to the land mask; pass mask005=... and vtag=... for the copy of
    the orography-affected mask."""
    mask005 = Path(cfg.mask005 if mask005 is None else mask005)
    if vtag is None:
        vtag = cfg.remap_tag + cfg.land_tag
    vmask = cfg.out_dir / f"cerra_mask_{cfg.var}_{vtag}.nc"
    vger = vmask.with_name(vmask.stem + "_ger.nc")
    for f in (vmask, vger):
        if f.exists():
            clean_axes(f)

    names: list[str] = []
    if cfg.der_mode != "uv":
        for y in cfg.years:
            for suf in ("", "_ger"):
                f = cfg.out_dir / f"cerra_dm_{cfg.var}_{y}_{vtag}{suf}.nc"
                if f.exists() and not names:
                    names = cdo_query(["showname", f]).split()
    if not names:
        if cfg.der_mode == "dp":
            names = [cfg.var]
        elif cfg.der_mode == "uv":
            names = ["u", "v"]
        if cfg.depth_avg:
            names = [cfg.out_var]      # e.g. soil moisture -> rzwc
        elif cfg.out_var != cfg.var:
            names = [cfg.out_var]      # direct mode with --out-var: field was renamed
        else:
            names = [VARCODE.get(cfg.var, cfg.var)]
    need = (cfg.force_mask or not vmask.exists() or not vger.exists()
            or (mask005.exists()
                and mask005.stat().st_mtime > min(vmask.stat().st_mtime, vger.stat().st_mtime)))
    if not need:
        log(f"   per-variable mask up to date: {vmask}")
        return
    mvn = first_name(mask005) or ("<mask_field>" if dry() else None)
    if not mvn:
        issue(f"cannot read the field name of {mask005} -- per-variable mask skipped")
        return
    log(f"== writing per-variable mask (field: {' '.join(names)}): {vmask}")
    mk(cfg.out_dir)
    if len(names) == 1:
        ok = cdo(f"rename mask field to '{names[0]}'", [f"chname,{mvn},{names[0]}"], [mask005], vmask)
    else:
        tmps = []
        ok = True
        for nm in names:
            t = vmask.with_name(f"{vmask.stem}.tmp_{nm}.nc")
            ok &= cdo(f"rename mask field to '{nm}'", [f"chname,{mvn},{nm}"], [mask005], t)
            tmps.append(t)
        ok = ok and cdo("merge per-variable mask fields", ["merge"], tmps, vmask)
        for t in tmps:
            rm(t)
    if not ok:
        issue(f"failed to write {vmask}")
        return
    if not cdo("per-variable mask Germany crop", [f"sellonlatbox,{BOX}"], [vmask], vger):
        issue(f"failed to write {vger}")
    clean_axes(vmask)
    clean_axes(vger)


# ---------------------------------------------------------------- one year
@dataclass(frozen=True)
class Prod:
    id: str
    op: str
    expts: int


class YearJob:
    def __init__(self, cfg: Cfg, year: int):
        self.c, self.year, self.pre = cfg, year, f"[{year}]"
        t = cfg.tmp_dir
        # in proc mode the "intermediate" is the processed 0.1deg file (attribute
        # name kept so all downstream steps work unchanged)
        gsfx = "01deg" if cfg.proc_mode else "005deg"
        self.in005 = t / f"cerra_{cfg.var}_{year}_{cfg.remap_tag}_{gsfx}_clean.nc"
        self.inGER = t / f"cerra_{cfg.var}_{year}_{cfg.remap_tag}_gerbox_{gsfx}.nc"
        self.inGM = t / f"cerra_{cfg.var}_{year}_{cfg.remap_tag}_germ_{gsfx}.nc"
        if cfg.der_mode:
            self.der_in = t / f"cerra_{cfg.var}_from_{cfg.rv1}_{cfg.rv2}_{year}_native.nc"
        elif cfg.depth_avg:
            self.der_in = t / f"cerra_{cfg.var}_davg_{year}_native.nc"
        else:
            self.der_in = t / f"cerra_{cfg.var}_{year}_native.nc"   # never produced in this mode

    def log(self, msg): log(msg, self.pre)
    def issue(self, msg): issue(msg, self.pre)

    # ---- file naming
    @staticmethod
    def out_pid(pid: str) -> str:
        """product prefix in the output file names: the daymax/daymin products
        share the cerra_dm_ prefix (the max/min lives in the variable label)"""
        return "dm" if pid in ("dx", "dn") else pid

    def prod_var(self, pid: str) -> str:
        """variable component of a product's file names; dx/dn carry the
        max/min suffix (VAR t2m -> cerra_dm_t2max_* / cerra_dm_t2min_*)"""
        if pid == "dx":
            return self.c.var_max
        if pid == "dn":
            return self.c.var_min
        return self.c.var

    def work_path(self, pid: str, suf: str) -> Path:
        c = self.c
        d = c.tmp_dir if c.der_mode == "uv" else c.out_dir_for(pid)
        return d / f"cerra_{self.out_pid(pid)}_{self.prod_var(pid)}_{self.year}_{c.tag}{suf}.nc"

    def comp_files(self, pid: str, suf: str) -> list[Path]:
        c = self.c
        opid = self.out_pid(pid)
        d = c.out_dir_for(pid)
        if c.der_mode == "uv":
            # u,v components get the same max/min treatment (cerra_dm_umax_*, ...)
            sfx = {"dx": "max", "dn": "min"}.get(pid, "")
            return [d / f"cerra_{opid}_{xname(k, sfx)}_{self.year}_{c.tag}{suf}.nc"
                    for k in ("u", "v")]
        return [d / f"cerra_{opid}_{self.prod_var(pid)}_{self.year}_{c.tag}{suf}.nc"]

    def suffixes(self) -> list[str]:
        c = self.c
        if c.proc_mode:
            # input is already on the 0.1deg grid: base product _01deg (+ crop)
            return ["_ger_01deg"] if c.ger_only else ["_01deg", "_ger_01deg"]
        coarse = [s for s, _ in c.coarse_grids()]
        if c.ger_only:
            s = ["_ger"] + [f"_ger{x}" for x in coarse]
        else:
            s = ["", "_ger"] + coarse + [f"_ger{x}" for x in coarse]
        return s

    def prod_files(self, pid: str) -> list[Path]:
        return [f for s in self.suffixes() for f in self.comp_files(pid, s)]

    def done(self, f: Path, expts: int) -> bool:
        return (not self.c.force_data) and f.exists() and ntime(f) == expts

    def prod_done(self, pid: str, suf: str, expts: int) -> bool:
        return all(self.done(f, expts) for f in self.comp_files(pid, suf))

    # ---- uv split / merge
    def finalize(self, pid: str, suf: str) -> bool:
        if self.c.der_mode != "uv":
            return True
        w = self.work_path(pid, suf)
        comps = self.comp_files(pid, suf)
        for name, f in zip(("u", "v"), comps):
            if not cdo(f"split {pid}{suf} into {name}", [f"selname,{name}"], [w], f, self.pre):
                self.issue(f"split of {w} into {name} failed")
                return False
        return True

    def ensure_work(self, pid: str, suf: str, expts: int) -> Path | None:
        w = self.work_path(pid, suf)
        if dry():
            return w                      # earlier (printed) steps would have produced it
        if w.exists() and ntime(w) == expts:
            return w
        if self.c.der_mode != "uv":
            return None
        comps = self.comp_files(pid, suf)
        if cdo(f"rebuild combined {pid}{suf} from u,v", ["merge"], comps, w, self.pre):
            return w
        self.issue(f"cannot rebuild {w} for the next step")
        return None

    def make(self, pid: str, expts: int, suf: str, what: str, args: list, inputs: list) -> bool:
        """Produce one product file (skip if complete), then split for uv."""
        if self.prod_done(pid, suf, expts):
            self.log(f"   {what}: exists and complete -- skipped")
            return True
        if not cdo(what, args, inputs, self.work_path(pid, suf), self.pre):
            self.issue(f"{what} failed")
            return False
        if not self.finalize(pid, suf):
            return False
        if not dry():
            for f in self.comp_files(pid, suf):
                self.log(f"   {what}: {hsize(f)}  {f}")
        return True

    # ---- locate inputs
    def locate(self, name: str) -> Path | None:
        for d in self.c.in_dirs:
            p = Path(d) / f"cerra_subdaily_{name}_{self.year}_temporary.nc"
            if p.exists():
                return p
        return None

    def locate_processed(self, name: str) -> Path | None:
        """--from-01deg: an already-processed daily file on the 0.1deg grid;
        pattern tokens {name} {year} {tag} are resolved against proc_dir."""
        pat = (self.c.proc_pattern.replace("{name}", name)
               .replace("{year}", str(self.year))
               .replace("{tag}", self.c.tag))
        # the script writes products into per-variable dirs ($BASE/<name>/...),
        # so look in DIR directly and in DIR/<name>/
        for d in (Path(self.c.proc_dir), Path(self.c.proc_dir) / name):
            hits = sorted(d.glob(pat))
            if hits:
                return hits[0]
        return None

    # (locate_processed is only called in proc_mode, i.e. proc_dir is set)

    def stage_split(self, extra: list = None) -> Path | None:
        """Extract one clean year from multi-year chunk files (--split-from / mislabeled inputs)."""
        c, y = self.c, self.year
        out = c.tmp_dir / f"cerra_{c.var}_{y}_staged_input.nc"
        if out.exists():
            n = ntime(out) or 0
            if n:
                self.log(f"reusing staged input: {out} ({n} steps)")
                return out
            rm(out)
        cands, seen = [], set()
        pats = c.split_patterns
        expanded = [p for p in pats if "{year}" not in p]
        expanded += [p.format(year=yy) for yy in (y, y - 1, y + 1) for p in pats if "{year}" in p]
        for cand in [*(extra or []), *(Path(p) for p in expanded)]:
            if cand not in seen:
                seen.add(cand)
                cands.append(cand)
        shift = [f"-shifttime,{c.split_shift}"] if c.split_shift else []
        tried = []
        for cand in cands:
            if not cand.exists():
                continue
            tried.append(cand)
            self.log(f"staging year {y} from chunk {cand.name} ...")
            if not cdo(f"extract year {y} from {cand.name}",
                       [*shift, f"-selyear,{y}"], [cand], out, self.pre):
                continue
            if dry():
                return out                 # counts checked as-if at the caller
            n = ntime(out) or 0
            self.log(f"   -> {n} timesteps")
            if complete_year_count(n, y):
                return out
            rm(out)
            self.log(f"   {cand.name} does not contain a complete year {y} -- trying next candidate")
        names = ", ".join(p.name for p in tried) or "none found"
        self.issue(f"--split-from: no chunk (tried: {names}) contains a complete year {y}")
        return None

    def check_year(self, src: Path) -> tuple:
        """Validate that the located input really contains this year; heal via selyear if not.

        Returns (src, staged): staged is set when the year had to be cut out of a chunk.
        Returns (None, None) if no clean year could be prepared."""
        y = self.year
        n = ntime(src) or 0
        span = time_span_years(src) if not dry() else None
        if complete_year_count(n, y) and (span is None or span[0] <= y <= span[1]):
            return src, None
        detail = f", years covered: {span[0]}..{span[1]}" if span else ""
        self.log(f"input is not a clean {y} file: {n} timesteps{detail} "
                 f"-> selecting {y} from it (selyear)")
        st = self.stage_split(extra=[src])
        return (st, st) if st else (None, None)

    # ---- main
    def run(self) -> bool:
        c, y, t0 = self.c, self.year, time.time()
        n_dry0 = _DRY_N[0]
        self.log("================= year start =================")
        mk(c.tmp_dir)

        # inputs
        staged: Path | None = None
        locate = self.locate_processed if c.proc_mode else self.locate
        if c.der_mode:
            f1, f2 = locate(c.rv1), locate(c.rv2)
            if not f1 or not f2:
                where = str(c.proc_dir) if c.proc_mode else ', '.join(map(str, c.in_dirs))
                self.issue(f"'{c.rv1}' or '{c.rv2}' input not found in {where}")
                return False
            n1, n2 = ntime(f1), ntime(f2)
            if n1 != n2:
                self.issue(f"{c.rv1} and {c.rv2} differ in timesteps ({n1} vs {n2}) -- not a matched pair")
                return False
            src = f1
        else:
            src = locate(c.var_in)
            f1 = f2 = None
            located = src is not None
            if src and not c.proc_mode:
                src, staged = self.check_year(src)   # select the right year/dates
                c = self.c
            if not located and not src and not staged and c.split_from:
                src = self.stage_split()
                staged = src
            if not src:
                if located:
                    self.issue(f"input for '{c.var_in}' does not contain a complete year {y} -- skipped (see above)")
                else:
                    where = " or via --split-from" if c.split_from else ""
                    self.issue(f"input file for '{c.var_in}' not found in {', '.join(map(str, c.in_dirs))}{where}")
                return False
            tag = " (staged with --split-from)" if staged else ""
            sz = f" ({hsize(src)})" if not dry() else ""
            self.log(f"input: {src}{tag}{sz}")

        # expected timestep counts (analytic, no 'showdate' scanning)
        diy = 366 if is_leap(y) else 365
        if dry() and staged and not src.exists():
            nts_in = 24 * diy
            self.log(f"DRY: staged year assumed complete hourly input ({nts_in} steps)")
        else:
            nts_in = ntime(src) or 0
        if c.proc_mode:
            # processed input is already a daily 0.1deg product: 365 steps
            if nts_in not in (365, 366):
                self.issue(f"--from-01deg: {Path(src).name} has {nts_in} timesteps, "
                           f"expected a daily year (365)")
                return False
            spd, e = 1, 365
            self.log(f"   processed 0.1deg input ({nts_in} daily steps) -> products "
                     f"with 365 steps on the 0.1deg grid")
        elif nts_in and nts_in % diy == 0:
            spd = nts_in // diy; e = 365 * spd
        elif nts_in and nts_in % 365 == 0:
            spd = nts_in // 365; e = nts_in
        else:
            spd, e = 0, nts_in
            self.issue(f"input has {nts_in} timesteps -- not a complete {diy}-day year "
                       f"(expected {24 * diy} for hourly input; is this a multi-year chunk?)")
            self.issue("year aborted -- cut per-year input first (cdo selyear, or --split-from)")
            return False

        if c.vpd_daily and not c.proc_mode:
            # --vpd-method tminmax: step 0 reduces the input to DAILY Tmax/Tmin/RH
            # (identity for already-daily --from-01deg input) -> everything after is daily
            if spd <= 1:
                self.issue("--vpd-method tminmax needs SUBDAILY RH/T input to derive "
                           f"Tmax/Tmin (found {spd} step(s)/day)")
                return False
            self.log(f"   VPD from daily Tmax/Tmin (RH {c.vpd_rh}): {spd} steps/day -> "
                     f"daily products ({diy} steps)")
            spd, e, nts_in = 1, 365, diy

        prods = [Prod("dm", "daymean", 365)]
        if c.daymax or c.daymin:
            if spd == 1:      # already-daily input: dx/dn would duplicate the dm files
                self.log(f"   daymax/daymin: input is already daily (1 step/day) -- the "
                         f"cerra_dm_{c.var_max}_* / cerra_dm_{c.var_min}_* products would "
                         f"duplicate the daily means; skipped")
            else:
                if c.daymax:
                    self.log(f"   daymax: daily maximum ({spd} steps/day) -> expect 365 "
                             f"({c.out_dir_for('dx')}/cerra_dm_{c.var_max}_*)")
                    prods.append(Prod("dx", "daymax", 365))
                if c.daymin:
                    self.log(f"   daymin: daily minimum ({spd} steps/day) -> expect 365 "
                             f"({c.out_dir_for('dn')}/cerra_dm_{c.var_min}_*)")
                    prods.append(Prod("dn", "daymin", 365))
        if c.interval_h:
            if spd == 0 or (c.interval_h * spd) % 24 != 0:
                self.issue(f"--interval {c.interval_h}h is not a whole number of timesteps at {spd} steps/day")
                return False
            nsteps = c.interval_h * spd // 24
            if e % nsteps:
                self.issue(f"{e} timesteps not divisible by {nsteps}")
            self.log(f"   {c.interval_h}-hourly = {nsteps} timestep(s) at {spd} steps/day -> expect {e // nsteps}")
            prods.append(Prod(f"{c.interval_h}h", f"timselmean,{nsteps}", e // nsteps))
        if c.subdaily:
            if spd == 1:      # already-daily input: cerra_sub_* would duplicate the dm files
                self.log(f"   subdaily: input is already daily ({nts_in} timesteps, 1 step/day) "
                         "-- the cerra_sub_* product would duplicate the daily means; skipped")
            else:
                self.log(f"   subdaily: expect {e} timesteps ({nts_in} in input, {spd} steps/day)")
                prods.append(Prod("sub", "copy", e))

        # output directories: dm / sub / n-hourly in $BASE/<VAR>, the
        # daymax/daymin products in their own $BASE/<VAR>max / $BASE/<VAR>min
        for p in prods:
            mk(self.c.out_dir_for(p.id))

        # skip whole year?
        if not c.force_data and all(self.done(f, p.expts) for p in prods if p.expts > 0
                                    for f in self.prod_files(p.id)) and all(p.expts > 0 for p in prods):
            self.log("SKIP: all outputs exist and are complete")
            for p in prods:
                for f in self.prod_files(p.id):
                    clean_axes(f, self.pre)
                    self.log(f"   {hsize(f)}  {f}")
            return True

        # step 0: derived variable / depth-average on the native grid
        if c.der_mode:
            if not self.step0(f1, f2, nts_in):
                return False
            step1_src, need_sort = self.der_in, False
        elif c.depth_avg:
            if not self.step0_depthavg(src, nts_in):
                return False
            step1_src, need_sort = self.der_in, None      # timestamps re-checked (and sorted) in step 1
        else:
            step1_src, need_sort = src, None

        # step 1: remap (+ del29feb, + sort only if needed) -> clean 0.05deg intermediate
        if not c.force_data and self.in005.exists() and ntime(self.in005) == e:
            self.log(f"   reusing intermediate: {self.in005}")
        else:
            rm(self.in005)
            if need_sort is None:
                need_sort = not is_sorted(step1_src)
                self.log(f"   input timestamps {'NOT sorted -> sorting once' if need_sort else 'already sorted'}")
            if c.proc_mode:
                # --from-01deg: the input is already a daily 0.1deg product ->
                # plain copy (+ sort / shift / rename), no remap, no del29feb
                args = (["-sorttimestamp"] if need_sort else []) + c.shift_args + ["copy"]
                if c.out_var_exp and not c.der_mode and not c.depth_avg:
                    old = first_name(step1_src)
                    if old and old != c.out_var:
                        args = [f"chname,{old},{c.out_var}", *args]
                        self.log(f"   renaming variable '{old}' -> '{c.out_var}' (--out-var)")
                if c.shift:
                    self.log(f"   shifting timestamps by {c.shift} (--shift-time)")
                self.log("step 1: processed 0.1deg input -> intermediate (copy, no remap)")
                ok = cdo("copy processed 0.1deg input", args, [step1_src], self.in005, self.pre)
                if not ok:
                    self.issue("step 1 failed (copy of processed 0.1deg input)")
                    return False
            else:
                # --step1-remapbil: native-grid method (bilinear); steps 3/4 keep c.remap
                args = [f"remap{c.remap_step1},{c.g005}", "-del29feb"] + (["-sorttimestamp"] if need_sort else []) + c.shift_args
                if c.shift:
                    self.log(f"   shifting timestamps by {c.shift} (--shift-time)")
                if c.out_var_exp and not c.der_mode and not c.depth_avg:
                    old = first_name(step1_src)
                    if old and old != c.out_var:
                        args = [f"chname,{old},{c.out_var}", *args]   # rename runs after remap
                        self.log(f"   renaming variable '{old}' -> '{c.out_var}' (--out-var)")
                    elif old is None and not dry():
                        self.issue(f"cannot read the variable name of {step1_src} -- rename to '{c.out_var}' skipped")
                self.log(f"step 1/4: remap{c.remap_step1} -> 0.05deg (grid {c.g005})")
                with heavy_slot(self.pre):        # --parallel-heavy gates the memory-heavy remap
                    ok = cdo("remap to 0.05deg", args, [step1_src], self.in005, self.pre)
                if not ok:
                    self.issue("step 1 failed (remap to 0.05deg)")
                    return False
        if not dry():
            self.log(f"   intermediate: {self.in005} ({hsize(self.in005)})")
        clean_axes(self.in005, self.pre)

        # step 1b: germany-only crops of the intermediate
        if c.ger_only:
            self.log(f"step 1b: crop intermediate (box {BOX} / margin {GMCROP})")
            for what, box, out in (("Germany box", BOX, self.inGER), ("Germany margin", GMCROP, self.inGM)):
                rm(out)
                if not cdo(f"crop intermediate to {what}", [f"sellonlatbox,{box}"], [self.in005], out, self.pre):
                    self.issue(f"step 1b failed ({what})")
                    return False
                clean_axes(out, self.pre)

        mfine = ["-ifthen", str((c.mask_ger if c.ger_only else c.mask005))] if c.land_only else []
        mgm = ["-ifthen", str(c.mask_gm)] if (c.land_only and c.ger_only) else []

        ok_all = True
        # step 2: temporal products on the base grid (0.05deg, or 0.1deg in --from-01deg mode)
        gsfx = "01deg" if c.proc_mode else "05deg"
        for p in prods:
            if c.ger_only:
                gsuf = "_ger_01deg" if c.proc_mode else "_ger"
                ok_all &= self.make(p.id, p.expts, gsuf, f"step 2: {p.id} Germany {gsfx}",
                                    [p.op, *mfine], [self.inGER])
            else:
                bsuf = "_01deg" if c.proc_mode else ""
                ok_all &= self.make(p.id, p.expts, bsuf, f"step 2: {p.id} {gsfx}",
                                    [p.op, *mfine], [self.in005])

        # step 3: coarse grids (optional 0.1deg + the usual 1deg/2deg)
        # (skipped in --from-01deg mode: the input already IS the 0.1deg product)
        if c.proc_mode:
            self.log("   step 3 skipped: --from-01deg input is already on the 0.1deg grid")
        elif c.coarse_grids():
            for p in prods:
                if c.ger_only:
                    ok_all &= self.coarse_ger_only(p, mgm)
                else:
                    src_w = self.ensure_work(p.id, "", p.expts)
                    if not src_w:
                        self.issue(f"step 3 needs the {p.id} 0.05deg product")
                        ok_all = False
                        continue
                    for suf, g in c.coarse_grids():
                        ok_all &= self.make(p.id, p.expts, suf, f"step 3: {p.id}{suf}",
                                            [f"remap{c.remap},{g}"], [src_w])

        # step 4: Germany crops (non germany-only)
        if not c.ger_only:
            base0 = "_01deg" if c.proc_mode else ""
            for p in prods:
                pairs = [("_ger_01deg" if c.proc_mode else "_ger", base0)] + (
                    [] if c.proc_mode else [(f"_ger{suf}", suf) for suf, _ in c.coarse_grids()])
                for suf, base in pairs:
                    if self.prod_done(p.id, suf, p.expts):
                        continue
                    s = self.ensure_work(p.id, base, p.expts)
                    if not s:
                        self.issue(f"step 4 needs the {p.id}{base or ' 0.05deg'} product")
                        ok_all = False
                        continue
                    ok_all &= self.make(p.id, p.expts, suf, f"step 4: {p.id}{suf}",
                                        [f"sellonlatbox,{BOX}"], [s])

        if dry():
            self.log(f"DRY: {_DRY_N[0] - n_dry0} cdo command(s) planned for this year "
                     f"(final check, cleanup and axis cleanup are skipped)")
            return ok_all

        # final check
        bad = not ok_all
        self.log("final check:")
        for p in prods:
            for f in self.prod_files(p.id):
                n = ntime(f) if f.exists() else None
                if n != p.expts:
                    self.issue(f"{f.name}: {n or 0} timesteps or missing (expected {p.expts})")
                    bad = True
                else:
                    clean_axes(f, self.pre)
                    self.log(f"   {hsize(f)}  {p.expts} timesteps  {f}")
        if not bad:
            if not c.keep_tmp:
                rmv = [self.in005, self.inGER, self.inGM, self.der_in]
                if staged:
                    rmv.append(staged)
                for f in rmv:
                    rm(f)
            if c.der_mode == "uv":
                for p in prods:
                    for suf in ("", "_1deg", "_2deg", "_ger", "_ger_1deg", "_ger_2deg"):
                        rm(self.work_path(p.id, suf))
            self.log(f"================= year ok in {fmt_elapsed(time.time() - t0)} =================")
        else:
            self.log(f"year finished WITH PROBLEMS in {fmt_elapsed(time.time() - t0)}; "
                     f"intermediate kept: {self.in005}")
        return not bad

    # ---- step 0
    def step0(self, f1: Path, f2: Path, nts_in: int) -> bool:
        c, y = self.c, self.year
        if not c.force_data and self.der_in.exists() and ntime(self.der_in) == nts_in:
            self.log(f"   reusing derived intermediate: {self.der_in}")
            return True
        rm(self.der_in)
        self.log(f"step 0: {c.var} from {c.rv1} + {c.rv2} ({c.der_mode} conversion)")
        n1, n2 = ("spd", "dir") if c.der_mode == "uv" else ("rh", "tk")
        q = (lambda a: None) if dry() else cdo_float
        if dry():
            self.log("   DRY: value-range checks skipped (temperature unit assumed Kelvin)")
        sides, tmps = [], []
        for src, new, rv in ((f1, n1, c.rv1), (f2, n2, c.rv2)):
            old = first_name(src)
            if not old:
                self.issue(f"cannot read variable name of {src}")
                return False
            out = c.tmp_dir / f"cerra_{rv}_{y}_{new}_side.nc"
            args = [f"chname,{old},{new}"] + ([] if is_sorted(src) else ["-sorttimestamp"]) + c.shift_args
            if not cdo(f"prepare {rv} ({old} -> {new})", args, [src], out, self.pre):
                self.issue(f"step 0 failed (prepare {rv})")
                return False
            sides.append(out); tmps.append(out)
        s1, s2 = sides

        if c.der_mode == "uv":
            lo = q(["output", "-timmin", "-fldmin", s2])
            hi = q(["output", "-timmax", "-fldmax", s2])
            if lo is not None and hi is not None:
                self.log(f"   direction range: [{lo}, {hi}] deg")
                if lo < -0.001 or hi > 360.001:
                    self.issue(f"direction range [{lo}, {hi}] outside [0,360] -- degrees, not radians?")
            k = "0.0174532925199433"
            expr = f"u=-spd*sin(dir*{k});v=-spd*cos(dir*{k})"
        elif c.der_mode == "vpd":
            hi_rh = q(["output", "-timmax", "-fldmax", s1])
            tlo = q(["output", "-timmin", "-fldmin", s2])
            thi = q(["output", "-timmax", "-fldmax", s2])
            tconv = "(tk-273.15)"                            # default: Kelvin
            if hi_rh is not None and tlo is not None and thi is not None:
                self.log(f"   humidity max: {hi_rh}, temperature range: [{tlo}, {thi}]")
                if tlo > 150:
                    pass
                elif thi < 60:
                    tconv = "tk"
                    self.log("   temperature looks like degC")
                else:
                    self.issue(f"temperature range [{tlo}, {thi}] does not identify K vs degC -- assuming Kelvin")
            rhp = "rh"
            if hi_rh is not None and hi_rh <= 1.5:
                rhp = "(rh*100)"
                self.log("   humidity looks like a fraction (max <= 1.5) -- scaled to percent")
            fac = {"kPa": "0.1*", "hPa": "", "Pa": "100*"}[c.vpd_unit]

            def e0(tv):      # saturation vapour pressure (hPa), Magnus
                tcv = tconv.replace("tk", tv)
                return f"6.1094*exp(17.625*{tcv}/(243.03+{tcv}))"

            def rhc(rv):     # RH in percent, clamped to [0, 100]
                return f"min(max({rhp.replace('rh', rv)},0),100)"

            if not c.vpd_daily:
                # per input timestep, BEFORE remap / daily averaging (VPD is nonlinear in T)
                expr = f"{c.var}={fac}{e0('tk')}*(1-{rhc('rh')}/100)"
                self.log(f"   VPD = es(T)*(1-RH/100) per step, output in {c.vpd_unit}")
            else:
                # FAO-56 daily: es = [e(Tmax)+e(Tmin)]/2 from the daily extremes below
                es = f"(({e0('tmax')})+({e0('tmin')}))/2"
                if c.vpd_rh == "minmax":     # FAO-56 eq. 17
                    ea = (f"(({e0('tmin')})*{rhc('rhmax')}/100"
                          f"+({e0('tmax')})*{rhc('rhmin')}/100)/2")
                    how = "ea = [e(Tmin)*RHmax + e(Tmax)*RHmin]/200 (FAO-56 eq. 17)"
                else:                        # FAO-56 eq. 19
                    ea = f"{rhc('rh')}/100*{es}"
                    how = "ea = RHmean/100 * es (FAO-56 eq. 19)"
                expr = f"{c.var}={fac}max({es}-({ea}),0)"
                self.log(f"   VPD = es - ea, es = [e(Tmax)+e(Tmin)]/2, {how}; output in {c.vpd_unit}")
        else:
            hi_rh = q(["output", "-timmax", "-fldmax", s1])
            tlo = q(["output", "-timmin", "-fldmin", s2])
            thi = q(["output", "-timmax", "-fldmax", s2])
            tconv, tout = "(tk-273.15)", "273.15+"            # default: Kelvin
            if hi_rh is not None and tlo is not None and thi is not None:
                self.log(f"   humidity max: {hi_rh}, temperature range: [{tlo}, {thi}]")
                if hi_rh > 105:
                    self.issue(f"humidity max {hi_rh} > 105 -- percent (not a fraction)?")
                if tlo > 150:
                    pass
                elif thi < 60:
                    tconv, tout = "tk", ""
                    self.log("   temperature looks like degC -- dew point written in degC")
                else:
                    self.issue(f"temperature range [{tlo}, {thi}] does not identify K vs degC -- assuming Kelvin")
            g = f"ln(max(rh,0.01)/100)+17.625*{tconv}/(243.03+{tconv})"
            expr = f"{c.var}={tout}243.03*({g})/(17.625-({g}))"

        merged = c.tmp_dir / f"cerra_{c.var}_{y}_merged_side.nc"
        tmps.append(merged)
        if c.vpd_daily:
            # daily Tmax/Tmin (+ RHmax/RHmin or RHmean) from the input sides, still on
            # the input grid; with daily (--from-01deg) input the daymax/daymin are identity
            rh_ops = (["-chname,rh,rhmax", "-daymax", s1, "-chname,rh,rhmin", "-daymin", s1]
                      if c.vpd_rh == "minmax" else ["-daymean", s1])
            margs = ["merge", "-chname,tk,tmax", "-daymax", s2,
                     "-chname,tk,tmin", "-daymin", s2, *rh_ops]
            mins = []
            mwhat = f"daily Tmax/Tmin + RH{'max/min' if c.vpd_rh == 'minmax' else 'mean'}"
        else:
            margs, mins, mwhat = ["merge"], [s1, s2], "merge inputs"
        expr_args = ([f"setattribute,{c.var}@units={c.vpd_unit}", f"-expr,{expr}"]
                     if c.der_mode == "vpd" else [f"expr,{expr}"])
        ok = (cdo(mwhat, margs, mins, merged, self.pre)
              and cdo(f"{c.der_mode} conversion (expr)", expr_args, [merged], self.der_in, self.pre))
        for t in tmps:
            rm(t)
        if not ok:
            self.issue(f"step 0 failed ({c.der_mode})")
            return False
        clean_axes(self.der_in, self.pre)
        self.log(f"   derived intermediate: {self.der_in} ({hsize(self.der_in)})")
        return True

    # ---- step 0 for --depth-average (soil layers -> single variable)
    def step0_depthavg(self, src: Path, nts_in: int) -> bool:
        """Weighted depth mean on the native grid (e.g. volumetric
        soil moisture swvl1-4 / 8-layer CERRA soils -> one column value),
        BEFORE any remap or temporal averaging. Raw layer values must never be interpolated or
        averaged first (unlike wind direction this is linear, but remapping
        per-layer and averaging after would weight cells, not layers)."""
        c, y = self.c, self.year
        davg = self.der_in
        if not c.force_data and davg.exists() and ntime(davg) == nts_in:
            self.log(f"   reusing depth-averaged intermediate: {davg}")
            return True
        rm(davg)
        self.log(f"step 0: depth-average soil layers -> '{c.out_var}' "
                 f"(native grid, weighted layer mean)")
        names = cdo_query(["showname", src]).split()
        if not names:
            self.issue(f"cannot read the variable names of {src}")
            return False

        # input style: per-layer variables (swvl1..swvl4, one name per layer)
        # or one variable carrying a depth axis
        m = [re.match(r"^(.*?)(\d+)$", n) for n in names]
        multi = len(names) > 1 and all(m) and len({x.group(1) for x in m}) == 1
        if multi:
            layers = sorted(names, key=lambda n: int(re.search(r"(\d+)$", n).group(1)))
            nlev = len(layers)
            self.log(f"   per-layer variables: {' '.join(layers)}")
        else:
            layers = None
            nlev = nlevel(src) or 0
            if nlev < 1:
                self.issue(f"cannot read the level count of {src} -- no depth axis found")
                return False
            self.log(f"   depth-axis variable: {names[0]} ({nlev} layer(s))")
            if nlev == 1:
                self.log("   single layer -- values passed through unchanged (renamed only)")

        # weights: --depth-weights > standard soil weights (8 layers) > depth bounds > equal
        if c.dw:
            w = parse_weights(c.dw)
            if not w:
                self.issue(f"--depth-weights '{c.dw}' is not a comma-separated "
                           "list of positive numbers")
                return False
            if len(w) != nlev:
                self.issue(f"--depth-weights has {len(w)} entr{'y' if len(w) == 1 else 'ies'}, "
                           f"but the input has {nlev} layer(s)")
                return False
            wsrc = "explicit weights"
        else:
            if nlev == len(STANDARD_SOIL_WEIGHTS):
                w = list(STANDARD_SOIL_WEIGHTS)
                wsrc = "standard soil weights (8 layers, sum 1)"
            else:
                w = [] if multi else read_depth_bounds(src, nlev)
                if w:
                    wsrc = "layer thickness from the depth bounds in the file"
                else:
                    w = [1.0] * nlev
                    wsrc = "equal weights (no standard match, no depth bounds)"
                    if nlev > 1:
                        self.issue("no standard weight match and no depth bounds -- "
                                   "using EQUAL weights for the layer mean")
        self.log(f"   {nlev} layer(s), weights [{', '.join(f'{x:g}' for x in w)}] ({wsrc})")

        tmps: list[Path] = []
        ok = True
        expr_src = src
        terms = None
        if nlev == 1 and not multi:
            ok = cdo(f"rename '{names[0]}' to '{c.out_var}'",
                     [f"chname,{names[0]},{c.out_var}", *c.shift_args], [src], davg, self.pre)
        elif multi:
            # per-layer variables in one file: expr can reference them directly
            terms = [f"{wi:g}*{ln}" for wi, ln in zip(w, layers)]
        else:
            # one depth-axis variable: extract layer by layer, then flatten
            old = names[0]
            sides = []
            for i in range(nlev):
                s = c.tmp_dir / f"cerra_{c.var}_{y}_layer{i+1}.nc"
                ok &= cdo(f"extract soil layer {i+1}/{nlev}",
                          [f"chname,{old},layer{i+1}", f"-sellevidx,{i+1}", *c.shift_args],
                          [src], s, self.pre)
                sides.append(s)
            tmps += sides
            merged = c.tmp_dir / f"cerra_{c.var}_{y}_layers_merged.nc"
            tmps.append(merged)
            ok = ok and cdo("merge soil layers", ["merge"], sides, merged, self.pre)
            terms = [f"{wi:g}*layer{i+1}" for i, wi in enumerate(w)]
            expr_src = merged
        if not ok:
            for t in tmps:
                rm(t)
            self.issue("step 0 failed (depth-average)")
            return False
        if terms is not None:
            expr = f"{c.out_var}=({'+'.join(terms)})/{sum(w):g}"
            sh = [] if expr_src != src else c.shift_args   # side files were already shifted
            if not cdo("depth-average (expr)", [f"expr,{expr}", *sh], [expr_src], davg, self.pre):
                for t in tmps:
                    rm(t)
                self.issue("step 0 failed (depth-average expr)")
                return False
        for t in tmps:
            rm(t)
        clean_axes(davg, self.pre)
        self.log(f"   depth-averaged intermediate: {davg} ({hsize(davg)})")
        if not dry() and re.search(r"swvl|moisture|rzwc", f"{c.var} {c.out_var}", re.I):
            hi = cdo_float(["output", "-timmax", "-fldmax", davg])
            if hi is not None and hi > 1.5:
                self.issue(f"{c.out_var} max {hi:.3g} -- volumetric soil moisture should be a "
                           "fraction (~0-0.7 m3/m3); is the input in percent?")
        return True

    # ---- coarse grids in --germany-only mode
    def coarse_ger_only(self, p: Prod, mgm: list) -> bool:
        c, y = self.c, self.year
        coarse = c.coarse_grids()
        sufs = [f"_ger{suf}" for suf, _ in coarse]
        if sufs and all(self.prod_done(p.id, s, p.expts) for s in sufs):
            self.log(f"   step 3: {p.id} ger coarse products exist and complete -- skipped")
            return True
        base = f"cerra_{p.id}_{c.var}_{y}_{c.tag}"
        gm = c.tmp_dir / f"{base}_gm.nc"
        fulls = [c.tmp_dir / f"{base}{suf}_full.nc" for suf, _ in coarse]
        tmps = [gm, *fulls]
        for t in tmps:
            rm(t)
        ok = cdo(f"{p.id} margin product on 0.05deg", [p.op, *mgm], [self.inGM], gm, self.pre)
        for (suf, g), full in zip(coarse, fulls):
            if not (cdo(f"{p.id} remap to {suf}", [f"remap{c.remap},{g}"], [gm], full, self.pre)
                    and cdo(f"{p.id} Germany crop ({suf})", [f"sellonlatbox,{BOX}"], [full],
                            self.work_path(p.id, f"_ger{suf}"), self.pre)
                    and self.finalize(p.id, f"_ger{suf}")):
                ok = False
        for t in tmps:
            rm(t)
        if not ok:
            self.issue(f"step 3 failed ({p.id} germany-only coarse)")
        return ok


def process_year(cfg: Cfg, year: int) -> tuple[int, bool]:
    try:
        return year, YearJob(cfg, year).run()
    except Exception as exc:                      # keep other years running
        issue(f"[{year}] unhandled exception: {exc!r}")
        return year, False


# -------------------------------------------------------------------- main
def parse_args() -> tuple[Cfg, int]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("positional", nargs="*", help="VAR [VAR_IN] <years>")
    ap.add_argument("--subdaily", action="store_true")
    ap.add_argument("--daymax", action="store_true",
                    help="ALSO write daily maximum values (cdo daymax), e.g. for "
                         "precipitation; same grids/crops as the daily means. Output "
                         "files use the cerra_dm_ prefix and the variable label with "
                         "a trailing 'm' stripped plus 'max' appended, and go to their "
                         "own directory: t2m -> $BASE/t2max/cerra_dm_t2max_*, tp -> "
                         "$BASE/tpmax/cerra_dm_tpmax_* (the field name inside the "
                         "files is unchanged). Skipped with a log note if the input "
                         "is already daily (the dx product would just duplicate the "
                         "daily means)")
    ap.add_argument("--daymin", action="store_true",
                    help="ALSO write daily minimum values (cdo daymin), e.g. for "
                         "temperature; same grids/crops, naming rule and directory "
                         "('min' appended: t2m -> $BASE/t2min/cerra_dm_t2min_*) and "
                         "skip rules as --daymax")
    ap.add_argument("--germany-only", action="store_true")
    ap.add_argument("--uv-from", metavar="SPD,DIR")
    ap.add_argument("--dewpoint-from", metavar="RH,T")
    ap.add_argument("--vpd-from", metavar="RH,T",
                    help="vapour pressure deficit from RH + temperature (output var = VAR): "
                         "VPD = es(T)*(1-RH/100), Magnus es; computed per timestep on the "
                         "input grid BEFORE remap and daily averaging (VPD is nonlinear "
                         "in T). With --from-01deg the RH/T inputs are the processed 0.1deg "
                         "daily files")
    ap.add_argument("--vpd-unit", default="kPa", choices=("kPa", "hPa", "Pa"),
                    help="unit of the --vpd-from output, written to the units attribute (default kPa)")
    ap.add_argument("--vpd-method", default="subdaily", choices=("subdaily", "tminmax"),
                    help="subdaily (default): VPD per input timestep, then averaged. "
                         "tminmax: FAO-56 daily VPD from daily Tmax/Tmin of the input "
                         "temperature (daily products only); works with --from-01deg, where "
                         "the processed daily RH/T on 0.1deg are the input")
    ap.add_argument("--vpd-rh", default="minmax", choices=("minmax", "mean"),
                    help="actual vapour pressure for --vpd-method tminmax: minmax (default, "
                         "FAO-56 eq. 17 with RHmax/RHmin) or mean (eq. 19, RHmean*es)")
    ap.add_argument("--depth-average", action="store_true",
                    help="soil variables: average the depth layers (e.g. volumetric soil "
                         "moisture swvl1-4) into a single variable on the native grid, "
                         "thickness-weighted, BEFORE any remap or temporal averaging")
    ap.add_argument("--depth-weights", metavar="W1,W2,...",
                    help="explicit layer weights for --depth-average; default: the standard "
                         "soil weights 0.01,0.03,0.06,0.1,0.2,0.2,0.2,0.2 (8 layers), else "
                         "the depth bounds in the file, else equal weights")
    ap.add_argument("--zip", type=int, default=4, metavar="N",
                    help="deflate level for the netCDF4 output, 1-9 (default 4); "
                         "0 = uncompressed output (no -z flag at all)")
    ap.add_argument("--out-var", metavar="NAME",
                    help="name of the variable written by --depth-average, or the rename "
                         "applied to the input field in direct mode (default: VAR; "
                         "e.g. --out-var rzwc for root-zone water content)")
    ap.add_argument("--shift-time", dest="shift_time", default="", metavar="SHIFT",
                    help="shift the native input timestamps, e.g. --shift-time 1hour "
                         "shifts back one hour (undoes the +1h valid-time offset of "
                         "CERRA/CDS GRIB deliveries, matching the soil-moisture "
                         "preprocessing). An explicit sign needs '=': "
                         "--shift-time=-1hour")
    ap.add_argument("--split-from", dest="split_from", default="", metavar="PATTERN",
                    help="if the per-year input file is missing, extract YEAR from multi-year "
                         "chunk files instead: comma-separated PATTERN(s), may contain {year}, "
                         "tried for YEAR, YEAR-1, YEAR+1 until one yields a complete year, "
                         "e.g. /work/.../tmp_files/tmp_{year}_zmean.nc. A located input whose "
                         "content does not match the year is treated as a chunk the same way "
                         "(the right year is selected from it automatically)")
    ap.add_argument("--split-shift", dest="split_shift", default="", metavar="SHIFT",
                    help="cdo -shifttime applied to the chunks BEFORE -selyear (same syntax as "
                         "--shift-time), e.g. --split-shift 1hour undoes the +1h CDS GRIB "
                         "valid-time offset while cutting clean years")
    ap.add_argument("--from-01deg", type=Path, default=None, metavar="DIR",
                    help="use ALREADY-PROCESSED daily files on the 0.1deg grid as input "
                         "(pattern --from-01deg-pattern in DIR, default "
                         "cerra_dm_{name}_{year}_{tag}_01deg.nc) instead of the native "
                         "subdaily downloads -- e.g. processed tmin/tmax/dewpoint to derive "
                         "VPD from them. Step 1 becomes a plain copy (no remap), products "
                         "are written on the 0.1deg grid (_01deg, _ger_01deg) and the "
                         "coarse-grid step is skipped")
    ap.add_argument("--from-01deg-pattern", default="cerra_dm_{name}_{year}_{tag}_01deg.nc",
                    metavar="PATTERN",
                    help="file name pattern for --from-01deg; tokens {name} {year} {tag} "
                         "(default: cerra_dm_{name}_{year}_{tag}_01deg.nc)")
    ap.add_argument("--interval", type=int, default=0, metavar="HOURS",
                    help="n-hourly means; HOURS must divide 24")
    ap.add_argument("--var-in")
    ap.add_argument("--land-only", action="store_true")
    ap.add_argument("--mask-only", action="store_true")
    ap.add_argument("--lsm", type=Path)
    ap.add_argument("--lsm-var", default="")
    ap.add_argument("--lsm-threshold", type=float, default=0.5)
    ap.add_argument("--orog", type=Path, metavar="FILE",
                    help="orography file for --orog-max mountain masking (e.g. the "
                         "CERRA/CDS 'orography' download); default CERRA_OROG_FILE "
                         "or $BASE/download/cerra_subdaily_orography_2005_temporary.nc")
    ap.add_argument("--orog-var", default="", metavar="<name|code>",
                    help="variable in the orography file: name, GRIB code (digits), "
                         "or empty = first variable")
    ap.add_argument("--orog-max", type=float, default=None, metavar="M",
                    help="CREATE a mask that also masks out mountainous regions "
                         "(cells with an elevation above M meters), as FILES for "
                         "masking external data; it is NEVER applied to the "
                         "pipeline's own products (--land-only keeps using the pure "
                         "land mask), and product names are unchanged. With "
                         "--land-only / --mask-only the land-sea criterion is "
                         "ANDed in (land AND orog <= M); without it the orography "
                         "mask is standalone. Mask files: mask_landorog_... or "
                         "mask_orog_..., plus _ger/coarse variants and the "
                         "per-variable copy cerra_mask_<VAR>_..._orogmax<M>.nc")
    ap.add_argument("--remapbil", action="store_true")
    ap.add_argument("--remapcon", action="store_true")
    ap.add_argument("--step1-remapbil", action="store_true",
                    help="use remapbil ONLY for step 1 (native -> 0.05deg); the land mask "
                         "and the coarse-grid remaps (steps 3/4) keep the global remapcon "
                         "setting. For inputs on projected/curvilinear grids without cell "
                         "corners (remapcon Abort: 'Source grid cell corner coordinates "
                         "missing!'). Product and mask names carry the tag "
                         "remapcon_s1bil so mixed runs never collide with pure-remapcon "
                         "files. No-op together with --remapbil (global bilinear wins).")
    ap.add_argument("--no-lowres", action="store_true")
    ap.add_argument("--01deg", dest="with01", action="store_true",
                    help="ALSO write products on a 0.1deg grid (cerra_*_01deg / "
                         "..._ger_01deg variants); requires europe_01deg.txt in "
                         "CERRA_GRID_DIR. Independent of --no-lowres.")
    ap.add_argument("-f", "--force", action="store_true")
    ap.add_argument("--force-mask", action="store_true")
    ap.add_argument("--force-data", action="store_true")
    ap.add_argument("--keep-intermediate", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cdo commands each year would run; execute and write nothing")
    ap.add_argument("--max-parallel", type=int,
                    default=int(os.environ.get("CERRA_MAX_PARALLEL", 8)))
    ap.add_argument("--parallel-heavy", type=int, default=0, metavar="N",
                    help="at most N concurrent step-1 FULL-GRID remaps -- the "
                         "memory-heavy operation -- independent of --max-parallel; "
                         "0 = unlimited (default). e.g. --max-parallel 4 "
                         "--parallel-heavy 2: cheap steps 2-4 run 4-way, the big "
                         "remaps only 2 at a time (prevents OOM-killer failures)")
    a = ap.parse_args()

    if a.dry_run:
        os.environ["CERRA_DRY_RUN"] = "1"      # read via dry(); survives process spawn

    names, years = [], []
    for tok in a.positional:
        (years.extend(expand_years(tok)) if re.match(r"\d{4}", tok) else names.append(tok))
    if len(names) > 2:
        die(f"unexpected argument '{names[2]}'")
    var = names[0] if names else ""
    var_in = a.var_in or (names[1] if len(names) > 1 else var)
    if a.mask_only:
        if var: log(f"--mask-only: variable '{var}' is only used for the per-variable mask")
        if years: log(f"WARN: --mask-only: ignoring years: {years}")
    else:
        if not var: die("no variable given")
        if not years: die("no years given")
    for v in (var, var_in):
        if "," in v:
            die(f"'{v}' is not a single variable name -- pairs belong in --uv-from / --dewpoint-from")
    if a.interval:
        if a.interval < 2 or a.interval > 24 or 24 % a.interval:
            die(f"invalid --interval {a.interval} (hours; must be >= 2 and divide 24)")
    if not 0 <= a.zip <= 9:
        die(f"invalid --zip {a.zip} (0 = uncompressed, 1-9 = deflate level)")
    if a.parallel_heavy < 0:
        die(f"invalid --parallel-heavy {a.parallel_heavy} (>= 1, or 0 = unlimited)")
    if a.orog_max is not None and a.orog_max < 0:
        die(f"invalid --orog-max {a.orog_max} (elevation threshold in meters, >= 0)")
    if a.orog and a.orog_max is None:
        log(f"WARN: --orog '{a.orog}' given without --orog-max -- ignored (no orography masking)")
    if a.orog_var and a.orog_max is None:
        log("WARN: --orog-var without --orog-max -- ignored")
    os.environ["CERRA_ZIP"] = f"zip_{a.zip}" if a.zip else ""   # read via zip_lvl(); survives process spawn
    if sum(bool(x) for x in (a.uv_from, a.dewpoint_from, a.vpd_from)) > 1:
        die("--uv-from, --dewpoint-from and --vpd-from are mutually exclusive")
    if a.depth_average and (a.uv_from or a.dewpoint_from or a.vpd_from):
        die("--depth-average cannot be combined with --uv-from / --dewpoint-from / --vpd-from")
    if (a.vpd_unit != "kPa" or a.vpd_method != "subdaily") and not a.vpd_from:
        log("WARN: --vpd-unit / --vpd-method without --vpd-from -- ignored")
    if a.vpd_rh != "minmax" and not (a.vpd_from and a.vpd_method == "tminmax"):
        log("WARN: --vpd-rh only applies to --vpd-from with --vpd-method tminmax -- ignored")
    if a.vpd_from and a.vpd_method == "tminmax":
        if a.interval and not a.from_01deg:
            die("--vpd-method tminmax produces daily VPD -- --interval is not possible")
        if a.subdaily:
            log("WARN: --vpd-method tminmax produces daily VPD -- --subdaily will be skipped")
    if a.depth_weights and not a.depth_average:
        log("WARN: --depth-weights without --depth-average -- ignored")
    if a.shift_time and a.shift_time[0] not in "+-":
        a.shift_time = f"-{a.shift_time}"       # bare '1hour' = back one hour
    if a.split_shift and a.split_shift[0] not in "+-":
        a.split_shift = f"-{a.split_shift}"     # same convention as --shift-time
    remap = "bil" if a.remapbil and not a.remapcon else "con"
    if a.step1_remapbil and remap == "bil":
        log("WARN: --step1-remapbil together with global --remapbil -- no-op "
            "(everything is bilinear already)")
    mode, spec = (("uv", a.uv_from) if a.uv_from else ("dp", a.dewpoint_from) if a.dewpoint_from
                  else ("vpd", a.vpd_from) if a.vpd_from else ("", ""))
    mode_opt = {"uv": "--uv-from", "dp": "--dewpoint-from", "vpd": "--vpd-from"}.get(mode, "")
    rv1 = rv2 = ""
    if mode:
        parts = spec.split(",")
        if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
            die(f"{mode_opt} expects two different comma-separated names")
        rv1, rv2 = parts
    if a.out_var and mode and not a.depth_average:
        log(f"WARN: --out-var with {mode_opt} -- ignored ('{a.out_var}')")
    if a.split_shift and not a.split_from:
        log("WARN: --split-shift without --split-from -- ignored")
    if a.split_shift and a.shift_time:
        log(f"WARN: --split-shift '{a.split_shift}' at staging AND --shift-time '{a.shift_time}' in step 1 "
            "-- timestamps are shifted TWICE; usually you want only one of them")
    if a.split_from and mode:
        die("--split-from is only supported in direct / depth-average modes")
    if a.from_01deg:
        if a.split_from:
            die("--from-01deg cannot be combined with --split-from (processed files are per-year already)")
        if getattr(a, "static", False):
            die("--from-01deg cannot be combined with --static")
        if a.interval:
            die("--from-01deg input is daily -- --interval is not possible")
        if not a.from_01deg.is_dir() and not dry():
            die(f"--from-01deg: {a.from_01deg} is not a directory")

    base = Path(os.environ.get("CERRA_BASE", "/work/uo1075/u244085/cerra_data"))
    lsm = a.lsm or Path(os.environ.get("CERRA_LSM_FILE",
                        base / "download/cerra_subdaily_land_sea_mask_2005_temporary.nc"))
    orog = a.orog or Path(os.environ.get("CERRA_OROG_FILE",
                         base / "download/cerra_subdaily_orography_2005_temporary.nc"))
    cfg = Cfg(
        var=var, var_in=var_in, years=tuple(years), base=base,
        in_dirs=(Path(os.environ.get("CERRA_IN_MAIN", base / "download")),
                 Path(os.environ.get("CERRA_IN_ALT", "/work/uo1075/u241308/reanalysis/cerra/download"))),
        grid_dir=Path(os.environ.get("CERRA_GRID_DIR", Path.cwd())),
        mask_dir=Path(os.environ.get("CERRA_MASK_DIR", base / "masks")),
        remap=remap, s1_bil=a.step1_remapbil,
        land_only=a.land_only, mask_only=a.mask_only, ger_only=a.germany_only,
        with01=a.with01,
        subdaily=a.subdaily, daymax=a.daymax, daymin=a.daymin, interval_h=a.interval, no_lowres=a.no_lowres,
        heavy_par=a.parallel_heavy,
        force_data=a.force or a.force_data, force_mask=a.force or a.force_mask,
        keep_tmp=a.keep_intermediate, der_mode=mode, rv1=rv1, rv2=rv2,
        vpd_unit=a.vpd_unit, vpd_method=a.vpd_method, vpd_rh=a.vpd_rh,
        depth_avg=a.depth_average, dw=(a.depth_weights or ""), out_var=(a.out_var or var),
        out_var_exp=bool(a.out_var), shift=(a.shift_time or ""),
        split_from=(a.split_from or ""), split_shift=(a.split_shift or ""),
        lsm_file=lsm, lsm_var=a.lsm_var, lsm_thr=a.lsm_threshold,
        orog_file=orog, orog_var=a.orog_var, orog_max=a.orog_max,
        proc_dir=a.from_01deg, proc_pattern=(a.from_01deg_pattern or ""))
    return cfg, max(1, a.max_parallel)


def main() -> int:
    cfg, max_par = parse_args()
    t0 = time.time()
    mk(cfg.out_dir)
    mk(cfg.tmp_dir)
    mk(cfg.mask_dir)

    log("=" * 70)
    if dry():
        log("DRY RUN: nothing is executed, written or deleted; inputs are only read")
    log("CERRA processing start")
    log(f"  variable : {cfg.var or '(mask-only run)'}  (input name: {cfg.var_in or '-'})")
    log(f"  years    : {list(cfg.years)} (up to {max_par} in parallel)")
    log(f"  options  : remap={cfg.remap} step1={cfg.remap_step1} land_only={cfg.land_only} "
         f"subdaily={cfg.subdaily} daymax={cfg.daymax} daymin={cfg.daymin} "
         f"interval_h={cfg.interval_h} ger_only={cfg.ger_only} derived={cfg.der_mode or 'none'} "
         f"{f'vpd={cfg.vpd_method}/{cfg.vpd_unit} ' if cfg.der_mode == 'vpd' else ''}"
         f"{f'vpd_rh={cfg.vpd_rh} ' if cfg.vpd_daily else ''}"
         f"depth_avg={cfg.depth_avg}{f' weights={cfg.dw}' if cfg.dw else ''}"
         f"{f' out_var={cfg.out_var}' if cfg.out_var != cfg.var else ''} "
         f"with01={cfg.with01} "
         f"from01deg={cfg.proc_dir or 'off'} "
         f"force_data={cfg.force_data} force_mask={cfg.force_mask} thr={cfg.lsm_thr} "
         f"orog={'off' if not cfg.orog_on else f'max{cfg.orog_max:g}m (mask files only)'} "
         f"zip={os.environ.get('CERRA_ZIP') or 'off'} "
         f"heavy={cfg.heavy_par or 'unlimited'} "
         f"shift={cfg.shift or 'none'} "
         f"split={'on' if cfg.split_from else 'off'}"
         f"{f' ({cfg.split_shift})' if cfg.split_from and cfg.split_shift else ''}")
    log(f"  output   : {cfg.out_dir}   masks: {cfg.mask_dir}   grids: {cfg.grid_dir}")
    log("=" * 70)

    grids = [cfg.g005] + ([] if cfg.mask_only else [g for _, g in cfg.coarse_grids()])
    for g in grids:
        if not g.exists():
            die(f"grid description not found: {g} (set CERRA_GRID_DIR)")
    if (cfg.land_only or cfg.mask_only) and not cfg.lsm_file.exists():
        die(f"land-sea mask not found: {cfg.lsm_file} (use --lsm / CERRA_LSM_FILE)")
    if cfg.orog_on and not cfg.orog_file.exists():
        die(f"orography file not found: {cfg.orog_file} (use --orog / CERRA_OROG_FILE)")
    if cfg.land_only or cfg.mask_only or cfg.orog_on:
        prepare_mask(cfg)

    if cfg.mask_only:
        if cfg.var:
            write_var_mask(cfg)
            if cfg.orog_on:
                write_var_mask(cfg, cfg.orog_mask005, cfg.remap_tag + cfg.orog_tag)
        log(f"mask-only run finished in {fmt_elapsed(time.time() - t0)}")
        return 0

    rc = 0
    if cfg.heavy_par and not dry():
        set_heavy_par(cfg.heavy_par)          # BEFORE the pool: fork'ed workers inherit it
    workers = 1 if dry() else min(max_par, len(cfg.years))      # sequential -> readable output
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_year, cfg, y) for y in cfg.years]
        for fut in as_completed(futs):
            y, ok = fut.result()
            log(f"[{y}] finished {'OK' if ok else 'WITH ERRORS (see ISSUE lines)'}")
            rc |= (not ok)

    if cfg.land_only and cfg.mask005.exists():
        write_var_mask(cfg)
    if cfg.orog_on and cfg.orog_mask005.exists():
        write_var_mask(cfg, cfg.orog_mask005, cfg.remap_tag + cfg.orog_tag)

    log("=" * 70)
    log(f"run summary for {cfg.var}: {len(cfg.years)} year(s), elapsed {fmt_elapsed(time.time() - t0)}")
    log("no issues" if rc == 0 else "PROBLEMS occurred -- grep the log for 'ISSUE:'")
    if dry():
        log("DRY RUN finished -- re-run without --dry-run to execute")
    log("=" * 70)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())