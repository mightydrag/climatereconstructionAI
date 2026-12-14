#!/usr/bin/env python3
"""
ERA5 (DKRZ /pool/data/ERA5, GRIB; monthly E5*_1D files, per-day 1H files)
-> daily means on 0.25deg (native regrid) and 2deg (+ Germany crops);
0.05deg and 1deg are skipped by default (--with-005 / --with-1deg).
Python port of pre_process_era5_indv_years.sh following the
architecture of process_cerra.py, so ERA5 and CERRA pipelines share the
same run, retry, logging and output scheme and stay directly comparable.
 
    process_era5.py VAR|CODE <years> [options]
 
    VAR|CODE  CDO/GRIB short name (2t, msl, t, ...) or DKRZ parameter code
              (167).  Resolved via the lookup table below; the code selects
              the pool folder $POOL/$SET/<sf|pl>/<an|fc>/1D/<code> and the monthly
              files E5?*_1D_<year>-<MM>_<code>.grb inside it (1H tree:
              per-day files *_1H_<year>-<MM>-<DD>_<code>.grb).
    <years>   2020 | 2020 2021 | 2020,2022-2024   (ranges may be reversed)
 
OPTIONS
  temporal products
    --stat mean|max|min|sum
                           daily statistic (default mean). max/min/sum need
                           subdaily data: the input auto-switches to the
                           hourly 1H tree (the 1D tree holds daily MEANS; a
                           year with only daily input is refused, ISSUE).
                           --interval / --subdaily aggregate with the same
                           statistic (timselmax, ...). Output channel (netCDF
                           variable + file/folder stem): <stem><stat>, e.g.
                           2t -> t2max / t2min, 2d -> d2max, msl -> mslmax;
                           mean keeps the plain name (2t). Forecast sources
                           mx2t/mn2t give channel t2max/t2min with file and
                           folder stem t2max_fc/t2min_fc (no clash with 2t).
                           Files: era5_day_<channel>_... (era5_dm_* for mean).
    --daily-only           write ONLY the daily product (era5_dm_* /
                           era5_day_*): overrides
                           --subdaily and --interval (also when a wrapper
                           passes them by default; env ERA5_DAILY_ONLY=1 does
                           the same). The input stays on the daily 1D tree
                           (no auto-switch to 1H). Composes with all grid /
                           crop / land-mask options.
    --subdaily             ALSO write outputs at subdaily resolution
                           (era5_sub_*), same grids/crops as the daily means.
                           Feb 29 is dropped, so files match the dm ones day
                           by day. The finest output resolution is 3 hours:
                           hourly input is aggregated to 3-hourly means
                           (timselmean), input already >= 3-hourly passes
                           through unchanged. Auto-switches the pool input
                           from the daily 1D tree to the hourly 1H tree when
                           one exists for the variable (explicit
                           ERA5_IN_MAIN / ERA5_IN_ALT are never overridden).
                           With no 1H tree found, the 1D input's subdaily
                           files simply duplicate the daily ones (NOTE).
    --interval HOURS       ALSO write aggregated n-hourly means (era5_<n>h_*).
                           HOURS must be >= 3 (minimum output resolution) and
                           divide 24 (3, 4, 6, 8, 12, 24); converted to real
                           timesteps from the input's steps/day (hourly input
                           + --interval 6 -> timselmean,6). REFUSED on daily
                           (1D) input: the files would be n-DAY means under
                           misleading names (ISSUE, the year counts as failed);
                           the input auto-switches to the hourly 1H tree when
                           one exists (see --subdaily).
  grids and crops
    The 0.25deg native product is always written; 0.05deg and 1deg are
    skipped by default (--with-005 / --with-1deg), only the 2deg coarse
    grid is produced.
    --regions R[,R...]     regional crops (default ger,ger16,ger32; same
                           boxes as the CERRA script):
                             ger   4-16E, 46-56N (original Germany box)
                             ger16 16x16 deg, cell edges 2-18E, 43-59N
                                   (0.25deg 64x64, 0.05deg 320x320,
                                   1deg 16x16, 2deg 8x8)
                             ger32 32x32 deg Central Europe, 6W-26E, 35-67N
                                   (0.25deg 128x128, 0.05deg 640x640,
                                   1deg 32x32, 2deg 16x16)
                           files carry _<R>: *_025deg_<R> / *_<R> /
                           *_<R>_1deg / *_<R>_2deg
    --germany-only         produce ONLY the regional crop products
                           (*_025deg_<R> / *_<R> / *_<R>_1deg / *_<R>_2deg).
                           The native-regrid steps still remap the FULL
                           Europe grid and crop afterwards, and the coarse
                           Germany grids are remapped from a box+3deg margin
                           to the FULL 1deg/2deg targets, so values and cell
                           alignment are identical to a full run. Composes
                           with --no-005 / --no-lowres.
    --with-005             ALSO produce the 0.05deg products (default: skipped;
                           the 2deg grid is then remapped directly from the
                           native 0.25deg product file)
    --with-1deg            ALSO produce the 1deg products (default: skipped,
                           only the 2deg coarse grid is written)
    --no-005               accepted for compatibility (0.05deg is skipped by
                           default); use --with-005 to enable it
    --no-lowres            skip the coarse products entirely (no 2deg either)
    --remapbil             bilinear interpolation for the coarse (1deg/2deg)
                           remaps instead of remapcon (default)
    --level <v>            select one pressure level (pl variables, e.g. 500)
  land mask
    --land-only            keep land cells only: the 0.25deg/0.05deg land
                           masks (remapped ERA5 lsm, binarized at
                           --lsm-threshold) are applied to the INTERMEDIATES
                           with -ifthen (mask is time-invariant, so masking
                           before the daymean equals masking the products);
                           coarser grids and crops inherit. Output names
                           carry _land.
    --lsm <file>           land-sea mask file (--lsm > ERA5_LSM_FILE > auto:
                           first code-172 GRIB in sf/an/IV, fallback 1D)
    --lsm-var <name|code>  variable in the mask file: name, GRIB code
                           (digits), or empty = first variable
    --lsm-threshold <t>    land-fraction threshold (default 0.5)
  optional SWI quantile mapping (rzwc only; needs python numpy + netCDF4)
    --swi-qm TEMPLATE      after all years are done, quantile-map the daily
                           rzwc products onto a reference soil wetness index
                           (e.g. CERRA-Land SWI processed on the SAME grids)
                           and write channel 'swi' to $BASE/swi/era5_dm_swi_*.
                           TEMPLATE = path of the reference files with the
                           placeholders {year}, {res} (025deg|005deg|1deg|
                           2deg), {ger} ('_<R>' in --germany-only runs, else
                           '') and {suffix} (the exact ERA5 product suffix:
                           _1deg, _ger_1deg, _025deg, _025deg_ger, '' ...).
                           Empirical QM per grid cell (101 quantiles, linear
                           between them, clamped outside the calibration
                           range); Germany crops of full runs are cut from
                           the mapped full grid (QM is per cell, so values are
                           identical).
    --swi-qm-cal YEARS     calibration years (default: the years of this run);
                           their rzwc products must exist (from this or an
                           earlier run) and their reference files too
    --swi-qm-res LIST      grids to map (default 1deg,2deg = the coarse
                           predictor grids; 025deg/005deg are memory-heavy; with the
                           default grid set only 025deg + 2deg are written)
    --swi-qm-by month|none separate quantiles per calendar month (default
                           month) or one distribution for the whole year
    --swi-ref-var NAME     variable in the reference files (default: the
                           first 3-D variable)
  output and housekeeping
    --allow-partial        process a year even if some months are missing in
                           ALL input dirs; outputs then cover the months that
                           exist (timestep counts are logged accordingly)
    --zip N                netCDF4 deflate level 1-9 (default 4);
                           0 = fully uncompressed output
    --keep-intermediate    keep the 0.25deg/0.05deg intermediates after the
                           year completes (for later reuse; removed by
                           default when the year succeeds)
    --dry-run              print every cdo command each year would run;
                           execute, write and delete nothing
    -f, --force            reprocess even if outputs exist
    --max-parallel N       years processed at the same time
                           (default ERA5_MAX_PARALLEL or 8)
    --parallel-heavy N     at most N concurrent native-regrid remaps (the
                           memory-heavy GRIB ingest), independent of
                           --max-parallel; 0 = unlimited. e.g.
                           --max-parallel 4 --parallel-heavy 2: cheap steps
                           run 4-way, the big remaps only 2 at a time.
 
  INPUT HANDLING (unchanged from the bash version)
    * the 1D pool stores ONE FILE PER MONTH, the 1H tree ONE FILE PER DAY;
      all files of a year are merged with cdo mergetime INSIDE the same cdo
      call that converts the native REDUCED GAUSSIAN grid (setgridtype,regular)
      and remaps it. The files go to -mergetime as a bracketed group
      "[ files... ]" (CDO >= 2.1 needs explicit subgroups for variable-input
      operators). This ingest chain is deliberately kept MINIMAL: no other
      operator ever shares the call -- CDO 2.2.2 has a resource-handle bug
      family (reshGetElem / grid_to_pointer, "list element not found") that
      fires on long chains combining -ifthen, -remap and -setgridtype with a
      GRIB mergetime group. All other operators (daymean, sellonlatbox, land
      mask, coarse remaps) run in SEPARATE short calls on the regular lonlat
      intermediates / products, which are safe to reread. The two native-regrid
      steps each re-read the GRIB files (seconds per year). NO netCDF of the
      setgridtype-converted NATIVE (Gaussian) grid is ever written.
    * ERA5 lags ~3 months behind real time: months missing from
      /pool/data/ERA5/E5 are automatically taken from the provisional ERA5T
      tree /pool/data/ERA5/ET (6-7 day delay, data may still be revised).
      The E5->ET fallback only applies BETWEEN TREES OF THE SAME temporal
      resolution (a daily 1D month is never mixed into an hourly year and
      vice versa); non-matching months count as missing instead.
    * "1D" files are ALREADY daily means, so `daymean` is a no-op safeguard;
      the 1D tree is used whenever it suffices (--stat mean, no subdaily
      products) and the 1H tree only when it is needed or 1D is missing.
    * -del29feb keeps every year at 365 timesteps, as in the CERRA script.
 
  environment overrides
    ERA5_POOL, ERA5_SET (E5 | ET), ERA5_TYPE (an | fc, default by code),
    ERA5_TP_1D (mean | sum, see precipitation), ERA5_DAILY_ONLY=1, ERA5_BASE, ERA5_IN_MAIN, ERA5_IN_ALT
    (defaults to the OTHER of E5/ET), ERA5_GRID_DIR (dir with
    europe_005deg.txt / _1deg.txt / _2deg.txt; the 0.25deg Europe grid
    description europe_025deg.txt is auto-generated if absent),
    ERA5_LSM_FILE, ERA5_NATIVE_REMAP (remap method of the native-regrid
    steps and the land mask, default bil; after the setgridtype,regular
    conversion the source is a regular 2D Gaussian grid, so any method
    works), ERA5_MAX_PARALLEL, ERA5_CDO_MODULE (pin the CDO module build,
    tried first by the sbatch wrapper).
 
  variable lookup (DKRZ parameter folder <-> CDO/GRIB short name)
    pl: 060 pv, 075 crwc, 076 cswc, 129 z, 130 t, 131 u, 132 v, 133 q,
        135 w, 138 vo, 155 d, 157 r, 203 o3, 246 clwc, 247 ciwc, 248 cc
    sf an: 039-042 swvl1-4, 134 sp, 141 sd, 151 msl, 165 10u, 166 10v,
        167 2t, 168 2d, 172 lsm
    sf fc: 034 sst, 044 es, 045 smlt, 049 10fg, 050 lspf, 057 uvb, 059 cape,
        066 lai_lv, 067 lai_hv, 078 tclw, 079 tciw, 137 tcwv, 142 lsp,
        143 cp, 144 sf, 145 bld, 146 sshf, 147 slhf, 159 blh, 164 tcc,
        169 ssrd, 175 strd, 176 ssr, 177 str, 178 tsr, 179 ttr, 180 ewss,
        181 nsss, 182 e, 195 lgws, 196 mgws, 197 gwd, 201 mx2t, 202 mn2t,
        205 ro, 208 tsrc, 209 ttrc, 210 ssrc, 211 strc, 212 tisr, 228 tp,
        239 csf, 240 lsf, 243 fal, 244 fsr, 245 flsr, 259 zust, 277 fdir,
        278 cdir, 279 cbh, 285 i10fg, 345 tcrw, 346 tcsw, 385 ssrdc,
        386 strdc, 474 crr, 475 lsrr, 476 csfr, 477 lssfr, 507 pev
        (read from .../sf/fc/<1D|1H>/)
    derived: rzwc = root-zone (0-1 m) volumetric soil water [m3 m-3]
        = 0.07 swvl1 + 0.21 swvl2 + 0.72 swvl3 (layer thicknesses 7/21/72 cm);
        each layer is remapped from GRIB on its own, then ONE short
        add/mulc call combines the regular-grid intermediates. x 1000 = mm.
        Use with --land-only (soil water is undefined over sea).
    Other codes: pass the number; a folder found only in the other (an/fc)
    tree is picked up automatically, ERA5_TYPE=an|fc forces one.
 
  surface solar radiation downwards (ssrd, 169; also strd 175, ssr 176, str 177)
    --stat mean (default): daily MEAN flux in W m-2 over the 00-00 UTC day (MPI-GE
    rsds), from the accumulations [J m-2]: / 3600 for the daily mean of hourly
    accumulations (DKRZ 1D tree, hourly input), / 86400 for daily totals
    (ERA5_RAD_1D=sum; auto-detected from one 1D file). A domain/annual-mean check
    flags a factor-24 error. rzwc input: ssrd --roll 10,30 (ssrd_10dmean, ...).

  total precipitation (tp, 228)
    --roll N[,N...]        after all years: trailing N-day windows of the daily
                           product on the coarse grids (1deg/2deg), across year
                           boundaries (roll_daily.py): sum for --stat sum, else mean
                           (--stat max -> mean of the daily maxima). Every year keeps
                           its 365 steps; day d = days d-N+1..d, the last N-1 days of
                           the previous year's product prepended -- include one
                           spin-up year (e.g. 1984-2025; the first year is padded,
                           with a warning). Output next to the daily folder:
                             <BASE>/tp_30dsum/era5_day_tp_30dsum_<Y>_<TAG>_<R>_2deg.nc
                           field tp_30dsum -- the files of the rolling <key>_era5
                           twins in climatereconstructionai/variables.py, e.g.
                             tp --stat sum --roll 7,10,30,90
                             2t --stat max --roll 10,30      (t2max_10dmean, ...)
                             2d --roll 10,30                 (2d_10dmean, ...)
                           Existing complete outputs are kept (--force rewrites).
    --stat mean (default): channel 'pr' in kg m-2 s-1 = daily MEAN total
    precipitation flux over the 00-00 UTC calendar day (MPI-ESM / CMIP pr).
    --stat sum: channel 'tp' in mm (= kg m-2) = daily TOTAL, 00-00 UTC,
    files era5_day_tp_*. --stat max|min is refused. Daily 1D files are used where they exist
    (DKRZ 1D = CDS daily-statistics method: daily mean of the hourly
    accumulations [m] -> pr: / 3.6, tp: x 24000); auto-detected from a
    sample file (max cell > 0.02 m -> daily totals: pr: / 86.4, tp: x 1000);
    set ERA5_TP_1D=mean|sum to override. Without 1D files (or with --subdaily /
    --interval) the hourly fc tree is used: hourly accumulations, valid at
    the END of their hour -> shifttime -1h, plus the boundary day files of
    the neighbouring years and selyear. A final plausibility check (domain
    annual mean 0.3-10 mm/day) flags a wrong factor as ISSUE. The same -1 h
    shift applies to mx2t/mn2t on hourly input.
 
  outputs (per year, in $BASE/<channel>; channel = VAR for --stat mean,
  e.g. t2max for 2t --stat max, pr for tp; "dm" -> "day" for max/min/sum)
    era5_dm_<VAR>[_lev<L>]_<year>_<NTAG>_025deg.nc   0.25 deg (from native)
    ..._<TAG>_2deg.nc                                 2 deg coarse (default; 1deg
                           and 0.05deg skipped unless --with-1deg / --with-005:
    ..._<NTAG>.nc                                     0.05 deg, ..._<TAG>_1deg.nc 1 deg)
    ..._<NTAG>_025deg_ger.nc  ..._<NTAG>_ger.nc       Germany 0.25/0.05 deg
    ..._<TAG>_ger_2deg.nc                             Germany 2deg (4-16E, 46-56N)
    ..._<TAG>_ger_1deg.nc                             Germany 1deg (--with-1deg)
    NTAG = remap<ERA5_NATIVE_REMAP>[_land]  (native-regrid products)
    TAG  = remapcon|remapbil[_land]         (coarse-grid products)
    with --interval n additionally: era5_<n>h_<VAR>... ("dm" -> "<n>h")
    with --subdaily additionally: era5_sub_<VAR>... ("dm" -> "sub", at
    least 3-hourly resolution)
    with --germany-only only the _025deg_<R> / _<R> / _<R>_1deg / _<R>_2deg
    files are written (same names and values as the crops of a full run).
 
EXAMPLES
  Coarse predictors (skip the 0.05deg chain), 1985-2020:
    process_era5.py 2t   1985-2020 --stat max --no-005     # t2max (hourly 2t)
    process_era5.py 2t   1985-2020 --stat min --no-005     # t2min
    process_era5.py mx2t 1985-2020 --stat max --no-005     # t2max from fc mx2t (t2max_fc)
    process_era5.py 2d   1985-2020 --no-005                # Td, daily mean (1D files)
    process_era5.py t    1985-2020 --level 850 --no-005    # ta850
    process_era5.py q    1985-2020 --level 850 --no-005    # hus850
    process_era5.py z    1985-2020 --level 500 --no-005    # geopotential; / 9.80665 = zg500
    process_era5.py u    1985-2020 --level 850 --no-005    # ua850 (v: va850)
    process_era5.py msl  1985-2020 --no-005                # psl
    process_era5.py 10u  1985-2020 --no-005                # uas (10v: vas)
    process_era5.py sd   1985-2020 --no-005                # snow water equiv. [m]; x 1000 = snw
    process_era5.py tp   1985-2020 --no-005                # pr, MPI-GE flux kg m-2 s-1
    process_era5.py tp   1985-2020 --stat sum --no-005     # daily total precipitation, mm
  Vapour pressure deficit [kPa], FAO-56 from 2t + 2d (codes 167, 168):
    process_era5.py vpd  1985-2020 --vpd-from 167,168 --no-005   # era5_dm_vpd_*, field vpd
  Root-zone soil water, optionally quantile-mapped onto CERRA-Land SWI:
    process_era5.py rzwc 1985-2020 --land-only --no-005
    process_era5.py rzwc 1985-2020 --land-only --no-005 \
        --swi-qm '/work/<proj>/cerra_land/swi/cerra_dm_swi_{year}_remapcon_land{suffix}.nc' \
        --swi-qm-cal 1991-2020 --swi-qm-res 1deg,2deg
  Other:
    process_era5.py 2t 2020 --dry-run                      # print the cdo commands only
    process_era5.py 2t 1985-2020 --germany-only --daily-only
    ERA5_MAX_PARALLEL=4 process_era5.py t 1985-2020 --level 500 --parallel-heavy 2
    ERA5_SET=ET process_era5.py 2t 2026 --allow-partial    # provisional ERA5T months
 
REFERENCES (parameter codes and pool layout)
  DKRZ ERA5 pool documentation (directory structure, file naming, an/fc,
  1H/1D/1M/IV, list of parameter codes):
    https://docs.dkrz.de/doc/dataservices/finding_and_accessing_data/era_data/index.html
  Translation table DKRZ pool parameter IDs -> GRIB codes (Heil, 2024):
    https://doi.org/10.5281/zenodo.10060933
  ECMWF parameter database (short names, units, definitions):
    https://codes.ecmwf.int/grib/param-db/
 
Differences to the bash version (all deliberate):
  * MINIMUM OUTPUT RESOLUTION 3 HOURS: --interval must be >= 3 (and divide
    24), and --subdaily aggregates input finer than 3 hours (hourly) to
    3-hourly means instead of writing huge hourly files.
  * --interval is converted to real timesteps from the input's steps/day
    (hourly input + --interval 6 -> timselmean,6), so it also works with
    non-hourly subdaily trees; expected counts use the CDO behaviour
    (a final partial block is kept, count = ceiling).
  * All outputs are written to <file>.part and renamed atomically -> no
    half-written intermediates or products after a time-limit kill.
    Transient cdo failures are retried; deterministic cdo errors (syntax,
    aborts) fail fast; kill signals get a hint (OOM killer, time limit...).
  * Years run in a process pool (--max-parallel); the memory-heavy native
    regrid can be capped separately (--parallel-heavy). One cdo chain per
    year, single-threaded (OMP_NUM_THREADS=1).
  * Output is deflate-compressed netCDF4 (--zip N sets the level, default 4;
    --zip 0 writes uncompressed).
  * Axis cleanup via netCDF4/NCO on every product (singleton height/level
    dims, scalar ghost coordinates, dangling 'coordinates' attributes);
    the netCDF variable is renamed to VAR via cdo chname (was ncrename).
    Without the python netCDF4 module the cleanup is skipped with a note.
  * Not ported (not requested / not applicable): --01deg, --uv-from,
    --dewpoint-from, --depth-average, --mask-only (see process_cerra.py).
    VPD is derived instead via --vpd-from CODE_T,CODE_TD (FAO-56
    e0(T)-e0(Td), computed per timestep before the daily aggregation).
 
Needs: cdo, NCO (ncwa, ncks, ncatted) and python3; python netCDF4 is
optional (axis cleanup only); --swi-qm needs numpy + netCDF4.
"""
from __future__ import annotations
 
import argparse
import calendar
import multiprocessing
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
 
# Germany crops, same keys and boxes as REGIONS in
# pre_process_cerra_indv_years_with_sub.py: name -> (crop box, box + 3deg margin;
# the margin is the source area for the --germany-only coarse remaps).
#   ger   : the original box 4-16E, 46-56N (files *_ger*, unchanged names)
#   ger16 : 16 x 16 deg, cell edges 2-18E, 43-59N of the 2deg grid. sellonlatbox
#           keeps cells whose CENTRE lies inside the box, edges included, so the
#           bounds sit just inside to get exact sizes: 0.25deg 64x64,
#           0.05deg 320x320, 1deg 16x16, 2deg 8x8 (files *_ger16*)
#   ger32 : 32 x 32 deg Central Europe, same centre as ger16, cell edges 6W-26E,
#           35-67N: 0.25deg 128x128, 0.05deg 640x640, 1deg 32x32, 2deg 16x16
#           (files *_ger32*). Margin clipped at the grids' southern edge (34N).
REGIONS = {
    "ger":   ("4,16,46,56", "1,19,43,59"),
    "ger16": ("1.99,17.96,42.99,58.96", "-1.01,20.96,39.99,61.96"),
    "ger32": ("-6.01,25.96,34.99,66.96", "-9.01,28.96,31.99,69.96"),
}
DEFAULT_REGIONS = ("ger", "ger16", "ger32")
MONTHS = ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12")
# product key -> file-name suffix (after the remap tag). Region keys:
# 025<R> -> _025deg_<R>, 005<R> -> _<R>, <R>1deg -> _<R>_1deg, <R>2deg -> _<R>_2deg
# (for R = ger exactly the old names)
FINE_SUF = {"025": "_025deg", "005": "",
            **{f"025{r}": f"_025deg_{r}" for r in REGIONS},
            **{f"005{r}": f"_{r}" for r in REGIONS}}
COARSE_SUF = {"1deg": "_1deg", "2deg": "_2deg",
              **{f"{r}{g}": f"_{r}_{g}" for r in REGIONS for g in ("1deg", "2deg")}}


def union_box(boxes) -> str:
    """smallest lon/lat box 'lon1,lon2,lat1,lat2' containing all given boxes"""
    b = [[float(x) for x in s.split(",")] for s in boxes]
    return ",".join(f"{v:g}" for v in (min(x[0] for x in b), max(x[1] for x in b),
                                       min(x[2] for x in b), max(x[3] for x in b)))
MIN_RES_H = 3           # minimum output resolution: no product finer than 3-hourly
 
G025_TEXT = "\n".join([
    "gridtype = lonlat",
    "gridsize = 30753",
    "xsize = 201",
    "xname = lon",
    "xunits = degrees_east",
    "xfirst = -15",
    "xinc = 0.25",
    "ysize = 153",
    "yname = lat",
    "yunits = degrees_north",
    "yfirst = 34",
    "yinc = 0.25",
    "",
])
 
# DKRZ parameter folder <-> CDO/GRIB short name
CODE_OF = {
    # pressure-level variables (folder .../pl/an/1D)
    "pv": 60, "crwc": 75, "cswc": 76, "z": 129, "t": 130, "u": 131, "v": 132,
    "q": 133, "w": 135, "vo": 138, "d": 155, "r": 157, "o3": 203,
    "clwc": 246, "ciwc": 247, "cc": 248,
    # single-level variables (folder .../sf/an/1D)
    "sd": 141, "msl": 151, "10u": 165, "10v": 166,
    "2t": 167, "2d": 168,
    "swvl1": 39, "swvl2": 40, "swvl3": 41, "swvl4": 42, "sp": 134, "lsm": 172,
    # single-level FORECAST variables (folder .../sf/fc/<1D|1H>)
    "sst": 34, "es": 44, "smlt": 45, "10fg": 49, "lspf": 50, "uvb": 57,
    "cape": 59, "lai_lv": 66, "lai_hv": 67, "tclw": 78, "tciw": 79,
    "tcwv": 137, "lsp": 142, "cp": 143, "sf": 144, "bld": 145, "sshf": 146,
    "slhf": 147, "blh": 159, "tcc": 164, "ssrd": 169, "strd": 175, "ssr": 176,
    "str": 177, "tsr": 178, "ttr": 179, "ewss": 180, "nsss": 181, "e": 182,
    "lgws": 195, "mgws": 196, "gwd": 197, "mx2t": 201, "mn2t": 202, "ro": 205,
    "tsrc": 208, "ttrc": 209, "ssrc": 210, "strc": 211, "tisr": 212,
    "tp": 228, "csf": 239, "lsf": 240, "fal": 243, "fsr": 244, "flsr": 245,
    "zust": 259, "fdir": 277, "cdir": 278, "cbh": 279, "i10fg": 285,
    "tcrw": 345, "tcsw": 346, "ssrdc": 385, "strdc": 386, "crr": 474,
    "lsrr": 475, "csfr": 476, "lssfr": 477, "pev": 507,
}
# forecast parameters: stored under .../sf/fc/, hourly values are valid at the
# END of their 1-hour interval (accumulation / max / min since the previous
# post-processing) -> hourly input is shifted by -1 h before daily statistics
FC_CODES = {34, 44, 45, 49, 50, 57, 59, 66, 67, 78, 79, 137, 142, 143, 144,
            145, 146, 147, 159, 164, 169, 175, 176, 177, 178, 179, 180, 181,
            182, 195, 196, 197, 201, 202, 205, 208, 209, 210, 211, 212, 228,
            239, 240, 243, 244, 245, 259, 277, 278, 279, 285, 345, 346, 385,
            386, 474, 475, 476, 477, 507}
# accumulated radiation fluxes [J m-2]: --stat mean -> daily MEAN flux [W m-2]
# (00-00 UTC, the MPI-GE / CMIP rsds, rlds, ... definition). DKRZ 1D files hold
# the daily mean of the hourly accumulations (J m-2 per hour -> / 3600);
# ERA5_RAD_1D=sum if they are daily totals (-> / 86400), auto-detected like tp.
RAD_CODES = {169: "ssrd", 175: "strd", 176: "ssr", 177: "str"}
# plausible domain/annual mean of the daily mean flux [W m-2] (factor 24 guard)
RAD_RANGE = {169: (40.0, 300.0), 176: (20.0, 260.0)}
# channel (netCDF variable) name stem for --stat max|min|sum: <stem><stat>
CHANNEL_STEM = {"2t": "t2", "2d": "d2", "10u": "u10", "10v": "v10",
                "mx2t": "t2", "mn2t": "t2"}
STATS = ("mean", "max", "min", "sum")
# derived variables: thickness-weighted sum of single-level fields.
# rzwc = root-zone (0-1 m) volumetric soil water [m3 m-3] from the ERA5
# layers swvl1 0-7 cm, swvl2 7-28 cm, swvl3 28-100 cm (weights 7/21/72 cm / 100 cm)
DERIVED = {"rzwc": ((39, 0.07), (40, 0.21), (41, 0.72))}
 
 
def channel_attrs(c) -> str:
    """cdo setattribute string for channels with defined units ('' = none)."""
    ch = c.channel
    if c.code == 228 and ch == "pr":          # MPI-GE (CMIP) definition
        return (f"{ch}@units=kg m-2 s-1,{ch}@standard_name=precipitation_flux,"
                f"{ch}@long_name=Precipitation")
    if c.code == 228:
        return f"{ch}@units=mm,{ch}@long_name=Total precipitation (daily total 00-00 UTC)"
    if c.code in RAD_CODES and c.stat == "mean":
        return (f"{ch}@units=W m-2,{ch}@long_name={RAD_CODES[c.code]} "
                "(daily mean flux 00-00 UTC)")
    if c.var == "rzwc":
        return (f"{ch}@units=m3 m-3,"
                f"{ch}@long_name=Root-zone (0-1 m) volumetric soil water content")
    if c.var == "vpd":
        return (f"{ch}@units=kPa,"
                f"{ch}@long_name=Vapour pressure deficit (FAO-56: e0(T) - e0(Td), "
                "from 2m temperature and 2m dewpoint)")
    return ""
PL_CODES = {60, 75, 76, 129, 130, 131, 132, 133, 135, 138, 155, 157, 203, 246, 247, 248}
NAME_OF = {code: name for name, code in CODE_OF.items()}
NATIVE_REMAPS = ("bil", "bic", "con", "con2", "dis", "nn")
 
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
DETERMINISTIC = re.compile(
    r"(syntax|unknown operator|operator .*not found|too (few|many)|illegal|invalid|"
    r"unsupported|parse|cannot be assigned|not enough|abort|corner coordinates missing|"
    r"not a regular 2d grid)", re.I)
 
_DRY_N = [0]    # commands printed so far in this process
 
 
# ------------------------------------------------------------------ helpers
def dry() -> bool:
    """Dry run: print every cdo command, execute nothing, write/delete nothing."""
    return os.environ.get("ERA5_DRY_RUN") == "1"
 
 
def zip_lvl() -> str:
    """cdo -z compression for nc4 output ('' = uncompressed), from ERA5_ZIP."""
    return os.environ.get("ERA5_ZIP", "zip_4")
 
 
_HEAVY_SEM = None         # module global: fork'ed year workers inherit it
 
 
def set_heavy_par(n: int) -> None:
    """Cap how many native-regrid remaps run at once (--parallel-heavy N)."""
    global _HEAVY_SEM
    if n and n > 0:
        _HEAVY_SEM = multiprocessing.Semaphore(n)
 
 
@contextmanager
def heavy_slot(pre: str = ""):
    """Gate for the memory-heavy native-regrid remap; blocks (with a note)
    while all --parallel-heavy slots are taken. The semaphore is a module
    global set before the worker pool is created, so the fork'ed year
    processes share it."""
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
 
 
def hsize(p) -> str:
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
 
 
def die_file_not_found(what: str, *paths) -> None:
    print(f"FATAL: {what} not found. Searched:", file=sys.stderr)
    for p in paths:
        print(f"    {p}", file=sys.stderr)
    print(f"    (job working directory: {Path.cwd()})", file=sys.stderr)
    print("    (export ERA5_GRID_DIR / pass --lsm if the file lives elsewhere)",
          file=sys.stderr)
    sys.exit(1)
 
 
def expand_years(spec: str) -> list:
    years = []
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
 
 
def cdo_query(args: list) -> str:
    r = subprocess.run(["cdo", "-s", *map(str, args)], capture_output=True, text=True, env=ENV)
    return r.stdout if r.returncode == 0 else ""
 
 
def cdo_float(args: list):
    try:
        return float(cdo_query(args).split()[0])
    except (IndexError, ValueError):
        return None
 
 
def ntime(p) -> int | None:
    try:
        return int(cdo_query(["ntime", p]).split()[0])
    except (IndexError, ValueError):
        return None
 
 
def first_name(p) -> str | None:
    n = cdo_query(["showname", p]).split()
    return n[0] if n else None
 
 
def find_month_files(d, code3: str, year: int, mm: str) -> list:
    """Every pool file of one month for one parameter code.
 
    DKRZ naming: ${FAMILY}${LEVEL}${TYPEID}_${TRESSUFFIX}_${DATE}_${PARAM}.grb
    1D trees keep ONE FILE PER MONTH (..._1D_YYYY-MM_CODE.grb); the 1H tree
    keeps ONE FILE PER DAY (..._1H_YYYY-MM-DD_CODE.grb). The date prefix
    YYYY-MM covers both, so one glob matches either layout. Sorted by name =
    chronologically (the date is zero-padded)."""
    d = Path(d)
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob(f"*/*_1[DH]_{year}-{mm}*.grb")
                  if p.name.endswith(f"_{code3}.grb"))
 
 
def cdo(what: str, args: list, inputs: list, out: Path, pre: str = "", retries: int = 3) -> bool:
    """Run cdo, write atomically (out.part -> out), retry transient failures.
 
    `inputs` may contain a bracketed file group for variable-input operators:
    pass ['[', *files, ']'] -> cdo ... -mergetime [ f1 f2 ... ] out."""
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
                    "(check 'sacct MaxRSS', lower ERA5_MAX_PARALLEL / --parallel-heavy "
                    "or raise --mem)",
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
            break                       # retrying a syntax error / abort is pointless
        if i < retries:
            time.sleep(10 * i)
    return False
 
 
def run_tool(cmd: list) -> bool:
    return subprocess.run(list(map(str, cmd)), capture_output=True, text=True, env=ENV).returncode == 0
 
 
def drop_bounds(path: Path, pre: str = "") -> None:
    """Remove bounds variables (dims bnds/nv/vertices, names *_bnds/*_bounds) and
    the 'bounds' attributes pointing to them; unused dimensions go with them.
    CRAI's loader cannot read files with a bnds dimension."""
    import netCDF4
    path = Path(path)
    tmp = path.with_name(path.name + ".bn.nc")
    with netCDF4.Dataset(path) as ds:
        bvars = [n for n, v in ds.variables.items()
                 if set(v.dimensions) & {"bnds", "nv", "vertices", "bounds", "nb2"}
                 or re.search(r"_(bnds|bounds)$", n)]
        battr = [n for n, v in ds.variables.items() if "bounds" in v.ncattrs()
                 and n not in bvars]
    # -C: NCO keeps CF-associated variables (time:bounds) unless told not to
    if bvars and run_tool(["ncks", "-O", "-C", "-x", "-v", ",".join(bvars), path, tmp]):
        os.replace(tmp, path)
        log(f"      removed bounds variable(s): {' '.join(bvars)}", pre)
    elif bvars:
        tmp.unlink(missing_ok=True)
        log("      WARNING: ncks failed removing the bounds variables", pre)
    for v in battr:
        if run_tool(["ncatted", "-O", "-a", f"bounds,{v},d,,", path, tmp]):
            os.replace(tmp, path)
        else:
            tmp.unlink(missing_ok=True)


def clean_axes(path: Path, pre: str = "") -> None:
    """Keep only time/lat/lon + the data variable(s): drop singleton dims
    (height, level...), scalar ghost coordinates, dangling 'coordinates'
    attributes and the bounds variables with their bnds dimension (CRAI cannot
    read those; replaces the bash version's drop_height_dim)."""
    if dry():
        return
    try:
        import netCDF4
    except ImportError:
        log("      axis cleanup skipped (netCDF4 not available)", pre)
        return
    drop_bounds(path, pre)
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
            if run_tool(["ncatted", "-O", "-a", f"coordinates,{v},d,,", path, tmp]):
                os.replace(tmp, path); changed = True
            else:
                tmp.unlink(missing_ok=True)
        if stuck:
            return
 
 
def rename_var(path: Path, want: str, pre: str = "") -> None:
    """Rename the (single) variable of a netCDF product to a fixed name
    (replaces the bash version's ncrename step; file naming is unaffected)."""
    if dry():
        return
    have = first_name(path)
    if not have:
        log("      variable name check skipped (showname failed)", pre)
        return
    if have == want:
        return
    if cdo(f"rename variable '{have}' -> '{want}'", [f"chname,{have},{want}"],
           [path], path, pre):
        log(f"      variable renamed: {have} -> {want}", pre)
    else:
        log(f"      WARNING: rename of '{have}' -> '{want}' failed -- variable stays '{have}'", pre)
 
 
# ------------------------------------------------------------------- config
@dataclass(frozen=True)
class Cfg:
    var: str
    code: int
    years: tuple
    base: Path
    pool: Path
    set: str
    lev_type: str                 # 'pl' | 'sf'
    in_main: Path
    in_alt: Path
    era5t_dir: Path
    grid_dir: Path
    g025: Path
    level: str = ""
    allow_partial: bool = False
    land_only: bool = False
    lsm_file: Path = Path()
    lsm_var: str = ""
    lsm_thr: float = 0.5
    remap: str = "con"           # coarse (lonlat -> lonlat) remap method
    native_remap: str = "bil"     # remap method of the native-regrid steps
    no_005: bool = True       # default: no 0.05deg products (--with-005 re-enables)
    no_1deg: bool = True      # default: no 1deg products (--with-1deg re-enables)
    no_lowres: bool = False
    ger_only: bool = False
    regions: tuple = DEFAULT_REGIONS   # Germany crops (keys of REGIONS)
    daily_only: bool = False
    stat: str = "mean"
    roll: tuple = ()            # --roll N[,N...]: trailing N-day windows (phase 2)
    comps: tuple = ()            # derived variable: ((code, weight), ...)
    vpd_from: tuple = ()          # --vpd-from CODE_T,CODE_TD: derive VPD from these codes
    channel: str = ""            # netCDF variable + file-name stem (t2max, pr, ...)
    subdaily: bool = False
    interval_h: int = 0
    force: bool = False
    keep_tmp: bool = False
    heavy_par: int = 0
    swi_qm: str = ""              # reference template -> SWI quantile mapping
    swi_cal: tuple = ()
    swi_res: tuple = ("1deg", "2deg")
    swi_by: str = "month"
    swi_ref_var: str = ""
 
    @property
    def code3(self): return f"{self.code:03d}"
    @property
    def levt(self): return f"_lev{self.level}" if self.level else ""
    @property
    def has_lsm(self): return str(self.lsm_file) not in ("", ".")
    @property
    def land_tag(self): return "_land" if self.land_only else ""
    @property
    def tag(self): return f"remap{self.remap}{self.land_tag}"        # coarse-grid products
    @property
    def ntag(self): return f"remap{self.native_remap}{self.land_tag}"  # native-regrid products
    @property
    def out_dir(self): return self.base / self.fstem
    @property
    def fstem(self):
        """file-name / folder stem: the channel, plus '_fc' when the channel is
        built from a forecast field (mx2t/mn2t -> t2max_fc / t2min_fc), so it
        never collides with the same channel from the analysis (2t)"""
        return self.channel + ("_fc" if self.code in (201, 202) else "")
    @property
    def is_pr(self): return self.code == 228     # tp -> MPI-GE pr
    @property
    def tmp_dir(self): return self.out_dir / "tmp_files"
    @property
    def g005(self): return self.grid_dir / "europe_005deg.txt"
    @property
    def g1(self): return self.grid_dir / "europe_1deg.txt"
    @property
    def g2(self): return self.grid_dir / "europe_2deg.txt"
    @property
    def lsm_id(self):
        return re.sub(r"[^A-Za-z0-9._-]", "_", self.lsm_file.stem) if self.has_lsm else "era5_172"
    @property
    def mask025(self):
        return self.tmp_dir / f"mask_land_{self.ntag}_thr{self.lsm_thr:g}_{self.lsm_id}_025deg.nc"
    @property
    def mask005(self):
        return self.tmp_dir / f"mask_land_{self.ntag}_thr{self.lsm_thr:g}_{self.lsm_id}_005deg.nc"
 
    def coarse_grids(self) -> list:
        """coarse target grids [(product suffix, grid description), ...] enabled here"""
        if self.no_lowres:
            return []
        return ([] if self.no_1deg else [("1deg", self.g1)]) + [("2deg", self.g2)]
 
 
# --------------------------------------------------------------- land mask
def mask_sel(cfg: Cfg) -> list:
    """variable selection for the land-sea mask source file."""
    if cfg.lsm_var == "":
        v = first_name(cfg.lsm_file)
        log(f"   mask variable: {v or '<first, showname failed>'}")
        return [f"-selname,{v}"] if v else []
    if not cfg.lsm_var.isdigit():
        log(f"   mask variable name: {cfg.lsm_var}")
        return [f"-selname,{cfg.lsm_var}"]
    log(f"   mask GRIB code: {cfg.lsm_var}")
    return [f"-selcode,{cfg.lsm_var}"]
 
 
def prepare_mask(cfg: Cfg, g: Path, m: Path, label: str) -> None:
    """Binarized land fraction on one target grid: remap the (time-invariant)
    mask GRIB with the native-regrid method (inline setgridtype,regular) and
    gec,<thr>. Names encode method, threshold and mask source file, so
    changing any of them builds a new mask instead of reusing a stale one."""
    sel = mask_sel(cfg)
    if not m.exists() or cfg.force:
        log(f"== preparing {label} land mask (remap{cfg.native_remap}, threshold {cfg.lsm_thr})")
        log(f"   mask source: {cfg.lsm_file} ({hsize(cfg.lsm_file)})")
        ok = cdo(f"land mask on {label} grid",
                 [f"gec,{cfg.lsm_thr}", f"-remap{cfg.native_remap},{g}",
                  "-setgridtype,regular", "-seltimestep,1", *sel],
                 [cfg.lsm_file], m)
        if not ok:
            log(f"   variables in {cfg.lsm_file}: {cdo_query(['showname', cfg.lsm_file]).strip()}")
            die_file_not_found("usable variable in land-sea mask", cfg.lsm_file)
    else:
        log(f"== reusing cached {label} land mask: {m}")
 
    if dry() and not m.exists():
        log("   DRY: mask sanity check skipped (mask file does not exist yet)")
        return
    n = cdo_float(["output", "-fldsum", m])
    ncells = None
    for line in cdo_query(["griddes", m]).splitlines():
        if line.strip().startswith("gridsize"):
            try:
                ncells = int(line.split("=")[1].split("#")[0])
            except ValueError:
                pass
            break
    pct = (100.0 * n / ncells) if (n is not None and ncells) else 0.0
    log(f"   land points: {n if n is not None else 0:.0f} of {ncells or '?'} cells ({pct:.1f} %)")
    if not n or n <= 0:
        die(f"{label} land mask has no land points (threshold {cfg.lsm_thr}?)")
    if pct < 10 or pct > 60:
        issue(f"land fraction {pct:.1f} % on {label} looks implausible -- "
              "is the mask variable really the land-sea mask?")
 
 
# ---------------------------------------------------------------- one year
@dataclass(frozen=True)
class Prod:
    id: str
    chain: tuple        # leading cdo operator(s); first token un-dashed
    expts: int
 
 
class YearJob:
    def __init__(self, cfg: Cfg, year: int):
        self.c, self.year, self.pre = cfg, year, f"[{year}]"
        t = cfg.tmp_dir
        v = f"era5_{cfg.var}{cfg.levt}_{year}_{cfg.ntag}"
        self.in025 = t / f"{v}_025deg.nc"
        self.in005 = t / f"{v}_005deg.nc"
        self.msk25 = t / f"{v}_025deg_masked.nc"
        self.msk05 = t / f"{v}_005deg_masked.nc"
        self.tmp_parts = []        # per-layer intermediates of a derived variable
        self.comp_files = []       # [(code, weight, files), ...]
 
    def log(self, msg): log(msg, self.pre)
    def issue(self, msg): issue(msg, self.pre)
 
    # ---- file naming (era5_<id>_<var>[_levL]_<year>_<NTAG|TAG><suffix>.nc)
    def prod_file(self, pid: str, suf: str) -> Path:
        c = self.c
        stem = f"era5_{pid}_{c.fstem}{c.levt}_{self.year}"
        if suf in FINE_SUF:
            return c.out_dir / f"{stem}_{c.ntag}{FINE_SUF[suf]}.nc"
        return c.out_dir / f"{stem}_{c.tag}{COARSE_SUF[suf]}.nc"
 
    def prod_files(self, pid: str) -> list:
        """every output file of one product in this mode"""
        c = self.c
        regs = c.regions
        sufs = [] if c.ger_only else ["025"] + ([] if c.no_005 else ["005"])
        sufs += [f"025{r}" for r in regs] + ([] if c.no_005 else [f"005{r}" for r in regs])
        if not c.no_lowres:
            coarse = [f"{r}{g}" for r in regs for g in (("2deg",) if c.no_1deg else ("1deg", "2deg"))]
            sufs += coarse if c.ger_only else [g for g in ("1deg", "2deg") if not (c.no_1deg and g == "1deg")] + coarse
        return [self.prod_file(pid, s) for s in sufs]
 
    def uptodate(self, f: Path, expts: int) -> bool:
        return (not self.c.force) and expts > 0 and f.exists() and ntime(f) == expts
 
    def finish(self, f: Path, log_size: bool = True) -> None:
        """rename the netCDF variable to VAR + axis cleanup (+ size log)."""
        rename_var(f, self.c.channel, self.pre)
        att = channel_attrs(self.c)
        if att and not dry():
            if not cdo(f"{self.c.channel} attributes", [f"setattribute,{att}"], [f], f, self.pre):
                self.log(f"      WARNING: setting the {self.c.channel} attributes failed")
        clean_axes(f, self.pre)
        if log_size:
            self.log(f"   output: {f} ({hsize(f)})")
 
    # ---- input files
    def month_files(self, d: Path, m: str) -> list:
        return find_month_files(d, self.c.code3, self.year, m)
 
    def remap_native(self, g: Path, out: Path, label: str, files: list, thresh: int) -> bool:
        """GRIB -> regular lonlat intermediate on grid g (the minimal ingest
        chain, see INPUT HANDLING). Derived variables: one such remap per
        component code into its own intermediate, then ONE short weighted-sum
        call on the regular netCDF (add/mulc only, no GRIB in that chain)."""
        c = self.c
 
        def one(fs, o, lab):
            ing = ([f"-sellevel,{c.level}"] if c.level else []) + \
                  ["-setgridtype,regular", "-copy" if len(fs) == 1 else "-mergetime"]
            with heavy_slot(self.pre):        # --parallel-heavy gates the memory-heavy remap
                return cdo(lab, [f"remap{c.native_remap},{g}", *ing], ["[", *fs, "]"], o, self.pre)
 
        if not c.comps:
            return one(files, out, label)
        parts = []
        for code, w, fs in self.comp_files:
            p = out.with_name(out.name.replace(f"era5_{c.var}", f"era5_c{code:03d}", 1))
            if not c.force and p.exists() and (ntime(p) or 0) >= thresh:
                self.log(f"   reusing layer intermediate {p.name}")
            else:
                rm(p)
                if not one(fs, p, f"{label} [component code {code:03d}]"):
                    return False
            parts.append((w, p))
            self.tmp_parts.append(p)
        args = []
        for i, (w, p) in enumerate(parts):
            if i < len(parts) - 1:
                args.append("-add")
            args += [f"-mulc,{w:g}", p]
        args[0] = args[0].lstrip("-")
        terms = " + ".join(f"{w:g}*c{code:03d}" for code, w, _ in self.comp_files)
        return cdo(f"{label}: {c.var} = {terms}", args, [], out, self.pre)
 
    def _vpd_expr(self, f_t: Path, f_td: Path, out: Path, label: str) -> bool:
        """FAO-56 vapour pressure deficit [kPa] from the temperature and
        dewpoint intermediates (K): vpd = max(e0(T) - e0(Td), 0) with
        e0(x) = 0.6108*exp(17.27*x/(x+237.3)), x in degC."""
        tv = first_name(f_t) or "t2"
        dv = first_name(f_td) or "d2"
        k = 273.15
        e0t = f"0.6108*exp(17.27*(({tv}-{k:g}))/(({tv}-{k:g})+237.3))"
        e0d = f"0.6108*exp(17.27*(({dv}-{k:g}))/(({dv}-{k:g})+237.3))"
        expr = f"{self.c.channel}=max({e0t}-{e0d},0)"
        mg = out.with_name(out.name.replace("_vpd_", "_mg_"))
        rm(mg)
        if not cdo(f"{label}: merge temperature + dewpoint", ["-merge"], [f_t, f_td], mg, self.pre):
            return False
        ok = cdo(f"{label}: vpd=max(e0(T)-e0(Td),0) [kPa]", [f"-expr,{expr}"], [mg], out, self.pre)
        rm(mg)
        return ok

    # ---- main
    def run(self) -> bool:
        c, y, t0 = self.c, self.year, time.time()
        n_dry0 = _DRY_N[0] if dry() else 0
        self.log("================= year start =================")
        mk(c.tmp_dir)
 
        # ---- collect the input files (prefer final E5 over provisional ERA5T).
        # The E5->ET fallback only applies between trees of the SAME temporal
        # resolution; a 1D month is never mixed into an hourly year (and vice
        # versa): non-matching months count as missing instead.
        alt_ok = c.in_main.name == c.in_alt.name
        files, months, missing, net = [], [], [], 0
        for m in MONTHS:
            mf = self.month_files(c.in_main, m)
            if not mf and alt_ok:
                mf = self.month_files(c.in_alt, m)
            if mf:
                files += mf
                months.append(m)
                if str(mf[0]).startswith(str(c.era5t_dir) + os.sep):
                    net += 1
            else:
                missing.append(m)
 
        # expected daily timesteps after cdo daymean -del29feb
        expect = 0
        for m in months:
            expect += 28 if m == "02" else 30 if m in ("04", "06", "09", "11") else 31
 
        if not files:
            self.issue(f"no input files for code {c.code3}; looked for "
                       f"{c.in_main}/{c.code3} and {c.in_alt}/{c.code3} "
                       f"(*_1D_{y}-<MM>_{c.code3}.grb monthly, "
                       f"*_1H_{y}-<MM>-<DD>_{c.code3}.grb per day)")
            d = c.in_main / c.code3
            if d.is_dir():
                sample = [p.name for p in sorted(d.glob(f"*{y}*.grb"))][:5]
                if sample:
                    self.log(f"   folder sample ({d}): {' '.join(sample)}")
            return False
        if missing:
            self.log(f"NOTE: months not found in any input dir: {' '.join(missing)}")
            if not c.allow_partial:
                self.issue(f"year {y} incomplete (missing months above) -- skipped; "
                           "use --allow-partial to process available months")
                return False
        if c.comps:
            # every component must cover exactly the months of the first one
            self.comp_files = [(c.code, c.comps[0][1], files)]
            for code, w in c.comps[1:]:
                fs, miss = [], []
                for m in months:
                    mf = find_month_files(c.in_main, f"{code:03d}", y, m)
                    if not mf and alt_ok:
                        mf = find_month_files(c.in_alt, f"{code:03d}", y, m)
                    (fs.extend(mf) if mf else miss.append(m))
                if miss:
                    self.issue(f"{c.var}: component code {code:03d} lacks month(s) "
                               f"{' '.join(miss)} -- year skipped")
                    return False
                self.comp_files.append((code, w, fs))
            self.log(f"derived {c.var}: " + " + ".join(
                f"{w:g} x code {code:03d} ({len(fs)} files)" for code, w, fs in self.comp_files))
        td_files = []
        if c.vpd_from:
            tdcode = c.vpd_from[1]
            for m in months:
                mf = find_month_files(c.in_main, f"{tdcode:03d}", y, m)
                if not mf and alt_ok:
                    mf = find_month_files(c.in_alt, f"{tdcode:03d}", y, m)
                if not mf:
                    self.issue(f"vpd: dewpoint code {tdcode:03d} lacks month {m} -- year skipped")
                    return False
                td_files += mf
            self.log(f"derived vpd: e0(code {c.vpd_from[0]:03d}) - e0(code {tdcode:03d}) "
                     f"({len(td_files)} dewpoint file(s))")
        self.log(f"input: {len(files)} file(s) over {len(months)} month(s), code {c.code3} "
                 f"({c.in_main}/{c.code3})")
        if len(months) < 12:
            self.log(f"   months: {' '.join(months)}")
        if net:
            self.log(f"   NOTE: {net} month(s) taken from provisional ERA5T "
                     f"({c.era5t_dir}) -- may still be revised")
 
        # ---- actual input timesteps (cheap metadata scans). 1H: hundreds of
        # per-day files, all with the same step count for one parameter:
        # count ONE file and scale instead of hundreds of scans.
        n0 = ntime(files[0]) or 0
        if len(files) > 24:
            nts_in = n0 * len(files)
            self.log(f"   input timesteps: {n0} per day file x {len(files)} files = {nts_in}")
        else:
            nts_in = n0
            for f in files[1:]:
                nts_in += ntime(f) or 0
        days_actual = sum(calendar.monthrange(y, int(m))[1] for m in months)
        spd = nts_in // days_actual if (days_actual and nts_in and nts_in % days_actual == 0) else 0
 
        # Feb 29 timesteps (removed by -del29feb; only needed by subdaily /
        # n-hourly products). Per-day 1H files: the day is in the FILE NAME;
        # monthly 1D files: counted per file via cdo showdate.
        feb = 0
        if (c.subdaily or c.interval_h) and y % 4 == 0 and nts_in:
            if re.search(r"_1H_\d{4}-\d{2}-\d{2}_", files[0].name):
                for f in files:
                    if "-02-29" in f.name:
                        feb += n0
                if feb:
                    self.log(f"   Feb 29 in input: {feb // n0} day file(s) x {n0} steps")
            else:
                for f in files:
                    feb += cdo_query(["showdate", f]).count("-02-29")
        e = nts_in - feb          # timesteps after -del29feb
 
        # ---- daily statistic, time fixes and the MPI-GE pr conversion
        hourly = bool(re.search(r"_1H_", files[0].name))
        # forecast fields on hourly input are valid at the END of their hour:
        # shift -1 h so the value ending 00 UTC belongs to the previous day
        # (00-00 UTC calendar day, CDS/MPI-GE convention). The neighbouring
        # day files of the adjacent years supply the hours that cross the
        # year boundary; -selyear trims the stream back to this year.
        shift = hourly and c.code in FC_CODES
        self.tfix = ["-del29feb", "-sorttimestamp"]
        if shift:
            self.tfix += [f"-selyear,{y}", "-shifttime,-1hour"]
            nb = []
            for yy, mm, pick in ((y - 1, "12", -1), (y + 1, "01", 0)):
                mf = find_month_files(c.in_main, c.code3, yy, mm)
                if not mf and alt_ok:
                    mf = find_month_files(c.in_alt, c.code3, yy, mm)
                if mf:
                    nb.append(mf[pick])
                else:
                    self.log(f"   NOTE: no {yy}-{mm} file for the year boundary -- the "
                             f"{'first' if yy < y else 'last'} day of {y} lacks the hour(s) "
                             "stored there")
            files = sorted(set(files) | set(nb), key=lambda p: p.name)
            self.log(f"   forecast field on hourly input: shifttime -1h + selyear,{y} "
                     f"({len(nb)} boundary file(s) added)")
        astat = c.stat
        conv = ()
        if c.is_pr:
            # total precipitation tp [m]. DKRZ 1D files follow the CDS
            # daily-statistics method (daily MEAN of the hourly accumulations);
            # ERA5_TP_1D=sum if they turn out to be daily totals. The
            # plausibility check below flags a wrong factor (factor 24 off).
            tp1d = os.environ.get("ERA5_TP_1D", "mean")
            src = "hourly accumulations" if hourly else f"1D daily {tp1d}"
            if c.stat == "mean":
                # -> pr [kg m-2 s-1] (MPI-GE: daily mean flux, 00-00 UTC):
                # mean hourly accumulation [m/h] x 1000 / 3600 = / 3.6
                astat = "mean"
                div = 86.4 if (not hourly and tp1d == "sum") else 3.6
                conv = (f"divc,{div:g}",)
                self.log(f"   pr (MPI-GE flux): tp {src} / {div:g} -> kg m-2 s-1")
            else:
                # --stat sum -> daily total tp [mm = kg m-2], 00-00 UTC:
                # hourly: daysum x 1000; 1D mean: x 24 x 1000; 1D sum: x 1000
                astat = "sum" if hourly else "mean"
                fac = 1000 if (hourly or tp1d == "sum") else 24000
                conv = (f"mulc,{fac:g}",)
                self.log(f"   tp daily total: tp {src} x {fac:g} -> mm")
        elif c.code in RAD_CODES and c.stat == "mean":
            # accumulated radiation [J m-2] -> daily mean flux [W m-2]: the mean
            # hourly accumulation / 3600 s; a 1D daily total / 86400 s
            rad1d = os.environ.get("ERA5_RAD_1D", "mean")
            div = 86400 if (not hourly and rad1d == "sum") else 3600
            conv = (f"divc,{div:g}",)
            src = "hourly accumulations" if hourly else f"1D daily {rad1d}"
            self.log(f"   {RAD_CODES[c.code]} daily mean flux: {src} / {div:g} -> W m-2")
 
        def chain(op: str) -> tuple:
            return (*conv, f"-{op}") if conv else (op,)
 
        if astat != "mean" and spd == 1:
            self.issue(f"--stat {c.stat} needs subdaily input, but the input is daily "
                       "(1 step/day; the 1D tree holds daily MEANS) and no hourly 1H tree "
                       "was found -- point ERA5_IN_MAIN at an hourly tree")
            return False
 
        # ---- product list: id | cdo operator chain | expected ntime
        day_pid = "dm" if c.stat == "mean" else "day"
        day_chain = chain(f"day{astat}")
        day_expect = expect
        prods = [Prod(day_pid, day_chain, day_expect)]
        agg_refused = False
        if c.interval_h:
            n = c.interval_h
            if spd == 1:
                self.issue(f"input is daily (1 step/day): --interval {n} would really write "
                           f"{n}-DAY means under era5_{n}h_* names -- {n}-hourly products NOT "
                           "built; no hourly 1H tree was found for this variable (see NOTE "
                           "above) -- drop --interval or point ERA5_IN_MAIN at an hourly tree")
                agg_refused = True
            elif not spd or (n * spd) % 24:
                self.issue(f"--interval {n}h is not a whole number of timesteps at "
                           f"{spd or '?'} steps/day -- refused")
                agg_refused = True
            else:
                nsteps = n * spd // 24
                exp_agg = -(-e // nsteps)
                if e % nsteps:
                    self.log(f"   NOTE: {e} timesteps not divisible by {nsteps}: the final "
                             f"of {exp_agg} blocks aggregates only {e % nsteps} timestep(s)")
                if n == 24:
                    self.log(f"   NOTE: --interval 24 on {24 // spd}-hourly input duplicates "
                             "the daily means (dm) product")
                self.log(f"   {n}-hourly = {nsteps} timestep(s) at {spd} steps/day "
                         f"-> expect {exp_agg} timesteps")
                prods.append(Prod(f"{n}h", chain(f"timsel{astat},{nsteps}"), exp_agg))
        if c.subdaily:
            if spd == 1 or (e == expect and e > 0):
                self.log(f"   subdaily: input is already daily ({nts_in} timesteps, 1 step/day) "
                         "-- the sub files duplicate the daily means")
                prods.append(Prod("sub", chain("copy"), e))
            else:
                # minimum output resolution MIN_RES_H: aggregate input finer
                # than that (e.g. hourly) into MIN_RES_H-hourly means
                agg = 1
                if spd:
                    target = 24 // MIN_RES_H          # steps/day at the minimum resolution
                    if spd > target:
                        agg = -(-spd // target)
                exp_sub = -(-e // agg) if agg > 1 else e
                if agg > 1:
                    out_spd = spd // agg
                    res = 24 // out_spd if out_spd else MIN_RES_H
                    self.log(f"   subdaily: input is {24 // spd}-hourly ({spd} steps/day); "
                             f"minimum output resolution is {MIN_RES_H}h -> writing "
                             f"{res}-hourly {astat}s (timsel{astat},{agg}) -> expect {exp_sub}")
                else:
                    self.log(f"   subdaily: expect {e} timesteps "
                             f"({nts_in} in input, {feb} of them Feb 29)")
                    if e <= 0:
                        self.issue("could not count input timesteps -- "
                                   "subdaily completeness check unreliable")
                prods.append(Prod("sub", chain("copy" if agg == 1 else f"timsel{astat},{agg}"), exp_sub))
 
        # ---- skip if all outputs exist AND are complete
        if not c.force:
            complete = (all(p.expts > 0 for p in prods)
                        and all(self.uptodate(f, p.expts)
                                for p in prods for f in self.prod_files(p.id)))
            if complete and not agg_refused:
                self.log("SKIP: all outputs exist and are complete")
                for p in prods:
                    for f in self.prod_files(p.id):
                        self.log(f"   {hsize(f)}  {p.expts} timesteps  {f}")
                return True
            if complete and agg_refused:
                self.log("NOTE: existing products are complete, but the n-hourly products "
                         "were refused (see ISSUE above) -- the year counts as failed")
 
        # ---- ingest chain: GRIB -> regular-grid stream. Kept as SHORT as
        # possible (CDO 2.2.2 resource-handle bug): (sellevel) ->
        # setgridtype,regular -> remap in ONE call on the raw GRIB, with the
        # files bound to -mergetime as a bracketed group. NO netCDF of the
        # regularized NATIVE grid is ever written; the two native-regrid
        # steps re-read the GRIB (seconds).
        # complete intermediate = at least as many timesteps as the input
        thresh = nts_in if nts_in else expect
 
        # ---- step 1/5: remap GRIB -> 0.25deg intermediate (+ land mask)
        reuse = not c.force and self.in025.exists() and (ntime(self.in025) or 0) >= thresh
        if reuse:
            self.log(f"   reusing 0.25deg intermediate: {self.in025} "
                     f"({hsize(self.in025)}, {ntime(self.in025)} timesteps)")
        else:
            if self.in025.exists():
                self.log(f"   0.25deg intermediate looks incomplete "
                         f"({ntime(self.in025) or 0} timesteps, expected >= {thresh}) -- remapping again")
            rm(self.in025)
            self.log(f"step 1/5: remap {'monthly' if len(files) > 1 else ''} GRIB -> 0.25deg "
                     f"(setgridtype,regular + remap{c.native_remap}, grid {c.g025})")
            ok = self.remap_native(c.g025, self.in025, "remap to 0.25deg intermediate", files, thresh)
            if not ok:
                self.issue("step 1 failed (remap to 0.25deg)")
                return False
        if not dry():
            self.log(f"   intermediate: {self.in025} ({hsize(self.in025)})")
        if c.land_only:
            # ONE short call per year/resolution: the mask is time-invariant,
            # so masking the intermediate and then averaging equals masking
            # the products; all products and crops inherit the mask.
            rm(self.msk25)
            if not cdo("land mask on 0.25deg intermediate (ifthen)", ["ifthen"],
                       [c.mask025, self.in025], self.msk25, self.pre):
                self.issue("step 1 failed (land mask 0.25deg)")
                return False
        src025 = self.msk25 if c.land_only else self.in025
 
        # ---- step 2/5: remap GRIB -> 0.05deg intermediate (+ land mask)
        if c.no_005:
            self.log("step 2/5: 0.05deg chain skipped (--no-005)")
            src005 = None
        else:
            reuse = not c.force and self.in005.exists() and (ntime(self.in005) or 0) >= thresh
            if reuse:
                self.log(f"   reusing 0.05deg intermediate: {self.in005} "
                         f"({hsize(self.in005)}, {ntime(self.in005)} timesteps)")
            else:
                if self.in005.exists():
                    self.log(f"   0.05deg intermediate looks incomplete "
                             f"({ntime(self.in005) or 0} timesteps, expected >= {thresh}) -- remapping again")
                rm(self.in005)
                self.log(f"step 2/5: remap {'monthly' if len(files) > 1 else ''} GRIB -> 0.05deg "
                         f"(setgridtype,regular + remap{c.native_remap}, grid {c.g005})")
                ok = self.remap_native(c.g005, self.in005, "remap to 0.05deg intermediate", files, thresh)
                if not ok:
                    self.issue("step 2 failed (remap to 0.05deg)")
                    return False
            if not dry():
                self.log(f"   intermediate: {self.in005} ({hsize(self.in005)})")
            if c.land_only:
                rm(self.msk05)
                if not cdo("land mask on 0.05deg intermediate (ifthen)", ["ifthen"],
                           [c.mask005, self.in005], self.msk05, self.pre):
                    self.issue("step 2 failed (land mask 0.05deg)")
                    return False
            src005 = self.msk05 if c.land_only else self.in005

        # ---- derived VPD (--vpd-from CODE_T,CODE_TD): per-timestep FAO-56
        # vpd = max(e0(T) - e0(Td), 0) [kPa] on the native-grid intermediates,
        # BEFORE the temporal aggregation (daily product = mean subdaily VPD)
        if c.vpd_from:
            tdcode = c.vpd_from[1]
            base_v = f"era5_{c.var}{c.levt}_{y}_{c.ntag}"
            td025 = t / f"era5_c{tdcode:03d}{c.levt}_{y}_{c.ntag}_025deg.nc"
            vpd025 = t / f"{base_v}_vpd_025deg.nc"
            if not self.remap_native(c.g025, td025,
                                     f"remap dewpoint code {tdcode:03d} -> 0.25deg (VPD source)",
                                     td_files, thresh) \
               or not self._vpd_expr(self.in025, td025, vpd025, "0.25deg"):
                self.issue("vpd: 0.25deg derivation failed")
                return False
            src025 = vpd025
            if c.land_only:
                rm(self.msk25)
                if not cdo("land mask on 0.25deg VPD (ifthen)", ["ifthen"],
                           [c.mask025, vpd025], self.msk25, self.pre):
                    self.issue("vpd: land mask 0.25deg failed")
                    return False
                src025 = self.msk25
            self.tmp_parts += [td025, vpd025]
            if not c.no_005:
                td005 = t / f"era5_c{tdcode:03d}{c.levt}_{y}_{c.ntag}_005deg.nc"
                vpd005 = t / f"{base_v}_vpd_005deg.nc"
                if not self.remap_native(c.g005, td005,
                                         f"remap dewpoint code {tdcode:03d} -> 0.05deg (VPD source)",
                                         td_files, thresh) \
                   or not self._vpd_expr(self.in005, td005, vpd005, "0.05deg"):
                    self.issue("vpd: 0.05deg derivation failed")
                    return False
                src005 = vpd005
                if c.land_only:
                    rm(self.msk05)
                    if not cdo("land mask on 0.05deg VPD (ifthen)", ["ifthen"],
                               [c.mask005, vpd005], self.msk05, self.pre):
                        self.issue("vpd: land mask 0.05deg failed")
                        return False
                    src005 = self.msk05
                self.tmp_parts += [td005, vpd005]
            self.log(f"   derived vpd on native grids: {vpd025.name}"
                     + (f", {vpd005.name}" if not c.no_005 else ""))

        # ---- step 3/5: fine products (0.25deg + 0.05deg families)
        # Short chains from the intermediates; the FIRST token is the MAIN
        # operator, every operator after it must be dash-prefixed.
        # -del29feb -sorttimestamp run BEFORE the temporal operator is
        # applied, so aggregation windows never span the removed Feb 29.
        # In --germany-only mode the products are cropped right inside the
        # chain (-sellonlatbox is per-cell and commutes with the temporal
        # operators, so the values equal a full run's crop).
        for p in prods:
            # 0.25deg family (always produced)
            if c.ger_only:
                for r in c.regions:
                    box = REGIONS[r][0]
                    f = self.prod_file(p.id, f"025{r}")
                    if self.uptodate(f, p.expts):
                        self.log(f"step 3/5: {p.id} {r} 0.25deg (exists and complete -- skipped)")
                        continue
                    self.log(f"step 3/5: {p.id} {r} 0.25deg from 0.25deg intermediate (crop {box})")
                    if not cdo(f"{p.id} {r} 0.25deg",
                               [*p.chain, *self.tfix, f"-sellonlatbox,{box}"],
                               [src025], f, self.pre):
                        self.issue(f"step 3 failed ({p.id} {r} 0.25deg)")
                        return False
                    self.finish(f)
            else:
                f = self.prod_file(p.id, "025")
                if self.uptodate(f, p.expts):
                    self.log(f"step 3/5: {p.id} on 0.25deg (exists and complete -- skipped)")
                else:
                    self.log(f"step 3/5: {p.id} on 0.25deg (from {src025})")
                    if not cdo(f"{p.id} on 0.25deg",
                               [*p.chain, *self.tfix], [src025], f, self.pre):
                        self.issue(f"step 3 failed ({p.id} 0.25deg)")
                        return False
                    self.finish(f)
            # 0.05deg family (skip: --no-005)
            if not c.no_005:
                if c.ger_only:
                    for r in c.regions:
                        box = REGIONS[r][0]
                        f = self.prod_file(p.id, f"005{r}")
                        if self.uptodate(f, p.expts):
                            self.log(f"step 3/5: {p.id} {r} 0.05deg (exists and complete -- skipped)")
                            continue
                        self.log(f"step 3/5: {p.id} {r} 0.05deg from 0.05deg intermediate (crop {box})")
                        if not cdo(f"{p.id} {r} 0.05deg",
                                   [*p.chain, *self.tfix, f"-sellonlatbox,{box}"],
                                   [src005], f, self.pre):
                            self.issue(f"step 3 failed ({p.id} {r} 0.05deg)")
                            return False
                        self.finish(f)
                else:
                    f = self.prod_file(p.id, "005")
                    if self.uptodate(f, p.expts):
                        self.log(f"step 3/5: {p.id} on 0.05deg (exists and complete -- skipped)")
                    else:
                        self.log(f"step 3/5: {p.id} on 0.05deg (from {src005})")
                        if not cdo(f"{p.id} on 0.05deg",
                                   [*p.chain, *self.tfix], [src005], f, self.pre):
                            self.issue(f"step 3 failed ({p.id} 0.05deg)")
                            return False
                        self.finish(f)
 
        # ---- step 4/5: coarse grids. remapcon averages valid cells only
        # (fracarea default), so all-ocean coarse cells become missing
        # automatically -- the land mask is inherited from the fine products.
        if c.no_lowres:
            self.log("step 4/5: coarse grids skipped (--no-lowres)")
        else:
            for p in prods:
                if c.ger_only:
                    # build the product on the union MARGIN of the regional
                    # boxes of the fine intermediate, remap to the FULL
                    # 1deg/2deg targets (cell alignment matches a full run),
                    # then crop each region
                    grids = [g for g in ("1deg", "2deg") if not (c.no_1deg and g == "1deg")]
                    outs = [self.prod_file(p.id, f"{r}{g}") for r in c.regions for g in grids]
                    if all(self.uptodate(f, p.expts) for f in outs):
                        self.log(f"step 4/5: {p.id} regional coarse grids (exist and complete -- skipped)")
                        continue
                    margin = union_box(REGIONS[r][1] for r in c.regions)
                    base = f"era5_{p.id}_{c.fstem}{c.levt}_{y}_{c.tag}"
                    tmpgm = c.tmp_dir / f"{base}_gm.nc"
                    full = {g: c.tmp_dir / f"{base}_{g}_full.nc" for g in grids}
                    for t in (tmpgm, *full.values()):
                        rm(t)
                    src = src025 if c.no_005 else src005
                    ok = cdo(f"{p.id} margin product (crop {margin})",
                             [*p.chain, *self.tfix, f"-sellonlatbox,{margin}"],
                             [src], tmpgm, self.pre)
                    if ok:
                        self.finish(tmpgm, log_size=False)
                    gmap = {"1deg": c.g1, "2deg": c.g2}
                    for g in grids:
                        ok = ok and cdo(f"{p.id} remap to {g} (full grid)",
                                        [f"remap{c.remap},{gmap[g]}"], [tmpgm], full[g], self.pre)
                    for r in c.regions:
                        for g in grids:
                            f = self.prod_file(p.id, f"{r}{g}")
                            ok = ok and cdo(f"{p.id} {r} crop ({g})",
                                            [f"-sellonlatbox,{REGIONS[r][0]}"], [full[g]], f, self.pre)
                            if ok:
                                self.log(f"   {p.id} {r}{g}: {hsize(f)} {f}")
                    for t in (tmpgm, *full.values()):
                        rm(t)
                    if not ok:
                        self.issue(f"step 4 failed ({p.id} regional coarse)")
                else:
                    src = self.prod_file(p.id, "025") if c.no_005 else self.prod_file(p.id, "005")
                    grids = ", ".join(f"{suf} ({g.name})" for suf, g in c.coarse_grids())
                    self.log(f"step 4/5: {p.id} remap to {grids}, source {src.name}")
                    for suf, g in c.coarse_grids():
                        f = self.prod_file(p.id, suf)
                        if self.uptodate(f, p.expts):
                            continue
                        if not cdo(f"{p.id} remap to {suf}", [f"remap{c.remap},{g}"],
                                   [src], f, self.pre):
                            self.issue(f"step 4 failed ({p.id} {suf})")
                    for suf, _g in c.coarse_grids():
                        f = self.prod_file(p.id, suf)
                        self.log(f"   {p.id} {suf}: {hsize(f)} {f}")
 
        # ---- step 5/5: regional crops (REGIONS). Crops come from the
        # corresponding grid files (values identical over the box), not from
        # re-remapping a cropped file. In --germany-only runs the crops were
        # written inside steps 3/4 instead.
        if c.ger_only:
            self.log("step 5/5: regional crops already written by steps 3/4 (--germany-only)")
        else:
            self.log("step 5/5: regional crops ("
                     + ", ".join(f"{r} {REGIONS[r][0]}" for r in c.regions) + ")")
            for p in prods:
                pairs = [(f"025{r}", "025") for r in c.regions]
                if not c.no_005:
                    pairs += [(f"005{r}", "005") for r in c.regions]
                if not c.no_lowres:
                    pairs += [(f"{r}{g}", g) for r in c.regions
                              for g in (("2deg",) if c.no_1deg else ("1deg", "2deg"))]
                for suf, base_suf in pairs:
                    f = self.prod_file(p.id, suf)
                    if self.uptodate(f, p.expts):
                        continue
                    if suf.startswith(("025", "005")):
                        r = suf[3:]
                    else:
                        r = suf[:-4]   # strip '1deg' or '2deg' (both 4 chars)
                    if not cdo(f"{p.id} {r} crop ({suf})", [f"sellonlatbox,{REGIONS[r][0]}"],
                               [self.prod_file(p.id, base_suf)], f, self.pre):
                        self.issue(f"step 5 failed ({p.id} {suf})")
 
        if dry():
            self.log(f"DRY: {_DRY_N[0] - n_dry0} cdo command(s) planned for this year "
                     "(final check, cleanup and axis cleanup are skipped)")
            return True
 
        # ---- final check: every output must exist with its expected timesteps
        bad = agg_refused
        self.log("final check:")
        for p in prods:
            for f in self.prod_files(p.id):
                n = ntime(f) if f.exists() else None
                if p.expts <= 0 or n != p.expts:
                    self.issue(f"{f.name}: {n or 0} timesteps or missing (expected {p.expts})")
                    bad = True
                else:
                    clean_axes(f, self.pre)
                    self.log(f"   {hsize(f)}  {n} timesteps  {f}")
        if c.is_pr and not bad:
            # factor-24 guard: European / German annual-mean precipitation is ~1-4 mm/day
            f = self.prod_file(day_pid, f"025{c.regions[0]}" if c.ger_only else "025")
            v = cdo_float(["output", "-timmean", "-fldmean", f])
            if v is None:
                self.log("   WARNING: precipitation plausibility check failed to run")
            else:
                mmd = v * 86400 if c.stat == "mean" else v     # pr flux | tp mm/day
                self.log(f"   {c.channel} plausibility: domain/annual mean {mmd:.2f} mm/day")
                if not 0.3 <= mmd <= 10:
                    self.issue(f"{c.channel} mean {mmd:.3g} mm/day is implausible (expected ~1-4) -- "
                               "the 1D tp files are probably daily "
                               f"{'totals: rerun with ERA5_TP_1D=sum' if not hourly and os.environ.get('ERA5_TP_1D', 'mean') == 'mean' else 'means: rerun with ERA5_TP_1D=mean' if not hourly else 'accumulations since forecast start (hourly fc tree), which need de-accumulation'} --force")
                    bad = True
        if c.code in RAD_RANGE and c.stat == "mean" and not bad:
            f = self.prod_file(day_pid, f"025{c.regions[0]}" if c.ger_only else "025")
            v = cdo_float(["output", "-timmean", "-fldmean", f])
            lo, hi = RAD_RANGE[c.code]
            if v is None:
                self.log("   WARNING: radiation plausibility check failed to run")
            else:
                self.log(f"   {c.channel} plausibility: domain/annual mean {v:.1f} W m-2")
                if not lo <= v <= hi:
                    other = "mean" if os.environ.get("ERA5_RAD_1D", "mean") == "sum" else "sum"
                    self.issue(f"{c.channel} mean {v:.3g} W m-2 is implausible (expected "
                               f"{lo:g}-{hi:g}) -- rerun with ERA5_RAD_1D={other} --force")
                    bad = True
        if not bad:
            if not c.keep_tmp:
                for f in (self.in005, self.in025, self.msk25, self.msk05, *self.tmp_parts):
                    rm(f)
            self.log(f"================= year ok in {fmt_elapsed(time.time() - t0)} =================")
        else:
            self.log(f"year finished WITH PROBLEMS in {fmt_elapsed(time.time() - t0)}; "
                      f"intermediates kept: {self.in025} {self.in005}")
        return not bad
 
 
def _roll_daily():
    """input/slurm-scripts/roll_daily.py (next to this script)"""
    import importlib.util
    path = Path(__file__).resolve().with_name("roll_daily.py")
    spec = importlib.util.spec_from_file_location("roll_daily", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def roll_products(cfg: Cfg) -> bool:
    """--roll: trailing windows of the daily product on the coarse grids, across
    year boundaries (roll_daily.py), one folder per window next to the daily one:
    <BASE>/<stem>_<N>d<op>/era5_<pid>_<stem>_<N>d<op><lev>_<YEAR>_<TAG><suffix>.nc"""
    rd = _roll_daily()
    pid = "dm" if cfg.stat == "mean" else "day"
    op = "sum" if cfg.stat == "sum" else "mean"
    stem = cfg.fstem
    # file templates: the year as the literal {year}
    tpls = [f for f in YearJob(cfg, "{year}").prod_files(pid)
            if f.name.endswith(("_1deg.nc", "_2deg.nc"))]
    if not tpls:
        issue("--roll: no coarse (1deg/2deg) daily products in this mode -- nothing rolled")
        return False
    ok = True
    for src in tpls:
        dst = (cfg.base / f"{stem}_{{lab}}"
               / src.name.replace(f"era5_{pid}_{stem}", f"era5_{pid}_{stem}_{{lab}}", 1))
        for n in cfg.roll:
            lab = f"{n}d{op}"
            log(f"--roll {lab}: {src.name} -> {str(dst).format(year='{year}', lab=lab)}")
            if dry():
                continue
            for y in sorted(cfg.years):
                ok &= rd.roll_year(y, n, op, str(src), str(dst), cfg.force, False)
    return ok


def process_year(cfg: Cfg, year: int) -> tuple:
    try:
        return year, YearJob(cfg, year).run()
    except Exception as exc:                      # keep other years running
        issue(f"[{year}] unhandled exception: {exc!r}")
        return year, False
 
 
# ------------------------------------------------------ SWI quantile mapping
QM_RES = {"025deg": "025", "005deg": "005", "1deg": "1deg", "2deg": "2deg"}
 

def region_key(base: str, r: str) -> str:
    """product key of region r on grid base: 025 -> 025<R>, 1deg -> <R>1deg"""
    return f"{base}{r}" if base in ("025", "005") else f"{r}{base}"
 
 
def _qm_read(path: Path, var: str = ""):
    """(data[t,y,x] float32 with NaN, months[t], lat[y], lon[x], varname)"""
    import numpy as np
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        if not var:
            var = next((n for n, v in ds.variables.items() if v.ndim == 3), "")
            if not var:
                raise ValueError(f"no 3-D variable in {path}")
        v = ds.variables[var]
        v.set_auto_maskandscale(True)
        a = np.ma.filled(v[:].astype("f4"), np.nan)
        t = ds.variables["time"]
        dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
        months = np.array([d.month for d in dates])
        lat = next(ds.variables[n][:] for n in ("lat", "latitude", "rlat", "y") if n in ds.variables)
        lon = next(ds.variables[n][:] for n in ("lon", "longitude", "rlon", "x") if n in ds.variables)
    return a, months, np.asarray(lat), np.asarray(lon), var
 
 
def _qm_align(ref, rlat, rlon, lat, lon):
    """bring the reference onto the product's lat/lon order (or None)."""
    import numpy as np
    if ref.shape[1:] != (lat.size, lon.size):
        return None
    if not np.allclose(rlat, lat, atol=1e-4):
        if np.allclose(rlat[::-1], lat, atol=1e-4):
            ref = ref[:, ::-1, :]
        else:
            return None
    if not np.allclose(rlon, lon, atol=1e-4):
        return None
    return ref
 
 
def swi_qm(cfg) -> bool:
    """Empirical quantile mapping of the daily rzwc products onto a
    reference SWI (per grid cell, per calendar month or whole year). Runs
    after all years are processed: the calibration needs several years."""
    log("=" * 70)
    log(f"SWI quantile mapping: rzwc -> swi, grids {','.join(cfg.swi_res)}, "
        f"calibration {cfg.swi_cal[0]}-{cfg.swi_cal[-1]} ({len(cfg.swi_cal)} years), "
        f"by {cfg.swi_by}")
    log(f"   reference template: {cfg.swi_qm}")
    out_dir = cfg.base / "swi"
    pid = "dm" if cfg.stat == "mean" else "day"
 
    def ref_path(y, key, res, r=""):
        suf = {**FINE_SUF, **COARSE_SUF}[key]         # '_1deg', '_ger16_1deg', '' ...
        return Path(cfg.swi_qm.format(year=y, res=res, suffix=suf,
                                      ger=f"_{r}" if r else ""))
 
    # what to calibrate: --germany-only maps every region on its own (only the
    # crops exist); a full run maps the full grid and crops the regions after
    def qm_targets(res):
        base = QM_RES[res]
        if cfg.ger_only:
            return [(region_key(base, r), r) for r in cfg.regions]
        return [(base, "")]
 
    if dry():
        for res in cfg.swi_res:
            for key, r in qm_targets(res):
                log(f"   DRY: {res}{' ' + r if r else ''}: calibrate on {len(cfg.swi_cal)} "
                    f"year(s), reference e.g. {ref_path(cfg.swi_cal[0], key, res, r)}")
                for y in cfg.years:
                    f = YearJob(cfg, y).prod_file(pid, key)
                    log(f"   DRY: {res} {y}: {f.name} -> {out_dir / f.name.replace(f'_{cfg.fstem}_', '_swi_', 1)}")
        return True
 
    import warnings
    import numpy as np
    import netCDF4
    mk(out_dir)
    qs = np.linspace(0.0, 1.0, 101)
    ok_all = True
 
    for res, key, r in [(res, k, r) for res in cfg.swi_res for k, r in qm_targets(res)]:
        jobs = {y: YearJob(cfg, y) for y in sorted(set(cfg.swi_cal) | set(cfg.years))}
 
        # ---- calibration
        mod, ref, mmon, rmon, grid = [], [], [], [], None
        for y in cfg.swi_cal:
            fm, fr = jobs[y].prod_file(pid, key), ref_path(y, key, res, r)
            if not fm.exists() or not fr.exists():
                issue(f"SWI QM {res}: calibration year {y} skipped -- missing "
                      f"{fm if not fm.exists() else fr}")
                continue
            a, m, lat, lon, _ = _qm_read(fm)
            b, mb, blat, blon, _ = _qm_read(fr, cfg.swi_ref_var)
            b = _qm_align(b, blat, blon, lat, lon)
            if b is None:
                issue(f"SWI QM {res}: reference grid of {fr.name} does not match "
                      f"{fm.name} ({lat.size}x{lon.size}) -- process it on the same grid")
                ok_all = False
                break
            grid = (lat, lon)
            mod.append(a); mmon.append(m); ref.append(b); rmon.append(mb)
        if not mod:
            issue(f"SWI QM {res}: no usable calibration year -- nothing mapped")
            ok_all = False
            continue
        if len(mod) < 10:
            log(f"   NOTE: SWI QM {res}: only {len(mod)} calibration year(s) -- "
                "tail quantiles will be noisy")
        mod, ref = np.concatenate(mod), np.concatenate(ref)
        mmon, rmon = np.concatenate(mmon), np.concatenate(rmon)
        groups = list(range(1, 13)) if cfg.swi_by == "month" else [0]
        qmod, qref = {}, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN (sea) cells
            for g in groups:
                sm = (mmon == g) if g else slice(None)
                sr = (rmon == g) if g else slice(None)
                qmod[g] = np.nanquantile(mod[sm], qs, axis=0)
                qref[g] = np.nanquantile(ref[sr], qs, axis=0)
        del mod, ref
        log(f"   {res}: quantiles from {len(mmon)} model / {len(rmon)} reference days")
 
        # ---- apply to every year of this run
        for y in cfg.years:
            src = jobs[y].prod_file(pid, key)
            dst = out_dir / src.name.replace(f"_{cfg.fstem}_", "_swi_", 1)
            if not src.exists():
                issue(f"SWI QM {res}: {src.name} missing -- year {y} not mapped")
                ok_all = False
                continue
            if dst.exists() and not cfg.force:
                log(f"   {dst.name} exists -- skipped (use -f to redo)")
            else:
                x, mx, lat, lon, vname = _qm_read(src)
                out = np.full_like(x, np.nan)
                for g in groups:
                    sel = (mx == g) if g else np.ones(mx.shape, bool)
                    if not sel.any():
                        continue
                    a, b = qmod[g], qref[g]
                    good = np.isfinite(a).all(0) & np.isfinite(b).all(0)
                    xs = x[sel]
                    o = np.full_like(xs, np.nan)
                    for j, i in zip(*np.nonzero(good)):
                        o[:, j, i] = np.interp(xs[:, j, i], a[:, j, i], b[:, j, i])
                    out[sel] = o
                part = dst.with_name(dst.name + ".part")
                shutil.copyfile(src, part)
                with netCDF4.Dataset(part, "r+") as ds:
                    ds.renameVariable(vname, "swi")
                    v = ds.variables["swi"]
                    v[:] = np.ma.masked_invalid(out)
                    for att in ("units", "long_name", "standard_name"):
                        if att in v.ncattrs():
                            v.delncattr(att)
                    v.units = "1"
                    v.long_name = "Soil wetness index (ERA5 rzwc 0-1 m, quantile-mapped)"
                    v.comment = (f"empirical quantile mapping per grid cell, 101 quantiles, "
                                 f"by {cfg.swi_by}, calibration {cfg.swi_cal[0]}-"
                                 f"{cfg.swi_cal[-1]}, reference {cfg.swi_qm}")
                os.replace(part, dst)
                log(f"   {res} {y}: {dst} ({hsize(dst)})")
            # regional crops of a full run: cut from the mapped full grid
            if not cfg.ger_only:
                for rr in cfg.regions:
                    gsrc = jobs[y].prod_file(pid, region_key(QM_RES[res], rr))
                    gdst = out_dir / gsrc.name.replace(f"_{cfg.fstem}_", "_swi_", 1)
                    if cfg.force or not gdst.exists():
                        if not cdo(f"swi {rr} crop ({res} {y})",
                                   [f"sellonlatbox,{REGIONS[rr][0]}"], [dst], gdst):
                            issue(f"SWI QM {res}: {rr} crop for {y} failed")
                            ok_all = False
    return ok_all
 
 
# -------------------------------------------------------------------- main
def ensure_g025(grid_dir: Path, tmp_dir: Path) -> Path:
    """0.25deg Europe grid (same domain as europe_005deg.txt, 15W-35E,
    34-72N, step 0.25deg -> 201 x 153 cells), auto-generated when absent."""
    g = grid_dir / "europe_025deg.txt"
    if g.exists():
        return g
    if not dry():
        try:
            g.write_text(G025_TEXT)
            log(f"auto-generated 0.25deg Europe grid description: {g}")
            return g
        except OSError:
            pass
    g = tmp_dir / "europe_025deg.txt"
    if not g.exists() and not dry():
        tmp_dir.mkdir(parents=True, exist_ok=True)
        g.write_text(G025_TEXT)
        log(f"auto-generated 0.25deg Europe grid description: {g}")
    return g
 
 
def parse_args() -> tuple:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("positional", nargs="*", help="VAR|CODE <years>")
    ap.add_argument("--daily-only", action="store_true",
                    help="write only the daily product (era5_dm_*/era5_day_*); overrides "
                         "--subdaily / --interval")
    ap.add_argument("--vpd-from", default="", metavar="CODE_T,CODE_TD",
                    help="derive VPD [kPa] after FAO-56 from temperature and dewpoint "
                         "(positional VAR must be 'vpd'; codes e.g. 167,168 = 2t,2d). "
                         "VPD is computed per input timestep, so the daily product is "
                         "the mean of the subdaily VPD (with 1D input: from the daily "
                         "means e0(T)-e0(Td))")
    ap.add_argument("--roll", default="", metavar="N[,N...]",
                    help="after all years: trailing N-day windows of the daily product "
                         "(coarse grids) across year boundaries, e.g. 7,30,90 -> "
                         "<BASE>/tp_30dsum/era5_day_tp_30dsum_*; sum for --stat sum, else "
                         "mean; 365 steps per year (include a spin-up year)")
    ap.add_argument("--stat", choices=STATS, default="mean",
                    help="daily statistic (default mean); max|min|sum read hourly "
                         "data; channel name e.g. 2t + max -> t2max")
    ap.add_argument("--subdaily", action="store_true")
    ap.add_argument("--interval", type=int, default=0, metavar="HOURS",
                    help="n-hourly means; HOURS must be >= 3 (minimum output "
                         "resolution) and divide 24")
    ap.add_argument("--germany-only", action="store_true")
    ap.add_argument("--regions", default=",".join(DEFAULT_REGIONS), metavar="R[,R...]",
                    help="regional crops to write, comma-separated keys of REGIONS "
                         f"({', '.join(f'{k}: {v[0]}' for k, v in REGIONS.items())}); "
                         f"default {','.join(DEFAULT_REGIONS)}. Files carry _<R> "
                         "(_ger, _025deg_ger16, _ger32_2deg, ...)")
    ap.add_argument("--land-only", action="store_true")
    ap.add_argument("--lsm", type=Path)
    ap.add_argument("--lsm-var", default="")
    ap.add_argument("--lsm-threshold", type=float, default=0.5)
    ap.add_argument("--remapbil", action="store_true",default=False)
    ap.add_argument("--remapcon", action="store_true",default=True)
    ap.add_argument("--no-005", dest="no_005", action="store_true", default=True,
                    help="accepted for compatibility; 0.05deg is skipped by default")
    ap.add_argument("--with-005", dest="no_005", action="store_false",
                    help="also produce the 0.05deg products (default: skipped)")
    ap.add_argument("--with-1deg", dest="no_1deg", action="store_false", default=True,
                    help="also produce the 1deg products (default: skipped, only 2deg)")
    ap.add_argument("--no-lowres", dest="no_lowres", action="store_true")
    ap.add_argument("--level", default="", metavar="V",
                    help="select pressure level(s) in hPa (e.g. 850 -> sellevel,85000; "
                         "values >= 1100 are taken as Pa already)")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--zip", type=int, default=4, metavar="N",
                    help="deflate level for the netCDF4 output, 1-9 (default 4); "
                         "0 = uncompressed output (no -z flag at all)")
    ap.add_argument("--swi-qm", default="", metavar="TEMPLATE",
                    help="quantile-map rzwc onto reference SWI files "
                         "(placeholders {year} {res} {ger} {suffix})")
    ap.add_argument("--swi-qm-cal", default="", metavar="YEARS",
                    help="calibration years (default: the run's years)")
    ap.add_argument("--swi-qm-res", default="2deg", metavar="LIST",
                    help="grids to map: 025deg,005deg,1deg,2deg (default 1deg,2deg)")
    ap.add_argument("--swi-qm-by", choices=("month", "none"), default="month")
    ap.add_argument("--swi-ref-var", default="", metavar="NAME")
    ap.add_argument("--keep-intermediate", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cdo commands each year would run; execute and write nothing")
    ap.add_argument("-f", "--force", action="store_true")
    ap.add_argument("--max-parallel", type=int, metavar="N")
    ap.add_argument("--parallel-heavy", type=int, default=0, metavar="N",
                    help="at most N concurrent native-regrid remaps -- the "
                         "memory-heavy GRIB ingest -- independent of "
                         "--max-parallel; 0 = unlimited (default)")
    a = ap.parse_args()
    regions = tuple(dict.fromkeys(r.strip() for r in a.regions.split(",") if r.strip()))
    bad_r = [r for r in regions if r not in REGIONS]
    if bad_r or not regions:
        die(f"invalid --regions {a.regions!r} (choose from {','.join(REGIONS)})")
 
    if a.dry_run:
        os.environ["ERA5_DRY_RUN"] = "1"      # read via dry(); survives process spawn
    if not 0 <= a.zip <= 9:
        die(f"invalid --zip {a.zip} (0 = uncompressed, 1-9 = deflate level)")
    os.environ["ERA5_ZIP"] = f"zip_{a.zip}" if a.zip else ""   # read via zip_lvl()
    if a.parallel_heavy < 0:
        die(f"invalid --parallel-heavy {a.parallel_heavy} (>= 1, or 0 = unlimited)")
    # --daily-only wins over --subdaily / --interval. Applied BEFORE the
    # --interval validation and the 1H auto-switch below, so the input stays
    # on the daily 1D tree and an (ignored) --interval value cannot abort.
    if a.daily_only or os.environ.get("ERA5_DAILY_ONLY") == "1":
        a.daily_only = True
        dropped = (["--subdaily"] if a.subdaily else []) + \
                  ([f"--interval {a.interval}"] if a.interval else [])
        if dropped:
            log(f"NOTE: --daily-only: ignoring {' '.join(dropped)} -- "
                "only the daily product (era5_dm_* / era5_day_*) is written")
        a.subdaily, a.interval = False, 0
    if a.roll in ("", "0"):
        a.roll = ()
    else:
        try:
            a.roll = tuple(_roll_daily().windows_arg(a.roll))
        except argparse.ArgumentTypeError as exc:
            die(f"invalid --roll '{a.roll}': {exc}")
        if a.no_lowres:
            die("--roll works on the coarse (1deg/2deg) products: drop --no-lowres")
    if a.interval and (a.interval < MIN_RES_H or a.interval > 24 or 24 % a.interval):
        die(f"invalid --interval {a.interval} (hours; minimum {MIN_RES_H} "
             "(minimum output resolution), must divide 24)")
    if a.level and not re.fullmatch(r"\d+(,\d+)*", a.level):
        die(f"invalid --level '{a.level}' (pressure level(s) in hPa, e.g. 850)")
    if a.level:
        # GRIB level axis is in Pa: hPa values (< 1100) are converted, Pa passed through
        a.level = ",".join(str(int(v) * 100) if int(v) < 1100 else str(int(v))
                           for v in a.level.split(","))
    if a.max_parallel is None:
        try:
            a.max_parallel = int(os.environ.get("ERA5_MAX_PARALLEL") or 8)
        except ValueError:
            log(f"WARN: invalid ERA5_MAX_PARALLEL='{os.environ.get('ERA5_MAX_PARALLEL')}' -- using 8")
            a.max_parallel = 8
    if a.max_parallel < 1:
        log(f"WARN: invalid --max-parallel {a.max_parallel} -- using 8")
        a.max_parallel = 8
 
    names, years = [], []
    for tok in a.positional:
        (years.extend(expand_years(tok)) if re.match(r"\d{4}", tok) else names.append(tok))
    if len(names) > 1:
        die(f"unexpected argument '{names[1]}'")
    if not names:
        die("no variable given (short name or parameter code)")
    if not years:
        die("no years given")
    var = names[0]

    # ---- --vpd-from CODE_T,CODE_TD: derived VPD (positional VAR = "vpd")
    vpd_from = ()
    if a.vpd_from:
        if var != "vpd":
            die("--vpd-from requires the positional variable 'vpd' "
                "(e.g. process_era5.py vpd 1985-2020 --vpd-from 167,168)")
        pair = [p.strip() for p in a.vpd_from.split(",")]
        if len(pair) != 2 or not all(p.isdigit() for p in pair):
            die("--vpd-from expects CODE_T,CODE_TD (e.g. --vpd-from 167,168)")
        vpd_from = (int(pair[0]), int(pair[1]))

    # ---- resolve short name <-> DKRZ parameter code
    if vpd_from:
        code = vpd_from[0]                           # primary tree: the temperature code
    elif re.fullmatch(r"\d+", var):
        code = int(var)
        var = NAME_OF.get(code, f"c{code:03d}")
    elif var in DERIVED:
        code = DERIVED[var][0][0]                 # first component: folder/tree lookup
    else:
        code = CODE_OF.get(var, 0)
        if not code:
            die(f"short name '{var}' is not in the lookup table -- pass the DKRZ "
                "parameter code instead (e.g. 167 for 2m temperature)")
    code3 = f"{code:03d}"                        # folder/file code, zero-padded
    lev_type = "pl" if code in PL_CODES else "sf"
 
    pool = Path(os.environ.get("ERA5_POOL", "/pool/data/ERA5"))
    set_ = os.environ.get("ERA5_SET", "E5")     # E5 (final, ~3 months lag) or ET (ERA5T)
    base = Path(os.environ.get("ERA5_BASE", "/work/uo1075/u244085/era5_data"))
    grid_dir = Path(os.environ.get("ERA5_GRID_DIR", Path.cwd()))
 
    # ---- statistic + output channel (netCDF variable / file-name stem)
    stat = a.stat
    if code == 228:          # total precipitation: mean -> MPI-GE pr, sum -> tp [mm]
        if stat not in ("mean", "sum"):
            die(f"--stat {stat} is not defined for total precipitation: use mean "
                "(MPI-GE pr, kg m-2 s-1) or sum (daily total tp, mm)")
        channel = "pr" if stat == "mean" else "tp"
    elif stat == "mean":
        channel = var                             # unchanged names for daily means
    else:
        channel = CHANNEL_STEM.get(var, var) + stat   # 2t + max -> t2max
    # daily max/min/sum need hourly data (the 1D tree holds daily MEANS)
    need_hourly = bool(a.subdaily or a.interval or (stat != "mean" and code != 228))
 
    # ---- analysis or forecast tree: forecast parameters (tp, mx2t, ...) live
    # under sf/fc/. ERA5_TYPE=an|fc overrides; an unknown code whose folder
    # only exists in the other tree is found automatically.
    typ = os.environ.get("ERA5_TYPE") or ("fc" if code in FC_CODES else "an")
    if not os.environ.get("ERA5_TYPE"):
        other = "an" if typ == "fc" else "fc"
        here = any((pool / set_ / lev_type / typ / r / code3).is_dir() for r in ("1D", "1H"))
        there = any((pool / set_ / lev_type / other / r / code3).is_dir() for r in ("1D", "1H"))
        if not here and there:
            log(f"NOTE: code {code3} not under {lev_type}/{typ}/ but under {lev_type}/{other}/ -- using {other}")
            typ = other
 
    in_main = Path(os.environ.get("ERA5_IN_MAIN") or pool / set_ / lev_type / typ / "1D")
    alt_set = "ET" if set_ == "E5" else "E5"     # the OTHER stream
    in_alt = Path(os.environ.get("ERA5_IN_ALT") or pool / alt_set / lev_type / typ / "1D")
    era5t_dir = pool / "ET" / lev_type / typ / "1D"   # provisional stream (recent months)
 
    # ---- daily (1D) files are used wherever they suffice. The input switches
    # to the hourly 1H tree only when (a) the products need subdaily data
    # (--subdaily, --interval, --stat max|min|sum) or (b) the variable has no
    # 1D files at all. Explicitly set ERA5_IN_MAIN / ERA5_IN_ALT are ALWAYS
    # respected as is.
    def to_1h(d: Path, pinned: bool):
        if pinned or d.name != "1D" or not years:
            return d, False
        h = d.parent / "1H"
        if not ((h / code3).is_dir() and find_month_files(h, code3, years[0], "01")):
            return d, False
        if need_hourly or not find_month_files(d, code3, years[0], "01"):
            return h, True
        return d, False
 
    in_main_1d = in_main          # keep the 1D path for the tp convention check
    in_main, s1 = to_1h(in_main, bool(os.environ.get("ERA5_IN_MAIN")))
    in_alt, s2 = to_1h(in_alt, bool(os.environ.get("ERA5_IN_ALT")))
    era5t_dir, s3 = to_1h(era5t_dir, False)
    # ---- auto-detect the 1D tp convention (daily MEAN of hourly accumulations
    # vs daily TOTAL) from one sample file: the max cell of a daily total is
    # >= ~0.02 m even in dry months, while a mean of hourly accumulations in
    # m/h never reaches that (0.02 m/h = 480 mm/day). Explicit ERA5_TP_1D wins.
    if code == 228 and not os.environ.get("ERA5_TP_1D") and not s1:
        d = in_main_1d / code3
        sample = sorted(d.glob("*_1D_*.grb"))[:1] if d.is_dir() else []
        if sample:
            v = cdo_float(["output", "-timmax", "-fldmax", sample[0]])
            if v is not None:
                os.environ["ERA5_TP_1D"] = "sum" if v > 0.02 else "mean"
                log(f"   tp 1D convention auto-detected: ERA5_TP_1D={os.environ['ERA5_TP_1D']} "
                    f"(max cell {v:.3g} m in {sample[0].name}); set ERA5_TP_1D to override")
    # the same for accumulated radiation: a daily mean of hourly accumulations
    # stays below ~1.5e6 J m-2 (~400 W m-2 x 3600 s), a daily total of ssrd
    # reaches ~3e7 J m-2 in summer. Explicit ERA5_RAD_1D wins.
    if code in RAD_CODES and stat == "mean" and not os.environ.get("ERA5_RAD_1D") and not s1:
        d = in_main_1d / code3
        sample = sorted(d.glob("*_1D_*.grb"))[:1] if d.is_dir() else []
        if sample:
            v = cdo_float(["output", "-timmax", "-fldmax", "-abs", sample[0]])
            if v is not None:
                os.environ["ERA5_RAD_1D"] = "sum" if v > 5e6 else "mean"
                log(f"   radiation 1D convention auto-detected: ERA5_RAD_1D="
                    f"{os.environ['ERA5_RAD_1D']} (max |cell| {v:.3g} J m-2 in "
                    f"{sample[0].name}); set ERA5_RAD_1D to override")
    switched = [d for d, s in ((in_main, s1), (in_alt, s2), (era5t_dir, s3)) if s]
    why = "--subdaily/--interval/--stat needs subdaily data" if need_hourly \
        else f"no daily 1D files for code {code3}"
    if switched:
        log(f"NOTE: input switched to the hourly 1H tree ({why}): "
            + " ".join(str(s) for s in switched))
    elif need_hourly:
        log(f"NOTE: subdaily data needed but no hourly 1H tree found for code {code} "
            "-- reading the daily 1D tree")
 
    out_dir = base / (channel + ("_fc" if code in (201, 202) else ""))
    tmp_dir = out_dir / "tmp_files"
    g025 = ensure_g025(grid_dir, tmp_dir)
 
    # ---- land-sea mask source (ERA5 lsm: GRIB code 172, time-invariant ->
    # DKRZ pool sf/an/IV/172, fallback sf/an/1D/172; or any --lsm file)
    if a.lsm:
        lsm_file = Path(a.lsm)
    elif os.environ.get("ERA5_LSM_FILE"):
        lsm_file = Path(os.environ["ERA5_LSM_FILE"])
    elif a.land_only:
        lsm_file = Path()
        for d in (pool / set_ / "sf" / "an" / "IV" / "172",
                  pool / alt_set / "sf" / "an" / "IV" / "172",
                  pool / set_ / "sf" / "an" / "1D" / "172",
                  pool / alt_set / "sf" / "an" / "1D" / "172"):
            hits = sorted(d.glob("*.grb")) if d.is_dir() else []
            if hits:
                lsm_file = hits[0]
                break
    else:
        lsm_file = Path()
 
    # ---- optional SWI quantile mapping (validated here, run after all years)
    swi_cal, swi_res = (), ()
    if a.swi_qm:
        if var != "rzwc":
            die("--swi-qm only applies to rzwc (root-zone soil water)")
        if "{year}" not in a.swi_qm:
            die("--swi-qm TEMPLATE needs a {year} placeholder (one reference file per year)")
        try:
            a.swi_qm.format(year=2000, res="1deg", ger="", suffix="_1deg")
        except (KeyError, IndexError, ValueError) as exc:
            die(f"--swi-qm TEMPLATE: bad placeholder ({exc}); allowed: "
                "{year} {res} {ger} {suffix}")
        swi_cal = tuple(sorted(set(expand_years(a.swi_qm_cal)))) if a.swi_qm_cal \
            else tuple(sorted(set(years)))
        swi_res = tuple(r for r in a.swi_qm_res.replace(" ", "").split(",") if r)
        bad = [r for r in swi_res if r not in QM_RES]
        if bad or not swi_res:
            die(f"invalid --swi-qm-res {a.swi_qm_res} (choose from {','.join(QM_RES)})")
        for r in swi_res:
            if (r == "005deg" and a.no_005) or (r == "1deg" and (a.no_1deg or a.no_lowres)) \
               or (r == "2deg" and a.no_lowres):
                die(f"--swi-qm-res {r} is not produced in this run "
                    "(--no-005/--with-005, 1deg default off, --no-lowres)")
        if not a.dry_run:
            try:
                import numpy, netCDF4  # noqa: F401
            except ImportError:
                die("--swi-qm needs the python modules numpy and netCDF4")
 
    remap = "bil" if (a.remapbil and not a.remapcon) else "con"
    native_remap = os.environ.get("ERA5_NATIVE_REMAP", "bil")
    if native_remap not in NATIVE_REMAPS:
        die(f"invalid ERA5_NATIVE_REMAP '{native_remap}' (one of: "
            f"{', '.join(NATIVE_REMAPS)})")
 
    cfg = Cfg(
        var=var, code=code, years=tuple(years), base=base, pool=pool, set=set_,
        lev_type=lev_type, in_main=in_main, in_alt=in_alt, era5t_dir=era5t_dir,
        grid_dir=grid_dir, g025=g025, level=a.level, allow_partial=a.allow_partial,
        land_only=a.land_only, lsm_file=lsm_file, lsm_var=a.lsm_var, lsm_thr=a.lsm_threshold,
        remap=remap, native_remap=native_remap, no_005=a.no_005, no_1deg=a.no_1deg,
        no_lowres=a.no_lowres,
        ger_only=a.germany_only, daily_only=a.daily_only, stat=stat, roll=a.roll, channel=channel,
        comps=DERIVED.get(var, ()), vpd_from=vpd_from,
        subdaily=a.subdaily, interval_h=a.interval,
        force=a.force, keep_tmp=a.keep_intermediate, heavy_par=a.parallel_heavy,
        swi_qm=a.swi_qm, swi_cal=swi_cal, swi_res=swi_res, swi_by=a.swi_qm_by,
        swi_ref_var=a.swi_ref_var)
    return cfg, max(1, a.max_parallel)
 
 
def main() -> int:
    cfg, max_par = parse_args()
    t0 = time.time()
    if shutil.which("cdo") is None:
        die("cdo not found in PATH -- load the CDO module first "
            "(the sbatch wrapper does this; pin with ERA5_CDO_MODULE)")
    mk(cfg.out_dir)
    mk(cfg.tmp_dir)
 
    log("=" * 70)
    if dry():
        log("DRY RUN: nothing is executed, written or deleted; inputs are only read")
    log("ERA5 processing start")
    log(f"  host      : {socket.gethostname()} (PID {os.getpid()})")
    try:
        r = subprocess.run(["cdo", "-V"], capture_output=True, text=True, env=ENV)
        log(f"  cdo       : {(r.stdout or r.stderr).strip().splitlines()[0]}")
    except (OSError, IndexError):
        log("  cdo       : <not found>")
    log(f"  variable  : {cfg.var} (code {cfg.code3}, {cfg.lev_type}-level, "
        f"folder {cfg.in_main}/{cfg.code3})")
    log(f"  years     : {list(cfg.years)} ({len(cfg.years)} total, up to {max_par} in parallel)")
    if cfg.level:
        log(f"  level     : {cfg.level} hPa")
    log(f"  options   : native-regrid=remap{cfg.native_remap} (inline setgridtype,regular on the "
        f"raw GRIB)  coarse-regrid=remap{cfg.remap}  land_only={cfg.land_only} "
        f"stat={cfg.stat} channel={cfg.channel} daily_only={cfg.daily_only} subdaily={cfg.subdaily} interval={cfg.interval_h} ger_only={cfg.ger_only} "
        f"force={cfg.force} no_005={cfg.no_005} no_1deg={cfg.no_1deg} no_lowres={cfg.no_lowres} thr={cfg.lsm_thr} "
        f"allow_partial={cfg.allow_partial} min_res={MIN_RES_H}h "
        f"zip={os.environ.get('ERA5_ZIP') or 'off'} heavy={cfg.heavy_par or 'unlimited'}")
    log(f"  input dirs: {cfg.in_main} | {cfg.in_alt}")
    log(f"  output dir: {cfg.out_dir}  (tmp: {cfg.tmp_dir})")
    log(f"  grid dir  : {cfg.grid_dir}")
    log(f"  lsm file  : {cfg.lsm_file if cfg.has_lsm else '<auto: first code-172 file found in sf/an/IV|1D trees>'}")
    try:
        du = shutil.disk_usage(cfg.out_dir)
        log(f"  disk free : {du.free / 2**30:.0f}G free of {du.total / 2**30:.0f}G")
    except OSError:
        pass
    log("=" * 70)
 
    # only require the grid descriptions that are actually used
    if not cfg.no_005 and not cfg.g005.exists():
        die_file_not_found("grid description 'europe_005deg.txt'", cfg.g005)
    for _, g in cfg.coarse_grids():
        if not g.exists():
            die_file_not_found(f"grid description '{g.name}'", g)
    if cfg.land_only and (not cfg.has_lsm or not cfg.lsm_file.exists()):
        alt = "ET" if cfg.set == "E5" else "E5"
        searched = []
        if cfg.has_lsm:
            searched.append(str(cfg.lsm_file))
        searched += [f"{cfg.pool}/{cfg.set}/sf/an/IV/172/* (invariant tree, "
                     "e.g. E5sf00_IV_INVARIANT_172.grb)",
                     f"{cfg.pool}/{alt}/sf/an/IV/172/*",
                     f"{cfg.pool}/{cfg.set}/sf/an/1D/172/*",
                     f"{cfg.pool}/{alt}/sf/an/1D/172/*"]
        die_file_not_found("land-sea mask (GRIB code 172)", *searched)
    if cfg.land_only:
        prepare_mask(cfg, cfg.g025, cfg.mask025, "0.25deg")
        if not cfg.no_005:
            prepare_mask(cfg, cfg.g005, cfg.mask005, "0.05deg")
 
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
 
    if cfg.roll:
        try:
            rc |= (not roll_products(cfg))
        except Exception as exc:
            issue(f"--roll: unhandled exception: {exc!r}")
            rc = 1

    if cfg.swi_qm:
        if rc and not dry():
            log("NOTE: some years failed -- SWI QM runs for the years whose rzwc products exist")
        try:
            rc |= (not swi_qm(cfg))
        except Exception as exc:
            issue(f"SWI quantile mapping: unhandled exception: {exc!r}")
            rc = 1
 
    log("=" * 70)
    log(f"run summary for {cfg.channel}: {len(cfg.years)} year(s), "
        f"elapsed {fmt_elapsed(time.time() - t0)}")
    log(f"no issues -- all outputs in {cfg.out_dir}" if rc == 0
        else "PROBLEMS occurred -- grep the log for 'ISSUE:'")
    if dry():
        log("DRY RUN finished -- re-run without --dry-run to execute")
    log("=" * 70)
    return int(rc)
 
 
if __name__ == "__main__":
    sys.exit(main())