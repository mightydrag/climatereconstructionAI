#!/usr/bin/env python3
"""
CERRA subdaily -> daily means (+ optional subdaily / n-hourly / daily max / daily min) on 0.05, 1 and 2 deg,
plus a Germany crop.  Python port of pre_process_cerra_indv_years.sh.
 
    process_cerra.py VAR [VAR_IN] <years> [options]
    process_cerra.py VAR <years> --depth-average [--out-var rzwc]
    process_cerra.py rzwc soil_moisture <years> --out-var rzwc --step1-remapbil
                                   (ready daily z-mean files -> direct mode, step 1 bilinear)
    process_cerra.py t2m 1984-2020 --partial-years   (first CERRA year: Sep-Dec 1984)
    process_cerra.py orography <years> --static      (single-timestep field -> daily year)
    process_cerra.py vwp vwiltm 2005 --static --depth-average --depth-weights W1,...,W7 \
                     --fill-missing-nn       (soil property: sea filled from the nearest land cell)
    process_cerra.py vpd <years> --vpd-from relative_humidity,t2m [--vpd-unit kPa]
    process_cerra.py vpd_fao <years> --vpd-from relative_humidity,t2m --vpd-method tminmax
    process_cerra.py vpd_td <years> --vpd-from-daily t2max,t2min,d2m [--daymax --daymin]
                                   (FAO-56 VPD from ALREADY PROCESSED daily products)
    process_cerra.py vpd_td <years> --vpd-from-daily t2max,t2min,dewpoint --land-only \
                     --germany-only --regions ger --no-005deg
                                   (only *_ger_01deg, from the *_ger_01deg sources)
    process_cerra.py t2m 1985-2025 --land-only --daymax --daymin
                                   (default: native -> 0.1deg directly, no 0.05deg,
                                    only the 0.1deg products)
    process_cerra.py t2m 1985-2025 --land-only --lowres
                                   (+ 2deg products, e.g. for the training inputs)
    process_cerra.py t2m 1985-2025 --via-005deg --land-only
                                   (old route: native -> 0.05deg -> 0.1/1/2deg)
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
                               Computed per subdaily step on the native grid,
                               so daily means are means of VPD (VPD is
                               nonlinear in T). RH clamped to [0, 100] %
                               (VPD >= 0); RH given as a fraction (max <= 1.5)
                               and degC/K temperature are detected from the
                               value range.
    --vpd-unit kPa|hPa|Pa      unit of the --vpd-from output (default kPa);
                               written to the units attribute.
    --vpd-method subdaily|tminmax
                               subdaily (default): VPD per subdaily step as
                               above, then averaged. tminmax: FAO-56 daily
                               VPD from the daily Tmax/Tmin of the subdaily
                               temperature (native grid, step 0):
                               es = [e(Tmax) + e(Tmin)] / 2, VPD = es - ea.
                               Products are daily (--interval rejected,
                               --subdaily skipped). --daymax / --daymin
                               give VPDmax = e(Tmax) - ea / VPDmin =
                               e(Tmin) - ea (same daily ea, clamped >= 0;
                               $BASE/<VAR>max, $BASE/<VAR>min). With the
                               default subdaily method --daymax / --daymin
                               are the max / min of the subdaily VPD.
                               Use a distinct VAR (e.g. vpd_fao) so the two
                               methods never share product files.
    --vpd-rh minmax|mean       ea for --vpd-method tminmax: minmax (default)
                               = [e(Tmin)*RHmax + e(Tmax)*RHmin] / 200
                               (FAO-56 eq. 17, RHmax/RHmin = daily max/min
                               of the subdaily RH); mean = RHmean/100 * es
                               (FAO-56 eq. 19).
    --vpd-from-daily TMAX,TMIN,TD
                               FAO-56 daily VPD from products this script
                               has ALREADY WRITTEN: three VAR labels (= the
                               directories $BASE/<label>), e.g.
                               t2max,t2min,d2m = daily max / min of t2m
                               (--daymax / --daymin) and the daily-mean dew
                               point (--dewpoint-from). Each 0.05 / 0.1deg
                               product (Europe and crops) is computed from
                               the sources of the SAME grid/crop:
                               cerra_dm_<label>_<year>_<TAG><suffix>.nc,
                               e.g. ..._ger_01deg -> ..._ger_01deg;
                               es = [e(Tmax) + e(Tmin)] / 2, ea = e(Td)
                               (FAO-56 eq. 12 + 14), VPD = max(es - ea, 0).
                               1deg/2deg are remapped from the finest
                               computed VPD. --regions, --germany-only,
                               --lowres, --no-01deg, --ndays work as
                               usual. Land-masked sources: pass --land-only
                               (and the same --lsm-threshold) so <TAG>
                               (remapcon_land_thr0.5) matches.
                               --daymax / --daymin give VPDmax = e(Tmax) - ea
                               / VPDmin = e(Tmin) - ea. No native input is
                               read; daily products only (see section 11).
    --vpd-src-tag TAG          product tag of the --vpd-from-daily sources
                               (e.g. remapcon_s1bil_land_thr0.5). Default:
                               this run's tag. Masking is inherited from the
                               sources (no mask is applied in this mode).
    --no-005deg                --vpd-from-daily only: no 0.05deg products;
                               the finest grid is 0.1deg (needs the
                               sources' *_01deg files).
    --depth-average          soil variables: average the depth layers into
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
    --shift-time SHIFT         shift the native input timestamps ONCE (in step 0
                               for derived / depth-averaged variables, else in
                               step 1), e.g. --shift-time 1hour shifts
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
    --partial-years            accept a year the input covers only partly,
                               e.g. the first CERRA year (Sep-Dec 1984).
                               The contiguous run of COMPLETE days of YEAR
                               (after --shift-time) is processed; incomplete
                               edge days and steps of other years are cut
                               off in step 1 (seldate). Products then have
                               one step per day of that run (Feb 29
                               dropped) instead of 365. A gap INSIDE the
                               run aborts the year. Whole years are
                               handled exactly as without the option.
    --static                   the input is a STATIC field (e.g. orography,
                               land-sea mask) stored with a single timestep
                               (one hour on the first day). Its first
                               timestep is copied to every day of YEAR
                               (cdo duplicate + settaxis, 12:00 stamps), so
                               the product is a full-year daily file
                               (365 steps after del29feb) like any other
                               variable. If cerra_subdaily_<VAR_IN>_<YEAR>_
                               temporary.nc is missing, any year's file
                               cerra_subdaily_<VAR_IN>_*_temporary.nc is
                               used (static = same for every year).
                               Not combinable with --uv-from /
                               --dewpoint-from / --split-from / --interval;
                               --subdaily / --daymax / --daymin are skipped
                               automatically (input is daily).
    --fill-missing-nn          fill missing cells (e.g. the sea of a soil
                               field such as the wilting point) with the
                               value of the NEAREST valid cell (cdo
                               setmisstonn) on the NATIVE grid, after step
                               S / step 0 and before any remap, so the
                               products have no missing values. With
                               --static the fill runs once on the single
                               timestep. Product and intermediate names
                               carry _nnfill. Not combinable with
                               --land-only (it would mask the sea again).
                               Missing values must be flagged as such in
                               the input (_FillValue / missing_value);
                               bare NaNs are not seen by cdo.
                               With --depth-average the layers are first
                               averaged over the layers that exist in each
                               cell (shallow soils have no deep layers),
                               and only the 2-D average is filled.
                               (All products keep only time/lat/lon: bounds
                               variables such as time_bnds with their bnds
                               dimension and singleton axes such as depth
                               are removed.)
 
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
                               $BASE/tpmax/cerra_dm_tpmax_*. The field name
                               inside the files follows the same rule
                               (t2m -> t2max, tp -> tpmax, u -> umax). Feb 29 is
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
 
    --ndays N[,N...]           ALSO write trailing N-day windows of the
                               daily means: day d = statistic over the daily
                               means d-N+1..d, so the files keep 365 steps
                               and match the dm files (e.g. rzwc targets)
                               day by day. The window goes into the variable
                               label of the file name, like --daymax:
                               cerra_dm_<VAR>_<N>d<op>_<year>_... in their
                               own directory $BASE/<VAR>_<N>d<op>
                               (tp --ndays 30 --ndays-op sum ->
                               $BASE/tp_30dsum/cerra_dm_tp_30dsum_2020_*),
                               on every grid/crop the dm files exist on;
                               field renamed <field>_<N>d<op> (tp_30dsum).
                               Runs as phase 2 after all years; the window
                               at the start of a year uses the last N-1
                               days of YEAR-1's dm file. Without it (first
                               year of the record) those days use the
                               shorter window (ISSUE line in the log).
    --ndays-op mean|sum        statistic of the --ndays windows: mean
                               (default), sum (accumulation), or mean,sum.
 
  grids and crops
    --germany-only             produce ONLY the Germany products (every
                               region of --regions), box+3deg margin as
                               coarse-remap source, so values match a
                               full-grid run exactly.
    --regions R[,R...]         regional crops to write (default ger,ger16,ger32):
                               ger   = original box 4-16E, 46-56N (*_ger*)
                               ger16 = 16x16 deg, cell edges 2-18E, 43-59N
                                       (*_ger16*, 0.1deg 160x160, 2deg 8x8)
                               ger32 = 32x32 deg Central Europe, cell edges
                                       6W-26E, 35-67N (*_ger32*, 0.1deg
                                       320x320, 1deg 32x32, 2deg 16x16)
    --lowres [GRIDS]           ALSO write coarse products (and their crops):
                               --lowres = 2deg, --lowres 1deg,2deg = both.
                               DEFAULT: none -- only the 0.1deg products. The
                               2deg products are what 2a_grid_change_cerra_ger.py
                               turns into the training inputs, so input
                               variables need --lowres.
    --no-lowres                no coarse products (the default; kept for old
                               job scripts, overrides --lowres).
    --no-01deg                 do NOT write the 0.1deg products. By default
                               (since change 17) every run writes them on top
                               of the usual ones (cerra_*_01deg and
                               _ger_01deg variants of every product); needs
                               europe_01deg.txt in CERRA_GRID_DIR. Independent
                               of --no-lowres. Computed from the 0.05deg
                               product via remapcon/bil, like the other
                               coarse grids; the land mask is inherited.
                               Re-running a finished variable adds missing
                               0.1deg products from the 0.05deg products
                               (no native remap).
    --01deg                    accepted for old job scripts; no-op (default).
    --direct-01deg             DEFAULT (explicit flag kept for old job
                               scripts). The finest grid is 0.1deg: step 1 remaps the
                               NATIVE grid directly to 0.1deg (no 0.05deg
                               intermediate, no 0.05deg products), the land
                               (and orography) mask is built on 0.1deg, and
                               1deg/2deg are remapped from the 0.1deg
                               products. Faster, much less memory, one
                               conservative remap instead of two. Product,
                               intermediate and mask names carry
                               remap<m>_d01 (cerra_dm_t2m_2020_remapcon_d01_
                               land_thr0.5_ger_01deg.nc), so they never mix
                               with / are never skipped as 0.05deg-route
                               files. Values differ slightly from those,
                               mostly at coasts (mask made on 0.1deg).
                               Needs europe_01deg.txt; not with --no-01deg.
                               With --vpd-from-daily: reads the _d01 sources.
    --via-005deg               the previous default route: native -> 0.05deg
                               (step 1), 0.1/1/2deg remapped from the 0.05deg
                               products, masks on 0.05deg, names WITHOUT _d01
                               (re-runs / extensions of existing 0.05deg-route
                               data). Implied by --no-01deg and by --no-005deg
                               (--vpd-from-daily) unless --direct-01deg is given.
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
 
=============================================================================
METHODS
=============================================================================
Sections: 1 processing chain, 2 inputs and years, 3 time handling,
4 derived variables (step 0), 5 remapping, 6 temporal products,
7 N-day windows, 8 Germany products, 9 masks, 10 output and robustness,
11 vapour pressure deficit.

1. PROCESSING CHAIN (per year, years in parallel)
     step S  --static only: single timestep -> one copy per day of YEAR
     staging --split-from / mislabeled input: cut YEAR out of a chunk
     step 0  derived variable (wind u,v / dew point / VPD / depth average)
             on the NATIVE grid, at the input's own time resolution
     step 1  native grid -> 0.05deg (remap), Feb 29 removed, timestamps
             sorted (only if needed) and shifted (--shift-time), optional
             rename (--out-var), optional nearest-neighbour fill of missing
             cells BEFORE the remap (--fill-missing-nn; with --static in
             step S) -> clean 0.05deg intermediate
     step 1b --germany-only: crop the intermediate to the Germany box and
             to the box + 3deg margin
     step 2  temporal products on 0.05deg (daily mean, max, min, n-hourly,
             subdaily), land mask applied here with --land-only
             Steps 0/1 run ONLY if a step-2 product is missing; a finished
             subdaily 0.05deg product (cerra_sub_*) replaces the
             intermediate as the step-2 source (no native remap)
     step 3  coarse grids (0.1 / 1 / 2deg) remapped from the step-2 products
     step 4  Germany crops of every grid
     phase 2 --ndays: trailing N-day windows, after ALL years are done
             (each year needs the previous year's daily means); --lags /
             --leads: daily means of the previous / next day(s)
   Rule behind the order: every NONLINEAR operation (wind direction,
   humidity/temperature formulas, layer weighting) happens first, on the
   original grid and time steps; only linear operations (conservative
   remap, means, sums) follow, so their order does not matter for means.

2. INPUTS AND YEARS
   * Input file: cerra_subdaily_<VAR_IN>_<YEAR>_temporary.nc, searched in
     CERRA_IN_MAIN, then CERRA_IN_ALT (first hit wins).
   * Completeness: the timestep count must be a whole number of days of
     YEAR (n % 366 == 0 in leap years, or n % 365 == 0); steps/day = n /
     days. Otherwise the year is aborted before the expensive remap.
   * --partial-years: a year that is only partly covered (first CERRA year
     starts on 1984-09-01) is accepted instead: the time axis is read, the
     --shift-time applied, and the contiguous run of complete days of YEAR
     (the most common step count per date = steps/day) is kept. Partial
     edge days / other-year steps are cut with seldate in step 1; a
     missing or incomplete day inside the run aborts the year. All
     products of such a year have (days - Feb 29) daily steps, e.g. 122
     for Sep-Dec 1984. With --split-from the chunks are tried first; the
     partial year is the fallback (the chunk with the most complete days).
     --static fields are still expanded to the whole year.
   * Year healing: if the located file does not cover YEAR cleanly (wrong
     count, or YEAR outside the years in its time axis), YEAR is cut out of
     it with cdo selyear and re-checked.
   * --split-from PATTERN: if no per-year file exists, chunk files from the
     pattern(s) are tried with {year} = YEAR, YEAR-1, YEAR+1 (chunks may
     straddle year boundaries); the
     first one that yields a complete year is used. --split-shift is
     applied to the chunk BEFORE selyear, so boundary hours land in the
     right year.
   * --static: the FIRST timestep of a time-invariant field (orography,
     land-sea mask) is copied to every day of YEAR (cdo duplicate +
     settaxis, stamps at 12:00) -> a normal daily input. If YEAR's file is
     missing, any year's file is used (the field is the same every year).

3. TIME HANDLING
   * --shift-time SHIFT (cdo shifttime): a bare value shifts BACKWARDS
     ('1hour' -> '-1hour'), e.g. to undo the +1 h valid-time offset of
     CERRA GRIB downloads so that each hour falls into the right day.
     Applied exactly once: in step 0 for derived / depth-averaged
     variables (before the daily aggregation inside step 0, where there
     is one), otherwise in step 1.
   * Sorting: timestamps are checked once and sorted only if they are not
     monotonic (step 0 sides / step 1).
   * Feb 29 is REMOVED (del29feb) in step 1, so every product has 365 days
     per year and files of different years / variables line up day by day.
     Products therefore have no Feb 29; leap-year totals over the year
     miss that day.

4. DERIVED VARIABLES (step 0, native grid, input time resolution)
   Direct mode (no derive option): the input variable is used as is;
   --out-var NAME renames it (e.g. GRIB shortName vsw -> rzwc).

   4a. Wind components (--uv-from SPD,DIR)
       Meteorological convention (DIR = direction the wind blows FROM,
       degrees clockwise from north):
           u = -SPD * sin(DIR),   v = -SPD * cos(DIR)
       (DIR converted to radians.) Computed per timestep BEFORE averaging:
       direction is circular (the mean of 350 deg and 10 deg is not 180
       deg), while u and v average linearly. Two files per product, one for
       u and one for v. Checks: both inputs must have the same number of
       timesteps; a direction range outside [0, 360] raises an ISSUE
       (radians instead of degrees?).

   4b. Dew point (--dewpoint-from RH,T)
       Inverse Magnus formula, Tc = temperature in degC:
           g  = ln(RH / 100) + 17.625 * Tc / (243.03 + Tc)
           Td = 243.03 * g / (17.625 - g)                  [degC]
       Output in K if the input temperature is in K (Td + 273.15), else in
       degC (unit detected from the value range, see section 11).
       RH is clamped to >= 0.01 % so ln() is defined; there is NO upper
       clamp and NO fraction detection: RH must be in percent (a maximum
       above 105 raises an ISSUE).

   4c. Vapour pressure deficit (--vpd-from RH,T): see section 11.

   4d. Depth average (--depth-average, soil variables)
       Weighted mean over the soil layers into ONE field:
           X = sum_i(w_i * x_i) / sum_i(w_i)
       Weights, in order of priority:
           1. --depth-weights W1,...,Wn (must match the layer count)
           2. 8 layers: standard soil weights 0.01,0.03,0.06,0.1,0.2,0.2,
              0.2,0.2 (sum 1)
           3. layer thickness from the depth coordinate's bounds
           4. equal weights (ISSUE line)
       Two input layouts: one variable with a depth axis (layers taken out
       one by one with sellevidx) or one variable per layer (swvl1, swvl2,
       ...: same name stem, layer number at the end). A single layer is
       passed through (renamed only). Field name: --out-var (default VAR).
       Plausibility: for soil-moisture names a maximum above 1.5 raises an
       ISSUE (percent instead of m3/m3?).

5. REMAPPING
   * Step 1 (native -> 0.05deg): remapcon (first-order conservative,
     area-weighted: preserves area means and totals) by default;
     --remapbil = bilinear interpolation everywhere. --step1-remapbil =
     bilinear ONLY for step 1, for projected/curvilinear inputs without
     cell corners, where remapcon aborts; such runs are tagged
     remapcon_s1bil in all file names.
   * Steps 3/4: coarse grids (--01deg, 1deg, 2deg) are remapped FROM the
     0.05deg products with the global method, not from the native grid.
     For daily MEANS the order does not matter (both operations are
     linear). For daily MAX / MIN it does: a coarse-grid max is the area
     mean of the 0.05deg daily maxima, not the max of the coarse-cell mean
     series -- usually what you want for fields like peak temperature.
     Likewise the 0.05deg max/min are taken from the already remapped
     subdaily fields.
   * Default (--direct-01deg): the same chain with 0.1deg as the finest grid: step 1
     remaps native -> 0.1deg, step 2 runs on 0.1deg, steps 3/4 remap /
     crop 1deg/2deg from the 0.1deg products; masks are built on 0.1deg.
     Files carry remap<m>_d01. --via-005deg: the 0.05deg chain described
     above, files without _d01.
   * Grids: CERRA_GRID_DIR/europe_005deg.txt, europe_01deg.txt,
     europe_1deg.txt, europe_2deg.txt (cdo grid descriptions).
   * --parallel-heavy N limits how many step-1 remaps run at the same time
     (the memory-heavy part); the other steps keep --max-parallel.

6. TEMPORAL PRODUCTS (step 2, from the 0.05deg intermediate)
     product      option        cdo operator           steps/year  file
     daily mean   (always)      daymean                365   cerra_dm_<VAR>_*
     daily max    --daymax      daymax                 365   cerra_dm_<VAR>max_*
     daily min    --daymin      daymin                 365   cerra_dm_<VAR>min_*
     n-hourly     --interval H  timselmean,k           365*24/H  cerra_<H>h_<VAR>_*
     subdaily     --subdaily    copy                   365*spd   cerra_sub_<VAR>_*
   * k = H * (steps per day) / 24: --interval is in HOURS and converted to
     timesteps from the real input resolution (3-hourly + --interval 6 ->
     timselmean,2). H must divide 24 and be a whole number of steps.
   * max/min: label = VAR with a trailing 'm' removed + max/min (t2m ->
     t2max), own directory $BASE/<label>, field renamed the same way.
   * Already-daily input (1 step/day): --daymax / --daymin / --subdaily are
     skipped (they would duplicate the daily mean); --interval is an error.

7. N-DAY WINDOWS (--ndays N[,N...], --ndays-op mean|sum, phase 2)
   Trailing windows built from the finished daily means of the same grid:
       value(d) = mean (or sum) of daily means d-N+1 .. d
   (cdo runmean/runsum with CDO_TIMESTAT_DATE=last, so each value is
   stamped with the LAST day of its window). The last N-1 days of YEAR-1
   are prepended, so the year keeps 365 steps and day 1 has a full window.
   Without a complete YEAR-1 file (first year of the record) the first
   N-1 days use the k available days: mean = mean of the k days, sum =
   sum of the k days scaled by N/k (an extrapolation; ISSUE line).
   YEAR-1 is only prepended if its file ends on Dec 31 and YEAR's starts
   on Jan 1 (a --partial-years first year that runs to Dec 31 counts); a
   partial year itself starts with the shorter windows and keeps the step
   count of its dm file.
   Masks and remaps are inherited from the daily means (mean and sum are
   linear). Files: $BASE/<VAR>_<N>d<op>/cerra_dm_<VAR>_<N>d<op>_<YEAR>_*,
   field <field>_<N>d<op>.

7b. LAGGED / LED DAYS (--lags K[,K...], --leads K[,K...], phase 2)
   The daily means of another day, stamped with day d, as input channels for
   the neighbouring days (instead of an LSTM window):
       lag K : value(d) = daily mean of d-K    (--lags 1  -> <VAR>_lag1)
       lead K: value(d) = daily mean of d+K    (--leads 1 -> <VAR>_lead1)
   Day steps of the dm files (Feb 29 already dropped), so Mar 1's lag1 is
   Feb 28. The last K days of YEAR-1 (lag) or the first K days of YEAR+1
   (lead) cross the year boundary; they are used only if that file directly
   adjoins YEAR (Dec 31 / Jan 1). Without it the first (lag) or last (lead)
   K days take the nearest day of YEAR itself (ISSUE line). Each value keeps
   YEAR's time axis (365 steps, aligned with the dm files). Files:
   $BASE/<VAR>_lag<K>/cerra_dm_<VAR>_lag<K>_<YEAR>_*, field <field>_lag<K>
   (lead: _lead<K>). MPI-GE counterpart: variables.py "lag" entries
   (notebooks/mpige_preprocess.py).

7c. START-DAY RELABELING OF ACCUMULATIONS (--relabel-start, phase 2)
   CERRA stamps its 24 h precipitation total with the END of the window: the
   value of day d is 06 UTC d-1 -> 06 UTC d (18 h of them on d-1). With
   --relabel-start every total moves to the day its window STARTS on (the
   1-day shift / majority-day convention):
       <VAR>_startday(d) = dm(d+1) = 06 UTC d -> 06 UTC d+1
   Same machinery as --leads 1 (YEAR+1's first day supplies Dec 31), own
   product $BASE/<VAR>_startday/cerra_dm_<VAR>_startday_<YEAR>_*, field
   <field>_startday. The last year of the record needs the first day of the
   following year (e.g. the 1 Jan 2026 06 UTC total for 31 Dec 2025: process
   2026 with --partial-years); without it 31 Dec keeps its own (end-stamped)
   value and an ISSUE line is written.

8. GERMANY PRODUCTS
   * Regions (REGIONS, selected with --regions, default both), each cut
     from every grid (_<R>, _<R>_01deg, _<R>_1deg, _<R>_2deg):
       ger   : the original box 4-16 E, 46-56 N (sellonlatbox 4,16,46,56)
       ger16 : 16 x 16 deg, cell edges 2-18 E, 43-59 N (sellonlatbox
               1.99,17.96,42.99,58.96: the bounds sit half a cell inside
               because sellonlatbox keeps cell CENTRES and includes the box
               edges): 320x320 at 0.05deg, 160x160 at 0.1deg (5 clean U-Net
               halvings), 16x16 at 1deg, 8x8 at 2deg.
   * Crop-box stamp: every regional file (products, N-day products, masks)
     carries the global attribute crop_box = the box it was cut with. A
     file with another crop_box counts as stale and is re-cut; files
     without one (older runs) are valid only for 'ger', the box the old
     script always used. Changing a box in REGIONS therefore needs no
     --force: the next run re-crops from the
     existing Europe products. Steps 0/1 (native remap) run ONLY if a
     0.05deg Europe product is missing, so a re-crop costs minutes, not a
     reprocessing (the native input file is still opened for its timestep
     count). Needs netCDF4; without it the check is skipped (warning).
   * --germany-only: only the regional products are made. The coarse
     regional grids are remapped from the region's box + 3 deg margin and
     cropped afterwards, so the border cells see the same
     source cells as in a full-grid run and the values match it. This mode
     has no Europe products to crop from: a changed box there means the
     full step 0/1 again.

9. MASKS
   * Land mask (--land-only / --mask-only): the land-sea mask (--lsm,
     variable --lsm-var) is remapped to 0.05deg with the STEP-1 method
     and binarized: land = fraction >= --lsm-threshold (default 0.5).
     With --land-only it is applied in step 2 (cdo ifthen: sea cells
     become missing). Coarse products inherit it through the remap (sea
     cells enter it as missing values). Product names get _land_thr<t>.
     Sanity check: no land points -> abort; land share outside 10-60 %
     -> ISSUE.
   * Coarse land masks (mask_land_..._01deg/_1deg/_2deg.nc): the land-sea
     fraction remapped directly to that grid and binarized at the same
     threshold. They are FILES for masking external data; the coverage
     of the pipeline's own coarse products follows from the 0.05deg mask
     and can differ slightly at coasts.
   * Orography mask (--orog-max M, file --orog / --orog-var): cells with
     elevation <= M m (lec on the remapped orography); with --land-only /
     --mask-only ANDed with the land mask. Coarse copies = remapped 0.05deg
     mask, kept where >= 0.5 (majority). NEVER applied to the products --
     only written as files for masking other data.
   * Per-variable copy (cerra_mask_<VAR>_*.nc, + _ger): the 0.05deg mask
     with its field renamed to the variable's field name(s), so it can be
     used directly against the products.

10. OUTPUT AND ROBUSTNESS
   * netCDF4, deflate level --zip (default 4, 0 = uncompressed).
   * Every file is written as <file>.part and renamed when complete, so a
     killed job never leaves a half-written file that looks finished.
   * A product counts as done if it exists with the expected number of
     timesteps (and, for max/min, the renamed field name); done products
     are skipped, so an interrupted run can simply be restarted.
     -f / --force-data / --force-mask redo products and/or masks.
   * Failed cdo calls are retried (3 attempts, growing pauses) unless the
     error is deterministic (syntax error, abort, missing cell corners);
     kills by a signal are explained in the log (OOM, time limit, ...).
   * Axis cleanup: singleton dimensions (e.g. height), scalar coordinates
     and dangling 'coordinates' attributes are removed, leaving time /
     lat / lon + the data variable.
   * --dry-run prints every cdo command without running anything.

11. VAPOUR PRESSURE DEFICIT (VPD)
  Inputs: relative humidity (RH, %) and 2 m temperature (T), both SUBDAILY
  (e.g. 3-hourly CERRA), given as --vpd-from RH,T (download name components,
  e.g. --vpd-from relative_humidity,t2m). All VPD formulas run in step 0 on
  the NATIVE grid, before any remap or time aggregation: VPD is nonlinear
  in T, so it must never be built from already averaged or remapped T/RH.

  Saturation vapour pressure (all methods, Magnus form, T in degC):
      e0(T) = 6.1094 hPa * exp(17.625 * T / (243.03 + T))
  (coefficients after Alduchov & Eskridge 1996, the same as --dewpoint-from;
  FAO-56 uses 0.6108 kPa / 17.27 / 237.3 -- differences < 0.5 %).

  Input checks (all methods):
    * RH is clamped to [0, 100] %, so supersaturation never gives VPD < 0.
    * RH stored as a fraction (max <= 1.5) is scaled to percent.
    * Kelvin vs degC is detected from the temperature range (min > 150 ->
      K; max < 60 -> degC; else ISSUE line, Kelvin assumed).
    * the output unit (--vpd-unit kPa|hPa|Pa, default kPa) is written to the
      'units' attribute.

  METHOD 1: subdaily (default, --vpd-method subdaily)
    VPD is computed for EVERY subdaily timestep from that step's T and RH:
        VPD(t) = e0(T(t)) * (1 - RH(t) / 100)
    and then aggregated like any other variable:
      product          option        value per day
      daily mean       (always)      mean of the subdaily VPD(t)
      daily maximum    --daymax      max  of the subdaily VPD(t)
      daily minimum    --daymin      min  of the subdaily VPD(t)
      subdaily         --subdaily    VPD(t) itself
      n-hourly mean    --interval N  mean over N hours
      N-day windows    --ndays N     trailing mean/sum of the daily means
    The daily MAXIMUM VPD is therefore the highest VPD actually reached at
    any timestep of the day, with the real humidity at that hour (usually
    the early afternoon). Resolution is limited by the input step: with
    3-hourly data the true peak between two steps can be missed slightly.
    Example:
      process_cerra.py vpd 1985-2020 --vpd-from relative_humidity,t2m --daymax --daymin
        -> $BASE/vpd/cerra_dm_vpd_*      (field vpd,    daily mean)
           $BASE/vpdmax/cerra_dm_vpdmax_*  (field vpdmax, daily max)
           $BASE/vpdmin/cerra_dm_vpdmin_*  (field vpdmin, daily min)

  METHOD 2: FAO-56 daily (--vpd-method tminmax)
    The subdaily T and RH are first reduced to DAILY values on the native
    grid: Tmax / Tmin = daily max / min of T, and RHmax / RHmin = daily
    max / min of RH (or RHmean = daily mean). Then (Allen et al. 1998,
    FAO Irrigation and Drainage Paper 56):
        es  = [e0(Tmax) + e0(Tmin)] / 2                      (FAO-56 eq. 12)
        ea  = [e0(Tmin) * RHmax + e0(Tmax) * RHmin] / 200    (eq. 17, --vpd-rh minmax, default)
        ea  = RHmean / 100 * es                              (eq. 19, --vpd-rh mean)
        VPD = max(es - ea, 0)
    With --daymax / --daymin, using the SAME daily ea:
        VPDmax = max(e0(Tmax) - ea, 0)
        VPDmin = max(e0(Tmin) - ea, 0)
    so that VPD = (VPDmax + VPDmin) / 2 whenever neither is clamped.
    Assumption: ea (the absolute humidity) is constant over the day; only
    the saturation pressure follows the temperature cycle.
    Constraints: all products are daily -- --interval is rejected,
    --subdaily is skipped; the input must be subdaily (Tmax/Tmin need more
    than one step per day).
    Example:
      process_cerra.py vpd_fao 1985-2020 --vpd-from relative_humidity,t2m \\
                       --vpd-method tminmax --daymax --daymin
        -> $BASE/vpd_fao/, $BASE/vpd_faomax/, $BASE/vpd_faomin/

  METHOD 3: FAO-56 daily from processed products (--vpd-from-daily TMAX,TMIN,TD)
    Uses the finished daily products of earlier runs instead of the native
    subdaily T/RH (no native input, no step 0/1). 0.05deg and 0.1deg products
    are computed pointwise from the sources of the same grid/crop; 1deg/2deg
    are remapped from the finest computed VPD (0.1deg with --no-005deg):
        es  = [e0(Tmax) + e0(Tmin)] / 2          (FAO-56 eq. 12)
        ea  = e0(Td)                             (FAO-56 eq. 14, Td = daily mean dew point)
        VPD = max(es - ea, 0)
        VPDmax = max(e0(Tmax) - ea, 0), VPDmin = max(e0(Tmin) - ea, 0)  (--daymax / --daymin)
    Same Magnus constants as --dewpoint-from, so e0(Td) = RH/100 * e0(T)
    holds exactly per timestep. Deviations from METHOD 2:
      * ea = e0(mean Td) <= mean e0(Td) (convexity): ea slightly low, VPD
        slightly high (typically ~1 %, Td has a small diurnal cycle).
      * e0 is applied AFTER the remap (inputs are already remapped).
        Negligible at 0.05 / 0.1deg (CERRA ~5.5 km); 1deg/2deg are remapped
        FROM the computed VPD, never computed from coarse Tmax/Tmin (that
        would underestimate es -- convexity). With --germany-only their
        border cells see only the box (no margin).
      * no mask is applied: the products inherit the sources' land mask.
    The three sources must have the same step count and dates (Feb 29 is
    already removed; partial years work if all three cover the same days).
    Temperature units (K / degC) are detected per source from the value range.
    Example:
      process_cerra.py vpd_td 1985-2020 --vpd-from-daily t2max,t2min,d2m --daymax --daymin
        -> $BASE/vpd_td/, $BASE/vpd_tdmax/, $BASE/vpd_tdmin/

  Which method?
    * subdaily: the most direct estimate from the reanalysis; its daily max
      is the real hourly peak. Preferred when the data are subdaily anyway.
    * tminmax: the standard agronomic / FAO-56 definition (reference
      evapotranspiration, crop models, station-based comparisons, datasets
      that only provide Tmax/Tmin). Its daily mean is usually somewhat
      HIGHER than the subdaily mean, because e0 is convex: averaging e0 at
      Tmax and Tmin overestimates the day's mean saturation pressure. Its
      VPDmax assumes the morning-to-afternoon ea stays constant and is
      therefore often higher than the subdaily max on days when the air
      dries out in the afternoon, and lower when it moistens.
    * --vpd-rh minmax vs mean: FAO-56 recommends eq. 17 (RHmax/RHmin) when
      both are available, which is always the case with subdaily input.

  Naming notes:
    * product file names do not contain the method: use a different VAR
      per method (vpd vs vpd_fao), otherwise a run with one method treats
      the other method's finished files as complete and skips them.
    * the max/min label strips a trailing 'm' from VAR (t2m -> t2max), so
      avoid VAR names ending in 'm' (vpd_tmm -> vpd_tmmax).
    * method 2 intermediates carry _tminmax_rh<minmax|mean>[_dxdn] in their
      names, so runs with different settings never reuse each other's
      temporary files.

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
#      The completion / reuse checks follow the new locations (old
#      cerra_dx_* / cerra_dn_* files are no longer detected).
#      UPDATE: the field name inside the dx/dn files is now renamed with
#      the same rule (t2m -> t2max / t2min, tp -> tpmax, u/v -> umax/vmax);
#      existing dx/dn files with the old field name count as incomplete and
#      are rewritten on the next run.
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
#  11. NEW OPTION: --static
#      static single-timestep inputs (orography, land-sea mask, ...) are
#      expanded to a full year of daily steps before step 0/1 (first
#      timestep copied to every day: cdo duplicate + settaxis at 12:00),
#      then processed like any daily input -> cerra_dm_<VAR>_<YEAR>_* with
#      365 steps. Falls back to any year's input file if YEAR's is missing.
#  12. NEW OPTIONS: --ndays N[,N...] / --ndays-op mean|sum|mean,sum
#      trailing N-day running mean / accumulation of the daily means
#      (CDO_TIMESTAT_DATE=last, runmean/runsum), 365 steps per year aligned
#      with the dm files; YEAR-1's dm file fills the window across the year
#      boundary. Phase 2 after all years. Field renamed <field>_<N>d<op>;
#      files cerra_dm_<VAR>_<N>d<op>_<year>_* in $BASE/<VAR>_<N>d<op>.
#  13. NEW OPTIONS: --vpd-from RH,T / --vpd-unit kPa|hPa|Pa
#      vapour pressure deficit VPD = es(T) * (1 - RH/100) (Magnus, same
#      constants as --dewpoint-from), derived in step 0 on the native
#      subdaily grid -- BEFORE remap and daily averaging, because VPD is
#      nonlinear in T. RH clamped to [0,100] %, fraction RH and degC
#      detected from the value range; units attribute set (default kPa).
#      --vpd-method tminmax (+ --vpd-rh minmax|mean): FAO-56 daily VPD from
#      Tmax/Tmin (daymax/daymin of the subdaily T on the native grid),
#      es = [e(Tmax)+e(Tmin)]/2, ea from RHmax/RHmin (eq. 17) or RHmean
#      (eq. 19); daily products only. --daymax / --daymin then give
#      VPDmax = e(Tmax) - ea and VPDmin = e(Tmin) - ea (computed in step 0
#      as extra fields of the daily intermediate, picked per product).
#  14. FIX: --shift-time with a derived / depth-averaged variable
#      (--uv-from, --dewpoint-from, --vpd-from, --depth-average) shifted the
#      timestamps TWICE (step 0 and step 1). Now step 1 shifts only in direct
#      mode. Products made before with that combination are shifted by 2x
#      SHIFT; regenerate them with --force-data.
#  15. DOCS: METHODS section in the module docstring (--help) describing
#      every processing method.
#  16. Germany box enlarged to 16 x 16 deg (cell edges 2-18E, 43-59N;
#      BOX = 1.99,17.96,42.99,58.96 so sellonlatbox gives exactly 160x160
#      at 0.1deg and 8x8 at 2deg), margin = box + 3deg. Since change 18
#      this box is the region ger16; ger keeps the original box.
#      Germany files are stamped with the global attribute crop_box; files
#      with another / no crop_box count as stale and are re-cut on the next
#      run (products, N-day products, land/orography masks, per-variable
#      masks) -- no --force needed after a box change.
#      Steps 0/1 (native -> 0.05deg) now run only if a 0.05deg Europe
#      product (or, with --germany-only, a Germany product) is missing or
#      stale: re-cropping / adding coarse grids reuses the finished 0.05deg
#      products instead of redoing the expensive remap.
#  17. 0.1deg products are written by DEFAULT (--no-01deg disables; --01deg
#      is a no-op kept for old job scripts). A finished variable re-run gets
#      its missing 0.1deg products from the 0.05deg products (no native remap).
#      Subdaily reuse: if the step-1 intermediate is gone but the complete
#      subdaily 0.05deg product cerra_sub_* exists, new temporal products
#      (--daymax / --daymin / --interval) are built from it instead of
#      redoing steps 0/1. uv cleanup now also removes the 0.1deg work files.
#  18. Two Germany crops side by side (REGIONS, --regions, default both):
#      'ger' = the original 4-16E, 46-56N box (files *_ger*, unchanged names,
#      existing unstamped files stay valid) and 'ger16' = the 16 x 16 deg box
#      of change 16 (files *_ger16*). Masks, per-variable masks, N-day
#      products and --germany-only follow every selected region. Margin
#      masks: *_germ.nc (ger), *_ger16m.nc (ger16).
#  19. NEW OPTION: --partial-years
#      years covered only partly by the input (first CERRA year starts
#      1984-09-01) are processed instead of aborted: the contiguous run of
#      complete days of YEAR (after --shift-time) is cut out in step 1
#      (seldate) and all products get one step per day of it (Feb 29
#      dropped). Expected step counts, skip/reuse checks and the --ndays
#      phase follow the real day count; --ndays only prepends YEAR-1 if it
#      ends on Dec 31. Without the option nothing changes.
#  20. NEW OPTIONS: --vpd-from-daily TMAX,TMIN,TD (+ --vpd-src-tag TAG)
#      FAO-56 daily VPD from ALREADY PROCESSED 0.05deg daily products
#      (cerra_dm_<label>_<year>_<TAG><suffix>.nc of daily Tmax, Tmin and mean
#      dew point): es = [e(Tmax)+e(Tmin)]/2, ea = e(Td) (eq. 12 + 14).
#      0.05/0.1deg products pointwise from the same-grid sources, 1/2deg
#      remapped from the finest VPD; no native input. --daymax / --daymin ->
#      VPDmax = e(Tmax) - ea, VPDmin = e(Tmin) - ea. --no-005deg: skip the
#      0.05deg products, compute straight on 0.1deg. Missing sources report
#      the files that exist (and suggest --land-only for masked products).
#  21. NEW OPTION: --direct-01deg
#      0.1deg is the finest grid of the whole chain: step 1 remaps the native
#      grid directly to 0.1deg, step 2 (temporal products, land mask) runs on
#      0.1deg, 1deg/2deg are remapped from the 0.1deg products, Germany crops
#      as usual (--germany-only uses the 0.1deg box/margin crops). Land /
#      orography masks are built on 0.1deg. All names carry remap<m>_d01,
#      e.g. cerra_dm_t2m_2020_remapcon_d01_land_thr0.5_ger_01deg.nc and
#      mask_land_remapcon_d01_thr0.5_..._01deg.nc. Without the option every
#      command and file name is unchanged.
#  22. --direct-01deg is the DEFAULT. New option --via-005deg selects the old
#      0.05deg route (names without _d01). --no-01deg, and --no-005deg with
#      --vpd-from-daily, imply --via-005deg unless --direct-01deg is given
#      explicitly, so job scripts using them keep working. Names are
#      unchanged per route: direct = remap<m>_d01, 0.05deg route = remap<m>,
#      so existing 0.05deg-route files are never taken for direct-route ones.
#  23. Coarse products are OPTIONAL: by default only the 0.1deg products are
#      written. --lowres adds 2deg, --lowres 1deg,2deg both (with crops and
#      coarse masks). --no-lowres stays accepted (= the default).
#  24. NEW OPTIONS: --lags K[,K...] / --leads K[,K...]
#      daily means of the previous / next K-th day as their own products
#      (<VAR>_lag<K>, <VAR>_lead<K>), phase 2 like --ndays; YEAR-1 / YEAR+1
#      fill the days across the year boundary. Docs: section 7b.
#  25. NEW OPTION: --relabel-start (section 7c): accumulations relabeled to the
#      start day of their window (<VAR>_startday), phase 2.
#  24. NEW OPTION: --fill-missing-nn
#      missing cells (e.g. the sea of static soil fields such as the wilting
#      point) are filled with the nearest valid cell (cdo setmisstonn) on the
#      native grid before any remap -- in step S for --static (once, on the
#      single timestep), else innermost in the step-1 chain. Names carry
#      _nnfill (products, intermediates, staged static file), so filled and
#      unfilled files never mix. Not combinable with --land-only.
#  27. FIX --fill-missing-nn with --depth-average: the layers were filled one by
#      one BEFORE the average, so the missing deep layers of shallow soils took
#      values of distant cells (fragmented maps over land). Now the average runs
#      over the valid layers of each cell and only the 2-D result is filled.
#      Products made before with this combination: regenerate (--force-data).
#  28. All products keep only time/lat/lon: the axis cleanup also removes the
#      bounds variables (time_bnds, depth_bnds, ...) and the bnds dimension,
#      which CRAI's loader cannot read.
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
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
 
# Germany crops: region name -> (box, box + 3deg margin). The name is the file
# suffix (_ger, _ger_01deg, ..., _ger16, _ger16_01deg, ...). The margin is the
# source area for the --germany-only coarse remaps.
#   ger   : the original box 4-16E, 46-56N (0.1deg 121 x 101, 2deg 6 x 5)
#   ger16 : 16 x 16 deg, cell edges 2-18E, 43-59N of the 2deg grid. sellonlatbox
#           keeps cells whose CENTRE lies inside the box, edges included, so the
#           bounds sit half a cell inside to get exact sizes: 0.05deg 320x320,
#           0.1deg 160x160 (2^5*5 -> 5 clean U-Net halvings), 1deg 16x16, 2deg 8x8
#   ger32 : 32 x 32 deg Central Europe box, same centre as ger16 (10E, 51N), cell
#           edges 6W-26E, 35-67N of the 2deg grid; same half-cell-inside bounds:
#           0.05deg 640x640, 0.1deg 320x320 (2^6*5), 1deg 32x32, 2deg 16x16.
#           The margin is clipped at the southern edge of the Europe grids (34N);
#           the southernmost 2deg row (35-37N) still has all its source cells.
REGIONS = {
    "ger":   ("4,16,46,56", "1,19,43,59"),
    "ger16": ("1.99,17.96,42.99,58.96", "-1.01,20.96,39.99,61.96"),
    "ger32": ("-6.01,25.96,34.99,66.96", "-9.01,28.96,31.99,69.96"),
}
DEFAULT_REGIONS = ("ger", "ger16", "ger32")
# regions whose files from before the crop_box stamp existed are valid without
# it (the old script always cut 'ger' with exactly this box)
LEGACY_REGIONS = {"ger"}
# global attribute that records which box a Germany file was cut with; a
# changed box makes the old files of that region count as stale -> re-cropped
BOX_ATTR = "crop_box"
_REGION_RE = re.compile(r"_(" + "|".join(sorted(REGIONS, key=len, reverse=True)) + r")(m?)(?=[_.]|$)")
 
# file name -> in-file variable name; only used as fallback for the mask field name
VARCODE = {
    "t2m": "2t", "2m_temperature": "2t", "orography": "orog",
    "land_sea_mask": "lsm", "tp": "tp", "relative_humidity": "2r",
    "surface_pressure": "sp", "wind_speed": "10si", "wind_direction": "10wdir",
    "tciwv": "tciwv", "total_column_integrated_water_vapour": "tciwv",
}
 
# standard soil weights for --depth-average (8 layers, normalized: sum = 1)
STANDARD_SOIL_WEIGHTS = [0.01, 0.03, 0.06, 0.1, 0.2, 0.2, 0.2, 0.2]

# suffixes of the VPDmax / VPDmin source fields in the daily intermediate
# (--vpd-method tminmax with --daymax / --daymin); renamed in the products
VPD_DX, VPD_DN = "_dxsrc", "_dnsrc"
 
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
    The same rule renames the field(s) inside the dx/dn files."""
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
 
 
_SHIFT_UNITS = {"s": "seconds", "sec": "seconds", "second": "seconds", "seconds": "seconds",
                "min": "minutes", "minute": "minutes", "minutes": "minutes",
                "h": "hours", "hour": "hours", "hours": "hours",
                "d": "days", "day": "days", "days": "days"}


def shift_delta(spec: str) -> timedelta | None:
    """cdo shifttime value ('-1hour', '-3hours', '30minutes', '1day') as a timedelta;
    timedelta(0) for no shift, None if not evaluable here (months/years, no unit)."""
    if not spec:
        return timedelta(0)
    m = re.fullmatch(r"\s*([+-]?\d+)\s*([A-Za-z]+)\s*", spec)
    unit = _SHIFT_UNITS.get(m[2].lower()) if m else None
    return timedelta(**{unit: int(m[1])}) if unit else None


@dataclass(frozen=True)
class Span:
    """complete days of YEAR found in an input (--partial-years)"""
    year: int
    spd: int            # steps per day (the most common count per date)
    first: date         # first complete day of YEAR
    last: date          # last complete day of YEAR
    trimmed: int        # steps outside first..last (partial edge days, other years)
    ndates: int         # distinct dates in the whole (shifted) input, any year

    @property
    def days(self) -> int:
        return (self.last - self.first).days + 1

    @property
    def full(self) -> bool:
        return self.first == date(self.year, 1, 1) and self.last == date(self.year, 12, 31)

    @property
    def out_days(self) -> int:
        """daily steps in the products (Feb 29 is dropped in step 1)"""
        feb29 = is_leap(self.year) and self.first <= date(self.year, 2, 29) <= self.last
        return self.days - (1 if feb29 else 0)

    def seldate(self) -> str:
        return f"-seldate,{self.first:%Y-%m-%d}T00:00:00,{self.last:%Y-%m-%d}T23:59:59"

    def __str__(self) -> str:
        return (f"{self.first} .. {self.last} ({self.days} complete day(s), "
                f"{self.spd} steps/day, {self.out_days} daily product steps)")


def read_timestamps(p: Path) -> list:
    out = []
    for t in cdo_query(["showtimestamp", p]).split():
        try:
            out.append(datetime.fromisoformat(t))
        except ValueError:
            pass
    return out


def year_span(p: Path, year: int, shift: str) -> tuple:
    """(Span, '') for the contiguous run of COMPLETE days of YEAR in file p, after
    applying the --shift-time that step 0/1 will apply; (None, reason) if there is
    none. Partial days at the edges and steps of other years are reported in
    Span.trimmed (step 1 cuts them away with seldate); a missing or incomplete day
    INSIDE the run is an error (a gap would silently shift the day alignment)."""
    delta = shift_delta(shift)
    if delta is None:
        return None, f"cannot evaluate the shift '{shift}' (use hours/minutes/days)"
    ts = [t + delta for t in read_timestamps(p)]
    if not ts:
        return None, "cannot read the time axis"
    per_day = Counter(t.date() for t in ts if t.year == year)
    if not per_day:
        return None, f"no timesteps in {year}"
    spd = Counter(per_day.values()).most_common(1)[0][0]
    full = sorted(d for d, k in per_day.items() if k == spd)
    first, last = full[0], full[-1]
    gaps = [d for d in (first + timedelta(i) for i in range((last - first).days + 1))
            if per_day.get(d, 0) != spd]
    if gaps:
        return None, (f"{len(gaps)} missing/incomplete day(s) between {first} and {last} "
                      f"(first: {gaps[0]}, {per_day.get(gaps[0], 0)} of {spd} steps)")
    sp = Span(year, spd, first, last, len(ts) - spd * ((last - first).days + 1),
              len({t.date() for t in ts}))
    if sp.out_days < 1:
        return None, "only Feb 29 present"
    return sp, ""


def edge_dates(p: Path) -> tuple | None:
    """(first, last) date of a file's time axis; None if unreadable"""
    ts = read_timestamps(p)
    return (ts[0].date(), ts[-1].date()) if ts else None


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
 
 
def cdo(what: str, args: list, inputs: list, out: Path, pre: str = "", retries: int = 3,
        env: dict = None) -> bool:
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
        ev = "".join(f"{k}={v} " for k, v in (env or {}).items())
        log(f"DRY: {what}: {ev}{shlex.join([*cmd[:-1], str(out)])}", pre)
        return True
    for i in range(1, retries + 1):
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env={**ENV, **(env or {})})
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
 
 
def region_of(path) -> tuple | None:
    """(region, is_margin) from a file name: ..._ger16_01deg.nc -> ('ger16', False),
    mask_..._germ.nc -> ('ger', True); None if the file is no regional crop"""
    m = _REGION_RE.search(Path(path).name)
    return (m.group(1), bool(m.group(2))) if m else None


def expected_box(path) -> str:
    """crop box a regional file must carry (the margin box for *_<region>m files)"""
    reg, marg = region_of(path)
    return REGIONS[reg][1 if marg else 0]


_BOX_WARNED = [False]


def box_ok(path, pre: str = "") -> bool:
    """True if the file was cut with the current crop box (global attribute
    BOX_ATTR). Files from before the attribute existed, or cut with another
    box, are stale. Without netCDF4 the check is skipped (counts as ok)."""
    try:
        import netCDF4
    except ImportError:
        if not _BOX_WARNED[0]:
            log("      WARNING: netCDF4 not available -- crop-box check skipped "
                "(a changed box in REGIONS will NOT trigger re-cropping)", pre)
            _BOX_WARNED[0] = True
        return True
    try:
        with netCDF4.Dataset(path) as ds:
            got = str(getattr(ds, BOX_ATTR, ""))
    except Exception:
        return False
    if not got:     # unstamped file from an older run: valid only for a legacy region
        return region_of(path)[0] in LEGACY_REGIONS
    return got == expected_box(path)


def stamp_box(path, pre: str = "") -> None:
    """write the crop box into the file's global attributes"""
    if dry():
        return
    try:
        import netCDF4
        with netCDF4.Dataset(path, "a") as ds:
            ds.setncattr(BOX_ATTR, expected_box(path))
    except Exception as exc:
        log(f"      WARNING: could not stamp {BOX_ATTR} on {Path(path).name}: {exc!r}", pre)


def is_ger(path) -> bool:
    """regional (Germany) product / mask, i.e. a crop of a Europe file"""
    return region_of(path) is not None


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


ALLOWED_DIMS = ("time", "lat", "lon", "latitude", "longitude")


def clean_axes(path: Path, pre: str = "") -> None:
    """Guarantee that a finished file has only time/lat/lon dimensions.

    Drops singleton dims (height...), scalar ghost coordinates, dangling
    'coordinates' attributes and the bounds variables with their bnds/nv
    dimension (CRAI cannot read those). If a data variable would lose a real
    (non-singleton) dimension -- e.g. an un-averaged soil depth axis -- the
    run dies instead of silently averaging it, and a final check refuses to
    leave any file with dimensions other than time/lat/lon in place."""
    if dry():
        return
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        log("      axis cleanup skipped (netCDF4 not available)", pre)
        return
    drop_bounds(path, pre)
    try:
        import netCDF4
    except ImportError:
        log("      axis cleanup skipped (netCDF4 not available)", pre)
        return
    allowed = set(ALLOWED_DIMS)
    aux_name = re.compile(r"(bnds|bounds|vertices)$")
    path = Path(path)
    tmp = path.with_name(path.name + ".ax.nc")
    changed = False
    for _ in range(4):
        with netCDF4.Dataset(path) as ds:
            names = set(ds.variables)
            dims = [n for n, d in ds.dimensions.items() if len(d) == 1 and n not in allowed]
            scalars = [n for n, v in ds.variables.items() if v.ndim == 0]
            dangling = [n for n, v in ds.variables.items()
                        if "coordinates" in v.ncattrs()
                        and any(r not in names for r in str(v.getncattr("coordinates")).split())]
        if not (dims or scalars or dangling):
            break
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
            break
    # strict guarantee: no dimension other than time/lat/lon may remain
    with netCDF4.Dataset(path) as ds:
        dims = {n: len(d) for n, d in ds.dimensions.items()}
        extra = {n: dims[n] for n in dims if n not in allowed}
        if not extra:
            if not changed:
                log("      axes ok: time/lat/lon + variable only (nothing to clean)", pre)
            return
        data_vars = [v for v, var in ds.variables.items()
                     if any(d in extra for d in var.dimensions) and not aux_name.search(v)]
        if data_vars:
            die(f"{path.name}: data variable(s) {', '.join(data_vars)} use dimension(s) "
                f"{sorted(extra)} other than time/lat/lon (un-averaged level axis, or a "
                "singleton drop that failed) -- refusing to output such a file")
        drop_vars = sorted({v for v, var in ds.variables.items()
                            if any(d in extra for d in var.dimensions)
                            or v.ndim == 0 or aux_name.search(v)})
    log(f"      removing dimension(s) {sorted(extra)} with auxiliary variable(s) "
        f"{drop_vars}", pre)
    with netCDF4.Dataset(path) as src, netCDF4.Dataset(tmp, "w", format="NETCDF4") as out:
        out.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
        for n, d in src.dimensions.items():
            if n in allowed:
                out.createDimension(n, None if d.isunlimited() else len(d))
        for n, v in src.variables.items():
            if n in drop_vars:
                continue
            filt = v.filters() if hasattr(v, "filters") else {}
            ov = out.createVariable(n, v.dtype, v.dimensions,
                                    zlib=filt.get("zlib", False),
                                    complevel=filt.get("complevel", 4),
                                    shuffle=filt.get("shuffle", False))
            ov.setncatts({a: v.getncattr(a) for a in v.ncattrs()})
            ov[:] = v[:]
    os.replace(tmp, path)
    with netCDF4.Dataset(path) as ds:
        left = [n for n in ds.dimensions if n not in allowed]
    if left:
        die(f"{path.name}: dimensions {left} other than time/lat/lon survived the cleanup")
    log("      axes ok: only time/lat/lon dimensions remain", pre)
 
 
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
    ger_only: bool = True
    with01: bool = True         # 0.1deg target grid (default on; --no-01deg disables)
    regions: tuple = DEFAULT_REGIONS   # --regions: Germany crops to write (keys of REGIONS)
    subdaily: bool = False
    daymax: bool = False        # --daymax: daily maximum product
    daymin: bool = False        # --daymin: daily minimum product
    interval_h: int = 0
    ndays: tuple = ()           # --ndays: trailing N-day windows, e.g. (3, 7, 30)
    ndays_ops: tuple = ("mean",)  # --ndays-op: mean and/or sum
    lags: tuple = ()            # --lags: previous-day products, e.g. (1,)
    leads: tuple = ()           # --leads: next-day products, e.g. (1,)
    relabel_start: bool = False  # --relabel-start: <VAR>_startday (06-06 total -> start day)
    heavy_par: int = 0           # --parallel-heavy: cap for the big step-1 remap
    lowres: tuple = ()           # coarse grids to write: ("2deg",), ("1deg", "2deg"), or none
    force_data: bool = False
    force_mask: bool = False
    keep_tmp: bool = False
    der_mode: str = ""          # "", "uv", "dp", "vpd", "vpdd" (VPD from processed daily products)
    vpdd_src: tuple = ()        # --vpd-from-daily: VAR labels (tmax, tmin, td) of the source products
    vpdd_tag: str = ""          # --vpd-src-tag: product tag of those sources ('' = this run's tag)
    no005: bool = False         # --no-005deg (--vpd-from-daily only): no 0.05deg products, finest = 0.1deg
    direct01: bool = False      # --direct-01deg: step 1 remaps native -> 0.1deg; no 0.05deg at all
    vpd_unit: str = "kPa"       # --vpd-unit: kPa | hPa | Pa
    vpd_method: str = "subdaily"  # --vpd-method: subdaily | tminmax
    vpd_rh: str = "minmax"      # --vpd-rh (tminmax only): minmax (FAO-56 eq. 17) | mean (eq. 19)
    rv1: str = ""
    rv2: str = ""
    depth_avg: bool = False     # --depth-average: soil layers -> single variable
    dw: str = ""                # explicit --depth-weights spec
    out_var: str = ""           # derived/renamed field name (default: var)
    out_var_exp: bool = False   # --out-var was given explicitly (enables direct-mode rename)
    shift: str = ""             # e.g. "-1hour": cdo -shifttime applied to the native input
    split_from: str = ""        # chunk pattern(s) with {year}: used when the per-year input file is missing
    split_shift: str = ""       # e.g. "-1hour": -shifttime applied to the chunk BEFORE -selyear
    static: bool = False        # --static: single-timestep input copied to every day of the year
    fill_nn: bool = False       # --fill-missing-nn: nearest-neighbour fill of missing cells (native grid)
    partial: bool = False       # --partial-years: accept years covering only part of YEAR
    lsm_file: Path = Path()
    lsm_var: str = ""
    lsm_thr: float = 0.5
    orog_file: Path = Path()
    orog_var: str = ""
    orog_max: float | None = None    # --orog-max: mask out cells ABOVE this elevation (m)
 
    @property
    def vpd_daily(self) -> bool:
        """--vpd-from with --vpd-method tminmax: VPD from daily Tmax/Tmin (daily output)"""
        return self.der_mode == "vpd" and self.vpd_method == "tminmax"

    @property
    def vpd_dxdn(self) -> bool:
        """tminmax VPD with --daymax/--daymin: step 0 also writes VPDmax = e(Tmax) - ea
        and VPDmin = e(Tmin) - ea (always both, so one intermediate serves either)"""
        return self.vpd_daily and (self.daymax or self.daymin)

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
        if self.direct01:
            t += "_d01"          # --direct-01deg: native -> 0.1deg directly, never mixed with 0.05deg-route files
        return t
    @property
    def fine_suf(self) -> str:
        """file suffix of the FINEST product grid: '' (0.05deg) or '_01deg'
        (--direct-01deg, or --no-005deg with --vpd-from-daily)"""
        return "_01deg" if (self.direct01 or self.no005) else ""
    @property
    def fine_lab(self) -> str:
        """label of the finest grid in intermediate / mask file names"""
        return "01deg" if self.fine_suf else "005deg"
    @property
    def fine_txt(self) -> str:
        """human-readable finest grid for log lines"""
        return "0.1deg" if self.fine_suf else "0.05deg"
    @property
    def gfine(self) -> Path:
        """grid description of the finest grid (step-1 target, land mask grid)"""
        return self.g01 if self.fine_suf else self.g005
    @property
    def land_tag(self): return f"_land_thr{self.lsm_thr:g}"
    @property
    def fill_tag(self) -> str:
        """--fill-missing-nn: marker in product / intermediate names"""
        return "_nnfill" if self.fill_nn else ""
    @property
    def tag(self): return self.remap_tag + (self.land_tag if self.land_only else "") + self.fill_tag
    @property
    def orog_on(self) -> bool:
        """--orog-max given: orography-affected mask FILES are created (for
        masking external data); they are NEVER applied to the products"""
        return self.orog_max is not None
    @property
    def nday_specs(self) -> list:
        """[(label, N, op), ...] for --ndays / --ndays-op, e.g. ('7dmean', 7, 'mean')"""
        return [(f"{n}d{op}", n, op) for n in self.ndays for op in self.ndays_ops]
    @property
    def nday_labels(self) -> list:
        return [s[0] for s in self.nday_specs]
    @property
    def shift_specs(self) -> list:
        """[(label, K), ...] for --lags (K > 0) / --leads (K < 0), e.g. ('lag1', 1)"""
        specs = [(f"lag{k}", k) for k in self.lags] + [(f"lead{k}", -k) for k in self.leads]
        return specs + ([("startday", -1)] if self.relabel_start else [])
    def nday_dir(self, lab: str) -> Path:
        """output directory of an --ndays product: $BASE/<VAR>_<N>d<op> (tp -> $BASE/tp_30dsum)"""
        return self.base / f"{self.var}_{lab}"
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
        # with 0.1deg as the finest grid it is no "coarse" grid any more
        out = [("_01deg", self.g01)] if (self.with01 and not self.fine_suf) else []
        grid = {"1deg": self.g1, "2deg": self.g2}
        out += [(f"_{r}", grid[r]) for r in ("1deg", "2deg") if r in self.lowres]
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
        """land mask on the FINEST grid (0.05deg, or 0.1deg with --direct-01deg)"""
        return self.mask_dir / f"{self.mask_stem}_{self.fine_lab}.nc"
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
        return self.mask_dir / f"{self.orog_mask_stem}_{self.fine_lab}.nc"
    def orog_mask_reg(self, r: str) -> Path:
        """regional crop of the orography-affected mask (..._ger.nc, ..._ger16.nc)"""
        return self.orog_mask005.with_name(self.orog_mask_stem + f"_{r}.nc")
    def orog_coarse_mask(self, suf: str) -> Path:
        """orography-affected mask on a coarse grid"""
        return self.mask_dir / f"{self.orog_mask_stem}{suf}.nc"
    def mask_reg(self, r: str) -> Path:
        """regional crop of the 0.05deg land mask (..._005deg_ger.nc, ..._005deg_ger16.nc)"""
        return self.mask005.with_name(self.mask005.stem + f"_{r}.nc")
    def mask_regm(self, r: str) -> Path:
        """margin crop of the land mask for --germany-only (..._germ.nc, ..._ger16m.nc)"""
        return self.mask005.with_name(self.mask005.stem + f"_{r}m.nc")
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
            log(f"== preparing {cfg.fine_txt} land mask (remap{cfg.remap_step1}, threshold {cfg.lsm_thr})")
            ok = cdo(f"land mask on {cfg.fine_txt} grid",
                     [f"gec,{cfg.lsm_thr}", f"-remap{cfg.remap_step1},{cfg.gfine}", "-seltimestep,1", *sel],
                     [cfg.lsm_file], cfg.mask005)
            if not ok:
                log(f"   variables in {cfg.lsm_file}: {cdo_query(['showname', cfg.lsm_file]).strip()}")
                die(f"no usable variable in land-sea mask {cfg.lsm_file}")
        else:
            log(f"== reusing existing {cfg.fine_txt} land mask: {cfg.mask005}")
 
        if dry() and not cfg.mask005.exists():
            log("   DRY: mask sanity check skipped (mask file does not exist yet)")
        else:
            n = cdo_float(["output", "-fldsum", cfg.mask005])
            frac = cdo_float(["output", "-fldmean", cfg.mask005])      # binary mask -> mean = land fraction
            pct = 100 * frac if frac is not None else 0.0
            log(f"   land points: {n:.0f} ({pct:.1f} % of cells)" if n is not None else "   land points: ?")
            if not n or n <= 0:
                die(f"{cfg.fine_txt} land mask has no land points (threshold?)")
            if pct < 10 or pct > 60:
                issue(f"land fraction {pct:.1f} % looks implausible -- is the mask variable really the land-sea mask?")
 
        for r in cfg.regions:
            box, marg = REGIONS[r]
            mr = cfg.mask_reg(r)
            if not mr.exists() or cfg.force_mask or not box_ok(mr):
                if not cdo(f"{r} crop of land mask", [f"sellonlatbox,{box}"], [cfg.mask005], mr):
                    die(f"failed to write the {r} crop of the land mask")
                stamp_box(mr)
            mm = cfg.mask_regm(r)
            if cfg.ger_only and (not mm.exists() or cfg.force_mask or not box_ok(mm)):
                if not cdo(f"{r} margin crop of land mask", [f"sellonlatbox,{marg}"], [cfg.mask005], mm):
                    die(f"failed to write the {r} margin crop of the land mask")
                stamp_box(mm)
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
                          f"gec,{cfg.lsm_thr}", f"-remap{cfg.remap_step1},{cfg.gfine}", "-seltimestep,1", *sel,
                          f"lec,{cfg.orog_max:g}", f"-remap{cfg.remap_step1},{cfg.gfine}", "-seltimestep,1", *osel],
                         [cfg.lsm_file, cfg.orog_file], cfg.orog_mask005)
            else:
                log(f"== preparing 0.05deg {kind} mask (remap{cfg.remap_step1}, "
                    f"elevation <= {cfg.orog_max:g} m) "
                    "-- mask file only, NOT applied to the products")
                ok = cdo(f"{kind} mask on 0.05deg grid",
                         [f"lec,{cfg.orog_max:g}", f"-remap{cfg.remap_step1},{cfg.gfine}",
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
 
        for r in cfg.regions:
            om = cfg.orog_mask_reg(r)
            if not om.exists() or cfg.force_mask or not box_ok(om):
                if not cdo(f"{r} crop of the {kind} mask", [f"sellonlatbox,{REGIONS[r][0]}"],
                           [cfg.orog_mask005], om):
                    die(f"failed to write the {r} crop of the orography mask")
                stamp_box(om)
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
        files += [cfg.mask005, *(cfg.mask_reg(r) for r in cfg.regions)]
        files += [cfg.coarse_mask(s) for s, _ in cfg.coarse_grids()]
        if cfg.ger_only:
            files += [cfg.mask_regm(r) for r in cfg.regions]
    if cfg.orog_on:
        files += [cfg.orog_mask005, *(cfg.orog_mask_reg(r) for r in cfg.regions)]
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
    vregs = {r: vmask.with_name(vmask.stem + f"_{r}.nc") for r in cfg.regions}
    for f in (vmask, *vregs.values()):
        if f.exists():
            clean_axes(f)
 
    names: list[str] = []
    if cfg.der_mode not in ("uv", "vpdd"):
        for y in cfg.years:
            for suf in (cfg.fine_suf, *(f"_{r}{cfg.fine_suf}" for r in cfg.regions)):
                f = cfg.out_dir / f"cerra_dm_{cfg.var}_{y}_{vtag}{suf}.nc"
                if f.exists() and not names:
                    names = cdo_query(["showname", f]).split()
    if not names:
        if cfg.der_mode in ("dp", "vpd", "vpdd"):
            names = [cfg.var]
        elif cfg.der_mode == "uv":
            names = ["u", "v"]
        if cfg.depth_avg:
            names = [cfg.out_var]      # e.g. soil moisture -> rzwc
        elif cfg.out_var != cfg.var:
            names = [cfg.out_var]      # direct mode with --out-var: field was renamed
        else:
            names = [VARCODE.get(cfg.var, cfg.var)]
    need_full = (cfg.force_mask or not vmask.exists()
                 or (mask005.exists() and mask005.stat().st_mtime > vmask.stat().st_mtime))
    need_reg = [r for r, f in vregs.items()
                if need_full or not f.exists() or not box_ok(f)
                or vmask.stat().st_mtime > f.stat().st_mtime]
    if not need_full and not need_reg:
        log(f"   per-variable mask up to date: {vmask}")
        return
    ok = True
    if need_full:
        ok = _write_vmask_full(cfg, mask005, vmask, names)
    if not ok:
        return
    for r in need_reg:
        vr = vregs[r]
        if not cdo(f"per-variable mask {r} crop", [f"sellonlatbox,{REGIONS[r][0]}"], [vmask], vr):
            issue(f"failed to write {vr}")
            continue
        clean_axes(vr)
        stamp_box(vr)
    clean_axes(vmask)


def _write_vmask_full(cfg: Cfg, mask005: Path, vmask: Path, names: list) -> bool:
    """the Europe-wide per-variable mask copy (field renamed to the variable)"""
    mvn = first_name(mask005) or ("<mask_field>" if dry() else None)
    if not mvn:
        issue(f"cannot read the field name of {mask005} -- per-variable mask skipped")
        return False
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
    return ok
 
 
# ---------------------------------------------------------------- one year
@dataclass(frozen=True)
class Prod:
    id: str
    op: str
    expts: int
 
 
class YearJob:
    def __init__(self, cfg: Cfg, year: int):
        self.c, self.year, self.pre = cfg, year, f"[{year}]"
        self.span: Span | None = None     # --partial-years: complete days of YEAR in the input
        self._vpdd_conv: dict = {}        # --vpd-from-daily: K/degC conversion per source label
        t = cfg.tmp_dir
        xt = "_dxdn" if cfg.vpd_dxdn else ""     # intermediates with the extra VPDmax/min fields
        xt += cfg.fill_tag                         # --fill-missing-nn: filled intermediates
        self.in005 = t / f"cerra_{cfg.var}_{year}_{cfg.remap_tag}{xt}_{cfg.fine_lab}_clean.nc"
        # --germany-only crops of the intermediate, per region: box / margin
        self.inREG = {r: t / f"cerra_{cfg.var}_{year}_{cfg.remap_tag}{xt}_{r}box_{cfg.fine_lab}.nc"
                      for r in cfg.regions}
        self.inRM = {r: t / f"cerra_{cfg.var}_{year}_{cfg.remap_tag}{xt}_{r}margin_{cfg.fine_lab}.nc"
                     for r in cfg.regions}
        if cfg.der_mode == "vpdd":
            self.der_in = t / f"cerra_{cfg.var}_{year}_vpdd_native.nc"   # never produced in this mode
        elif cfg.der_mode:
            mtag = f"_tminmax_rh{cfg.vpd_rh}{xt}" if cfg.vpd_daily else ""
            self.der_in = t / f"cerra_{cfg.var}_from_{cfg.rv1}_{cfg.rv2}_{year}{mtag}_native.nc"
        elif cfg.depth_avg:
            self.der_in = t / f"cerra_{cfg.var}_davg_{year}{cfg.fill_tag}_native.nc"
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
        coarse = [s for s, _ in c.coarse_grids()]
        grids = [c.fine_suf, *coarse]      # finest grid ('' = 0.05deg, '_01deg') + coarse
        reg = [f"_{r}{x}" for r in c.regions for x in grids]
        return reg if c.ger_only else [*grids, *reg]
 
    def prod_files(self, pid: str) -> list[Path]:
        return [f for s in self.suffixes() for f in self.comp_files(pid, s)]
 
    def done(self, f: Path, expts: int, pid: str = "") -> bool:
        return ((not self.c.force_data) and f.exists() and ntime(f) == expts
                and self.field_ok(pid, f)
                and (not is_ger(f) or box_ok(f, self.pre)))   # stale crop box -> re-crop
 
    def prod_done(self, pid: str, suf: str, expts: int) -> bool:
        return all(self.done(f, expts, pid) for f in self.comp_files(pid, suf))
 
    # ---- field names of the daymax/daymin products
    @staticmethod
    def field_sfx(pid: str) -> str:
        return {"dx": "max", "dn": "min"}.get(pid, "")
 
    def field_ok(self, pid: str, f: Path) -> bool:
        """dx/dn files must carry the max/min field name (t2m -> t2max); files from
        older runs with the unchanged field name count as NOT done -> rewritten."""
        sfx = self.field_sfx(pid)
        if not sfx or dry():
            return True
        names = cdo_query(["showname", f]).split()
        return bool(names) and all(n.endswith(sfx) for n in names)
 
    def field_names(self, src: Path) -> list[str]:
        """field name(s) in a product source; dry-run guess if the file does not exist yet"""
        if Path(src).exists():
            names = cdo_query(["showname", src]).split()
            if names:
                return names
        c = self.c
        if c.der_mode == "uv":
            return ["u", "v"]
        if c.der_mode in ("dp", "vpd", "vpdd"):
            return [c.var]
        if c.depth_avg or c.out_var_exp:
            return [c.out_var]
        return [VARCODE.get(c.var_in, c.var_in)]
 
    def op_args(self, p: "Prod", src: Path, mask: list) -> list:
        """cdo operator chain for a temporal product; daymax/daymin also rename
        the field(s) with the same rule as the file label (t2m -> t2max / t2min,
        u -> umax, tp -> tpmax)."""
        sfx = self.field_sfx(p.id)
        c = self.c
        if c.vpd_dxdn:
            # --vpd-method tminmax with --daymax/--daymin: the daily intermediate
            # carries VPD, VPDmax and VPDmin fields; each product picks its own
            fld = {"dm": c.var, "dx": c.var + VPD_DX, "dn": c.var + VPD_DN}[p.id]
            sel = [f"-selname,{fld}"]
            if not sfx:
                return [p.op, *mask, *sel]
            self.log(f"   {p.id}: field {fld} -> {xname(c.var, sfx)}")
            return [f"chname,{fld},{xname(c.var, sfx)}", f"-{p.op}", *mask, *sel]
        if not sfx:
            return [p.op, *mask]
        names = self.field_names(src)
        ren = ",".join(f"{n},{xname(n, sfx)}" for n in names)
        self.log(f"   {p.id}: field(s) renamed {', '.join(f'{n} -> {xname(n, sfx)}' for n in names)}")
        return [f"chname,{ren}", f"-{p.op}", *mask]
 
    # ---- uv split / merge
    def finalize(self, pid: str, suf: str) -> bool:
        if self.c.der_mode != "uv":
            return True
        w = self.work_path(pid, suf)
        comps = self.comp_files(pid, suf)
        for name, f in zip(("u", "v"), comps):
            name = xname(name, self.field_sfx(pid)) if self.field_sfx(pid) else name   # umax / vmin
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
                if is_ger(f):
                    stamp_box(f, self.pre)
                self.log(f"   {what}: {hsize(f)}  {f}")
        return True
 
    def sub_source(self, e: int) -> Path | None:
        """Complete subdaily 0.05deg Europe product (cerra_sub_*) usable as the step-2
        source instead of the step-1 intermediate; None if not usable.
        Not used with --germany-only (needs the margin crop of the intermediate),
        --vpd-method tminmax (no subdaily product), --force-data (reprocess), or
        when the intermediate itself is still there (step 1 just reuses it).
        With --land-only the sub product is already masked: applying the same
        mask again in step 2 changes nothing."""
        c = self.c
        if c.ger_only or c.vpd_daily or c.force_data:
            return None
        if self.in005.exists() and ntime(self.in005) == e:
            return None
        if not self.prod_done("sub", c.fine_suf, e):
            return None
        return self.ensure_work("sub", c.fine_suf, e)    # uv: u,v files merged into one

    # ---- locate inputs
    def locate(self, name: str) -> Path | None:
        for d in self.c.in_dirs:
            p = Path(d) / f"cerra_subdaily_{name}_{self.year}_temporary.nc"
            if p.exists():
                return p
        return None
 
    def locate_any(self, name: str) -> Path | None:
        """--static fallback: any year's input file of this variable (static
        fields are identical for every year); the first match in sorted order."""
        for d in self.c.in_dirs:
            hits = sorted(Path(d).glob(f"cerra_subdaily_{name}_*_temporary.nc"))
            if hits:
                return hits[0]
        return None
 
    def stage_static(self, src: Path) -> Path | None:
        """--static: copy the FIRST timestep of a static input (e.g. one hour on
        the first day) to every day of YEAR -> one step per day, 366 in a leap
        year (Feb 29 is dropped later in step 1, like for any other input).
        Timestamps at 12:00 so a --shift-time of a few hours stays on the same day."""
        c, y = self.c, self.year
        diy = 366 if is_leap(y) else 365
        out = c.tmp_dir / f"cerra_{c.var}_{y}{c.fill_tag}_static_daily.nc"
        if not c.force_data and out.exists() and ntime(out) == diy:
            self.log(f"reusing static daily input: {out} ({diy} steps)")
            return out
        rm(out)
        n = None if dry() else ntime(src)
        if n and n > 1:
            self.log(f"   --static: input has {n} timesteps -- only the FIRST one is used")
        self.log(f"step S: static field -> {diy} daily steps of {y} (copies of timestep 1)")
        # --fill-missing-nn: fill once, on the single timestep, before replicating
        # (with --depth-average the fill runs on the 2-D average in step 1 instead:
        # filling single layers would put values of distant cells into the
        # deep layers of shallow soils)
        fill = ["-setmisstonn"] if c.fill_nn and not c.depth_avg else []
        if fill:
            self.log("   filling missing cells with the nearest valid cell (setmisstonn, native grid)")
        if not cdo(f"replicate static field to {diy} days of {y}",
                   [f"settaxis,{y}-01-01,12:00:00,1day", f"-duplicate,{diy}", *fill, "-seltimestep,1"],
                   [src], out, self.pre):
            self.issue("--static: replicating the static field failed "
                       "(cdo 'duplicate' needs CDO >= 1.9.x)")
            return None
        if not dry():
            n = ntime(out) or 0
            if n != diy:
                self.issue(f"--static: staged file has {n} timesteps, expected {diy}")
                rm(out)
                return None
        return out
 
    def get_span(self, src: Path) -> Span | None:
        """--partial-years: complete days of YEAR in src (logged), None + ISSUE if unusable"""
        sp, why = year_span(src, self.year, self.c.shift)
        if sp is None:
            self.issue(f"--partial-years: {Path(src).name}: {why}")
        return sp

    def stage_split(self, extra: list = None) -> Path | None:
        """Extract one clean year from multi-year chunk files (--split-from / mislabeled inputs).
        With --partial-years a chunk holding only part of YEAR is accepted as a last
        resort (the one with the most complete days), after all candidates failed
        to give the whole year."""
        c, y = self.c, self.year
        out = c.tmp_dir / f"cerra_{c.var}_{y}_staged_input.nc"
        best = c.tmp_dir / f"cerra_{c.var}_{y}_staged_partial.nc"
        if out.exists():
            n = ntime(out) or 0
            if n:
                self.log(f"reusing staged input: {out} ({n} steps)")
                return out
            rm(out)
        rm(best)
        best_sp: Span | None = None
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
                rm(best)
                return out
            if c.partial:
                sp, _ = year_span(out, y, c.shift)
                if sp and (best_sp is None or sp.days > best_sp.days):
                    os.replace(out, best)
                    best_sp = sp
            rm(out)
            self.log(f"   {cand.name} does not contain a complete year {y} -- trying next candidate")
        if best_sp is not None:
            os.replace(best, out)
            self.span = best_sp
            self.issue(f"--partial-years: no chunk holds the whole year {y}; using the part "
                       f"{best_sp}")
            return out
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
        if self.c.partial:
            # part of a year (e.g. the first CERRA year, Sep-Dec): used in place, step 1
            # cuts it to its complete days (no selyear copy). If --split-from is given
            # and this file lacks part of YEAR, the chunks get a chance first.
            sp, _ = year_span(src, y, self.c.shift)
            if sp and (sp.full or not self.c.split_from):
                self.span = sp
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
        if c.der_mode == "vpdd":
            # VPD from processed daily products: computed grid by grid, no native input
            return self.run_vpdd(t0)
        staged: Path | None = None
        if c.der_mode:
            f1, f2 = self.locate(c.rv1), self.locate(c.rv2)
            if not f1 or not f2:
                self.issue(f"'{c.rv1}' or '{c.rv2}' input not found in {', '.join(map(str, c.in_dirs))}")
                return False
            n1, n2 = ntime(f1), ntime(f2)
            if n1 != n2:
                self.issue(f"{c.rv1} and {c.rv2} differ in timesteps ({n1} vs {n2}) -- not a matched pair")
                return False
            src = f1
        elif c.static:
            f1 = f2 = None
            src = self.locate(c.var_in) or self.locate_any(c.var_in)
            if not src:
                self.issue(f"static input for '{c.var_in}' not found in "
                           f"{', '.join(map(str, c.in_dirs))} (any year)")
                return False
            self.log(f"static input: {src}" + ("" if dry() else f" ({hsize(src)})"))
            staged = self.stage_static(src)
            if not staged:
                return False
            src = staged
            self.log(f"input: {src} (static field copied to every day of {y})")
        else:
            src = self.locate(c.var_in)
            f1 = f2 = None
            located = src is not None
            if src:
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
        ndays_out = 365          # daily steps per product (fewer for a --partial-years year)
        if dry() and staged and not src.exists():
            nts_in = diy if c.static else 24 * diy
            self.log(f"DRY: staged year assumed complete {'daily' if c.static else 'hourly'} "
                     f"input ({nts_in} steps)")
        else:
            nts_in = ntime(src) or 0
        if self.span is None and nts_in and nts_in % diy == 0:
            spd = nts_in // diy; e = 365 * spd
        elif self.span is None and nts_in and nts_in % 365 == 0:
            spd = nts_in // 365; e = nts_in
        elif c.partial and not c.static:
            if self.span is None and Path(src).exists():
                self.span = self.get_span(src)
            if self.span is None:
                if dry():
                    self.log("DRY: --partial-years: span not determined -- assuming a whole year")
                    spd = max(1, nts_in // diy); e = 365 * spd
                else:
                    self.issue("year aborted -- no usable run of complete days")
                    return False
            if self.span is not None:
                sp = self.span
                spd, ndays_out = sp.spd, sp.out_days
                e = ndays_out * spd
                self.log(f"   {'PARTIAL year' if not sp.full else 'year'} (--partial-years): {sp}"
                         + (f"; {sp.trimmed} step(s) outside these days are dropped in step 1"
                            if sp.trimmed else ""))
        else:
            spd, e = 0, nts_in
            self.issue(f"input has {nts_in} timesteps -- not a complete {diy}-day year "
                       f"(expected {24 * diy} for hourly input; is this a multi-year chunk?)")
            self.issue("year aborted -- cut per-year input first (cdo selyear, or --split-from); "
                       "if the year is really only partly covered (e.g. the first CERRA year, "
                       "Sep-Dec 1984), pass --partial-years")
            return False

        if c.vpd_daily:
            # --vpd-method tminmax: step 0 reduces the subdaily T/RH to DAILY
            # Tmax/Tmin/RH on the native grid -> everything after is daily
            if spd <= 1:
                self.issue("--vpd-method tminmax needs SUBDAILY temperature/RH input "
                           f"(found {spd} step(s)/day) to derive Tmax/Tmin")
                return False
            self.log(f"   VPD from daily Tmax/Tmin (RH {c.vpd_rh}): {spd} steps/day -> "
                     f"daily ({diy} steps); all products are daily")
            spd, e = 1, ndays_out
            nts_in = self.span.ndates if self.span else diy   # daily steps of the step-0 output

        D = ndays_out
        prods = [Prod("dm", "daymean", D)]
        if c.daymax or c.daymin:
            if c.vpd_dxdn:    # tminmax VPD: VPDmax/VPDmin come from e(Tmax)/e(Tmin) in step 0
                if c.daymax:
                    self.log(f"   daymax: VPDmax = e(Tmax) - ea -> expect {D} "
                             f"({c.out_dir_for('dx')}/cerra_dm_{c.var_max}_*)")
                    prods.append(Prod("dx", "daymax", D))
                if c.daymin:
                    self.log(f"   daymin: VPDmin = e(Tmin) - ea -> expect {D} "
                             f"({c.out_dir_for('dn')}/cerra_dm_{c.var_min}_*)")
                    prods.append(Prod("dn", "daymin", D))
            elif spd == 1:    # already-daily input: dx/dn would duplicate the dm files
                self.log(f"   daymax/daymin: input is already daily (1 step/day) -- the "
                         f"cerra_dm_{c.var_max}_* / cerra_dm_{c.var_min}_* products would "
                         f"duplicate the daily means; skipped")
            else:
                if c.daymax:
                    self.log(f"   daymax: daily maximum ({spd} steps/day) -> expect {D} "
                             f"({c.out_dir_for('dx')}/cerra_dm_{c.var_max}_*)")
                    prods.append(Prod("dx", "daymax", D))
                if c.daymin:
                    self.log(f"   daymin: daily minimum ({spd} steps/day) -> expect {D} "
                             f"({c.out_dir_for('dn')}/cerra_dm_{c.var_min}_*)")
                    prods.append(Prod("dn", "daymin", D))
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
        if not c.force_data and all(self.done(f, p.expts, p.id) for p in prods if p.expts > 0
                                    for f in self.prod_files(p.id)) and all(p.expts > 0 for p in prods):
            self.log("SKIP: all outputs exist and are complete")
            for p in prods:
                for f in self.prod_files(p.id):
                    clean_axes(f, self.pre)
                    self.log(f"   {hsize(f)}  {f}")
            return True
 
        # steps 0/1 (native grid -> 0.05deg intermediate) are only needed when a
        # step-2 product is missing: Germany crops (step 4) and coarse grids
        # (step 3) are cut / remapped from the finished 0.05deg Europe products,
        # so e.g. a changed BOX only re-crops, without the expensive remap.
        # (--germany-only crops the intermediate itself -> needs step 1 whenever
        # one of its Germany products is missing or stale.)
        if c.ger_only:
            s1_sufs = self.suffixes()          # all regional products come from step 1b
        else:
            s1_sufs = [c.fine_suf]
        need_s1 = any(not self.prod_done(p.id, s, p.expts) for p in prods for s in s1_sufs)
        src005 = self.in005           # source of the step-2 products
        if need_s1:
            # a finished subdaily 0.05deg product (cerra_sub_*, --subdaily) holds the
            # same data as the step-1 intermediate (remapped, Feb 29 removed, sorted,
            # shifted, renamed, derived) -> new temporal products (--daymax, --daymin,
            # --interval) are built from it instead of redoing the native remap
            sub = self.sub_source(e)
            if sub:
                need_s1, src005 = False, sub
                self.log(f"steps 0/1 skipped: step-2 products are built from the existing "
                         f"subdaily 0.05deg product {Path(sub).name}")
        if not need_s1:
            if src005 == self.in005:
                self.log("steps 0/1 skipped: the 0.05deg products exist -- only the missing "
                         "or stale coarse grids / Germany crops are made")
        else:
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
                # --step1-remapbil: native-grid method (bilinear); steps 3/4 keep c.remap
                # --shift-time: derived / depth-averaged intermediates were already
                # shifted in step 0 -> shift here only in direct mode (no double shift)
                shift1 = [] if (c.der_mode or c.depth_avg) else c.shift_args
                # --partial-years: keep only the complete days of YEAR (after the shift)
                cut = [self.span.seldate()] if (self.span and self.span.trimmed) else []
                args = ([f"remap{c.remap_step1},{c.gfine}", "-del29feb", *cut]
                        + (["-sorttimestamp"] if need_sort else []) + shift1)
                if c.fill_nn and (not c.static or c.depth_avg):
                    # innermost operator: fill on the native grid, before the remap
                    # (--static inputs without --depth-average were already filled
                    # once in step S; depth averages are filled here, as 2-D fields)
                    args.append("-setmisstonn")
                    self.log("   filling missing cells with the nearest valid cell (setmisstonn, native grid)")
                if cut:
                    self.log(f"   cutting to {self.span.first} .. {self.span.last} ({cut[0][1:]})")
                if shift1:
                    self.log(f"   shifting timestamps by {c.shift} (--shift-time)")
                elif c.shift:
                    self.log(f"   timestamps already shifted by {c.shift} in step 0")
                if c.out_var_exp and not c.der_mode and not c.depth_avg:
                    old = first_name(step1_src)
                    if old and old != c.out_var:
                        args = [f"chname,{old},{c.out_var}", f"-{args[0]}", *args[1:]]   # rename runs after remap
                        self.log(f"   renaming variable '{old}' -> '{c.out_var}' (--out-var)")
                    elif old is None and not dry():
                        self.issue(f"cannot read the variable name of {step1_src} -- rename to '{c.out_var}' skipped")
                self.log(f"step 1/4: remap{c.remap_step1} -> {c.fine_txt} (grid {c.gfine})")
                with heavy_slot(self.pre):        # --parallel-heavy gates the memory-heavy remap
                    ok = cdo(f"remap to {c.fine_txt}", args, [step1_src], self.in005, self.pre)
                if not ok:
                    self.issue(f"step 1 failed (remap to {c.fine_txt})")
                    return False
            if not dry():
                self.log(f"   intermediate: {self.in005} ({hsize(self.in005)})")
                if c.fill_nn:
                    # missing cells left after the fill (first timestep);
                    # > 0 e.g. where the target grid reaches outside the CERRA domain
                    nmiss = cdo_float(["output", "-fldsum", "-setmisstoc,1",
                                       "-mulc,0", "-seltimestep,1", self.in005])
                    if nmiss:
                        self.issue(f"--fill-missing-nn: {nmiss:g} missing cell(s) left in the "
                                   f"intermediate (outside the source domain?)")
                    elif nmiss == 0:
                        self.log("   --fill-missing-nn: no missing cells left")
            clean_axes(self.in005, self.pre)
 
            # step 1b: germany-only crops of the intermediate
            if c.ger_only:
                for r in c.regions:
                    box, marg = REGIONS[r]
                    self.log(f"step 1b: crop intermediate to {r} (box {box} / margin {marg})")
                    for what, bx, out in ((f"{r} box", box, self.inREG[r]),
                                          (f"{r} margin", marg, self.inRM[r])):
                        rm(out)
                        if not cdo(f"crop intermediate to {what}", [f"sellonlatbox,{bx}"],
                                   [self.in005], out, self.pre):
                            self.issue(f"step 1b failed ({what})")
                            return False
                        clean_axes(out, self.pre)
 

        def mask_args(mfile: Path) -> list:
            return ["-ifthen", str(mfile)] if c.land_only else []
        mfine = mask_args(c.mask005)

        ok_all = True
        # step 2: temporal products on 0.05deg
        for p in prods:
            if c.ger_only:
                for r in c.regions:
                    ok_all &= self.make(p.id, p.expts, f"_{r}{c.fine_suf}", f"step 2: {p.id} {r} {c.fine_txt}",
                                        self.op_args(p, self.inREG[r], mask_args(c.mask_reg(r))),
                                        [self.inREG[r]])
            else:
                ok_all &= self.make(p.id, p.expts, c.fine_suf, f"step 2: {p.id} {c.fine_txt}",
                                    self.op_args(p, src005, mfine), [src005])
 
        # step 3: coarse grids (optional 0.1deg + the usual 1deg/2deg)
        if c.coarse_grids():
            for p in prods:
                if c.ger_only:
                    for r in c.regions:
                        ok_all &= self.coarse_ger_only(p, r, mask_args(c.mask_regm(r)))
                else:
                    src_w = self.ensure_work(p.id, c.fine_suf, p.expts)
                    if not src_w:
                        self.issue(f"step 3 needs the {p.id} {c.fine_txt} product")
                        ok_all = False
                        continue
                    for suf, g in c.coarse_grids():
                        ok_all &= self.make(p.id, p.expts, suf, f"step 3: {p.id}{suf}",
                                            [f"remap{c.remap},{g}"], [src_w])
 
        # step 4: Germany crops (non germany-only)
        if not c.ger_only:
            for p in prods:
                pairs = [(f"_{r}{base}", base, r) for r in c.regions
                         for base in [c.fine_suf, *(suf for suf, _ in c.coarse_grids())]]
                for suf, base, r in pairs:
                    if self.prod_done(p.id, suf, p.expts):
                        continue
                    s = self.ensure_work(p.id, base, p.expts)
                    if not s:
                        self.issue(f"step 4 needs the {p.id}{base or ' ' + c.fine_txt} product")
                        ok_all = False
                        continue
                    ok_all &= self.make(p.id, p.expts, suf, f"step 4: {p.id}{suf}",
                                        [f"sellonlatbox,{REGIONS[r][0]}"], [s])
 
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
                rmv = [self.in005, *self.inREG.values(), *self.inRM.values(), self.der_in]
                if staged:
                    rmv.append(staged)
                for f in rmv:
                    rm(f)
            if c.der_mode == "uv":
                for p in prods:
                    for suf in self.suffixes():
                        rm(self.work_path(p.id, suf))
                if src005 != self.in005:
                    rm(src005)             # combined u,v subdaily rebuilt for step 2
            self.log(f"================= year ok in {fmt_elapsed(time.time() - t0)} =================")
        else:
            self.log(f"year finished WITH PROBLEMS in {fmt_elapsed(time.time() - t0)}; "
                     f"intermediate kept: {self.in005}")
        return not bad
 
    # ---- --vpd-from-daily: VPD from processed daily products, grid by grid
    @staticmethod
    def vpdd_grid(suf: str) -> str:
        """grid part of a product suffix: '' (0.05deg), '_01deg', '_1deg' or '_2deg'"""
        m = re.search(r"(_01deg|_1deg|_2deg)$", suf)
        return m.group(1) if m else ""

    def vpdd_sources(self, suf: str) -> tuple:
        """(sources, n) of one grid/crop suffix: the processed daily Tmax, Tmin, Td files
        $BASE/<label>/cerra_dm_<label>_<year>_<srctag><suf>.nc, checked for equal step
        counts and dates; (None, 0) + ISSUE if unusable."""
        c, y = self.c, self.year
        stag = c.vpdd_tag or c.tag
        srcs = {}
        for key, lab in zip(("tmax", "tmin", "td"), c.vpdd_src):
            p = c.base / lab / f"cerra_dm_{lab}_{y}_{stag}{suf}.nc"
            if not p.exists():
                if dry():
                    self.log(f"   DRY: {key} source does not exist yet, assumed: {p.name}")
                else:
                    seen = sorted(x.name for x in (c.base / lab).glob(f"cerra_dm_{lab}_{y}_*{suf}.nc"))
                    hint = ""
                    if seen:
                        hint = f"; files of {y} there: {', '.join(seen[:4])}"
                        if not c.land_only and any(c.land_tag in s for s in seen):
                            hint += f" -- products are land-masked: add --land-only " \
                                    f"(--lsm-threshold {c.lsm_thr:g}) so the tags match"
                        elif not c.vpdd_tag:
                            hint += " -- or set --vpd-src-tag"
                    self.issue(f"--vpd-from-daily: {key} source not found: {p}{hint}")
                    return None, 0
            srcs[key] = p
        if not all(p.exists() for p in srcs.values()):      # dry run without sources
            return srcs, 365
        ns = {k: ntime(p) or 0 for k, p in srcs.items()}
        if dry() and not all(ns.values()):
            return srcs, 365                               # dry run: unreadable -> assume a full year
        if not all(ns.values()) or len(set(ns.values())) != 1:
            self.issue(f"--vpd-from-daily{suf}: sources differ in timesteps or are empty ({ns})")
            return None, 0
        dates = {k: [t.date() for t in read_timestamps(p)] for k, p in srcs.items()}
        if not (dates["tmax"] == dates["tmin"] == dates["td"]):
            self.issue(f"--vpd-from-daily{suf}: the sources' dates do not match")
            return None, 0
        n = ns["tmax"]
        if n == 1:
            self.issue(f"--vpd-from-daily{suf}: sources have a single timestep -- not daily products")
            return None, 0
        return srcs, n

    def vpdd_conv(self, key: str, f: Path) -> str:
        """expression for degC of a source field (K or degC detected from the value
        range, once per source per year)"""
        if key in self._vpdd_conv:
            return self._vpdd_conv[key]
        tc = f"({key}-273.15)"                     # default: Kelvin
        if not dry() and Path(f).exists():
            lo = cdo_float(["output", "-timmin", "-fldmin", f])
            hi = cdo_float(["output", "-timmax", "-fldmax", f])
            if lo is not None and hi is not None:
                self.log(f"   {key} range: [{lo:.2f}, {hi:.2f}]")
                if lo > 150:
                    pass
                elif hi < 60:
                    tc = key
                    self.log(f"   {key} looks like degC")
                else:
                    self.issue(f"{key} range [{lo}, {hi}] does not identify K vs degC -- assuming Kelvin")
        self._vpdd_conv[key] = tc
        return tc

    def vpdd_expr(self, pid: str, conv: dict) -> tuple:
        """(field name, cdo expr) of one product: dm = VPD, dx = VPDmax, dn = VPDmin"""
        c = self.c
        fac = {"kPa": "0.1*", "hPa": "", "Pa": "100*"}[c.vpd_unit]

        def e0(k):          # saturation vapour pressure (hPa), Magnus (same as --dewpoint-from)
            t = conv[k]
            return f"(6.1094*exp(17.625*{t}/(243.03+{t})))"
        ea = e0("td")
        name, body = {"dm": (c.var, f"max(({e0('tmax')}+{e0('tmin')})/2-{ea},0)"),
                      "dx": (c.var_max, f"max({e0('tmax')}-{ea},0)"),
                      "dn": (c.var_min, f"max({e0('tmin')}-{ea},0)")}[pid]
        return name, f"{name}={fac}{body}"

    def run_vpdd(self, t0: float) -> bool:
        """--vpd-from-daily: FAO-56 VPD from the processed daily Tmax/Tmin/Td products.
        0.05deg and 0.1deg products (Europe and crops) are computed POINTWISE from the
        sources of the SAME grid/crop (e.g. _ger_01deg from the _ger_01deg sources);
        e0 is nonlinear, but at these resolutions the remap-before-e0 error is
        negligible. 1deg/2deg are remapped FROM the finest computed VPD (0.05deg, or
        0.1deg with --no-005deg) -- never computed from coarse Tmax/Tmin (convexity)."""
        c, y = self.c, self.year
        n_dry0 = _DRY_N[0]
        pids = ["dm"] + (["dx"] if c.daymax else []) + (["dn"] if c.daymin else [])
        for p in pids:
            mk(c.out_dir_for(p))
        self.log(f"VPD from processed daily products {','.join(c.vpdd_src)} "
                 f"(tag {c.vpdd_tag or c.tag}): es = [e(Tmax)+e(Tmin)]/2, ea = e(Td), "
                 f"products: {', '.join(pids)}, unit {c.vpd_unit}")
        sufs = self.suffixes()
        fine = [s for s in sufs if self.vpdd_grid(s) in ("", "_01deg")]
        base = c.fine_suf                             # finest computed grid
        ok_all, nmap = True, {}

        # 0.05 / 0.1deg: pointwise from the same-grid sources
        for suf in fine:
            srcs, n = self.vpdd_sources(suf)
            if not srcs:
                ok_all = False
                continue
            nmap[suf] = n
            if all(self.prod_done(p, suf, n) for p in pids):
                self.log(f"   VPD{suf or ' 0.05deg'}: all products exist and complete -- skipped")
                continue
            conv = {k: self.vpdd_conv(k, f) for k, f in srcs.items()}
            ins = []
            for k, f in srcs.items():
                old = (first_name(f) if Path(f).exists() else None) or ("<field>" if dry() else None)
                if not old:
                    self.issue(f"cannot read the field name of {f}")
                    return False
                # common 12:00 stamps: daymean / daymax products may differ in time of day
                ins += ["-settime,12:00:00", f"-chname,{old},{k}", f]
            for p in pids:
                name, expr = self.vpdd_expr(p, conv)
                ok_all &= self.make(p, n, suf, f"VPD {p}{suf or ' 0.05deg'}",
                                    [f"setattribute,{name}@units={c.vpd_unit}", f"-expr,{expr}",
                                     "-merge"], ins)

        # 1deg / 2deg: remapped from the finest computed VPD
        grids = dict(c.coarse_grids())
        noted = False
        for suf in (s for s in sufs if s not in fine):
            g = self.vpdd_grid(suf)
            reg = suf[1:len(suf) - len(g)]               # '' for Europe, else the region
            n = nmap.get(f"_{reg}{base}" if reg else base)
            if n is None:
                self.issue(f"VPD{suf}: no finer VPD product (VPD{(f'_{reg}' if reg else '') + base}) "
                           "to remap from -- skipped")
                ok_all = False
                continue
            if not reg:                                   # Europe coarse grid
                src_suf, args = base, [f"remap{c.remap},{grids[g]}"]
            elif c.ger_only:                              # region only: remap the box, crop again
                src_suf = f"_{reg}{base}"
                args = [f"sellonlatbox,{REGIONS[reg][0]}", f"-remap{c.remap},{grids[g]}"]
                if not noted:
                    self.log("   note: --germany-only -- the coarse VPD border cells are remapped "
                             "from the box only (no margin), they may differ from a full run")
                    noted = True
            else:                                         # crop of the Europe coarse product
                src_suf, args = g, [f"sellonlatbox,{REGIONS[reg][0]}"]
            for p in pids:
                src = self.comp_files(p, src_suf)[0]
                if not dry() and not src.exists():
                    self.issue(f"VPD{suf}: source product {src.name} missing -- skipped")
                    ok_all = False
                    continue
                ok_all &= self.make(p, n, suf, f"VPD {p}{suf}", args, [src])

        if dry():
            self.log(f"DRY: {_DRY_N[0] - n_dry0} cdo command(s) planned for this year")
            return ok_all
        bad = not ok_all
        self.log("final check:")
        for p in pids:
            for suf in sufs:
                n = nmap.get(suf) or nmap.get(suf[:len(suf) - len(self.vpdd_grid(suf))] + base)
                for f in self.comp_files(p, suf):
                    nt = ntime(f) if f.exists() else None
                    if n is None or nt != n:
                        self.issue(f"{f.name}: {nt or 0} timesteps or missing (expected {n})")
                        bad = True
                    else:
                        clean_axes(f, self.pre)
                        self.log(f"   {hsize(f)}  {n} timesteps  {f}")
        self.log(f"================= year {'ok' if not bad else 'finished WITH PROBLEMS'} "
                 f"in {fmt_elapsed(time.time() - t0)} =================")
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
                    self.log("   temperature looks like degC" +
                             (" -- dew point written in degC" if c.der_mode == "dp" else ""))
                else:
                    self.issue(f"temperature range [{tlo}, {thi}] does not identify K vs degC -- assuming Kelvin")
            if c.der_mode == "vpd":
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
                    expr = f"{c.var}={fac}{e0('tk')}*(1-{rhc('rh')}/100)"
                    self.log(f"   VPD = es(T) * (1 - RH/100) per subdaily step, output in {c.vpd_unit}")
                else:
                    es = f"(({e0('tmax')})+({e0('tmin')}))/2"
                    if c.vpd_rh == "minmax":     # FAO-56 eq. 17
                        ea = (f"(({e0('tmin')})*{rhc('rhmax')}/100"
                              f"+({e0('tmax')})*{rhc('rhmin')}/100)/2")
                        how = "ea = [e(Tmin)*RHmax + e(Tmax)*RHmin] / 200 (FAO-56 eq. 17)"
                    else:                        # FAO-56 eq. 19
                        ea = f"{rhc('rh')}/100*{es}"
                        how = "ea = RHmean/100 * es (FAO-56 eq. 19)"
                    expr = f"{c.var}={fac}max({es}-({ea}),0)"
                    self.log(f"   VPD = es - ea, es = [e(Tmax) + e(Tmin)] / 2, {how}; "
                             f"output in {c.vpd_unit}")
                    if c.vpd_dxdn:   # same daily ea, saturation at Tmax / Tmin
                        expr += (f";{c.var}{VPD_DX}={fac}max({e0('tmax')}-({ea}),0)"
                                 f";{c.var}{VPD_DN}={fac}max({e0('tmin')}-({ea}),0)")
                        self.log("   + VPDmax = e(Tmax) - ea, VPDmin = e(Tmin) - ea (for --daymax / --daymin)")
            else:
                g = f"ln(max(rh,0.01)/100)+17.625*{tconv}/(243.03+{tconv})"
                expr = f"{c.var}={tout}243.03*({g})/(17.625-({g}))"
 
        merged = c.tmp_dir / f"cerra_{c.var}_{y}_merged_side.nc"
        tmps.append(merged)
        if c.vpd_daily:
            # daily Tmax/Tmin (+ RHmax/RHmin or RHmean) from the subdaily sides,
            # still on the native grid (identical daily time axes -> merge is safe)
            rh_ops = (["-chname,rh,rhmax", "-daymax", s1, "-chname,rh,rhmin", "-daymin", s1]
                      if c.vpd_rh == "minmax" else ["-daymean", s1])
            margs, mins = ["merge", "-chname,tk,tmax", "-daymax", s2,
                           "-chname,tk,tmin", "-daymin", s2, *rh_ops], []
            mwhat = f"daily Tmax/Tmin + RH{'max/min' if c.vpd_rh == 'minmax' else 'mean'}"
        else:
            margs, mins, mwhat = ["merge"], [s1, s2], "merge inputs"
        ok = (cdo(mwhat, margs, mins, merged, self.pre)
              and cdo(f"{c.der_mode} conversion (expr)",
                      ([f"setattribute," + ",".join(f"{c.var}{x}@units={c.vpd_unit}" for x in
                                                ("", *((VPD_DX, VPD_DN) if c.vpd_dxdn else ()))),
                        f"-expr,{expr}"]
                       if c.der_mode == "vpd" else [f"expr,{expr}"]),
                      [merged], self.der_in, self.pre))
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
        if terms is not None and c.fill_nn:
            # --fill-missing-nn: average over the layers that EXIST in each cell
            # (deep layers are missing on land where the soil is shallower than
            # the layer), sum(w_i x_i) / sum(w_i) over valid layers; cells without
            # any layer (sea) stay missing and are filled AFTERWARDS, on the 2-D
            # average (step 1), so no layer takes values of distant cells
            lnames = [t.split("*", 1)[1] for t in terms]
            num = "+".join(f"(isMissval({ln})?0:{wi:g}*{ln})" for wi, ln in zip(w, lnames))
            den = "+".join(f"(isMissval({ln})?0:{wi:g})" for wi, ln in zip(w, lnames))
            expr = (f"_num={num};_den={den};"
                    f"{c.out_var}=(_den>0)?_num/_den:missval({lnames[0]})")
            self.log("   --fill-missing-nn: depth average over the valid layers of each cell")
        elif terms is not None:
            expr = f"{c.out_var}=({'+'.join(terms)})/{sum(w):g}"
        if terms is not None:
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
 
    # ---- phase 2 (--ndays): trailing N-day mean / sum of the daily means
    def run_ndays(self) -> bool:
        """For every --ndays N and --ndays-op, and every grid/crop the daily means
        exist on: value of day d = mean (or sum) of the daily means d-N+1 .. d.
        Built from the finished cerra_dm_* files of the SAME grid, so masks and
        remaps are inherited (mean and sum commute with the linear remaps).
        The last N-1 days of the previous year's dm file fill the window at the
        start of the year; without it those days use the shorter window."""
        c = self.c
        prev_job = YearJob(c, self.year - 1)
        ok_all = True
        for lab, n, op in c.nday_specs:
            od = c.nday_dir(lab)              # own directory, like daymax/daymin
            mk(od)
            for suf in self.suffixes():
                for cur, prev in zip(self.comp_files("dm", suf), prev_job.comp_files("dm", suf)):
                    # window in the variable label: cerra_dm_tp_2020_* -> cerra_dm_tp_30dsum_2020_*
                    out = od / cur.name.replace(f"_{self.year}_", f"_{lab}_{self.year}_", 1)
                    ok_all &= self.nday_one(n, op, lab, cur, prev, out)
        return ok_all
 
    def nday_one(self, n: int, op: str, lab: str, cur: Path, prev: Path, out: Path) -> bool:
        """One N-day product. The step count follows the dm file (365, or fewer for a
        --partial-years year); YEAR-1 is prepended only if it ends on Dec 31 directly
        before YEAR's first day and holds at least N-1 days."""
        c, y = self.c, self.year
        what = f"step 5: {lab} {out.name}"
        nc = (ntime(cur) or 0) if cur.exists() else (365 if dry() else 0)
        if (not c.force_data and nc and out.exists() and ntime(out) == nc
                and all(nm.endswith(f"_{lab}") for nm in cdo_query(["showname", out]).split() or ["?"])
                and (not is_ger(out) or box_ok(out, self.pre))):
            self.log(f"   {what}: exists and complete -- skipped")
            return True
        if not dry() and not nc:
            self.issue(f"{lab}: daily means {cur.name} missing or empty -- skipped")
            return False
        names = self.field_names(cur)
        ren = "chname," + ",".join(f"{nm},{nm}_{lab}" for nm in names)   # rzwc -> rzwc_7dmean
        env = {"CDO_TIMESTAT_DATE": "last"}       # label each window with its LAST day
        tmps: list[Path] = []
        if dry():
            pn = 365
            prev_ok = prev.exists() or (y - 1) in c.years
        else:
            pn = (ntime(prev) or 0) if prev.exists() else 0
            prev_ok = pn >= n - 1
            if prev_ok:
                # the previous file must end on Dec 31 and this one start on Jan 1, else
                # the window would bridge a gap (e.g. a --partial-years first year)
                pe, ce = edge_dates(prev), edge_dates(cur)
                prev_ok = bool(pe and ce and pe[1] == date(y - 1, 12, 31) and ce[0] == date(y, 1, 1))
        if prev_ok:
            cat = c.tmp_dir / f"{out.stem}.prevcat.nc"
            tmps.append(cat)
            ok = (cdo(f"{lab}: last {n - 1} day(s) of {y - 1} + {y}", ["mergetime"],
                      [f"-seltimestep,{pn - n + 2}/{pn}", prev, cur], cat, self.pre)
                  and cdo(what, [ren, f"-run{op},{n}"], [cat], out, self.pre, env=env))
        else:
            self.issue(f"{lab}: no usable {y - 1} daily means directly before {y} ({prev.name}) -- "
                       f"the first {n - 1} day(s) use the shorter window "
                       f"({'mean of the available days' if op == 'mean' else f'sum scaled to {n} days'})")
            parts = []
            kmax = min(n - 1, nc)
            for k in range(1, kmax + 1):
                h = c.tmp_dir / f"{out.stem}.head{k}.nc"
                tmps.append(h)
                args = ([f"timmean", f"-seltimestep,1/{k}"] if op == "mean" else
                        [f"mulc,{n / k:g}", "-timsum", f"-seltimestep,1/{k}"])
                if not cdo(f"{lab}: partial window day {k}", args, [cur], h, self.pre, env=env):
                    break
                parts.append(h)
            ok = len(parts) == kmax
            if ok and nc >= n:            # a (partial) year shorter than N has no full window
                body = c.tmp_dir / f"{out.stem}.body.nc"
                tmps.append(body)
                ok = cdo(f"{lab}: full windows", [f"run{op},{n}"], [cur], body, self.pre, env=env)
                parts.append(body)
            ok = ok and cdo(what, [ren, "-mergetime"], parts, out, self.pre)
        for t in tmps:
            rm(t)
        if not ok:
            self.issue(f"{what} failed")
            return False
        if not dry():
            nt = ntime(out)
            if nt != nc:
                self.issue(f"{out.name}: {nt} timesteps (expected {nc}, like {cur.name})")
                return False
            clean_axes(out, self.pre)
            if is_ger(out):
                stamp_box(out, self.pre)
            self.log(f"   {hsize(out)}  {nc} timesteps  {out}")
        return True
 
    # ---- phase 2 (--lags / --leads): daily means of the previous / next day(s)
    def run_shifts(self) -> bool:
        """For every --lags / --leads K and every grid/crop the daily means exist
        on: value of day d = daily mean of d-K (lag) or d+K (lead), with YEAR's
        time axis. YEAR-1 / YEAR+1 supply the days across the year boundary."""
        c = self.c
        prev_job, next_job = YearJob(c, self.year - 1), YearJob(c, self.year + 1)
        ok_all = True
        for lab, k in c.shift_specs:
            od = c.nday_dir(lab)              # $BASE/<VAR>_lag1, like the N-day products
            mk(od)
            for suf in self.suffixes():
                for cur, prev, nxt in zip(self.comp_files("dm", suf),
                                          prev_job.comp_files("dm", suf),
                                          next_job.comp_files("dm", suf)):
                    out = od / cur.name.replace(f"_{self.year}_", f"_{lab}_{self.year}_", 1)
                    ok_all &= self.shift_one(k, lab, cur, prev if k > 0 else nxt, out)
        return ok_all

    def shift_one(self, k: int, lab: str, cur: Path, nb: Path, out: Path) -> bool:
        """One lag (k > 0) / lead (k < 0) product: cat the |k| boundary days of the
        neighbouring year (nb) to YEAR, select the shifted steps and put them on
        YEAR's time axis (cdo add with 0 x YEAR's daily means)."""
        c, y = self.c, self.year
        n = abs(k)
        what = f"step 5: {lab} {out.name}"
        nc = (ntime(cur) or 0) if cur.exists() else (365 if dry() else 0)
        if (not c.force_data and nc and out.exists() and ntime(out) == nc
                and all(nm.endswith(f"_{lab}") for nm in cdo_query(["showname", out]).split() or ["?"])
                and (not is_ger(out) or box_ok(out, self.pre))):
            self.log(f"   {what}: exists and complete -- skipped")
            return True
        if not dry() and not nc:
            self.issue(f"{lab}: daily means {cur.name} missing or empty -- skipped")
            return False
        if nc < n:
            self.issue(f"{lab}: {cur.name} has only {nc} day(s) -- skipped")
            return False
        names = self.field_names(cur)
        ren = "chname," + ",".join(f"{nm},{nm}_{lab}" for nm in names)   # tp -> tp_lag1
        ny = y - 1 if k > 0 else y + 1
        if dry():
            nn = 365
            nb_ok = nb.exists() or ny in c.years
        else:
            nn = (ntime(nb) or 0) if nb.exists() else 0
            nb_ok = nn >= n
            if nb_ok:
                be, ce = edge_dates(nb), edge_dates(cur)
                nb_ok = bool(be and ce and (
                    (be[1] == date(y - 1, 12, 31) and ce[0] == date(y, 1, 1)) if k > 0 else
                    (ce[1] == date(y, 12, 31) and be[0] == date(y + 1, 1, 1))))
        if nb_ok:
            edge = ([f"-seltimestep,{nn - n + 1}/{nn}", nb] if k > 0 else
                    [f"-seltimestep,1/{n}", nb])
        else:
            self.issue(f"{lab}: no usable {ny} daily means {'before' if k > 0 else 'after'} "
                       f"{y} ({nb.name}) -- the {'first' if k > 0 else 'last'} {n} day(s) "
                       "take the nearest day of the year itself")
            edge = [f"-duplicate,{n}", f"-seltimestep,{1 if k > 0 else nc}", cur]
        parts = [*edge, cur] if k > 0 else [cur, *edge]
        first = 1 if k > 0 else n + 1
        cat = c.tmp_dir / f"{out.stem}.shiftcat.nc"
        ok = (cdo(f"{lab}: {y} + {n} boundary day(s) of {ny}", ["cat"], parts, cat, self.pre)
              and cdo(what, [ren, "-add", "-mulc,0", cur,
                             f"-seltimestep,{first}/{first + nc - 1}"], [cat], out, self.pre))
        rm(cat)
        if not ok:
            self.issue(f"{what} failed")
            return False
        if not dry():
            nt = ntime(out)
            if nt != nc:
                self.issue(f"{out.name}: {nt} timesteps (expected {nc}, like {cur.name})")
                return False
            clean_axes(out, self.pre)
            if is_ger(out):
                stamp_box(out, self.pre)
            self.log(f"   {hsize(out)}  {nc} timesteps  {out}")
        return True

    # ---- coarse grids in --germany-only mode
    def coarse_ger_only(self, p: Prod, r: str, mgm: list) -> bool:
        c, y = self.c, self.year
        coarse = c.coarse_grids()
        box = REGIONS[r][0]
        sufs = [f"_{r}{suf}" for suf, _ in coarse]
        if sufs and all(self.prod_done(p.id, s, p.expts) for s in sufs):
            self.log(f"   step 3: {p.id} {r} coarse products exist and complete -- skipped")
            return True
        base = f"cerra_{p.id}_{c.var}_{y}_{c.tag}_{r}"
        gm = c.tmp_dir / f"{base}_gm.nc"
        fulls = [c.tmp_dir / f"{base}{suf}_full.nc" for suf, _ in coarse]
        tmps = [gm, *fulls]
        for t in tmps:
            rm(t)
        src = self.inRM[r]
        ok = cdo(f"{p.id} {r} margin product on {c.fine_txt}", self.op_args(p, src, mgm), [src], gm, self.pre)
        for (suf, g), full in zip(coarse, fulls):
            if not (cdo(f"{p.id} remap to {suf}", [f"remap{c.remap},{g}"], [gm], full, self.pre)
                    and cdo(f"{p.id} {r} crop ({suf})", [f"sellonlatbox,{box}"], [full],
                            self.work_path(p.id, f"_{r}{suf}"), self.pre)
                    and self.finalize(p.id, f"_{r}{suf}")):
                ok = False
            else:
                for f in self.comp_files(p.id, f"_{r}{suf}"):
                    stamp_box(f, self.pre)
        for t in tmps:
            rm(t)
        if not ok:
            self.issue(f"step 3 failed ({p.id} {r} germany-only coarse)")
        return ok
 
 
def process_ndays(cfg: Cfg, year: int) -> tuple[int, bool]:
    try:
        job = YearJob(cfg, year)
        ok = job.run_ndays() if cfg.ndays else True
        if cfg.shift_specs:
            ok &= job.run_shifts()
        return year, ok
    except Exception as exc:
        issue(f"[{year}] unhandled exception (N-day / lag products): {exc!r}")
        return year, False
 
 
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
    ap.add_argument("--subdaily", action="store_true",
                    help="ALSO write the products at the input's subdaily resolution (cerra_sub_*, Feb 29 dropped)")
    ap.add_argument("--daymax", action="store_true",
                    help="ALSO write daily maximum values (cdo daymax), e.g. for "
                         "precipitation; same grids/crops as the daily means. Output "
                         "files use the cerra_dm_ prefix and the variable label with "
                         "a trailing 'm' stripped plus 'max' appended, and go to their "
                         "own directory: t2m -> $BASE/t2max/cerra_dm_t2max_*, tp -> "
                         "$BASE/tpmax/cerra_dm_tpmax_*; the field inside the files "
                         "is renamed by the same rule (t2m -> t2max). Skipped with a log note if the input "
                         "is already daily (the dx product would just duplicate the "
                         "daily means)")
    ap.add_argument("--daymin", action="store_true",
                    help="ALSO write daily minimum values (cdo daymin), e.g. for "
                         "temperature; same grids/crops, naming rule and directory "
                         "('min' appended: t2m -> $BASE/t2min/cerra_dm_t2min_*) and "
                         "skip rules as --daymax")
    ap.add_argument("--germany-only", action="store_true",
                    help="ONLY the Germany products (16x16 deg box 2-18E, 43-59N); coarse grids "
                         "remapped from box + 3deg margin")
    ap.add_argument("--uv-from", metavar="SPD,DIR",
                    help="u,v wind components from speed + direction (from-direction, deg): "
                         "u = -spd*sin(dir), v = -spd*cos(dir); per timestep on the native grid")
    ap.add_argument("--dewpoint-from", metavar="RH,T",
                    help="dew point from RH (percent) + temperature, inverse Magnus formula; "
                         "output in K or degC like the input temperature")
    ap.add_argument("--vpd-from", metavar="RH,T",
                    help="vapour pressure deficit from RH + temperature (output var = VAR): "
                         "VPD = es(T)*(1-RH/100), Magnus es; computed per subdaily step on "
                         "the native grid before remap and daily averaging")
    ap.add_argument("--vpd-unit", default="kPa", choices=("kPa", "hPa", "Pa"),
                    help="unit of the --vpd-from output (default kPa)")
    ap.add_argument("--vpd-method", default="subdaily", choices=("subdaily", "tminmax"),
                    help="subdaily (default): VPD per subdaily step, then averaged; "
                         "tminmax: FAO-56 daily VPD from Tmax/Tmin of the subdaily "
                         "temperature, es = [e(Tmax)+e(Tmin)]/2 (daily products only)")
    ap.add_argument("--vpd-rh", default="minmax", choices=("minmax", "mean"),
                    help="actual vapour pressure for --vpd-method tminmax: minmax "
                         "(default, RHmax with Tmin + RHmin with Tmax, FAO-56 eq. 17) "
                         "or mean (RHmean * es, FAO-56 eq. 19)")
    ap.add_argument("--vpd-from-daily", metavar="TMAX,TMIN,TD",
                    help="FAO-56 daily VPD from ALREADY PROCESSED 0.05deg daily products of "
                         "this script: VAR labels of daily Tmax, Tmin and mean dew point, "
                         "e.g. t2max,t2min,d2m (files $BASE/<label>/cerra_dm_<label>_<year>_<TAG>.nc); "
                         "es = [e(Tmax)+e(Tmin)]/2, ea = e(Td); no native input is read")
    ap.add_argument("--vpd-src-tag", default="", metavar="TAG",
                    help="product tag of the --vpd-from-daily sources (e.g. remapcon_land_thr0.5); "
                         "default: this run's tag (with --land-only also the unmasked tag)")
    ap.add_argument("--direct-01deg", dest="direct01", action="store_const", const=True,
                    default=None,
                    help="DEFAULT: step 1 remaps the NATIVE grid directly to 0.1deg (no "
                         "0.05deg intermediate or products); the land mask is built on 0.1deg "
                         "and 1deg/2deg are remapped from the 0.1deg products. Product and "
                         "mask names carry remap<m>_d01 so they never mix with 0.05deg-route "
                         "files")
    ap.add_argument("--via-005deg", dest="direct01", action="store_const", const=False,
                    help="the previous default: native -> 0.05deg, 0.1/1/2deg remapped from "
                         "the 0.05deg products, names without _d01. Implied by --no-01deg "
                         "and --no-005deg unless --direct-01deg is given")
    ap.add_argument("--no-005deg", dest="no005", action="store_true",
                    help="--vpd-from-daily only: write NO 0.05deg products; VPD is computed "
                         "directly on 0.1deg from the sources' 0.1deg products (e.g. "
                         "_ger_01deg), 1deg/2deg are remapped from it")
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
                    help="shift the native input timestamps once (step 0 for derived variables, "
                         "else step 1), e.g. --shift-time 1hour "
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
    ap.add_argument("--static", action="store_true",
                    help="input is a static single-timestep field (e.g. orography, one hour "
                         "on the first day): its first timestep is copied to every day of "
                         "each YEAR -> full-year daily products (365 steps). Uses any year's "
                         "input file if YEAR's is missing")
    ap.add_argument("--fill-missing-nn", action="store_true",
                    help="fill missing cells (e.g. the sea of soil fields such as the wilting "
                         "point) with the nearest valid cell (cdo setmisstonn) on the native grid "
                         "before any remap; names carry _nnfill. Not with --land-only")
    ap.add_argument("--partial-years", action="store_true",
                    help="accept years the input covers only partly (e.g. the first CERRA "
                         "year, which starts in September 1984): the contiguous run of "
                         "COMPLETE days of YEAR is processed and the products get one step "
                         "per day of that run (Feb 29 dropped) instead of 365")
    ap.add_argument("--ndays", default="", metavar="N[,N...]",
                    help="ALSO write trailing N-day windows of the daily means (one value "
                         "per day = days d-N+1..d, 365 steps, aligned with the dm files), "
                         "e.g. --ndays 3,7,30 -> $BASE/<VAR>_7dmean/cerra_dm_<VAR>_7dmean_*; "
                         "field renamed <field>_7dmean. Runs after all years (uses YEAR-1's dm file for "
                         "the window at the start of the year)")
    ap.add_argument("--lags", default="", metavar="K[,K...]",
                    help="ALSO write the daily means of the K-th PREVIOUS day, stamped with "
                         "day d (value(d) = dm(d-K), 365 steps, aligned with the dm files), "
                         "e.g. --lags 1 -> $BASE/<VAR>_lag1/cerra_dm_<VAR>_lag1_*; field "
                         "renamed <field>_lag1. Phase 2 like --ndays (YEAR-1 supplies the "
                         "first days)")
    ap.add_argument("--leads", default="", metavar="K[,K...]",
                    help="ALSO write the daily means of the K-th NEXT day (value(d) = "
                         "dm(d+K)), e.g. --leads 1 -> <VAR>_lead1; YEAR+1 supplies the "
                         "last days")
    ap.add_argument("--relabel-start", action="store_true",
                    help="ALSO write the accumulations relabeled to the START day of their "
                         "window: CERRA's 06-06 precipitation total is stamped with its end "
                         "day; <VAR>_startday(d) = window 06 UTC d -> 06 UTC d+1 (= the dm "
                         "value of d+1). $BASE/<VAR>_startday/cerra_dm_<VAR>_startday_*; "
                         "phase 2, YEAR+1 supplies Dec 31 (see METHODS 7c)")
    ap.add_argument("--ndays-op", default="mean", metavar="mean|sum|mean,sum",
                    help="statistic of the --ndays windows: mean (default), sum "
                         "(accumulation, e.g. precipitation), or both")
    ap.add_argument("--interval", type=int, default=0, metavar="HOURS",
                    help="ALSO write n-hourly means (cerra_<H>h_*); HOURS >= 2, must divide 24 "
                         "and be a whole number of input steps")
    ap.add_argument("--var-in", help="download file name component (same as positional VAR_IN)")
    ap.add_argument("--land-only", action="store_true",
                    help="mask all products to land (0.05deg land mask, fraction >= --lsm-threshold)")
    ap.add_argument("--mask-only", action="store_true",
                    help="only write/refresh the mask files and exit")
    ap.add_argument("--lsm", type=Path, metavar="FILE",
                    help="land-sea mask file (default CERRA_LSM_FILE or $BASE/download/...land_sea_mask_2005...)")
    ap.add_argument("--lsm-var", default="", metavar="<name|code>",
                    help="variable in the land-sea mask file: name, GRIB code, or empty = first")
    ap.add_argument("--lsm-threshold", type=float, default=0.5, metavar="T",
                    help="land if the remapped land fraction >= T (default 0.5)")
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
    ap.add_argument("--remapbil", action="store_true", help="bilinear interpolation for all remaps")
    ap.add_argument("--remapcon", action="store_true",
                    help="first-order conservative remapping (default; --remapbil wins if both)")
    ap.add_argument("--step1-remapbil", action="store_true",
                    help="use remapbil ONLY for step 1 (native -> 0.05deg); the land mask "
                         "and the coarse-grid remaps (steps 3/4) keep the global remapcon "
                         "setting. For inputs on projected/curvilinear grids without cell "
                         "corners (remapcon Abort: 'Source grid cell corner coordinates "
                         "missing!'). Product and mask names carry the tag "
                         "remapcon_s1bil so mixed runs never collide with pure-remapcon "
                         "files. No-op together with --remapbil (global bilinear wins).")
    ap.add_argument("--lowres", nargs="?", const="2deg", default="", metavar="GRIDS",
                    help="also write coarse products: --lowres = 2deg, --lowres 1deg,2deg = "
                         "both (default: none, only 0.1deg)")
    ap.add_argument("--no-lowres", action="store_true",
                    help="no coarse products (the default; overrides --lowres)")
    ap.add_argument("--regions", default=",".join(DEFAULT_REGIONS), metavar="R[,R...]",
                    help="Germany crops to write, comma-separated keys of REGIONS "
                         f"({', '.join(f'{k}: {v[0]}' for k, v in REGIONS.items())}); "
                         f"default {','.join(DEFAULT_REGIONS)}. Files carry _<R> "
                         "(_ger, _ger16_01deg, ...)")
    ap.add_argument("--no-01deg", dest="no01", action="store_true",
                    help="do NOT write the 0.1deg products (cerra_*_01deg / ..._ger_01deg); "
                         "by default they are always written (needs europe_01deg.txt in "
                         "CERRA_GRID_DIR). Independent of --no-lowres.")
    ap.add_argument("--01deg", dest="with01", action="store_true",
                    help="no-op, kept for old job scripts (0.1deg is the default now)")
    ap.add_argument("-f", "--force", action="store_true", help="redo products AND masks")
    ap.add_argument("--force-mask", action="store_true", help="rebuild only the masks")
    ap.add_argument("--force-data", action="store_true", help="redo only the products (masks reused)")
    ap.add_argument("--keep-intermediate", action="store_true",
                    help="keep the 0.05deg intermediate after a successful year")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cdo commands each year would run; execute and write nothing")
    ap.add_argument("--max-parallel", type=int, metavar="N",
                    default=int(os.environ.get("CERRA_MAX_PARALLEL", 8)),
                    help="years processed at the same time (default CERRA_MAX_PARALLEL or 8)")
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
    if sum(bool(x) for x in (a.uv_from, a.dewpoint_from, a.vpd_from, a.vpd_from_daily)) > 1:
        die("--uv-from, --dewpoint-from, --vpd-from and --vpd-from-daily are mutually exclusive")
    if a.depth_average and (a.uv_from or a.dewpoint_from or a.vpd_from or a.vpd_from_daily):
        die("--depth-average cannot be combined with --uv-from / --dewpoint-from / --vpd-from "
            "/ --vpd-from-daily")
    if a.vpd_unit != "kPa" and not (a.vpd_from or a.vpd_from_daily):
        log("WARN: --vpd-unit without --vpd-from / --vpd-from-daily -- ignored")
    if a.vpd_method != "subdaily" and not a.vpd_from:
        log("WARN: --vpd-method without --vpd-from -- ignored"
            + (" (--vpd-from-daily is always FAO-56 with ea = e(Td))" if a.vpd_from_daily else ""))
    if a.vpd_src_tag and not a.vpd_from_daily:
        log("WARN: --vpd-src-tag without --vpd-from-daily -- ignored")
    lowres = () if a.no_lowres else tuple(
        dict.fromkeys(g.strip() for g in a.lowres.split(",") if g.strip()))
    if set(lowres) - {"1deg", "2deg"}:
        die(f"invalid --lowres {a.lowres!r} (1deg, 2deg or 1deg,2deg)")
    # route: --direct-01deg (default) or --via-005deg; the 0.05deg-route-only
    # options --no-01deg / --no-005deg select the old route when neither is given
    if a.direct01 is None:
        a.direct01 = not (a.no01 or a.no005)
        if not a.direct01:
            log(f"NOTE: {'--no-01deg' if a.no01 else '--no-005deg'} -> 0.05deg route "
                "(--via-005deg; names without _d01)")
    if a.no005 and not a.vpd_from_daily:
        die("--no-005deg is only supported with --vpd-from-daily -- for the native chain "
            "use --direct-01deg (native -> 0.1deg directly)")
    if a.direct01 and a.no005:
        log("WARN: --no-005deg is implied by --direct-01deg -- ignored")
        a.no005 = False
    if (a.no005 or a.direct01) and a.no01:
        die(f"{'--direct-01deg' if a.direct01 else '--no-005deg'} with --no-01deg leaves no grid")
    if a.vpd_rh != "minmax" and not (a.vpd_from and a.vpd_method == "tminmax"):
        log("WARN: --vpd-rh only applies to --vpd-from with --vpd-method tminmax -- ignored")
    if a.vpd_from and a.vpd_method == "tminmax":
        if a.interval:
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
                  else ("vpd", a.vpd_from) if a.vpd_from
                  else ("vpdd", a.vpd_from_daily) if a.vpd_from_daily else ("", ""))
    mode_opt = {"uv": "--uv-from", "dp": "--dewpoint-from", "vpd": "--vpd-from",
                "vpdd": "--vpd-from-daily"}.get(mode, "")
    rv1 = rv2 = ""
    vpdd_src: tuple = ()
    if mode == "vpdd":
        parts = [p.strip() for p in spec.split(",")]
        if len(parts) != 3 or not all(parts) or len(set(parts)) != 3:
            die("--vpd-from-daily expects three different comma-separated VAR labels: TMAX,TMIN,TD")
        vpdd_src = tuple(parts)
        if var in vpdd_src:
            die(f"VAR '{var}' must differ from the --vpd-from-daily sources (it names the output dir)")
        if a.interval:
            die("--vpd-from-daily produces daily VPD -- --interval is not possible")
        if a.subdaily:
            log("WARN: --vpd-from-daily produces daily VPD -- --subdaily will be skipped")
        if a.shift_time:
            log("WARN: --shift-time with --vpd-from-daily -- ignored (the sources are already "
                "processed and shifted)")
            a.shift_time = ""
        if a.partial_years:
            log("WARN: --partial-years has no effect with --vpd-from-daily (the step count "
                "follows the source products)")
            a.partial_years = False
    elif mode:
        parts = spec.split(",")
        if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
            die("--uv-from / --dewpoint-from / --vpd-from expect two different comma-separated names")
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
    ndays: list[int] = []
    for t in (x for x in a.ndays.replace(" ", "").split(",") if x):
        if not t.isdigit() or not 2 <= int(t) <= 365:
            die(f"invalid --ndays entry '{t}' (whole days, 2..365)")
        if int(t) not in ndays:
            ndays.append(int(t))
    shifts = {}
    for opt, raw in (("--lags", a.lags), ("--leads", a.leads)):
        ks: list[int] = []
        for t in (x for x in raw.replace(" ", "").split(",") if x):
            if not t.isdigit() or not 1 <= int(t) <= 31:
                die(f"invalid {opt} entry '{t}' (whole days, 1..31)")
            if int(t) not in ks:
                ks.append(int(t))
        shifts[opt] = tuple(ks)
    nd_ops = [x for x in a.ndays_op.replace(" ", "").split(",") if x]
    if not nd_ops or any(o not in ("mean", "sum") for o in nd_ops):
        die(f"invalid --ndays-op '{a.ndays_op}' (mean, sum or mean,sum)")
    nd_ops = list(dict.fromkeys(nd_ops))
    if a.ndays_op != "mean" and not ndays:
        log("WARN: --ndays-op without --ndays -- ignored")
    if a.fill_missing_nn and a.land_only:
        die("--fill-missing-nn cannot be combined with --land-only (the land mask would "
            "remove the filled sea cells again)")
    if a.partial_years and a.static:
        log("WARN: --partial-years has no effect with --static (static fields are always "
            "expanded to the whole year)")
    if a.static:
        if mode:
            die(f"--static cannot be combined with {mode_opt}")
        if a.split_from:
            die("--static cannot be combined with --split-from (a static field has no chunks)")
        if a.interval:
            die("--static produces daily data -- --interval is not possible")
        if a.subdaily or a.daymax or a.daymin:
            log("WARN: --static input is daily -- --subdaily / --daymax / --daymin will be skipped")
        if a.shift_time:
            log(f"WARN: --static with --shift-time '{a.shift_time}': applied to the 12:00 "
                "stamps, so shifts under 12h keep every value on its day")
 
    regions = tuple(dict.fromkeys(x for x in a.regions.replace(" ", "").split(",") if x))
    bad = [x for x in regions if x not in REGIONS]
    if bad or not regions:
        die(f"invalid --regions '{a.regions}' (choose from {', '.join(REGIONS)})")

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
        with01=not a.no01, regions=regions,
        subdaily=a.subdaily, daymax=a.daymax, daymin=a.daymin, interval_h=a.interval, lowres=lowres,
        ndays=tuple(ndays), ndays_ops=tuple(nd_ops),
        lags=shifts["--lags"], leads=shifts["--leads"], relabel_start=a.relabel_start,
        heavy_par=a.parallel_heavy,
        force_data=a.force or a.force_data, force_mask=a.force or a.force_mask,
        keep_tmp=a.keep_intermediate, der_mode=mode, vpd_unit=a.vpd_unit,
        vpd_method=a.vpd_method, vpd_rh=a.vpd_rh, rv1=rv1, rv2=rv2,
        vpdd_src=vpdd_src, vpdd_tag=a.vpd_src_tag, no005=a.no005, direct01=a.direct01,
        depth_avg=a.depth_average, dw=(a.depth_weights or ""), out_var=(a.out_var or var),
        out_var_exp=bool(a.out_var), shift=(a.shift_time or ""),
        split_from=(a.split_from or ""), split_shift=(a.split_shift or ""),
        static=a.static, partial=a.partial_years, fill_nn=a.fill_missing_nn,
        lsm_file=lsm, lsm_var=a.lsm_var, lsm_thr=a.lsm_threshold,
        orog_file=orog, orog_var=a.orog_var, orog_max=a.orog_max)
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
         f"{f'vpd_from_daily={chr(44).join(cfg.vpdd_src)}/{cfg.vpd_unit} tag={cfg.vpdd_tag or cfg.tag} no005={cfg.no005} ' if cfg.der_mode == 'vpdd' else ''}"
         f"{f'vpd_rh={cfg.vpd_rh} ' if cfg.vpd_daily else ''}"
         f"depth_avg={cfg.depth_avg}{f' weights={cfg.dw}' if cfg.dw else ''}"
         f"{f' out_var={cfg.out_var}' if cfg.out_var != cfg.var else ''} "
         f"with01={cfg.with01} lowres={','.join(cfg.lowres) or 'none'} fine={cfg.fine_lab}{' (direct)' if cfg.direct01 else ''} regions={','.join(cfg.regions)} "
         f"force_data={cfg.force_data} force_mask={cfg.force_mask} thr={cfg.lsm_thr} "
         f"orog={'off' if not cfg.orog_on else f'max{cfg.orog_max:g}m (mask files only)'} "
         f"zip={os.environ.get('CERRA_ZIP') or 'off'} "
         f"heavy={cfg.heavy_par or 'unlimited'} "
         f"shift={cfg.shift or 'none'} "
         f"static={cfg.static} partial_years={cfg.partial} fill_nn={cfg.fill_nn} "
         f"ndays={','.join(cfg.nday_labels) or 'off'} "
         f"shifts={','.join(l for l, _ in cfg.shift_specs) or 'off'} "
         f"split={'on' if cfg.split_from else 'off'}"
         f"{f' ({cfg.split_shift})' if cfg.split_from and cfg.split_shift else ''}")
    log(f"  output   : {cfg.out_dir}   masks: {cfg.mask_dir}   grids: {cfg.grid_dir}")
    log("=" * 70)
 
    grids = [cfg.gfine] + ([] if cfg.mask_only else [g for _, g in cfg.coarse_grids()])
    for g in grids:
        if not g.exists():
            hint = " -- or pass --no-01deg" if (g == cfg.g01 and not cfg.fine_suf) else ""
            die(f"grid description not found: {g} (set CERRA_GRID_DIR{hint})")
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
    ok_years = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_year, cfg, y) for y in cfg.years]
        for fut in as_completed(futs):
            y, ok = fut.result()
            log(f"[{y}] finished {'OK' if ok else 'WITH ERRORS (see ISSUE lines)'}")
            rc |= (not ok)
            if ok:
                ok_years.append(y)
 
    # phase 2 (--ndays, --lags, --leads): N-day windows and lagged days need the
    # PREVIOUS (and for leads the NEXT) year's daily means too, so they run only
    # after every year's dm products exist
    if (cfg.ndays or cfg.shift_specs) and ok_years:
        log("=" * 70)
        log(f"phase 2: {', '.join(cfg.nday_labels + [l for l, _ in cfg.shift_specs])} "
            f"(built from the daily means) for {len(ok_years)} year(s)")
        with ProcessPoolExecutor(max_workers=1 if dry() else min(max_par, len(ok_years))) as ex:
            futs = [ex.submit(process_ndays, cfg, y) for y in sorted(ok_years)]
            for fut in as_completed(futs):
                y, ok = fut.result()
                log(f"[{y}] N-day products {'OK' if ok else 'WITH ERRORS (see ISSUE lines)'}")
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