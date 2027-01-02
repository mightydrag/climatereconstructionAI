#!/usr/bin/env python3
"""
analysis.py
===========
Per-grid-cell evaluation of NN downscaling output against reference data.

Two input modes:
  * CONFIG-FILE MODE (--args-file, recommended): pass the arguments file of
    the reconstruction run ('--key value' lines). The script extracts:
      - variable             <- --config-name (fallback: --var)
      - NN output directory  <- --evaluation-dirs / --config-name /
                               --run-name / data
      - reference files      <- --target-file-template (preferred; glob chars
                               allowed, tokens {var}/{var_nc}/{year}/{reg}/
                               {tag}/{res}); falls back to the LAST
                               comma-separated JSON of --test-names
      - FGC baseline files   <- found automatically (--fgc-baseline, see
                               FRACTION OF GAP CLOSED)
      - years                <- --start-year/--end-year (CLI --year-min/--year-max
                               override)
      - cell mask            <- --steady-mask-file (template), else
                               --steady-masks (first listed file), else
                               --static-mask-template, else --mask-file-template
                               (first evaluation year)
    Relative paths in the args file / JSON lists are resolved against the
    location of the args file / JSON list.
  * MANUAL MODE: --path-original, --path-nn, --var, --year-min, --year-max
    (the behaviour of the previous version).

PASS 1 (per year, lazy, one .compute() per year):
  bias, MSE, ubRMSE (unbiased RMSE = sqrt(RMSE^2 - bias^2), i.e. the
  standard deviation of the error), error quantiles, explained variance,
  correlation, day-of-year climatological sums (if --deseasonalize), scalar stats.
PASS 2 (only with --deseasonalize, per year):
  per-cell day-of-year climatology (from ALL years) is removed from BOTH
  fields; EV / correlation are recomputed on the anomalies.

CLIMATE MODE (--climate-mode): for free-running model output (MPI-GE), whose
  days are not the observed days, all day-by-day scores are meaningless;
  --climate-mode hands the remaining options to 4b_climate_evaluation.py,
  which compares distributions per season and member (see its --help).

PER YEAR (always): pooled bias / RMSE / ubRMSE of every evaluation year, to tell a
  model weakness from a shift in single years; with --seasonal also MAE, EV,
  correlation and variance ratio, and the same per year AND season (DJF = Jan,
  Feb and Dec of that calendar year). In the stats file and in
  <var>_<y0>-<y1>_yearly.csv.
SEASONAL (--seasonal): pooled verification statistics per meteorological
  season (DJF, MAM, JJA, SON) -- bias/RMSE/ubRMSE/MAE/EV/corr/R2/variance
  ratio of the NN, RMSE/MAE of the coarse input and the MAE fraction of
  gap closed per season; printed, written to the stats file and plotted in
  <var>_<y0>-<y1>_seasonal.png (one panel per metric) with JJA (summer)
  highlighted. Coarse values
  and the FGC use the points where NN, reference and coarse input are all
  valid (as the main FGC). 4a_slurm_evaluation.sh always passes --seasonal.

PAPER METRICS (--paper-metrics 1, default): additionally computes the metrics
of Wang & Tian (2024, doi:10.1007/s00382-024-07406-9) for comparison with that
paper: pooled KGE / KSS / RMSE, RMSE/KGE/KSS stratified by observation
percentile bins (--paper-percentiles, default 1,33,66,99), a per-cell KGE map,
the map correlation of the day-of-year climatology between NN and reference,
and for SPEI variables the per-cell drought intensity (SPEI <= -1 events) and
moderate/severe/extreme drought-category frequencies. Results are printed,
written into <var>_stats_<y0>-<y1>.txt and <var>_paper_metrics.json, and the
KGE / drought maps into <var>_maps_<y0>-<y1>.nc and *.png.

MAP DISPLAY: --map-zoom valid (default) crops every map panel to the bounding
box of the non-NaN cells (regions removed by the steady mask no longer shrink
the plotted region), and --map-aspect auto (default) sets the y/x aspect to
1/cos(mean latitude of the valid cells) so mid-latitude domains are not
squeezed vertically.

ANNUAL INDICES (--annual-indices 1, default): per-cell ETCCDI-style annual
indices RX1day / SDII (precipitation), TXx (t2max), TNn (t2min) plus the
interannual variability ratio (variance of the annual means over the years),
as NN / reference / bias / relative-bias maps in <tag>_maps.nc, figures and
the stats file.

FIGURES PDF (--figures-pdf 1, default): all <tag>_*.png are packed into
<tag>_figures.pdf, several per landscape page when they fit (shelf packing,
images keep their aspect ratio, sorted by file name).

Outputs (into --output-dir):
  <var>_maps_<y0>-<y1>.nc, <var>_stats_<y0>-<y1>.txt,
  <var>_paper_metrics.json, *.png

POINT / AREA STATISTICS (default: Hamburg at 53.5511N/9.9937E,
see --point-lat/--point-lon/--point-name; disable with --no-point-stats):
  the grid cell nearest to the point -- or, with --point-radius-km R > 0,
  ALL grid cells within R km (great-circle) of it -- is selected in the
  same per-year passes; pooled bias/RMSE/ubRMSE/MAE/EV/correlation/R2 over those
  cells (and their deseasonalized counterparts) are added to the stats
  file, plus time-series and value-distribution (histogram/CDF) figures
  (<var>_point_<name>_<y0>-<y1>_timeseries.png and _value_distribution.png,
  or _area_... with radius). The distribution uses all valid days and selected
  cells, without --qq-stride sub-sampling. When FGC baseline files are available,
  domain and point distributions include the baseline on samples valid in all
  three fields.
  The FRACTION OF GAP CLOSED PER METRIC (MAE, delta mean, variance ratio,
  delta p98, EMD, PSS, dry-day frequency, --fgc-tail events) is computed for
  the point as well, from ALL its days (no --qq-stride sub-sampling) and with
  the thresholds of the point itself: table in the stats file next to the
  pooled domain values, <tag>_point_<name>_fgc.csv and .png.

DISTRIBUTION MATCHING:
  variance ratio (var NN / var ref) and fraction of gap closed
  (1 - MAE(NN, ref) / MAE(coarse input, ref), per grid cell and pooled;
  a coarse grid is interpolated onto the target grid, --coarse-interp);
  falls back to the no-skill climatology baseline when no coarse input
  files are given); ROC curves
  with AUC and Peirce skill score (PSS) for exceedance events at the
  reference quantiles given by --roc-quantiles (<var>_roc_<y0>-<y1>.png);
  the ROC skill score ROCSS = 2 * AUC - 1 is reported alongside.

VALUE-STYLE METRICS (computed in pass 1, per grid cell and year on the
samples where BOTH fields are valid, then averaged over the years):
  * Spearman rank correlation (in addition to the Pearson correlation / R2)
  * percentile biases P_q(NN) - P_q(ref) for q in --pct-bias-quantiles,
    normalised by the reference mean (--pct-bias-norm mean, default;
    'none' keeps them in variable units). Absolute versions are always
    stored in the maps file.
  * per-cell ROCSS = 2 * AUC - 1 for the events ref > P_q(ref) with q in
    --rocss-quantiles (cell-wise thresholds)
  * precipitation only (auto-detected, or --wet-threshold): wet-day
    frequency of NN and reference (value >= threshold, default 1 mm/day),
    the frequency change NN - ref (percentage points) and relative change
    (%), plus ROCSS for wet-day occurrence. The same for DRY days (value <
    threshold): dry_freq_nn/_ref/_change (pp)/_change_rel (%); with a coarse
    input also its own change (dry_freq_change_coarse) and the fraction of
    gap closed 1 - |change NN| / |change coarse| (fraction_gap_closed_dryfreq,
    row 'Dry freq' of the per-metric FGC table; NaN where the coarse input
    misses by less than --fgc-min-gap x the reference dry-day frequency).
  * lag-1 autocorrelation of NN and reference per cell (VALUE BAC1; bias
    map bac1_bias), always.
  * fixed-threshold day frequencies (VALUE BFB0/BFA20/BFA25) via
    --thr-freq: 'auto' gives temperature variables days below 0 degC plus
    days above 20 degC (t2min-like) / 25 degC (t2max-like), degC converted
    to K for Kelvin data; maps freq_<label>_nn/_ref/_change (pp).
  * summary figure <var>_<y0>-<y1>_value_summary.png: one box per metric
    over all grid cells (pooled value as a dot); the dashed black line
    marks the observational reference (bias 0, correlation/R2/ROCSS 1).
    The numbers behind it go to <var>_<y0>-<y1>_value_summary.csv.

FRACTION OF GAP CLOSED:
  FGC = 1 - E(NN, ref) / E(baseline, ref), baseline = coarse input (else
  climatology), computed on the samples where NN, ref and baseline are all
  valid. --fgc-error mae|mse picks E (MAE default; MSE = training loss).
  --fgc-aggregate ratio-of-sums (default) sums the errors over all years
  per cell before dividing; mean-of-ratios averages yearly ratios (old
  behaviour, unstable where the baseline error is tiny, e.g. dry cells).
  FGC is also reported PER METRIC (MAE, delta mean, variance ratio,
  delta p98, EMD, PSS; with pass 3 also CRPS (1 - CRPS/MAE_coarse), Brier
  (mean BSS vs the coarse input over --brier-thresholds), dry / wet spells
  (days per year in spells >= --spell-days: 1 - |NN-ref|/|coarse-ref|) and
  Spell PSS (day-by-day PSS of being in a long spell, as a skill score vs the
  coarse input)): printed, written to the stats file and plotted as
  a variable x metric heatmap <var>_<y0>-<y1>_fgc_metrics.png with each
  cell annotated mean ± std (across grid cells for the per-cell metrics,
  across ROC quantiles for PSS). Bias, variance-ratio and p98 FGCs are NaN
  where the coarse input has no real gap (--fgc-min-gap); the per-cell
  bias / variance-ratio maps follow --fgc-aggregate (ratio-of-sums: cell
  bias and variances over all years, then one ratio). Pooled NN values are
  taken on the points where the coarse input exists. Distribution metrics
  (var ratio, p98, EMD) are best judged on --nn-suffix sample.
  --fgc-baseline names the baseline; one option, the files are found:
    era5 (default)  the ERA5 field of the variable, 2 deg product of
                    pre_process_era5.py in the era5_data folder next to
                    cerra_data (names from variables.py, e.g. dewpoint ->
                    era5_data/2d/era5_dm_2d_<year>_remapcon_<reg>_2deg.nc);
                    not found -> coarse, then climatology
    coarse          the CERRA target itself averaged to 2 deg: a much stricter
                    baseline, the model never sees this field unless the
                    run is driven by CERRA; not found -> climatology
    climatology     no files: the per-cell mean of the reference
    <template>      any other files, e.g. '/path/{var}/x_{var}_{year}_{reg}.nc'
                    (tokens as below, glob chars ok); must exist
  Baseline files may be on any regular lat/lon grid (--coarse-interp) and may
  name their variable differently. The baseline and files actually used are
  printed at startup and written to the stats-file header.

FRACTION OF GAP CLOSED ON TAIL EVENTS (--fgc-tail):
  The FGC above averages over ALL days, so it is dominated by ordinary days.
  --fgc-tail restricts it to the days of an event, e.g. droughts:
    --fgc-tail le:0.1          rzwc: days with ref <= the cell's p10
    --fgc-tail ge:0.9,ge:0.95  vpd: days with ref >= the cell's p90 / p95
    --fgc-tail lt:abs:1        tp: dry days, ref < 1 (FILE units, e.g. mm/day)
  Each token is OP:THRESHOLD, OP in lt/le/gt/ge. A plain number in (0, 1) is
  a quantile of the reference, taken PER GRID CELL over all evaluated years
  (an extra pre-pass over the reference files); 'abs:<value>' is a fixed
  threshold in file units. Use le/ge (not lt/gt) for quantiles of
  precipitation: its low quantiles are often exactly 0.
  Two FGC maps per token, always ratio-of-sums over all years (the errors are
  only summed on the event days, with the --fgc-error measure):
    obs: days where the REFERENCE is in the tail -- "how well does the NN get
         the observed events right compared with the baseline";
    any: days where the reference, the NN OR the baseline is in the tail
         (same threshold) -- also penalises false alarms. Conditioning on
         the observed events alone rewards a model that predicts the tail
         too often (the forecaster's dilemma), so read both.
  Cells with fewer than --fgc-tail-min-days event days (summed over the
  years) are NaN. Results: rows 'MAE <op> <thr>' / '... any' in the per-metric
  FGC table and heatmap (pooled = ratio of the error sums over all cells and
  days), maps fraction_gap_closed_tail_<key>[_any] and tail_<key>_days in the
  maps file, and one map + histogram figure per token and conditioning.
  Default --fgc-tail auto: precipitation lt:abs:<1 mm/day in the file
  unit>,le:0.25 (dry days and the driest quarter), rzwc le:0.1, vpd ge:0.9,
  other variables off; --fgc-tail off disables it. --fgc-tail-vpd (default
  auto = ge:0.9) is the spec of the --derive-vpd evaluation.

MAP COLOUR BARS:
  --cbar-levels N (default 11) discretises every map colour bar into N
  levels instead of a continuous gradient (0/1 = continuous).

SKILL THRESHOLDS (--skill-thresholds, on by default):
  after the pooled scalar metrics, pass/fail rules are evaluated for the
  variable and reported to stdout, the stats file and
  <tag>_skill_check.json. 'default' uses the built-in
  SKILL_THRESHOLDS_DEFAULTS, which propose satisfactory levels for the
  five daily downscaling variables (t2m, t2max, t2min,
  relative_humidity, tp) plus a generic 'default' group for all others.
  A custom spec is semicolon-separated groups 'var:rule,rule;...' with
  rules 'metric>=x', 'metric<=x', 'metric in [lo,hi]' or 'abs:metric<=x'
  (a group without 'var:' is the default group). --no-skill-check
  disables the check.

DERIVED VPD (--derive-vpd 1|auto): from the temperature (t2max + t2min, else
  t2m) and dewpoint files of the run and of the reference, per-year VPD
  (FAO-56 Eq. 11/12/14, kPa, clipped >= 0) is derived into
  <out-dir>/vpd_nn|vpd_ref and evaluated as the additional variable 'vpd'
  (output dir <out-dir>/vpd, same mask as the main variable). With the default
  --fgc-baseline era5 and complete daily ERA5 ingredient files, VPD is also
  derived from them into <out-dir>/vpd_era5 and used as the FGC baseline;
  otherwise FGC uses the climatology baseline. The reference files are taken
  from each variable's own --test-names list (config mode), else from the
  same folder or the sibling folder of the variable (.../t2max/ ->
  .../dewpoint/). Kelvin is recognised by the units attribute or, when that
  is missing (CRAI output), by the value range. 4a_slurm_evaluation.sh
  switches this on by itself, once per run, when the targets of the run hold
  a complete set (DERIVE_VPD=0 disables it). After both evaluations,
  combined figures with one panel per variable (main variable and vpd) are
  drawn per metric into <out-dir>/combined_<metric>_*.png.

SPATIAL STRUCTURE (PASS 4, per year; --spatial-metrics, auto: precipitation):
  per-cell scores cannot tell a spatially independent random draw from a
  coherent one. Pass 4 reports, for the evaluated field (use --nn-suffix
  sample), the reference and the coarse input on the cells valid in all of
  them: the distribution of the daily wet-area fraction (share of cells >=
  the wet-day threshold) and its correlation with the reference; and the
  statistics of AREA MEANS over --spatial-block-sizes b x b blocks, the whole
  domain and the regions of --area-mask-file (e.g. catchments): variance
  ratio, relative biases of the mean, p95, p99 and mean annual maximum, and
  the correlation with the reference. Independent noise shows up as a
  variance ratio / p99 bias that falls with the block size. Output: a table
  in the stats file, <tag>_spatial.csv and <tag>_spatial.png.

PROBABILISTIC SCORES AND SPELLS (PASS 3, per year):
  for hurdle runs the <name>_hurdle_params.nc files (p_wet, gamma_shape,
  wet_mean) next to the NN files give the full predictive distribution:
  closed-form CRPS (vs. the MAE of the evaluated field and of the coarse
  input -- the CRPS of a single value is its absolute error), Brier score
  and reliability for exceedance of --brier-thresholds (the NN probability
  vs. the 0/1 forecasts of the evaluated field and the coarse input and the
  per-cell climatology; <tag>_reliability.png). Dry/wet spells of at least
  --spell-days days (wet = value >= --spell-threshold): frequency, length,
  annual longest spell, and day-by-day hit rate / false alarms / CSI / PSS
  of 'inside a long spell' for the evaluated field, the most likely state
  of the distribution (P(wet) > 0.5) and the coarse input. For hurdle runs
  also the PROBABILITY of being inside a long spell (exact for draws that are
  independent between the days): Brier score, skill, reliability, and the
  yes/no scores of probability >= 0.5. Maps of all of
  these -> <tag>_prob_spell_maps.nc. VALUE AMS metrics (--ams-metrics):
  the MEDIAN of the annual longest dry/wet spell (BDryAMS/BWetAMS) joins
  the spell table, and for temperature variables cold/warm spells below /
  above the per-cell 10th/90th reference percentile (BColdAMS/BWarmAMS) are
  scored the same way.

File-name patterns and --mask-file support these placeholders:
    {var}    -> the variable/config name, e.g. 'relative_humidity'
    {var_nc} -> the NetCDF variable name, e.g. '2r' (VAR_FILE_DEFAULTS;
                falls back to the config name)
    {year}   -> the year (file patterns only, not --mask-file)
    {tag}    -> the per-variable remap/land tag of the newest CERRA product
                file names, e.g. 'remapcon_land_thr0.5' (VAR_TAG_DEFAULTS;
                rzwc: 'remapcon_s1bil_land_thr0.5')
    {res}    -> the target-grid resolution suffix (DEFAULT_RES, e.g. '01deg';
                override with --res, e.g. --res 005deg for the 0.05 deg
                products). NOTE: a '2deg' in the run name is the INPUT
                resolution; the target products use the high-res suffix,
                e.g. ..._ger_01deg.nc
    {tag} / {res} can be overridden per run with --tag / --res.
    --fgc-baseline templates additionally support:
    {evar} {elev} {etag} {eprefix}  -> the ERA5/MPI source name, pressure
                level, product tag and file prefix of the variable
                (variables.py), e.g. tp -> era5_dm_pr_<year>_remapcon_ger_2deg.nc
"""

import argparse
import contextlib
import importlib.util
import io
import subprocess
import sys
import glob
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import dask

import matplotlib
matplotlib.use("Agg")  # headless: MUST come before pyplot import on compute nodes
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Wang & Tian (2024, doi:10.1007/s00382-024-07406-9) paper-comparable metrics
# (PR #147), loaded directly from the repo file so the compute node does not
# have to import the whole package (torch) just for these NumPy functions.
REPO_ROOT = Path(__file__).resolve().parents[2]
pm = None
try:
    _pm_spec = importlib.util.spec_from_file_location(
        "paper_metrics",
        REPO_ROOT / "climatereconstructionai" / "utils" / "paper_metrics.py")
    pm = importlib.util.module_from_spec(_pm_spec)
    _pm_spec.loader.exec_module(pm)
except Exception as exc:
    print(f"WARNING: could not load paper_metrics ({exc}); "
          "--paper-metrics output will be skipped")

# FAO-56 vapour pressure / VPD (utils/humidity.py), loaded by path like
# paper_metrics so the compute node does not need the package (torch)
hum = None
try:
    _hum_spec = importlib.util.spec_from_file_location(
        "humidity",
        REPO_ROOT / "climatereconstructionai" / "utils" / "humidity.py")
    hum = importlib.util.module_from_spec(_hum_spec)
    _hum_spec.loader.exec_module(hum)
except Exception as exc:
    print(f"WARNING: could not load humidity ({exc}); "
          "--derive-vpd will be skipped")

# CERRA key -> ERA5/MPI source name and product tokens (variables.py, loaded
# by path like humidity so the compute node does not need the package), for
# the {evar}/{elev}/{etag}/{eprefix} file-name tokens of --fgc-baseline.
# Two naming families exist: the pre_process_era5.py products (ERA5_TWINS
# channel names, e.g. era5_day_tp_..._2deg.nc, era5_dm_rzwc_..._remapcon_land)
# and the raw ERA5/MPI source products (CMIP6 names, e.g.
# era5_dm_pr_2025_remapcon_ger32_2deg.nc); era5_candidates() lists both and
# the pattern resolution picks the one whose file exists.
vartab = None
ERA5_EVAR, ERA5_ELEV, ERA5_ETAG, ERA5_EPREFIX = {}, {}, {}, {}


# targets that are another variable's field relabelled: CERRA tp of the start
# day (06-06 UTC) is compared with the ERA5 tp of the same day (00-00 UTC)
ERA5_SAME_QUANTITY = {"tp_startday": "tp"}


def era5_candidates(var):
    """[(evar, eprefix, etag, elev)] for `var`: the ERA5_TWINS product name
    first, then the raw MPI/ERA5 (CMIP6) source name; deduplicated."""
    cands = []
    var = ERA5_SAME_QUANTITY.get(var, var)
    twin = getattr(vartab, "ERA5_TWINS", {}).get(var)
    if twin:
        lev = twin.get("level")
        cands.append((twin.get("var", var), twin.get("prefix", "dm"),
                      twin.get("tag", "remapcon"),
                      f"_lev{int(lev) * 100}" if lev else ""))
    entry = (getattr(vartab, "VARIABLES", {}) or {}).get(var) or {}
    mv = (entry.get("mpi") or {}).get("var")
    if mv:
        cands.append((mv, "dm", "remapcon", ""))
    if not cands:
        cands.append((var, "dm", "remapcon", ""))
    return list(dict.fromkeys(cands))


try:
    _vt_spec = importlib.util.spec_from_file_location(
        "crai_variables",
        REPO_ROOT / "climatereconstructionai" / "variables.py")
    vartab = importlib.util.module_from_spec(_vt_spec)
    _vt_spec.loader.exec_module(vartab)
    for _k in getattr(vartab, "VARIABLES", {}):
        _c = era5_candidates(_k)[0]
        ERA5_EVAR[_k], ERA5_EPREFIX[_k], ERA5_ETAG[_k], ERA5_ELEV[_k] = _c
except Exception as exc:
    print(f"WARNING: could not load variables.py ({exc}); the "
          "{evar}/{elev}/{etag}/{eprefix} tokens fall back to the variable name")

DROUGHT_METRIC_NAMES = (
    ["intensity_nn", "intensity_ref"]
    + [f"freq_{c}_{s}" for s in ("nn", "ref")
       for c in ("moderate", "severe", "extreme")]
    + [f"{m}_{s}" for m in ("nevents", "maxdur", "meandur") for s in ("nn", "ref")]
)

# One-line "what this metric says" footnotes for the figures (map_and_hist keys
# and the standalone figures); metric_note() falls back to a generic text.
METRIC_DESCRIPTIONS = {
    "mse": "MSE per cell: average squared NN-reference error; dominated by large errors, 0 = perfect.",
    "bias": "Mean error per cell: positive = NN too high, negative = too low; 0 = unbiased.",
    "rmse": "RMSE per cell: typical error magnitude in variable units; 0 = perfect.",
    "ubrmse": "Unbiased RMSE per cell: RMSE after removing the mean bias, i.e. the pure random error.",
    "correlation": "Pearson correlation per cell: 1 = perfect co-variation in time, 0 = none, -1 = inverted.",
    "r2": "R2 per cell (squared Pearson correlation): share of the reference variance co-explained.",
    "spearman": "Spearman rank correlation per cell: strength of monotone agreement, robust to outliers.",
    "kge": "KGE per cell (Wang & Tian 2024): 1 = perfect match of correlation, variability and bias combined.",
    "explained_variance": "Explained variance per cell: 1 = perfect, 0 = no better than predicting the mean.",
    "variance_ratio": "Variance ratio (NN / reference) per cell: 1 = correct variability, >1 = too variable.",
    "fraction_gap_closed": "FGC per cell vs the coarse input: 1 = full gap closed, 0 = no gain, <0 = worse than coarse.",
    "error_quantiles_hist": "Distribution across cells of per-cell error quantiles: where typical-to-extreme errors sit.",
    "roc": "ROC curves for exceeding reference quantiles: closer to the top-left corner = better event detection (AUC/ROCSS/PSS in the stats file).",
    "qq": "Q-Q plot of pooled NN vs reference values: points on the 1:1 line = matching distributions.",
    "seasonal": "Pooled verification metrics per season: how the NN skill varies across the year (JJA highlighted).",
    "fgc_metrics": "Fraction of gap closed per metric vs the coarse input: 1 = gap fully closed for that metric.",
    "value_distribution": "Histograms and CDF of NN, reference and available FGC-baseline values: overlap = matching distribution.",
    "value_summary": "Pooled metrics per year (diamonds) against the multi-year mean: year-to-year consistency.",
    "reliability": "Reliability diagram of exceedance probabilities: close to the diagonal = well calibrated.",
    "timeseries": "Area-mean NN vs reference time series and their error over time.",
}


def metric_note(fname):
    """Short description of what the figure `fname` shows."""
    if fname in METRIC_DESCRIPTIONS:
        return METRIC_DESCRIPTIONS[fname]
    if fname.startswith("q") and fname[1:].isdigit():
        return (f"Per-cell q{int(fname[1:]):02d} of the error (NN - reference): "
                "the error level exceeded only 1-q of the time; near 0 = small errors.")
    if fname.startswith("pct_bias_"):
        return ("Percentile bias per cell (P_q(NN) - P_q(reference)): "
                "0 = the q-th percentile of the distribution matches exactly.")
    if fname.startswith("rocss_"):
        return ("ROCSS per cell for events above the reference quantile: "
                "1 = perfect detection, 0 = no skill.")
    if fname.startswith("wet_freq_change_rel"):
        return "Relative change in wet-day frequency (NN vs reference) in %: 0 = unchanged."
    if fname.startswith("wet_freq_change"):
        return "Change in wet-day frequency (NN minus reference) in percentage points: 0 = unchanged."
    if fname.startswith("dry_freq_change_rel"):
        return "Relative change in dry-day frequency (NN vs reference) in %: 0 = unchanged."
    if fname.startswith("dry_freq_change_coarse"):
        return "Change in dry-day frequency of the coarse input (minus reference) in percentage points."
    if fname.startswith("dry_freq_change"):
        return "Change in dry-day frequency (NN minus reference) in percentage points: 0 = unchanged."
    if fname == "fraction_gap_closed_dryfreq":
        return ("FGC of the dry-day frequency vs the coarse input: 1 = frequency exact, 0 = no gain, "
                "<0 = worse.")
    if fname.startswith("rocss_wet"):
        return "ROCSS per cell for wet-day occurrence: 1 = perfect, 0 = no skill."
    if fname.startswith("drought_intensity"):
        return ("Mean SPEI of drought months (SPEI <= -1) per cell: more negative = stronger drought "
                "(Wang & Tian 2024).")
    if fname.startswith("drought_freq"):
        cat = fname.split("_")[2]
        return (f"Fraction of months in the {cat} drought category per cell "
                f"(Wang & Tian 2024): higher = more frequent {cat} drought.")
    if fname.startswith("drought_nevents"):
        return "Number of drought events (consecutive months with SPEI <= -1) per cell: higher = more events."
    if fname.startswith("drought_maxdur"):
        return "Longest drought event duration (months, SPEI <= -1) per cell: higher = longer droughts."
    if fname.startswith("drought_meandur"):
        return "Mean drought event duration (months, SPEI <= -1) per cell: higher = longer droughts."
    if fname == "interannual_var_ratio" or fname.startswith("idx_"):
        if fname == "interannual_var_ratio":
            return IDX_DESCRIPTIONS["interannual_var_ratio"]
        parts = fname.split("_")  # idx_<label>_<suffix>
        label, suffix = parts[1], parts[2]
        base = IDX_DESCRIPTIONS.get(label, f"Annual index {label}.")
        if suffix == "bias":
            return base + " Shown: bias map (NN - reference); 0 = unbiased."
        if suffix == "relbias":
            return base + " Shown: relative bias ((NN - ref)/|ref|); 0 = unbiased."
        return base + f" Shown: {suffix} field per cell."
    if fname.endswith("_anomaly"):
        base = fname[: -len("_anomaly")]
        base = {"ev": "explained_variance", "corr": "correlation"}.get(base, base)
        return metric_note(base) + " Computed after removing the day-of-year climatology."
    return f"Map of '{fname}' per grid cell; histogram = distribution of values over all valid cells."


# ------------------------------------------------------------------
# Skill thresholds (pass/fail criteria on the pooled scalar metrics)
# ------------------------------------------------------------------
# Proposed "satisfactory" levels for the five daily downscaling variables
# (daily fields over Germany vs the CERRA reference; bias/RMSE in the
# file units, everything else unitless), loosely following the daily skill
# reported for comparable CERRA downscaling studies (e.g. Wang & Tian
# 2024, doi:10.1007/s00382-024-07406-9). These are starting points to be
# refined -- edit freely or override with --skill-thresholds.
SKILL_THRESHOLDS_DEFAULTS = {
    "default": ["r2>=0.5", "fgc>=0.3", "var_ratio in [0.8,1.25]"],
    "t2m": ["r2>=0.9", "abs:bias<=0.5", "rmse<=1.5", "fgc>=0.7",
            "var_ratio in [0.95,1.05]"],
    "t2max": ["r2>=0.85", "abs:bias<=0.8", "rmse<=2.0", "fgc>=0.6"],
    "t2min": ["r2>=0.85", "abs:bias<=0.8", "rmse<=2.0", "fgc>=0.6"],
    "relative_humidity": ["r2>=0.75", "abs:bias<=5.0", "rmse<=8.0",
                          "fgc>=0.5"],
    "tp": ["r2>=0.5", "abs:bias<=0.2", "fgc>=0.3",
           "var_ratio in [0.8,1.2]", "abs:wet_freq_change_rel<=20.0"],
}


def parse_skill_rule(rule):
    """Parse one skill rule into (rule_text, metric, op, values, use_abs).
    Accepted forms: 'metric>=x', 'metric<=x', 'metric in [lo,hi]' and
    'abs:metric<op>x' (the absolute value is compared)."""
    text = rule.strip()
    body = text[4:] if text.startswith("abs:") else text
    use_abs = text.startswith("abs:")
    m = re.match(r"^([A-Za-z0-9_]+)\s*(>=|<=)\s*(-?[\d.]+)$", body)
    if m:
        return text, m.group(1), m.group(2), (float(m.group(3)),), use_abs
    m = re.match(r"^([A-Za-z0-9_]+)\s+in\s+\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]$",
                 body)
    if m:
        return text, m.group(1), "in", (float(m.group(2)), float(m.group(3))), use_abs
    raise SystemExit(f"--skill-thresholds: cannot parse rule '{text}' "
                     "(use 'metric>=x', 'metric<=x', 'metric in [lo,hi]' "
                     "or 'abs:metric<=x')")


def parse_skill_thresholds(spec, var):
    """Resolve the threshold rules for `var`. 'default' (or empty) -> the
    built-in SKILL_THRESHOLDS_DEFAULTS; otherwise semicolon-separated
    groups 'name:rule,rule;...' (a group without a name is the 'default'
    group). Returns (parsed_rules, source_description)."""
    if spec.strip().lower() in ("default", ""):
        groups, src = SKILL_THRESHOLDS_DEFAULTS, "built-in defaults"
    else:
        groups = {}
        for grp in spec.split(";"):
            grp = grp.strip()
            if not grp:
                continue
            if ":" in grp:
                name, rules = grp.split(":", 1)
                groups[name.strip()] = rules
            else:
                groups["default"] = grp
        src = "custom --skill-thresholds"
    rules = groups.get(str(var), groups.get("default", []))
    if isinstance(rules, str):
        rules = rules.split(",")
    parsed = [parse_skill_rule(r) for r in rules if r.strip()]
    return parsed, src


def run_skill_check(metrics, rules):
    """Evaluate parsed rules against the metric dict. Returns a list of
    result dicts (rule, value, passed, note); a NaN / missing metric never
    passes and is flagged in note."""
    results = []
    for text, metric, op, vals, use_abs in rules:
        if metric not in metrics:
            results.append({"rule": text, "value": None, "passed": False,
                            "note": f"metric '{metric}' not computed"})
            continue
        v = metrics[metric]
        if v is None or not np.isfinite(v):
            results.append({"rule": text, "value": np.nan, "passed": False,
                            "note": "value is NaN"})
            continue
        x = abs(float(v)) if use_abs else float(v)
        if op == ">=":
            ok = x >= vals[0]
        elif op == "<=":
            ok = x <= vals[0]
        else:
            ok = vals[0] <= x <= vals[1]
        results.append({"rule": text, "value": float(v), "passed": bool(ok),
                        "note": ""})
    return results


# ------------------------------------------------------------------
# Derived VPD (--derive-vpd) and combined per-variable figures
# ------------------------------------------------------------------
def vpd_ingredient_files(var, files, key, args=None):
    """{year: (nn_file, ref_file)} of the ingredient `key` for the years of
    `files` (the files of the evaluated variable `var`).

    Config mode: resolved like a run of 4a for that variable, i.e. from its
    own --test-names list. Otherwise the variable token of the file names is
    replaced; the reference is then looked up in the same folder and in the
    variable's own folder (cerra_data/t2max/ -> cerra_data/dewpoint/)."""
    if key == var:
        return dict(files)
    if args is not None and getattr(args, "args_file", None):
        sub = argparse.Namespace(**vars(args))
        sub.var, sub.var_file, sub.var_file_nn = key, None, None
        sub.fgc_baseline = "climatology"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                found = resolve_inputs(sub)[3]
        except (ValueError, KeyError, OSError):
            found = {}
        # a variable without its own list falls back to the LAST one, i.e. to
        # another variable: accept only files that are named after `key`
        if all(y in found and all(f"_{key}_" in Path(p).name for p in found[y])
               for y in files):
            return {y: found[y] for y in files}

    def sibling(path):
        path = Path(path)
        if f"_{var}_" not in path.name:
            raise ValueError(f"cannot derive a '{key}' file name from '{path}'")
        name = path.name.replace(f"_{var}_", f"_{key}_", 1)
        same = path.with_name(name)
        own = path.parent.parent / key / name
        return own if (path.parent.name == var and not same.is_file()) else same

    return {y: (sibling(nn), sibling(ref)) for y, (nn, ref) in files.items()}


def read_temperature_c(path, key):
    """Temperature / dewpoint field of `path` in degC. Kelvin is recognised by
    the units attribute; without a usable one (CRAI output files have none)
    by the values (median > 150)."""
    name = VAR_FILE_DEFAULTS.get(key, key)
    with xr.open_dataset(str(path)) as ds:
        da = ds[name] if name in ds.data_vars else ds[list(ds.data_vars)[0]]
        da = da.load()
    unit = str(da.attrs.get("units", "")).strip().lower()
    if unit in ("k", "kelvin"):
        kelvin = True
    elif unit in ("c", "degc", "deg_c", "celsius", "degree_celsius",
                  "degrees_celsius", "\u00b0c"):
        kelvin = False
    else:
        vals = da.values[np.isfinite(da.values)]
        kelvin = bool(vals.size and np.median(vals) > 150)
    return da - 273.15 if kelvin else da


def vpd_ingredient_set(var, files, args=None):
    """Temperature keys and NN/reference paths of a complete VPD ingredient set."""
    chosen, paths, problems = None, {}, []
    for cand in (("t2max", "t2min"), ("t2m",)):
        try:
            paths = {k: vpd_ingredient_files(var, files, k, args)
                     for k in (*cand, "dewpoint")}
        except ValueError as exc:
            problems.append(str(exc))
            continue
        missing = [str(p) for k in paths for y in files
                   for p in paths[k][y] if not Path(p).is_file()]
        if not missing:
            chosen = cand
            break
        problems.append(f"{'+'.join(cand)}+dewpoint: {len(missing)} missing, e.g. "
                        + ", ".join(missing[:3]))
    if chosen is None:
        raise FileNotFoundError(
            "no complete VPD ingredient set (t2max+t2min or t2m, plus dewpoint) "
            f"for the run of '{var}':\n  " + "\n  ".join(problems))
    return chosen, paths


def write_vpd_products(files, chosen, paths, side, label, odir):
    """Write per-year VPD from one side of an ingredient-path mapping."""
    odir.mkdir(parents=True, exist_ok=True)
    for y in sorted(files):
        fields = [read_temperature_c(paths[k][y][side], k)
                  for k in (*chosen, "dewpoint")]
        *temps, tdew = xr.align(*fields, join="exact")
        vpd = hum.vapour_pressure_deficit(temps, tdew)
        vpd.name = "vpd"
        vpd.attrs = {"units": "kPa", "long_name": "vapour pressure deficit",
                     "method": ("FAO-56 Eq. 11/12/14" if len(temps) == 2
                                else "FAO-56 Eq. 11/14"),
                     "references": hum.FAO56_REFERENCE}
        out = odir / f"vpd_{y}.nc"
        vpd.to_dataset().to_netcdf(out)
        print(f"derived VPD ({label}, {y}): {out}")


def derive_vpd(var, files, out_dir, args=None):
    """Derive per-year VPD (FAO-56, kPa) for the NN output and the reference
    from the run's temperature and dewpoint files, and write them as
    <out_dir>/vpd_nn/vpd_<year>.nc and <out_dir>/vpd_ref/vpd_<year>.nc.

    Temperature ingredients: t2max + t2min (FAO-56 Eq. 12) when both exist,
    else t2m (Eq. 11); dewpoint always (Eq. 14). Returns (nn_dir, ref_dir);
    raises FileNotFoundError listing the missing ingredient files."""
    if hum is None:
        raise RuntimeError("humidity module not loaded; cannot derive VPD")
    chosen, paths = vpd_ingredient_set(var, files, args)
    dirs = (out_dir / "vpd_nn", out_dir / "vpd_ref")
    for i, (label, odir) in enumerate(zip(("NN", "ref"), dirs)):
        write_vpd_products(files, chosen, paths, i, label, odir)
    return dirs


def derive_era5_vpd_baseline(var, files, out_dir, args=None):
    """Derive coarse VPD from complete daily ERA5 ingredients, else return None."""
    chosen, _ = vpd_ingredient_set(var, files, args)
    region = None
    if args is not None and getattr(args, "args_file", None):
        region = parse_args_file(args.args_file).get("region")
    region = region or region_from_name(next(iter(files.values()))[1])
    paths = {}
    for key in (*chosen, "dewpoint"):
        label, found = find_fgc_baseline("era5", key, files, reg=region)
        if label != "ERA5":
            print(f"VPD FGC baseline: daily ERA5 {key} is incomplete; "
                  "using climatology")
            return None
        paths[key] = {y: (path, path) for y, path in found.items()}
    odir = out_dir / "vpd_era5"
    write_vpd_products(files, chosen, paths, 0, "ERA5", odir)
    return odir


def discrete_cmap_norm(cmap, lo, hi, levels, vals):
    """(cmap, BoundaryNorm, bounds) with `levels` colours between lo and hi.
    Every extension (values of `vals` outside lo..hi) is an extra colour bin:
    BoundaryNorm raises a ValueError when ncolors < number of bins."""
    from matplotlib.colors import BoundaryNorm
    vals = np.asarray(vals, dtype="float64")
    vals = vals[np.isfinite(vals)]
    below = bool(vals.size and vals.min() < lo)
    above = bool(vals.size and vals.max() > hi)
    extend = {(False, False): "neither", (True, False): "min",
              (False, True): "max", (True, True): "both"}[(below, above)]
    ncolors = levels + int(below) + int(above)
    bounds = np.linspace(lo, hi, levels + 1)
    base = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    cmap_obj = (base.resampled(ncolors) if hasattr(base, "resampled")
                else plt.get_cmap(cmap, ncolors))
    return cmap_obj, BoundaryNorm(bounds, ncolors=ncolors, extend=extend), bounds


def combined_metric_figures(out_dir, main_var, main_tag, vpd_dir, years, args,
                            fgc_base="coarse input"):
    """One figure per metric with one panel per evaluated variable (the main
    variable and the derived vpd), sharing vmin/vmax and a discretised
    colour bar (--cbar-levels). Written to <out_dir>/combined_<metric>_*.png."""
    ylab = f"{years[0]}-{years[-1]}"
    entries = [(main_var, out_dir / f"{main_tag}_maps.nc")]
    vpd_maps = sorted(vpd_dir.glob("vpd_*_maps.nc"))
    if vpd_maps:
        entries.append(("vpd", vpd_maps[0]))
    if len(entries) < 2:
        print("combined figures: only one variable evaluated, skipped")
        return
    ds = {}
    for name, path in entries:
        if path.is_file():
            ds[name] = xr.open_dataset(path)
    if len(ds) < 2:
        print("combined figures: maps files missing, skipped")
        return
    keys = [k for k in ("fraction_gap_closed", "r2", "correlation", "rmse",
                        "bias", "variance_ratio")
            if all(k in d for d in ds.values())]
    levels = int(getattr(args, "cbar_levels", 0) or 0)
    for key in keys:
        das = {name: d[key] for name, d in ds.items()}
        vals = np.concatenate([da.values.ravel() for da in das.values()])
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        lo, hi = float(vals.min()), float(vals.max())
        if key == "bias":
            m = float(np.nanmax(np.abs(vals)))
            lo, hi = -m, m
        if lo == hi:
            pad = abs(lo) * 0.05 or 0.5
            lo, hi = lo - pad, hi + pad
        cmap = "RdBu_r" if key in ("bias", "correlation") else "viridis"
        if levels > 1:
            cmap_obj, norm, bounds = discrete_cmap_norm(cmap, lo, hi, levels, vals)
            cbar_kw = {"ticks": bounds}
        else:
            cmap_obj, norm = cmap, None
            cbar_kw = {}
        fig, axes = plt.subplots(1, len(das), figsize=(6.5 * len(das), 5),
                                 squeeze=False)
        for ax, (name, da) in zip(axes[0], das.items()):
            if norm is not None:
                da.plot(ax=ax, cmap=cmap_obj, norm=norm,
                        cbar_kwargs={"label": key, **cbar_kw})
            else:
                da.plot(ax=ax, cmap=cmap_obj, vmin=lo, vmax=hi,
                        cbar_kwargs={"label": key})
            ax.set_title(f"{name}, {ylab}")
        fig.suptitle(f"{key} per grid cell, {ylab} (FGC ref: {fgc_base})")
        fig.text(0.99, 0.005, metric_note(key), ha="right", va="bottom",
                 fontsize=7.5, style="italic", color="0.35")
        plt.tight_layout(rect=(0, 0.03, 1, 0.95))
        out = out_dir / f"combined_{key}_{'_vs_'.join(ds)}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Combined figure written to {out}")
    for d in ds.values():
        d.close()


# ------------------------------------------------------------------
# Arguments
# ------------------------------------------------------------------
# variable name used in file names / config-name  ->  NetCDF variable name
# inside the data files. Used when --var-file is not given explicitly.
VAR_FILE_DEFAULTS = {
    "t2m":               "2t",
    "t2max":             "2tmax",
    "t2min":             "2tmin",
    "dewpoint":          "dewpoint",
    "vpd":               "vpd",
    "orography":         "orog",
    "land_sea_mask":     "lsm",
    "tp":                "tp",
    "tp_startday":       "tp_startday",
    "relative_humidity": "2r",
    "surface_pressure":  "sp",
    "wind_speed":        "10si",
    "wind_direction":    "10wdir",
    "tciwv":             "tciwv",
    "rzwc":              "vsw",
    "mslp":              "msl",
    "geopot700":         "z700",
    "geopot500":         "z",
    "z700":              "z700",
    "z500":              "z500",
    "rh850":             "rh850",
    "t850":              "t850",
    "u850":              "u850",
    "v850":              "v850",
    "rh700":             "rh700",
    "t700":              "t700",
    "u700":              "u700",
    "v700":              "v700",
    "dewpoint850":       "dewpoint850",
}
# generic fallback candidates if the mapping misses
VAR_CANDIDATES = ["2t", "t2m", "tas", "air_temperature"]

# per-variable remap/land tag ({tag} token) of the newest CERRA product file
# names, cerra_dm_{var}_{year}_{tag}_ger_{res}.nc
# (notebooks/cerra_experiment_config.py: other = "remapcon_land_thr0.5",
#  other_vars = {"rzwc": "remapcon_s1bil_land_thr0.5"})
VAR_TAG_DEFAULTS = {
    "rzwc": "remapcon_s1bil_land_thr0.5",
    # variables.py "other": these target files use the remapcon_d01 variant
    "dewpoint850": "remapcon_d01",
    "rh700": "remapcon_d01",
    "v700": "remapcon_d01",
    "u700": "remapcon_d01",
    "t700": "remapcon_d01",
}
DEFAULT_TAG = "remapcon_land_thr0.5"
# target-grid suffix of the newest product files (cerra_experiment_config.py:
# high_res = "01deg"); NOT the input resolution ("2deg" in the run names)
DEFAULT_RES = "01deg"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NN downscaling evaluation")
    p.add_argument("--args-file", default=None,
                   help="Arguments file ('--key value' lines) of the "
                        "reconstruction run; drives variable, paths, years "
                        "and mask (recommended mode)")
    p.add_argument("--path-original", default=None,
                   help="[manual mode] reference data dir")
    p.add_argument("--path-nn", default=None,
                   help="[manual mode] NN output data dir")
    p.add_argument("--var", default=None,
                   help="Variable name used in file names "
                        "(config mode: fallback for --config-name)")
    p.add_argument("--var-file", default=None,
                   help="NetCDF variable name (default: auto-detected)")
    p.add_argument("--var-file-nn", default=None,
                   help="NetCDF variable name in the NN output files "
                        "(default: same as --var-file, else auto-detected)")
    p.add_argument("--year-min", type=int, default=None,
                   help="[manual mode] first year (config mode: optional filter)")
    p.add_argument("--year-max", type=int, default=None,
                   help="[manual mode] last year (config mode: optional filter)")
    p.add_argument("--output-dir", default=None,
                   help="Results/figures directory. Default: the experiment's "
                        "evaluation directory, i.e. the parent of the NN 'data' "
                        "dir (<evaluation-dirs>/<config-name>/<run-name>/ in "
                        "config mode, --path-nn/.. in manual mode) + "
                        "--output-subdir")
    p.add_argument("--output-subdir", default="analysis",
                   help="Sub-directory of the experiment's evaluation directory "
                        "used when --output-dir is not given (default: analysis)")
    p.add_argument("--nn-suffix", default="output",
                   help="Which evaluation file to analyse: 'output' (the mean / point "
                        "forecast, default) or 'sample' (one random draw, --write-sample "
                        "of the evaluation); token {nn} of --file-pattern-nn")
    p.add_argument("--file-pattern-nn", default="cerra_dm_{var}_{reg}_{year}_crai_{nn}.nc",
                   help="NN file name pattern relative to the NN output dir. "
                        "Tokens: {var} config name (e.g. 'relative_humidity'), "
                        "{var_nc} NetCDF var name (e.g. '2r'), {year}, "
                        "{tag}, {res}")
    p.add_argument("--file-pattern-ref", default="cerra_dm_{var}_{year}_{tag}_ger_{res}.nc",
                   help="[manual mode] reference file name pattern, newest CERRA "
                        "product naming cerra_dm_{var}_{year}_{tag}_ger_{res}.nc; "
                        "same tokens as --file-pattern-nn")
    p.add_argument("--fgc-baseline", default="era5", metavar="BASELINE",
                   help="Baseline of the fraction of gap closed: 'era5' (default) = "
                        "the ERA5 field of the variable, 'coarse' = the CERRA target "
                        "averaged to 2 deg, 'climatology', or a file template such as "
                        "'/path/{var}/x_{var}_{year}_{reg}.nc'. The era5 and coarse "
                        "files are found automatically (see FRACTION OF GAP CLOSED)")
    p.add_argument("--tag", default=None,
                   help="Override the {tag} token in file patterns (default: "
                        "remapcon_land_thr0.5; rzwc: remapcon_s1bil_land_thr0.5)")
    p.add_argument("--res", default=None,
                   help="Override the {res} token in file patterns (default: 01deg; "
                        "use e.g. 005deg when the NN output is on the 0.05 deg grid)")
    p.add_argument("--coarse-interp", choices=("nearest", "linear"),
                   default="linear",
                   help="How a coarse field on a different (e.g. 2 deg) grid is "
                        "put onto the target grid for the FGC baseline: 'linear' "
                        "(default) = bilinear interpolation; 'nearest' = the "
                        "value of the closest coarse cell (blocky: the FGC map "
                        "then shows the 2 deg cells)")
    p.add_argument("--rename-nn", default="",
                   help="Optional coord renames for the NN file, "
                        "e.g. 'longitude:lon,latitude:lat,valid_time:time'")
    p.add_argument("--quantiles", default="0.05,0.25,0.5,0.75,0.95",
                   help="Comma-separated error quantiles per grid cell")
    p.add_argument("--quantile-stride", type=int, default=1,
                   help="Time sub-sampling stride for the quantile maps")
    p.add_argument("--qq-stride", type=int, default=10,
                   help="Time sub-sampling stride of the pooled samples: QQ plot, "
                        "but also the pooled MAE, EV, R2, variance ratio, ROC and "
                        "fraction of gap closed (1 = all days)")
    p.add_argument("--dist-log", action="store_true",
                   help="Log-spaced bins and log axes in the value-distribution "
                        "figure (histogram and CDF); automatic for tp/tp_startday")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Scale factor applied to bias/RMSE/quantile MAPS only")
    p.add_argument("--chunk-time", type=int, default=30)
    p.add_argument("--deseasonalize", action="store_true",
                   help="Remove the per-cell day-of-year climatology (from ALL "
                        "years) from both fields before computing EV/correlation")
    p.add_argument("--seasonal", action="store_true",
                   help="Additionally compute the pooled verification statistics "
                        "per meteorological season (DJF, MAM, JJA, SON): printed, "
                        "written to the stats file and plotted in "
                        "<var>_<y0>-<y1>_seasonal.png (one panel per metric) "
                        "with JJA highlighted")
    p.add_argument("--mask-file", default=None,
                   help="NetCDF mask file; may contain the {var} and {var_nc} "
                        "tokens (config mode: --steady-masks from "
                        "the args file is used unless this is given)")
    p.add_argument("--mask-var", default=None,
                   help="Mask variable name (default: the only/first data var)")
    p.add_argument("--mask-value", type=float, default=1.0,
                   help="Mask value that defines the selection (default: 1)")
    p.add_argument("--mask-mode", choices=("keep", "exclude"), default="keep",
                   help="'keep': keep ONLY cells where mask == value; "
                        "'exclude': NaN the cells where mask == value")
    p.add_argument("--point-name", default="Hamburg",
                   help="Name of the point location for the point statistics "
                        "(used in the stats file and figure names)")
    p.add_argument("--point-lat", type=float, default=53.5511,
                   help="Latitude of the point for the point statistics; the "
                        "nearest grid cell is used (default: Hamburg)")
    p.add_argument("--point-lon", type=float, default=9.9937,
                   help="Longitude of the point for the point statistics; the "
                        "nearest grid cell is used (default: Hamburg)")
    p.add_argument("--point-radius-km", type=float, default=0.0,
                   help="If > 0, pool the point statistics over ALL grid "
                        "cells within this radius (km, great-circle) of "
                        "--point-lat/--point-lon instead of only the nearest "
                        "cell (default 0: single nearest cell)")
    p.add_argument("--no-point-stats", action="store_true",
                   help="Disable the point statistics (default: enabled for "
                        "the --point-lat/--point-lon location)")
    p.add_argument("--roc-quantiles", default="0.5,0.9,0.95,0.99",
                   help="Reference quantiles defining the exceedance events "
                        "for the ROC/AUC/PSS analysis (comma-separated)")
    p.add_argument("--roc-max-points", type=int, default=200000,
                   help="Max number of pooled samples used for the ROC "
                        "curve / AUC computation")
    p.add_argument("--prob-metrics", choices=("auto", "on", "off"), default="auto",
                   help="Probabilistic scores of the hurdle-gamma distribution "
                        "(CRPS, Brier score, reliability) from the "
                        "<name>_hurdle_params.nc files next to the NN files; auto: "
                        "on when these files exist")
    p.add_argument("--hurdle-params-suffix", default="hurdle_params",
                   help="Suffix that replaces output/sample in the NN file name "
                        "to find the hurdle parameter file")
    p.add_argument("--hurdle-shift", choices=("auto", "0", "1"), default="auto",
                   help="Whether the gamma models the excess over the hurdle "
                        "threshold (the run's --hurdle-shift); auto: the "
                        "'hurdle_shift' attribute of the parameter file")
    p.add_argument("--brier-thresholds", default="hurdle,1,10,20",
                   help="Exceedance thresholds in mm/day (converted to the file "
                        "unit like --wet-threshold auto) for the Brier score and "
                        "reliability; 'hurdle' = the run's hurdle threshold "
                        "(raw file units)")
    p.add_argument("--spell-metrics", choices=("auto", "on", "off"), default="auto",
                   help="Dry/wet spell metrics; auto: on for precipitation "
                        "(hurdle parameter files or tp/pr variable)")
    p.add_argument("--spell-days", type=int, default=10,
                   help="Minimum length (days) of a long dry/wet spell; 0 "
                        "disables the spell metrics")
    p.add_argument("--spell-threshold", default="auto",
                   help="Wet-day threshold for the spell metrics, wet = value "
                        ">= threshold; 'auto': 1 mm/day in the file unit (as "
                        "--wet-threshold auto, the ETCCDI wet day); a number is "
                        "taken in the file unit")
    p.add_argument("--spatial-metrics", choices=("auto", "on", "off"), default="auto",
                   help="Pass 4, spatial structure: daily wet-area fraction "
                        "(precipitation) and statistics of area means over "
                        "--spatial-block-sizes blocks, the whole domain and the "
                        "--area-mask-file regions; auto: on for precipitation. "
                        "Use with --nn-suffix sample to judge a random draw")
    p.add_argument("--spatial-block-sizes", default="5,10,20,40",
                   help="Pass 4: edge lengths (grid cells) of the square blocks "
                        "the fields are averaged over (comma-separated)")
    p.add_argument("--spatial-min-valid", type=float, default=0.5,
                   help="Pass 4: minimum share of valid cells for a block or "
                        "region mean (else NaN)")
    p.add_argument("--area-mask-file", default=None,
                   help="Pass 4: NetCDF on the target grid with region masks, "
                        "e.g. catchments: an integer variable whose distinct "
                        "positive values are the regions, or one 0/1 variable")
    p.add_argument("--area-mask-var", default=None,
                   help="Pass 4: variable in --area-mask-file (default: the "
                        "first variable with >= 2 dimensions)")
    # --- fraction of gap closed ---------------------------------------------
    p.add_argument("--fgc-error", choices=("mae", "mse"), default="mse",
                   help="Error measure of the fraction of gap closed: "
                        "1 - E_NN / E_baseline with E = MAE (default) or MSE "
                        "(MSE matches the training loss)")
    p.add_argument("--fgc-tail", default="auto",
                   help="Fraction of gap closed restricted to tail-event days, "
                        "comma-separated OP:THR tokens, OP in lt/le/gt/ge; THR "
                        "a quantile in (0,1) of the reference per grid cell "
                        "(over all years) or 'abs:<value>' in file units. "
                        "'auto' (default): precipitation lt:abs:<1 mm/day in the "
                        "file unit>,le:0.25; rzwc le:0.1; vpd ge:0.9; other "
                        "variables off. 'off' disables. See FRACTION OF GAP "
                        "CLOSED ON TAIL EVENTS")
    p.add_argument("--fgc-tail-min-days", type=int, default=10,
                   help="Minimum number of event days of a grid cell (over all "
                        "years) for its tail FGC; fewer -> NaN. Default 10")
    p.add_argument("--fgc-tail-vpd", default="auto",
                   help="--fgc-tail spec for the derived VPD evaluation "
                        "(--derive-vpd); 'auto' (default) = ge:0.9, 'off' "
                        "disables")
    p.add_argument("--fgc-min-gap", type=float, default=0.05,
                   help="Per-metric fraction of gap closed: only where the "
                        "coarse input has a real gap -- |bias| and |delta p98| "
                        ">= this x std(ref), |variance ratio - 1| >= this "
                        "(else NaN; the coarse input is often nearly unbiased, "
                        "which makes the ratio explode). Default 0.05")
    p.add_argument("--fgc-aggregate", choices=("ratio-of-sums", "mean-of-ratios"),
                   default="ratio-of-sums",
                   help="Per-cell fraction of gap closed over the years: "
                        "'ratio-of-sums' (default) sums the NN and baseline "
                        "errors over all years and divides once (robust for "
                        "dry cells / years with a tiny baseline error, e.g. "
                        "precipitation); 'mean-of-ratios' = old behaviour, "
                        "one ratio per year, averaged over the years")
    # --- VALUE-style metrics ---------------------------------------------
    p.add_argument("--pct-bias-quantiles", default="0.02,0.5,0.98",
                   help="Quantiles for the per-cell percentile biases "
                        "P_q(NN) - P_q(ref) (comma-separated)")
    p.add_argument("--pct-bias-norm", choices=("mean", "none"), default="mean",
                   help="'mean': divide the percentile biases by the per-cell "
                        "reference mean (unitless; avoid for variables whose "
                        "mean can be ~0, e.g. temperature in degC); 'none': "
                        "keep them in variable units")
    p.add_argument("--rocss-quantiles", default="0.9",
                   help="Reference quantiles defining the per-cell exceedance "
                        "events for the per-cell ROCSS maps (comma-separated; "
                        "empty string disables)")
    p.add_argument("--wet-threshold", default="auto",
                   help="Wet-day threshold for the rain-frequency metrics, in "
                        "the variable's units. 'auto' (default): enabled only "
                        "for precipitation variables (tp/pr/precip...), "
                        "1 mm/day converted from the file unit; a number "
                        "forces it on; 'off' disables it")
    p.add_argument("--thr-freq", default="auto",
                   help="Fixed-threshold day frequencies (VALUE BFB0/BFA20/"
                        "BFA25), per cell and pooled, as NN/ref/change maps. "
                        "'auto' (default): temperature variables get days "
                        "below 0 degC (bfb0) plus days above 20 degC (bfa20, "
                        "t2min-like) / 25 degC (bfa25, t2max-like); degC are "
                        "converted to K for Kelvin data. 'off' disables; "
                        "else 'lt:<v>,ge:<v>,...' in file units")
    p.add_argument("--ams-metrics", choices=("auto", "on", "off"), default="auto",
                   help="VALUE annual-maxima-of-spells: median of the annual "
                        "longest dry/wet spell >= --spell-days days (precip: "
                        "BDryAMS/BWetAMS) and cold/warm spells below/above "
                        "the per-cell 10th/90th reference percentile "
                        "(temperature: BColdAMS/BWarmAMS). 'auto' (default): on "
                        "for precipitation and temperature; requires "
                        "--spell-days > 0")
    p.add_argument("--cbar-levels", type=int, default=11,
                   help="Discretise the map colour bars into this many "
                        "levels (BoundaryNorm over the map's vmin..vmax, or "
                        "its data range when unset; default 11). 0 or 1 "
                        "keeps the continuous colour bar")
    # --- Wang & Tian (2024) paper-comparable metrics ---------------------
    p.add_argument("--paper-metrics", default="1",
                   help="1 (default): also compute KGE, KSS, percentile-binned "
                        "RMSE/KGE/KSS, the map correlation of the day-of-year "
                        "climatology and (for SPEI variables) drought intensity "
                        "and category frequencies (written to "
                        "<tag>_paper_metrics.json); 0 disables")
    p.add_argument("--paper-percentiles", default="1,33,66,99",
                   help="Observation-percentile bin edges for the binned "
                        "RMSE/KGE/KSS (comma-separated)")
    # --- map display ------------------------------------------------------
    p.add_argument("--map-zoom", choices=("valid", "none"), default="valid",
                   help="'valid' (default): crop each map to the bounding box "
                        "of the non-NaN cells (the steady-masked-out regions "
                        "are excluded, so e.g. Germany fills the panel); "
                        "'none': keep the full grid extent")
    p.add_argument("--map-aspect", default="auto",
                   help="Map aspect (y-unit per x-unit). 'auto' (default): "
                        "1/cos(mean latitude of the valid cells), stretching "
                        "the y axis so mid-latitude domains are not squeezed; "
                        "'equal' or a float for a fixed aspect")
    p.add_argument("--figures-pdf", default="1",
                   help="1 (default): after all figures are written, combine "
                        "every <tag>_*.png in the output dir into "
                        "<tag>_figures.pdf, packing several figures per page "
                        "when they fit (sorted by name); 0 disables")
    p.add_argument("--annual-indices", default="1",
                   help="1 (default): also compute the per-cell annual ETCCDI-"
                        "style indices RX1day / SDII (precip), TXx (t2max), "
                        "TNn (t2min) and the interannual variability ratio "
                        "(variance of annual means), as maps + stats; 0 disables")
    p.add_argument("--skill-thresholds", default="default",
                   help="Pass/fail rules on the pooled scalar metrics, printed "
                        "to stdout, written to the stats file and to "
                        "<tag>_skill_check.json. 'default' (default): the "
                        "built-in SKILL_THRESHOLDS_DEFAULTS (proposed "
                        "satisfactory levels for t2m/t2max/t2min/"
                        "relative_humidity/tp plus a generic default group). "
                        "Custom: semicolon-separated groups 'var:rule,rule;...' "
                        "with rules 'metric>=x', 'metric<=x', "
                        "'metric in [lo,hi]', 'abs:metric<=x'; a group "
                        "without 'var:' is the default for all other "
                        "variables. Metrics: bias, rmse, ubrmse, mae, ev, "
                        "corr, r2, var_ratio, fgc, spearman, kge, kss, "
                        "rocss_qNN, wet_freq_change_rel, rocss_wet")
    p.add_argument("--no-skill-check", action="store_true",
                   help="Disable the skill threshold pass/fail check "
                        "(--skill-thresholds)")
    p.add_argument("--derive-vpd", choices=("0", "1", "auto"), default="0",
                   help="Also derive VPD (FAO-56, kPa) from the run's "
                        "temperature (t2max+t2min, else t2m) and dewpoint files "
                        "and evaluate it as the additional variable 'vpd' into "
                        "<output-dir>/vpd (own stats/maps; with --fgc-baseline "
                        "era5, FGC vs VPD derived from complete daily ERA5 "
                        "ingredients, else climatology; the mask of the main "
                        "variable): 1 = require "
                        "all ingredient files, "
                        "'auto' = skip when any is missing, 0 (default) = off. "
                        "Afterwards, combined figures with one panel per variable "
                        "(main variable and vpd) are written to "
                        "<output-dir>/combined_<metric>_*.png")
    return p.parse_args()


# ------------------------------------------------------------------
# Arguments-file parsing ('--key value' lines, '#' comments)
# ------------------------------------------------------------------
def parse_args_file(path):
    """Parse an arguments file: one '--key value' pair per line.
    Lines starting with '#' are ignored (e.g. '#--xrdss-paths ...').
    Bare flags ('--normalize-data') are stored as True. Later occurrences
    of the same key win."""
    cfg = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if not tokens[0].startswith("--"):
            continue  # free text lines are ignored
        key = tokens[0][2:]
        if len(tokens) > 1 and not tokens[1].startswith("--"):
            cfg[key] = tokens[1]
        else:
            cfg[key] = True
    return cfg


def read_data_list(list_path):
    """Read a data-list JSON (or plain text file) -> list of file paths.

    Supports: JSON array of strings, JSON dict with 'files'/'data'/'paths'
    keys, or a text file with one path per line. Directories are expanded
    to their sorted *.nc contents. Relative paths resolve against the
    list file's location."""
    p = Path(list_path)
    if not p.is_file():
        raise FileNotFoundError(f"Data list not found: {p}")
    try:
        content = json.loads(p.read_text())
    except json.JSONDecodeError:
        entries = [l.strip() for l in p.read_text().splitlines()
                   if l.strip() and not l.strip().startswith("#")]
    else:
        if isinstance(content, str):
            content = [content]
        if isinstance(content, list):
            entries = [str(e) for e in content]
        elif isinstance(content, dict):
            for key in ("files", "data", "paths", "datasets"):
                if key in content:
                    entries = [str(e) for e in content[key]]
                    break
            else:
                raise ValueError(f"Unrecognised data-list format in {p} "
                                 f"(keys: {list(content)})")
        else:
            raise ValueError(f"Unrecognised data-list format in {p}")

    files = []
    for e in entries:
        ep = Path(e)
        if not ep.is_absolute():
            ep = p.parent / ep
        ep = ep.resolve()
        if ep.is_dir():
            files.extend(sorted(str(f) for f in ep.glob("*.nc")))
        else:
            files.append(str(ep))
    return files


def extract_year(path):
    """First 4-digit year (19xx/20xx) in the file name, else None."""
    m = re.findall(r"(?:19|20)\d{2}", Path(path).stem)
    return int(m[0]) if m else None


NN_SUFFIX = "output"


def subst_tokens(s, var, year=None, reg="ger", ecand=None):
    """Substitute the file-name tokens in a pattern/path string by plain
    string replacement (unlike str.format(), stray braces cannot crash the
    run; an unknown token stays literal and check_files reports it):
      {var}    -> the variable/config name, e.g. 'relative_humidity'
      {var_nc} -> the NetCDF variable name, e.g. '2r'
                  (VAR_FILE_DEFAULTS; falls back to the config name)
      {year}   -> the year (only when given; --mask-file has none)
      {reg}    -> the region (config mode: --region, default 'ger')
      {tag}    -> the per-variable remap/land tag (VAR_TAG_DEFAULTS;
                  DEFAULT_TAG otherwise)
      {res}    -> the resolution suffix (DEFAULT_RES)
      {nn}     -> the evaluation file kind (--nn-suffix: output / sample)
      {evar}   -> the ERA5/MPI source name of the variable (variables.py:
                  era5 twin channel, else mpi.var), e.g. tp -> 'pr' or 'tp';
                  used for the ERA5 products of --fgc-baseline, e.g.
                  era5_dm_pr_<year>_remapcon_<reg>_2deg.nc
      {elev}   -> pressure-level suffix, e.g. '_lev85000' (q850, ...), else ''
      {etag}   -> the ERA5 coarse product tag (default 'remapcon')
      {eprefix}-> the ERA5 file prefix ('dm' daily mean, 'day' for
                  --stat max/min/sum products)
      ecand    -> optional (evar, eprefix, etag, elev) candidate overriding the
                  default first candidate of era5_candidates(var)
    """
    s = str(s)
    s = s.replace("{nn}", NN_SUFFIX)
    s = s.replace("{var_nc}", VAR_FILE_DEFAULTS.get(str(var), str(var)))
    s = s.replace("{tag}", VAR_TAG_DEFAULTS.get(str(var), DEFAULT_TAG))
    s = s.replace("{res}", DEFAULT_RES)
    if ecand is not None:
        s = s.replace("{evar}", ecand[0])
        s = s.replace("{eprefix}", ecand[1])
        s = s.replace("{etag}", ecand[2])
        s = s.replace("{elev}", ecand[3])
    else:
        s = s.replace("{evar}", ERA5_EVAR.get(str(var), str(var)))
        s = s.replace("{elev}", ERA5_ELEV.get(str(var), ""))
        s = s.replace("{etag}", ERA5_ETAG.get(str(var), "remapcon"))
        s = s.replace("{eprefix}", ERA5_EPREFIX.get(str(var), "dm"))
    s = s.replace("{reg}", str(reg))
    s = s.replace("{var}", str(var))
    if year is not None:
        s = s.replace("{year}", str(year))
    return s


def resolve_pattern_files(tpl, var, reg="ger", year=None):
    """Substitute a file-name pattern; when it uses the ERA5 tokens
    ({evar}/{eprefix}/{etag}/{elev}), try era5_candidates(var) in order and
    return the first whose substituted file(s) exist (glob chars honoured),
    so both the pre_process_era5 product name and the raw ERA5/MPI source
    name work. Falls back to the first candidate."""
    t = str(tpl)
    if not any(tok in t for tok in ("{evar}", "{eprefix}", "{etag}", "{elev}")):
        return subst_tokens(t, var, year=year, reg=reg)
    cands = era5_candidates(var)
    for cand in cands:
        s = subst_tokens(t, var, year=year, reg=reg, ecand=cand)
        if any(c in s for c in "*?["):
            if glob.glob(s):
                return s
        elif Path(s).is_file():
            return s
    return subst_tokens(t, var, year=year, reg=reg, ecand=cands[0])


def pattern_path(base_dir, pattern, var, year, reg="ger"):
    """Join base_dir with the file-name pattern after token substitution."""
    return Path(base_dir) / subst_tokens(pattern, var, year, reg)


def find_fgc_baseline(spec, var, files, reg="ger", run_template=None, base=None):
    """Files of the FGC baseline (--fgc-baseline): (label, {year: path}).

    spec: 'era5', 'coarse', 'climatology' or a file template; files: the
    {year: (nn, ref)} mapping; run_template: --data-file-template of the run
    (its CERRA input, tried first for 'coarse'); base: folder that relative
    templates refer to. A baseline is used only if it has a file for EVERY
    year, so all years are measured against the same field. era5 falls back to
    coarse, both to the climatology (empty mapping), with a message; the files
    of an explicit template must exist."""
    ref_dir = Path(next(iter(files.values()))[1]).parent   # <root>/cerra_data/<var>
    era5_tpl = str(ref_dir.parent.parent / "era5_data" / "{evar}"
                   / "era5_{eprefix}_{evar}{elev}_{year}_{etag}_{reg}_2deg.nc")
    coarse_tpls = ([str(run_template)] if run_template else []) + [
        str(ref_dir / "cerra_dm_{var}_{year}_remapcon*_{reg}_2deg.nc")]
    era5 = [("ERA5", era5_tpl)]
    coarse = [("CERRA averaged to 2 deg", t) for t in coarse_tpls]
    known = {"era5": era5 + coarse, "coarse": coarse, "climatology": []}
    explicit = spec not in known
    if explicit and not any(c in str(spec) for c in "/{.*"):
        raise ValueError(f"--fgc-baseline '{spec}': use era5, coarse, climatology "
                         "or a file template containing {year}")
    if explicit and "{year}" not in str(spec) and len(files) > 1:
        raise ValueError(f"--fgc-baseline '{spec}' has no {{year}}, but "
                         f"{len(files)} years are evaluated")

    def find(tpl, year):
        if base is not None and not Path(tpl).is_absolute():
            tpl = str(Path(base) / tpl)
        path = resolve_pattern_files(tpl, var, reg=reg, year=year)
        hits = sorted(glob.glob(path)) if any(c in path for c in "*?[") else []
        if len(hits) > 1:
            print(f"WARNING: {len(hits)} FGC baseline files match for {year}; "
                  f"using the first: {hits[0]}")
        return Path(hits[0] if hits else path)

    for label, tpl in ([("files of --fgc-baseline", str(spec))] if explicit
                       else known[spec]):
        found = {y: find(tpl, y) for y in sorted(files)}
        absent = [f for f in found.values() if not f.is_file()]
        if not absent:
            return label, found
        msg = (f"FGC baseline {label}: {len(absent)} of {len(found)} file(s) "
               f"missing, e.g. {absent[0]}")
        if explicit:
            raise FileNotFoundError(msg)
        print(msg + " -> trying the next baseline")
    return "climatology", {}


def region_from_name(path, default="ger"):
    """Region token of a product file name: ..._ger16_01deg.nc -> 'ger16'."""
    m = re.search(r"_([a-z]+\d*)_\d+deg\.nc$", Path(path).name)
    return m.group(1) if m else default


def apply_token_overrides(args):
    """--tag / --res override the {tag} / {res} pattern tokens (DEFAULT_TAG /
    DEFAULT_RES) for this run."""
    global DEFAULT_TAG, DEFAULT_RES
    if getattr(args, "tag", None):
        DEFAULT_TAG = args.tag
    if getattr(args, "res", None):
        DEFAULT_RES = args.res


def resolve_inputs(args):
    """Resolve variable, dirs, the {year: (nn_file, ref_file)} mapping, the mask
    file, the config name (None in manual mode), the {year: file} mapping of the
    FGC baseline (empty = climatology) and its label.
    Config-file mode if --args-file is given, else manual."""
    if args.args_file:
        cfg = parse_args_file(args.args_file)
        base = Path(args.args_file).resolve().parent

        def cfg_get(key, default=None):
            v = cfg.get(key, default)
            return v if v is not True else default  # bare flag -> no value

        # ---- relative paths: the args files live in input/levante/, but CRAI
        # runs from the repo root, so --data-root-dir (./data/) and
        # --evaluation-dirs (./evaluations/) are relative to the repo root and
        # the JSON lists of cerra_experiment_config.py sit under
        # <repo>/data/<split>/<var>/. Candidate roots: the args file's folder,
        # then the first parent that holds climatereconstructionai/ (repo root).
        roots = [base] + [p for p in base.parents
                          if (p / "climatereconstructionai").is_dir()][:1]
        data_root = Path(str(cfg_get("data-root-dir", "./data/")))

        def resolve_rel(p, *subdirs):
            """Resolve a relative path from the args file. First existing of,
            per root: <root>/<data-root>/<subdir>/p (each subdir in order),
            <root>/<data-root>/p, <root>/p. Nothing exists -> the first
            candidate (so the error message names the most likely place)."""
            p = Path(p)
            if p.is_absolute():
                return p
            cands = []
            for r in roots:
                dr = data_root if data_root.is_absolute() else r / data_root
                cands += [dr / s / p for s in subdirs] + [dr / p, r / p]
            return next((c for c in cands if c.exists()), cands[0])

        var = args.var or cfg_get("config-name")
        if not var:
            raise ValueError("Neither --var nor --config-name (in the args "
                             "file) is set")

        # ---- NN output directory: <evaluation-dirs>/<config-name>/<run-name>/data
        run_name = cfg_get("run-name")
        if not run_name:
            raise ValueError("--run-name is missing in the args file")
        eval_dir = str(cfg_get("evaluation-dirs", "evaluations")).split(",")[0].strip()
        eval_dir = Path(eval_dir)
        config_name = cfg_get("config-name", var)
        if not eval_dir.is_absolute():
            # the root whose evaluations/ holds this run, else the args folder
            eval_dir = next((r / eval_dir for r in roots
                             if (r / eval_dir / config_name / run_name).is_dir()),
                            base / eval_dir)
        path_nn = eval_dir / config_name / run_name / "data"
        print(f"args file : {args.args_file}")
        print(f"run name  : {run_name}")
        print(f"NN dir    : {path_nn}")

        region = cfg_get("region") or "ger"

        def template_file(tpl, year=None):
            """Resolve a config file template to a path: relative paths resolve
            against the args file, tokens are substituted, glob chars are
            expanded (first sorted match; the literal pattern is kept when
            nothing matches so check_files can report it)."""
            t = str(tpl)
            if not Path(t).is_absolute():
                t = str(base / t)
            t = resolve_pattern_files(t, var, reg=region, year=year)
            if any(c in t for c in "*?["):
                m = sorted(glob.glob(t))
                if m:
                    if len(m) > 1:
                        print(f"WARNING: {len(m)} files match '{tpl}'"
                              + (f" for {year}" if year is not None else "")
                              + f"; using the first: {m[0]}")
                    return m[0]
            return t

        # ---- year range: CLI --year-min/--year-max win, else --start-year/--end-year
        y0 = args.year_min if args.year_min is not None else cfg_get("start-year")
        y1 = args.year_max if args.year_max is not None else cfg_get("end-year")

        # ---- reference files: the --test-names JSON of THIS variable when
        # listed (authoritative names, incl. the per-variable remapcon /
        # remapcon_d01 tag baked in by write_json_lists), else
        # --target-file-template when present (glob chars allowed; tokens
        # {var}/{var_nc}/{year}/{reg}/{tag}/{res}), else the LAST
        # comma-separated --test-names JSON
        files = {}
        ref_files = []
        test_names = cfg_get("test-names")
        var_jsons = ([t.strip() for t in str(test_names).split(",") if t.strip()]
                     if test_names else [])
        this_var_jsons = [t for t in var_jsons if t.split("/")[0] == var]
        ref_template = cfg_get("target-file-template")
        if this_var_jsons:
            target_json = this_var_jsons[-1]
            target_p = resolve_rel(target_json, "test")
            ref_files = read_data_list(target_p)
            print(f"reference : {len(ref_files)} test files from {target_json}")
            for rf in ref_files:
                y = extract_year(rf)
                if y is None:
                    print(f"WARNING: no year in the file name -> skipped: {rf}")
                    continue
                files[y] = (pattern_path(path_nn, args.file_pattern_nn, var, y, reg=region),
                            Path(rf))
        elif ref_template:
            if y0 is None or y1 is None:
                raise ValueError("--target-file-template is set, but the year range "
                                 "is unknown: pass --year-min/--year-max or set "
                                 "--start-year/--end-year in the args file")
            for y in range(int(y0), int(y1) + 1):
                rf = template_file(ref_template, year=y)
                files[y] = (pattern_path(path_nn, args.file_pattern_nn, var, y, reg=region),
                            Path(rf))
                ref_files.append(rf)
            print(f"reference : {len(files)} years from --target-file-template "
                  f"{ref_template}")
        else:
            if not var_jsons:
                raise ValueError("--test-names is missing in the args file (and no "
                                 "--target-file-template either)")
            target_json = var_jsons[-1]
            target_p = resolve_rel(target_json, "test")
            ref_files = read_data_list(target_p)
            print(f"reference : {len(ref_files)} test files from {target_json}")
            for rf in ref_files:
                y = extract_year(rf)
                if y is None:
                    print(f"WARNING: no year in the file name -> skipped: {rf}")
                    continue
                files[y] = (pattern_path(path_nn, args.file_pattern_nn, var, y, reg=region),
                            Path(rf))

        # year range filter (CLI or --start-year/--end-year from the args file)
        if y0 is not None:
            files = {y: v for y, v in files.items() if y >= int(y0)}
        if y1 is not None:
            files = {y: v for y, v in files.items() if y <= int(y1)}
        if not files:
            raise ValueError("No reference files with a year in their name")

        fgc_label, coarse_files = find_fgc_baseline(
            args.fgc_baseline, var, files, reg=region, base=base,
            run_template=(cfg_get("data-file-template")
                          or cfg_get("input-file-template")))

        path_original = str(Path(ref_files[0]).parent)

        # ---- mask: CLI --mask-file > --steady-mask-file (template) >
        # --steady-masks (first listed file) > --static-mask-template >
        # --mask-file-template (first evaluation year)
        mask_file = args.mask_file
        mask_src = "--mask-file" if mask_file else None
        if not mask_file:
            tpl = cfg_get("steady-mask-file")
            if tpl:
                mask_file = template_file(tpl)
                mask_src = "--steady-mask-file"
        if not mask_file:
            steady = cfg_get("steady-masks")
            if steady:
                steady_json = [s for s in str(steady).split(",") if s.strip()][0].strip()
                sp = resolve_rel(steady_json, "test/masks", "masks")
                mask_list = read_data_list(sp)
                if mask_list:
                    mask_file = mask_list[0]
                    mask_src = f"--steady-masks ({steady_json})"
        if not mask_file:
            tpl = cfg_get("static-mask-template")
            if tpl:
                mask_file = template_file(tpl)
                mask_src = "--static-mask-template"
        if not mask_file:
            tpl = cfg_get("mask-file-template")
            if tpl:
                mask_file = template_file(tpl, year=sorted(files)[0])
                mask_src = f"--mask-file-template (year {sorted(files)[0]})"
        if mask_file:
            print(f"mask file : {mask_file} (from {mask_src})")
        return (var, path_original, str(path_nn), files, mask_file, config_name,
                coarse_files, fgc_label)

    # ---------------- manual mode ----------------
    missing = [k for k, v in [("--path-original", args.path_original),
                              ("--path-nn", args.path_nn),
                              ("--var", args.var),
                              ("--year-min", args.year_min),
                              ("--year-max", args.year_max)] if v is None]
    if missing:
        raise ValueError("Missing required arguments (or pass --args-file): "
                         + ", ".join(missing))
    years = list(range(args.year_min, args.year_max + 1))
    files = {
        y: (pattern_path(args.path_nn, args.file_pattern_nn, args.var, y),
            pattern_path(args.path_original, args.file_pattern_ref, args.var, y))
        for y in years
    }
    fgc_label, coarse_files = find_fgc_baseline(
        args.fgc_baseline, args.var, files,
        reg=region_from_name(files[years[0]][1]))
    return (args.var, args.path_original, args.path_nn, files, args.mask_file,
            None, coarse_files, fgc_label)


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
def check_files(files):
    """Fail fast with a clear message if any input file is missing; for the
    first missing file, list what IS in its directory to help fix the
    file-name pattern."""
    missing = sorted({f for f in files if not Path(f).is_file()})
    if missing:
        msg = "Missing input files:\n  " + "\n  ".join(str(m) for m in missing)
        parent = Path(missing[0]).parent
        if parent.is_dir():
            present = sorted(f.name for f in parent.iterdir() if f.is_file())
            if present:
                msg += (f"\n\nFiles present in {parent} (first 5):\n  "
                        + "\n  ".join(present[:5])
                        + f"\n  ... adjust --file-pattern-ref / --file-pattern-nn "
                          "if these do not match.")
        raise FileNotFoundError(msg)


def detect_var_file(args, ref_file):
    """Auto-detect the NetCDF variable name from the reference file."""
    if args.var_file:
        return args.var_file
    candidates = [VAR_FILE_DEFAULTS.get(args.var), args.var] + VAR_CANDIDATES
    candidates = [c for c in candidates if c]
    with xr.open_dataset(str(ref_file)) as ds:
        hit = [v for v in candidates if v in ds.data_vars]
        if not hit:
            raise ValueError(
                f"None of {candidates} found in {ref_file}.\n"
                f"Available variables: {list(ds.data_vars)}. "
                "Pass --var-file explicitly."
            )
    return hit[0]


def detect_var_file_nn(args, nn_file, var_file):
    """NetCDF variable name in the NN output file. The NN files may use a
    different name than the reference (e.g. 'prediction' instead of '2t').
    Order: --var-file-nn, then the reference name, then a single data var,
    then the usual candidates."""
    if args.var_file_nn:
        return args.var_file_nn
    with xr.open_dataset(nn_file) as ds:
        if var_file in ds.data_vars:
            return var_file
        if len(ds.data_vars) == 1:
            name = list(ds.data_vars)[0]
            print(f"NN variable: '{name}' (auto-detected; the reference "
                  f"file uses '{var_file}')")
            return name
        candidates = [VAR_FILE_DEFAULTS.get(args.var), args.var] + VAR_CANDIDATES
        hit = [c for c in candidates if c and c in ds.data_vars]
        if hit:
            print(f"NN variable: '{hit[0]}' (auto-detected; the reference "
                  f"file uses '{var_file}')")
            return hit[0]
        raise ValueError(
            f"Cannot determine the data variable in the NN file\n"
            f"  {nn_file}\n(the reference variable '{var_file}' is absent; "
            f"available: {list(ds.data_vars)}). Pass --var-file-nn explicitly."
        )


def ensure_datetime_time(da, file_ref):
    """Make sure the 'time' axis is a decoded datetime axis.

    Some preprocessing pipelines write 'time' as plain numbers without
    CF units, so xarray leaves it numeric and both
    groupby("time.dayofyear") and the .dt accessor crash. In that case
    the axis is rebuilt as a full calendar year starting Jan 1st: the
    year is taken from the file name and the step length is inferred
    from the number of timesteps (one year per file, no leap days)."""
    t = da["time"]
    if np.issubdtype(t.dtype, np.datetime64) or t.dtype == object:
        return da  # already datetime64 / cftime

    year = extract_year(file_ref)
    n = int(t.size)
    steps_per_day = None
    if year is not None:
        for days in (365, 366):
            if n % days == 0:
                steps_per_day = n // days
                break
    if steps_per_day is None:
        raise ValueError(
            f"The 'time' axis of\n  {file_ref}\nis not decoded (dtype "
            f"{t.dtype}, {n} steps) and cannot be rebuilt automatically "
            f"(need a year in the file name and a whole number of days "
            f"per year). Fix the time units in the data file."
        )
    freq = pd.Timedelta(hours=24 / steps_per_day)
    new_time = pd.date_range(f"{year}-01-01 00:00", periods=n, freq=freq)
    print(f"WARNING: numeric 'time' axis in {Path(file_ref).name} "
          f"(dtype {t.dtype}) -> rebuilt as {n} steps of {freq} starting "
          f"{year}-01-01. Check that this matches the data's calendar!")
    return da.assign_coords(time=new_time)


def common_time_masks(t_nn, t_ref, doy_nn=None, doy_ref=None):
    """Boolean masks selecting the timesteps present in BOTH time axes.

    Matches by absolute time value first; if that yields nothing (e.g. the
    NN output file carries a constant wrong year), retries by day-of-year.
    Returns (mask_nn, mask_ref, mode), or None when no value-based match is
    possible (numeric / undecoded time axis)."""
    t_nn = np.asarray(t_nn)
    t_ref = np.asarray(t_ref)
    if not (np.issubdtype(t_nn.dtype, np.datetime64) or t_nn.dtype == object):
        return None
    m_nn = np.isin(t_nn, t_ref)
    m_ref = np.isin(t_ref, t_nn)
    if m_nn.any() and m_ref.any() and int(m_nn.sum()) == int(m_ref.sum()):
        return m_nn, m_ref, "time values"
    if doy_nn is not None and doy_ref is not None:
        m_nn = np.isin(doy_nn, doy_ref)
        m_ref = np.isin(doy_ref, doy_nn)
        if m_nn.any() and m_ref.any() and int(m_nn.sum()) == int(m_ref.sum()):
            return m_nn, m_ref, "day-of-year"
    return None


def plot_time(t):
    """Convert a time coordinate to values matplotlib can plot: datetime64
    and cftime (e.g. DatetimeNoLeap) axes become a pandas DatetimeIndex,
    numeric axes are returned unchanged."""
    vals = np.asarray(t.values if hasattr(t, "values") else t)
    if np.issubdtype(vals.dtype, np.datetime64):
        return pd.DatetimeIndex(vals)
    if vals.dtype == object:  # cftime objects (noleap/360_day calendars)
        return pd.DatetimeIndex(
            [pd.Timestamp(v.year, v.month, v.day, getattr(v, "hour", 0),
                          getattr(v, "minute", 0), getattr(v, "second", 0))
             for v in vals]
        )
    return vals


def value_distribution_figure(nn_values, ref_values, var_file, dist_log, title,
                              baseline_values=None):
    """Build a histogram and empirical CDF from paired finite samples."""
    nn_values = np.asarray(nn_values, dtype="float64").ravel()
    ref_values = np.asarray(ref_values, dtype="float64").ravel()
    n_samples = nn_values.size
    if ref_values.size != n_samples:
        raise ValueError("NN and reference distribution samples must have the same size")
    finite = np.isfinite(nn_values) & np.isfinite(ref_values)
    nn_values = nn_values[finite]
    ref_values = ref_values[finite]
    if not nn_values.size:
        return None
    if baseline_values is not None:
        baseline_values = np.asarray(baseline_values, dtype="float64").ravel()
        if baseline_values.size != n_samples:
            raise ValueError("FGC baseline and NN distribution samples must have the same size")
        baseline_values = baseline_values[finite]
        baseline_ok = np.isfinite(baseline_values)
        if baseline_ok.any():
            nn_values = nn_values[baseline_ok]
            ref_values = ref_values[baseline_ok]
            baseline_values = baseline_values[baseline_ok]
        else:
            baseline_values = None

    distributions = [(ref_values, "C1", "Reference"),
                     (nn_values, "C0", "NN")]
    if baseline_values is not None:
        distributions.append((baseline_values, "C2", "FGC baseline"))
    fig, (ax_hist, ax_cdf) = plt.subplots(1, 2, figsize=(13, 5))
    lo = min(float(values.min()) for values, _, _ in distributions)
    hi = max(float(values.max()) for values, _, _ in distributions)
    if lo == hi:
        dist_log = False
        pad = abs(lo) * 0.05 or 0.5
        lo, hi = lo - pad, hi + pad
    dist_eps = max(hi * 1e-6, 1e-12)
    if dist_log and hi > dist_eps:
        bins = np.logspace(np.log10(max(lo, dist_eps)), np.log10(hi), 51)
    else:
        dist_log = False
        bins = np.linspace(lo, hi, 51)
    for values, color, lab in distributions:
        ax_hist.hist(values, bins=bins, density=True, alpha=0.6,
                     color=color, label=lab)
    ax_hist.axvline(float(ref_values.mean()), color="C1", ls="--", lw=1,
                    label=f"ref mean = {float(ref_values.mean()):.4f}")
    ax_hist.axvline(float(nn_values.mean()), color="C0", ls="--", lw=1,
                    label=f"NN mean  = {float(nn_values.mean()):.4f}")
    if baseline_values is not None:
        ax_hist.axvline(float(baseline_values.mean()), color="C2", ls="--", lw=1,
                        label=f"FGC baseline mean = {float(baseline_values.mean()):.4f}")
    if dist_log:
        ax_hist.set_xscale("log")
        ax_hist.set_yscale("log")
        zero_text = (f"zeros: ref {100 * float(np.mean(ref_values <= 0)):.1f}%, "
                     f"NN {100 * float(np.mean(nn_values <= 0)):.1f}%")
        if baseline_values is not None:
            zero_text += f", FGC base {100 * float(np.mean(baseline_values <= 0)):.1f}%"
        ax_hist.text(0.02, 0.95, zero_text,
                     transform=ax_hist.transAxes, va="top", fontsize=8)
    ax_hist.set_xlabel(f"{var_file} value" + (" (log scale)" if dist_log else ""))
    ax_hist.set_ylabel("Density")
    ax_hist.set_title(f"Distribution of values, {title}")
    ax_hist.legend(frameon=False)

    for data, color, lab in distributions:
        xs = np.sort(data)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        i_cdf = np.unique(np.linspace(0, len(xs) - 1, min(20000, len(xs))).astype(int))
        ax_cdf.plot(xs[i_cdf], ys[i_cdf], color=color, lw=1.5, label=lab)
    if dist_log:
        ax_cdf.set_xscale("log")
        ax_cdf.set_xlim(left=dist_eps)
    ax_cdf.set_xlabel(f"{var_file} value" + (" (log scale)" if dist_log else ""))
    ax_cdf.set_ylabel("Cumulative fraction")
    ax_cdf.set_title(f"Empirical CDF, {title}")
    ax_cdf.legend(frameon=False)
    plt.tight_layout()
    return fig


def load_pair(file_nn, file_ref, chunks, var_file, var_file_nn=None,
              keep_mask=None, rename_nn=""):
    """Open NN + reference, fix NN time axis, mask ocean, apply cell mask,
    align. var_file_nn is the NetCDF variable name in the NN file (may
    differ from the reference; see detect_var_file_nn)."""
    ref = xr.open_dataset(file_ref, chunks=chunks)[var_file]
    # make sure 'time' is a decoded datetime axis (needed for the
    # day-of-year climatology); rebuilds it if stored as plain numbers
    ref = ensure_datetime_time(ref, file_ref)

    # Open the NN file WITHOUT dask chunks first: its coordinate names may
    # differ (see --rename-nn), and chunk keys are only valid AFTER the
    # renames have been applied.
    nn_ds = xr.open_dataset(file_nn)

    # Optional coordinate renames on the NN file (dataset level, so they
    # also fix the time dimension name before chunking)
    if rename_nn:
        renames = dict(
            (pair.split(":") for pair in rename_nn.split(",") if ":" in pair)
        )
        renames = {k: v for k, v in renames.items()
                   if k in nn_ds.dims or k in nn_ds.coords}
        if renames:
            nn_ds = nn_ds.rename(renames)

    nn = nn_ds[var_file_nn or var_file]
    nn = nn.chunk({k: v for k, v in chunks.items() if k in nn.dims})

    if "time" not in nn.dims:
        raise ValueError(
            f"NN file\n  {file_nn}\nhas no 'time' dimension after the "
            f"renames (dims: {list(nn.dims)}). Check --rename-nn."
        )

    # The NN output time axis cannot be trusted (constant/wrong year): when
    # both files have the same number of steps it is simply overwritten with
    # the reference time axis. When the lengths differ -- typically because
    # an LSTM input window (--lstm-steps, e.g. [2,1]) leaves the first days
    # of each year without a full window, so they are absent from the NN
    # output -- the pair is aligned on the time VALUES: only the common steps
    # are evaluated and the remaining reference days are dropped from both.
    n_ref = ref.sizes["time"]
    n_nn = nn.sizes["time"]
    if n_nn == n_ref:
        nn["time"] = ref["time"]
    else:
        t_nn = nn["time"]
        doy_nn = doy_ref = None
        if np.issubdtype(t_nn.dtype, np.datetime64) or t_nn.dtype == object:
            doy_nn = t_nn.dt.dayofyear.values
            doy_ref = ref["time"].dt.dayofyear.values
        matched = common_time_masks(t_nn.values, ref["time"].values,
                                    doy_nn, doy_ref)
        if matched is not None:
            m_nn, m_ref, how = matched
            missing = [str(t)[:10] for t in ref["time"].values[~m_ref]]
            extra = [str(t)[:10] for t in t_nn.values[~m_nn]]
            nn = nn.isel(time=m_nn)
            ref = ref.isel(time=m_ref)
            nn["time"] = ref["time"]
            msg = (f"WARNING: NN file\n  {file_nn}\nhas {n_nn} timesteps, but the "
                   f"reference\n  {file_ref}\nhas {n_ref}. Aligned on {how}: "
                   f"evaluating the {int(m_ref.sum())} common step(s).")
            if extra:
                msg += f"\n  NN-only steps dropped: {extra[:10]}"
            if missing:
                msg += (f"\n  reference days without NN output (skipped): "
                        f"{missing[:10]}")
            print(msg)
        elif n_nn > n_ref:
            print(f"WARNING: NN file\n  {file_nn}\nhas {n_nn} timesteps, but the "
                  f"reference\n  {file_ref}\nhas only {n_ref}; truncating the NN "
                  "output to the first n_ref steps (positional).")
            nn = nn.isel(time=slice(n_ref))
            nn["time"] = ref["time"]
        else:
            raise ValueError(
                f"NN file\n  {file_nn}\nhas {n_nn} timesteps, but the reference\n"
                f"  {file_ref}\nhas {n_ref}. The NN time axis is not decodable, so "
                "the steps cannot be matched by value. This usually happens when "
                "an LSTM input window (--lstm-steps, e.g. [2,1]) removed the first "
                "days of the year from the NN output; fix the time units in the "
                "NN file so the axes can be aligned."
            )

    # Spatial axes must match per-cell. Snap tiny float differences; on a
    # real grid mismatch fail with a clear message instead of the xarray
    # AlignmentError that xr.where/align would raise further down.
    nn_lat, nn_lon = detect_spatial_names(nn)
    ref_lat, ref_lon = detect_spatial_names(ref)
    for nn_name, ref_name in ((nn_lat, ref_lat), (nn_lon, ref_lon)):
        a, b = nn[nn_name], ref[ref_name]
        if a.size == b.size and np.allclose(a.values, b.values):
            if not np.array_equal(a.values, b.values):
                nn = nn.assign_coords({nn_name: b.values})
        else:
            raise ValueError(
                f"Grid mismatch between NN output and reference along "
                f"'{nn_name}': NN has {a.size} cells "
                f"({float(a.values.min()):.4f}..{float(a.values.max()):.4f}), "
                f"the reference has {b.size} cells "
                f"({float(b.values.min()):.4f}..{float(b.values.max()):.4f}).\n"
                f"  NN file   : {file_nn}\n"
                f"  reference : {file_ref}\n"
                "Per-cell metrics need both fields on the same grid. Check that "
                "--file-pattern-ref uses the run's TARGET resolution ({res}, "
                "e.g. ..._ger_01deg.nc; override the {res} token with --res, "
                "e.g. --res 005deg for 0.05 deg products); a '2deg' in the run "
                "name is the INPUT resolution, and its products (..._ger_2deg.nc) "
                "are on a coarser grid than the NN output."
            )

    # Mask ocean / invalid cells using the reference NaN pattern
    nn = xr.where(np.isnan(ref), np.nan, nn)
    nn, ref = xr.align(nn, ref, join="exact")

    # Optional cell mask from a file (applied to BOTH fields, so all
    # metrics, the climatology and the pooled counts respect it)
    if keep_mask is not None:
        nn = nn.where(keep_mask)
        ref = ref.where(keep_mask)
    return nn, ref


def align_time_to_ref(da, ref, label):
    """Give da the reference time axis: assign when the lengths match, else
    align on common time values (or day-of-year), else truncate positionally."""
    if da.sizes.get("time", 0) == ref.sizes["time"]:
        da["time"] = ref["time"]
        return da
    doy_c = doy_r = None
    if (np.issubdtype(da["time"].dtype, np.datetime64)
            or da["time"].dtype == object):
        doy_c = da["time"].dt.dayofyear.values
        doy_r = ref["time"].dt.dayofyear.values
    matched = common_time_masks(da["time"].values, ref["time"].values,
                                doy_c, doy_r)
    if matched is not None:
        m_c, m_r, how = matched
        da = da.isel(time=m_c)
        da["time"] = ref["time"].values[m_r]
        print(f"WARNING: {label}\n  aligned to the reference on {how}: "
              f"{int(m_r.sum())} common step(s).")
    elif da.sizes["time"] > ref.sizes["time"]:
        da = da.isel(time=slice(ref.sizes["time"]))
        da["time"] = ref["time"]
    else:
        raise ValueError(
            f"{label}\n  has {da.sizes['time']} timesteps, but the reference has "
            f"{ref.sizes['time']} and the axes cannot be matched by value.")
    return da


def interp_to_grid(da, coords, method):
    """Put a coarse field onto the target coordinates. 'nearest' = closest
    coarse cell everywhere; 'linear' = bilinear between the coarse cell
    centers, and outside the outermost centers (half a coarse cell at the box
    edge, where xarray's interp gives NaN) the closest coarse cell, so the
    edge cells keep their baseline."""
    if method == "nearest":
        # reindex (not interp) also reaches beyond the outermost centers
        return da.reindex(coords, method="nearest")
    out = da.interp(coords, method=method)
    if method == "linear":
        # reindex (not interp) also reaches beyond the outermost centers
        out = out.fillna(da.reindex(coords, method="nearest"))
    return out


def coarse_variable(ds, var_file, file_coarse):
    """Data variable of an FGC baseline file: the reference's NetCDF name if it
    is there, else the only variable with a time axis (ERA5 names differ)."""
    if var_file in ds.data_vars:
        return var_file
    cand = [v for v in ds.data_vars if ds[v].ndim >= 3 and "bnds" not in ds[v].dims]
    if len(cand) != 1:
        raise ValueError(f"FGC baseline file\n  {file_coarse}\nhas no variable "
                         f"'{var_file}' and not exactly one field: {list(ds.data_vars)}")
    return cand[0]


def load_coarse(file_coarse, ref, chunks, var_file, keep_mask=None, interp="linear"):
    """Open an FGC baseline file and align it to the (already aligned) reference
    field: same time axis, same grid (a different grid is interpolated with
    method `interp`, --coarse-interp), the reference NaN pattern and the cell
    mask."""
    ds = xr.open_dataset(file_coarse, chunks=chunks)
    coarse = ds[coarse_variable(ds, var_file, file_coarse)]
    coarse = ensure_datetime_time(coarse, file_coarse)
    coarse = align_time_to_ref(coarse, ref, f"coarse input file\n  {file_coarse}")
    c_lat, c_lon = detect_spatial_names(coarse)
    r_lat, r_lon = detect_spatial_names(ref)
    same_grid = True
    for c_name, r_name in ((c_lat, r_lat), (c_lon, r_lon)):
        a, b = coarse[c_name], ref[r_name]
        if a.size == b.size and np.allclose(a.values, b.values):
            if not np.array_equal(a.values, b.values):
                coarse = coarse.assign_coords({c_name: b.values})
        else:
            same_grid = False
    if not same_grid:
        rename = {c: r for c, r in ((c_lat, r_lat), (c_lon, r_lon)) if c != r}
        if rename:
            coarse = coarse.rename(rename)
        coarse = coarse.sortby(r_lat).sortby(r_lon)
        coarse = interp_to_grid(coarse.load(), {r_lat: ref[r_lat].values,
                                                r_lon: ref[r_lon].values}, interp)
        coarse = coarse.chunk({k: v for k, v in chunks.items() if k in coarse.dims})
    coarse = xr.where(np.isnan(ref), np.nan, coarse)
    coarse = xr.align(coarse, ref, join="exact")[0]
    if keep_mask is not None:
        coarse = coarse.where(keep_mask)
    return coarse


# ------------------------------------------------------------------
# Optional cell mask from a file
# ------------------------------------------------------------------
def detect_spatial_names(ds):
    lat = next((d for d in ("lat", "latitude", "y")
                if d in ds.dims or d in ds.coords), None)
    lon = next((d for d in ("lon", "longitude", "x")
                if d in ds.dims or d in ds.coords), None)
    if lat is None or lon is None:
        raise ValueError(
            "Could not detect the spatial dims "
            f"(dims: {list(ds.dims)}, coords: {list(ds.coords)})."
        )
    return lat, lon


def build_keep_mask(args, mask_file, ref_file):
    """Load the mask file and return a (lat, lon) boolean DataArray of the
    cells to KEEP, aligned to the data grid. None if no mask file given."""
    if not mask_file:
        return None

    # fail fast with a clear message instead of a cryptic xarray
    # LRU-cache KeyError when the mask path is wrong
    if not Path(mask_file).is_file():
        hint = ""
        parent = Path(mask_file).parent
        if parent.is_dir():
            cand = sorted(parent.glob("*steady_mask*.nc"))
            if cand:
                hint = ("\nAvailable steady-mask files there:\n  "
                        + "\n  ".join(str(c) for c in cand[:10]))
        raise FileNotFoundError(
            f"Mask file not found: {mask_file}{hint}\n"
            "Pass the correct --mask-file / MASK_FILE (or fix the "
            "--steady-masks entry in the args file)."
        )

    with xr.open_dataset(mask_file) as mds:
        if args.mask_var:
            if args.mask_var not in mds.variables:
                raise ValueError(
                    f"Mask variable '{args.mask_var}' not found in "
                    f"{mask_file}. Available: {list(mds.data_vars)}."
                )
            m = mds[args.mask_var]
        elif len(mds.data_vars) == 1:
            m = mds[list(mds.data_vars)[0]]
        else:
            raise ValueError(
                f"Mask file {mask_file} contains several variables "
                f"({list(mds.data_vars)}). Pass --mask-var explicitly."
            )
        m = m.squeeze().load()  # drop singleton dims (e.g. time)

    m_lat, m_lon = detect_spatial_names(m)

    # the data grid (names + coordinate values)
    with xr.open_dataset(ref_file) as ds0:
        d_lat, d_lon = detect_spatial_names(ds0)
        d_lat_vals = ds0[d_lat].values
        d_lon_vals = ds0[d_lon].values

    # rename the mask coords onto the data's names
    if m_lat != d_lat:
        m = m.rename({m_lat: d_lat})
    if m_lon != d_lon:
        m = m.rename({m_lon: d_lon})

    # align to the data grid; nearest-neighbour if the grids differ
    same_grid = (
        m[d_lat].size == d_lat_vals.size
        and m[d_lon].size == d_lon_vals.size
        and np.allclose(m[d_lat].values, d_lat_vals)
        and np.allclose(m[d_lon].values, d_lon_vals)
    )
    if not same_grid:
        print("WARNING: mask grid differs from the data grid -> "
              "nearest-neighbour reindexing (check the alignment!)")
        m = m.reindex({d_lat: d_lat_vals, d_lon: d_lon_vals}, method="nearest")

    if args.mask_mode == "keep":
        keep = m == args.mask_value   # keep ONLY mask == value
    else:
        # NaN the cells with mask == value; NaN mask cells are dropped too
        keep = (m != args.mask_value) & m.notnull()

    # Collapse any remaining non-spatial dimension (e.g. a time axis in
    # the mask file): a cell is kept only if the condition holds for ALL
    # steps, so the mask is True for EVERY time step of the data.
    extra_dims = sorted(set(keep.dims) - {d_lat, d_lon})
    for extra in extra_dims:
        print(f"Mask: reducing over extra dimension '{extra}' "
              f"(size {keep.sizes[extra]}) with .all() -> time-invariant mask")
        keep = keep.all(extra)
    keep = keep.squeeze()

    keep = keep.reset_coords(drop=True)
    n_keep = int(keep.sum())
    n_all = int(keep.size)
    print(f"Mask: mode={args.mask_mode}, value={args.mask_value} -> "
          f"{n_keep}/{n_all} cells kept ({100.0 * n_keep / max(n_all, 1):.1f}%)")
    return keep


# ------------------------------------------------------------------
# Point / area statistics, e.g. for Hamburg and its surroundings
# ------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (degrees in, numpy arrays allowed)."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = (np.radians(lat1), np.radians(lon1),
                              np.radians(lat2), np.radians(lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def build_point_mask(ds, lat_name, lon_name, lat, lon, radius_km):
    """Boolean (lat, lon) DataArray of the grid cells used for the point /
    area statistics: ALL cells within radius_km of (lat, lon), or only the
    nearest cell when radius_km == 0."""
    lat_vals = ds[lat_name].values
    lon_vals = ds[lon_name].values
    if radius_km and radius_km > 0:
        la2, lo2 = np.meshgrid(lat_vals, lon_vals, indexing="ij")
        mask = haversine_km(lat, lon, la2, lo2) <= radius_km
    else:
        mask = np.zeros((lat_vals.size, lon_vals.size), dtype=bool)
        mask[int(np.argmin(np.abs(lat_vals - lat))),
             int(np.argmin(np.abs(lon_vals - lon)))] = True
    return xr.DataArray(mask, dims=(lat_name, lon_name),
                        coords={lat_name: lat_vals, lon_name: lon_vals})


def ubrmse_from_moments(mse, bias):
    """Unbiased RMSE sqrt(MSE - bias^2) (= std of the error, ddof=0).
    Works on floats and xarray objects; tiny negative round-off -> 0."""
    d = mse - bias ** 2
    if isinstance(d, (xr.DataArray, xr.Dataset)):
        return np.sqrt(d.clip(min=0))
    return float(np.sqrt(max(float(d), 0.0))) if np.isfinite(d) else np.nan


def pooled_stats(se, sse, sae, sr, ssr, sn, ssn, cnr, n):
    """Verification statistics pooled over n space-time points, computed
    from accumulated sums (bias=se/n, RMSE=sqrt(sse/n), MAE=sae/n, EV and
    correlation from the pooled moments). NaN when n < 2."""
    out = {"n": int(n), "bias": np.nan, "rmse": np.nan, "ubrmse": np.nan,
           "mae": np.nan,
           "ev": np.nan, "corr": np.nan, "r2": np.nan, "var_ratio": np.nan}
    if n < 2:
        return out
    var_e = (sse - se * se / n) / (n - 1)
    var_r = (ssr - sr * sr / n) / (n - 1)
    var_n = (ssn - sn * sn / n) / (n - 1)
    cov_nr = (cnr - sn * sr / n) / (n - 1)
    corr = np.nan
    if var_n > 0 and var_r > 0:
        corr = float(cov_nr / np.sqrt(var_n * var_r))
    out["bias"] = float(se / n)
    out["rmse"] = float(np.sqrt(sse / n))
    out["ubrmse"] = ubrmse_from_moments(sse / n, se / n)
    out["mae"] = float(sae / n)
    out["ev"] = float(1 - var_e / var_r) if var_r > 0 else np.nan
    out["corr"] = corr
    out["r2"] = corr ** 2 if np.isfinite(corr) else np.nan
    out["var_ratio"] = float(var_n / var_r) if var_r > 0 else np.nan
    return out


MOMENT_KEYS = ("se", "sse", "sae", "sr", "ssr", "sn", "ssn", "cnr")

# meteorological seasons, index 0..3 used for the --seasonal groupby
SEASON_NAMES = ("DJF", "MAM", "JJA", "SON")
SEASONAL_KEYS = ("seas_se", "seas_sse", "seas_sae", "seas_sr", "seas_ssr",
                 "seas_sn", "seas_ssn", "seas_cnr", "seas_cnt",
                 # coarse input, on the points where NN, ref AND coarse are valid
                 "seas_c_se", "seas_c_sse", "seas_c_sae", "seas_c_sr", "seas_c_ssr",
                 "seas_c_sn", "seas_c_ssn", "seas_c_cnr", "seas_c_cnt",
                 # NN absolute error on those same points (FGC numerator)
                 "seas_fgc_num")


def yearly_rows(year, stats, seasonal_on):
    """Pooled NN statistics of one evaluation year from the pass-1 sums.

    Returns [{"year", "season", <pooled_stats keys>}]: one row for the whole
    year (season "all") and, with --seasonal, one per season with data. The
    seasonal sums carry all moments, so the year row is their sum over the
    seasons; without them only bias / RMSE / ubRMSE are available."""
    rows = []
    if seasonal_on and "seas_cnt" in stats:
        keys = ("seas_se", "seas_sse", "seas_sae", "seas_sr", "seas_ssr",
                "seas_sn", "seas_ssn", "seas_cnr", "seas_cnt")
        tot = [float(stats[k].sum()) for k in keys]
        rows.append({"year": year, "season": "all", **pooled_stats(*tot)})
        for i, sname in enumerate(SEASON_NAMES):
            g = [float(stats[k].reindex(season=[i], fill_value=0.0).isel(season=0))
                 for k in keys]
            if g[-1] >= 2:
                rows.append({"year": year, "season": sname, **pooled_stats(*g)})
    else:
        n = float(stats["cnt"])
        row = {"year": year, "season": "all", "n": int(n)}
        if n > 0:
            bias, mse = float(stats["se"]) / n, float(stats["sse"]) / n
            row.update(bias=bias, rmse=float(np.sqrt(mse)),
                       ubrmse=ubrmse_from_moments(mse, bias))
        rows.append(row)
    return rows


def yearly_table_lines(rows, prec=4):
    """Text table of yearly_rows (all years): the year rows first, then the
    year-by-season rows grouped by season."""
    cols = [("bias", "bias", 11, prec), ("rmse", "RMSE", 9, prec),
            ("ubrmse", "ubRMSE", 9, prec), ("mae", "MAE", 9, prec),
            ("ev", "EV", 8, max(prec - 1, 3)), ("corr", "corr", 8, max(prec - 1, 3)),
            ("var_ratio", "var_r", 8, max(prec - 1, 3))]
    cols = [c for c in cols if any(np.isfinite(r.get(c[0], np.nan)) for r in rows)]
    lines = [f"  {'year':<6s}{'season':<8s}{'n':>10s}"
             + "".join(f"{lab:>{w}s}" for _, lab, w, _ in cols)]
    order = ["all"] + list(SEASON_NAMES)
    for season in order:
        for r in rows:
            if r["season"] != season:
                continue
            lines.append(f"  {str(r['year']):<6s}{season:<8s}{r['n']:>10d}"
                         + "".join(f"{r.get(k, np.nan):>{w}.{p}f}" for k, _, w, p in cols))
    return lines


def moment_sums(pred, ref, prefix, where=None):
    """Lazy pooled moment sums of a prediction (NN or coarse baseline)
    against the reference, on the points where both are valid (and
    `where`, if given). Keys are prefixed so that several predictions can
    share one xr.Dataset / one .compute(); feed them to add_moments."""
    valid = pred.notnull() & ref.notnull()
    if where is not None:
        valid = valid & where
    p = pred.where(valid)
    r = ref.where(valid)
    e = p - r
    return {f"{prefix}se": e.sum(), f"{prefix}sse": (e ** 2).sum(),
            f"{prefix}sae": np.abs(e).sum(),
            f"{prefix}sr": r.sum(), f"{prefix}ssr": (r ** 2).sum(),
            f"{prefix}sn": p.sum(), f"{prefix}ssn": (p ** 2).sum(),
            f"{prefix}cnr": (p * r).sum(), f"{prefix}cnt": e.count()}


def add_moments(acc, stats, prefix):
    """Add the computed moment sums with `prefix` (see moment_sums) to the
    accumulator dict acc (keys MOMENT_KEYS + 'n')."""
    for k in MOMENT_KEYS:
        acc[k] += float(stats[prefix + k])
    acc["n"] += float(stats[prefix + "cnt"])


def pooled_from(acc):
    """pooled_stats from an accumulator dict (see add_moments)."""
    return pooled_stats(*(acc[k] for k in MOMENT_KEYS), acc["n"])


def stat_line(label, nn_val, coarse_val=None, show_coarse=False, prec=4,
              width=46):
    """One line of the stats table: label, NN value and -- when a coarse
    baseline exists -- the same metric for the coarse input next to it
    (blank where the metric is not defined for the baseline)."""
    s = f"{label:<{width}}{nn_val:>14.{prec}f}"
    if show_coarse:
        s += (f"{coarse_val:>16.{prec}f}" if coarse_val is not None
              and np.isfinite(coarse_val) else f"{'':>16}")
    return s


def stat_header(show_coarse, width=46):
    if not show_coarse:
        return ""
    return f"{'':<{width}}{'NN':>14}{'coarse input':>16}"


def roc_analysis(scores, events, threshold, max_points=200000):
    """ROC analysis for the binary `events` with continuous `scores`:
    AUC (rank / Mann-Whitney formula, ties averaged) and ROC curve points
    on a sub-sample of at most max_points points, plus the Peirce skill
    score PSS = TPR + TNR - 1 from the confusion matrix at `threshold`
    (all valid points). Returns None for degenerate events."""
    scores = np.asarray(scores, dtype="float64").ravel()
    events = np.asarray(events, dtype=bool).ravel()
    finite = np.isfinite(scores)
    scores = scores[finite]
    events = events[finite]
    n = scores.size
    n_pos = int(events.sum())
    n_neg = n - n_pos
    if n < 2 or n_pos == 0 or n_neg == 0:
        return None
    tp = int(np.sum(events & (scores > threshold)))
    fp = int(np.sum(~events & (scores > threshold)))
    fn = n_pos - tp
    tn = n_neg - fp
    pss = (tp / (tp + fn) + tn / (tn + fp) - 1.0
           if (tp + fn) > 0 and (tn + fp) > 0 else np.nan)
    if n > max_points:
        idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
        s_sub = scores[idx]
        e_sub = events[idx]
    else:
        s_sub, e_sub = scores, events
    s_sorted = np.sort(s_sub)
    e_sorted = e_sub[np.argsort(s_sub, kind="mergesort")].astype(np.int64)
    p_sub = int(e_sorted.sum())
    if p_sub == 0 or p_sub == s_sorted.size:  # degenerate sub-sample
        s_sorted = np.sort(scores)
        e_sorted = events[np.argsort(scores, kind="mergesort")].astype(np.int64)
        p_sub = n_pos
    uniq, inv, counts = np.unique(s_sorted, return_inverse=True,
                                  return_counts=True)
    starts = np.cumsum(counts) - counts
    avg_rank = starts + (counts + 1) / 2.0  # 1-based average rank per tie
    ranks = avg_rank[inv]
    auc = float((ranks[e_sorted == 1].sum() - p_sub * (p_sub + 1) / 2)
                / (p_sub * (s_sorted.size - p_sub)))
    thr = np.quantile(s_sub, np.linspace(0, 1, 201))
    cum_pos = np.concatenate([[0], np.cumsum(e_sorted)])
    k = np.searchsorted(s_sorted, thr, side="right")
    tp_gt = p_sub - cum_pos[k]
    fp_gt = (s_sorted.size - k) - tp_gt
    fpr = np.concatenate([[0.0], fp_gt / (s_sorted.size - p_sub), [1.0]])
    tpr = np.concatenate([[0.0], tp_gt / p_sub, [1.0]])
    return {"threshold": float(threshold), "auc": auc, "rocss": 2 * auc - 1,
            "pss": float(pss),
            "fpr": fpr, "tpr": tpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def avg_rank_lastaxis(a):
    """1-based average ranks (ties averaged, as in scipy.stats.rankdata)
    along the LAST axis, pure numpy (no scipy/bottleneck needed).
    NaNs must be replaced by the caller (e.g. by +inf, which ranks them
    last and leaves the ranks of the finite values unchanged)."""
    a = np.asarray(a, dtype="float64")
    n = a.shape[-1]
    if n == 0:
        return np.empty_like(a)
    order = np.argsort(a, axis=-1, kind="stable")
    s = np.take_along_axis(a, order, axis=-1)
    idx = np.broadcast_to(np.arange(n), s.shape)
    new_grp = np.ones(s.shape, dtype=bool)
    new_grp[..., 1:] = s[..., 1:] != s[..., :-1]
    end_grp = np.ones(s.shape, dtype=bool)
    end_grp[..., :-1] = new_grp[..., 1:]
    start = np.maximum.accumulate(np.where(new_grp, idx, 0), axis=-1)
    end = np.flip(np.minimum.accumulate(
        np.flip(np.where(end_grp, idx, n - 1), axis=-1), axis=-1), axis=-1)
    avg = (start + end) / 2.0 + 1.0
    ranks = np.empty_like(avg)
    np.put_along_axis(ranks, order, avg, axis=-1)
    return ranks


def _pearson_lastaxis(x, y, valid):
    """Pearson correlation along the last axis over the `valid` samples."""
    n = valid.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = np.where(valid, x, 0.0).sum(-1) / n
        ym = np.where(valid, y, 0.0).sum(-1) / n
        dx = np.where(valid, x - xm[..., None], 0.0)
        dy = np.where(valid, y - ym[..., None], 0.0)
        r = (dx * dy).sum(-1) / np.sqrt((dx ** 2).sum(-1) * (dy ** 2).sum(-1))
    return np.where(n >= 3, r, np.nan)


def _auc_from_ranks(score_ranks, events, valid):
    """Mann-Whitney AUC along the last axis: P(score of an event >
    score of a non-event), ties counted 1/2. `score_ranks` are the
    average ranks of the scores among the valid samples."""
    ev = events & valid
    n1 = ev.sum(-1).astype("float64")
    n0 = valid.sum(-1) - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((np.where(ev, score_ranks, 0.0).sum(-1) - n1 * (n1 + 1) / 2)
               / (n1 * n0))
    return np.where((n1 > 0) & (n0 > 0), auc, np.nan)


def _lag1_autocorr(x, valid):
    """Lag-1 autocorrelation along the last axis over consecutive sample
    pairs where BOTH are valid (VALUE BAC1 input); NaN when n < 3."""
    v = valid[..., :-1] & valid[..., 1:]
    n = v.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        x0 = np.where(v, x[..., :-1], 0.0)
        x1 = np.where(v, x[..., 1:], 0.0)
        m0 = x0.sum(-1) / n
        m1 = x1.sum(-1) / n
        d0 = np.where(v, x[..., :-1] - m0[..., None], 0.0)
        d1 = np.where(v, x[..., 1:] - m1[..., None], 0.0)
        r = (d0 * d1).sum(-1) / np.sqrt((d0 ** 2).sum(-1) * (d1 ** 2).sum(-1))
    return np.where(n >= 3, r, np.nan)


def cell_rank_stats(nn, ref, pct_qs, roc_qs, wet_thr, thr_specs=None):
    """Per-cell (all leading axes) statistics along the LAST (time) axis,
    on the samples where BOTH fields are finite:
      [0]                spearman      rank correlation NN vs ref
      [1]                ref_mean      mean of the reference
      [2 : 2+P]          P_q(NN) - P_q(ref) for q in pct_qs (variable units)
      [.. : ..+R]        AUC of NN for the events ref > P_q(ref), q in roc_qs
      then, if wet_thr is not None (NaN otherwise):
                         wet-day frequency NN, wet-day frequency ref,
                         AUC of NN for the events ref >= wet_thr
      then:              lag-1 autocorrelation of NN and of ref (VALUE BAC1)
      then, per entry (label, value, mode) in thr_specs (empty otherwise):
                         frequency of days with value < / > the threshold,
                         NN and ref (VALUE BFB0 / BFA20 / BFA25)
    Returns an array of shape leading_shape + (n_metrics,)."""
    nn = np.asarray(nn, dtype="float64")
    ref = np.asarray(ref, dtype="float64")
    valid = np.isfinite(nn) & np.isfinite(ref)
    nn_v = np.where(valid, nn, np.nan)
    ref_v = np.where(valid, ref, np.nan)
    r_nn = avg_rank_lastaxis(np.where(valid, nn, np.inf))
    r_ref = avg_rank_lastaxis(np.where(valid, ref, np.inf))
    out = [_pearson_lastaxis(r_nn, r_ref, valid), np.nanmean(ref_v, axis=-1)]
    for q in pct_qs:
        out.append(np.nanquantile(nn_v, q, axis=-1)
                   - np.nanquantile(ref_v, q, axis=-1))
    for q in roc_qs:
        thr = np.nanquantile(ref_v, q, axis=-1)
        with np.errstate(invalid="ignore"):
            events = ref_v > thr[..., None]
        out.append(_auc_from_ranks(r_nn, events, valid))
    nan = np.full(valid.shape[:-1], np.nan)
    if wet_thr is not None:
        n = valid.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            wet_nn = valid & (nn_v >= wet_thr)
            wet_ref = valid & (ref_v >= wet_thr)
            out.append(np.where(n > 0, wet_nn.sum(-1) / n, np.nan))
            out.append(np.where(n > 0, wet_ref.sum(-1) / n, np.nan))
        out.append(_auc_from_ranks(r_nn, wet_ref, valid))
    else:
        out.extend([nan, nan, nan])
    out.append(_lag1_autocorr(np.where(valid, nn, np.nan), valid))
    out.append(_lag1_autocorr(np.where(valid, ref, np.nan), valid))
    n = valid.sum(-1)
    for label, thr, mode in (thr_specs or []):
        with np.errstate(invalid="ignore", divide="ignore"):
            hit_nn = valid & ((nn_v >= thr) if mode == "ge" else (nn_v < thr))
            hit_ref = valid & ((ref_v >= thr) if mode == "ge" else (ref_v < thr))
            out.append(np.where(n > 0, hit_nn.sum(-1) / n, np.nan))
            out.append(np.where(n > 0, hit_ref.sum(-1) / n, np.nan))
    return np.stack(out, axis=-1)


PRECIP_VARS = {"tp", "pr", "precip", "precipitation", "rr", "tot_prec",
               "total_precipitation"}


def is_precip(*names):
    for n in names:
        if not n:
            continue
        n = str(n).lower()
        if n in PRECIP_VARS or any(n.startswith(p + "_") for p in PRECIP_VARS):
            return True
    return False


def is_spei(*names):
    return any("spei" in str(n).lower() for n in names if n)


TEMP_VARS = {"t2m", "tas", "2t", "t2max", "tasmax", "tx", "t2min", "tasmin",
             "tn", "tm", "tasmean", "temperature"}


def is_temperature(*names):
    for n in names:
        if not n:
            continue
        n = str(n).lower()
        if n in TEMP_VARS or n.startswith("2t") \
                or any(n.startswith(p + "_") for p in TEMP_VARS):
            return True
    return False


def _looks_like_kelvin(unit, ref_median):
    u = str(unit).lower().strip()
    if u in ("k", "kelvin", "degrees_k", "degree_k"):
        return True
    return ref_median is not None and np.isfinite(ref_median) and ref_median > 150.0


def resolve_thr_specs(spec, var, var_file, unit, ref_median):
    """Fixed-threshold day frequencies (VALUE BFB0 / BFA20 / BFA25).
    Returns a list of (label, threshold in FILE units, mode 'ge'|'lt').
    'off' -> []; 'auto' -> temperature variables get the VALUE thresholds
    (below 0 degC = BFB0; above 20 degC = BFA20 for t2min-like; above
    25 degC = BFA25 for t2max-like); anything else -> parsed from
    'lt:<v>,ge:<v>,...' with values in file units (degC auto-converted
    to K for Kelvin temperature data)."""
    spec = str(spec).strip().lower()
    if spec in ("", "off", "none"):
        return []
    temp = is_temperature(var, var_file)
    c_to_k = 273.15 if (temp and _looks_like_kelvin(unit, ref_median)) else 0.0
    if spec == "auto":
        if not temp:
            return []
        v = str(var).lower() + " " + str(var_file).lower()
        out = [("bfb0", 0.0 + c_to_k, "lt")]
        if any(k in v for k in ("t2min", "tasmin", "2tmin")) or "tn" in v.split():
            out.append(("bfa20", 20.0 + c_to_k, "ge"))
        if any(k in v for k in ("t2max", "tasmax", "2tmax")) or "tx" in v.split():
            out.append(("bfa25", 25.0 + c_to_k, "ge"))
        return out
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        mode, _, val = tok.partition(":")
        mode = mode.strip().lower()
        if mode not in ("lt", "ge", "gt", "le"):
            raise ValueError(f"--thr-freq: cannot parse '{tok}' "
                             "(expected lt:<v> or ge:<v>)")
        mode = "lt" if mode in ("lt", "le") else "ge"
        v = float(val) + c_to_k
        lab = val.strip().replace(".", "p").replace("-", "m")
        out.append((f"thr_{mode}_{lab}", v, mode))
    return out


def cell_drought_stats(nn, ref):
    """Per-cell drought characteristics of a SPEI series (Wang & Tian 2024),
    time axis LAST: mean intensity of drought events (SPEI <= -1), frequency of
    the moderate / severe / extreme categories, and event count / max / mean
    duration, for NN and reference. The pm helpers work on 1-D series, so they
    are applied per cell along the last axis (a pooled scalar here breaks
    the apply_ufunc output shape). Output order matches DROUGHT_METRIC_NAMES."""
    nn = np.asarray(nn, dtype="float64")
    ref = np.asarray(ref, dtype="float64")

    def per_cell(func, series):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.apply_along_axis(func, -1, series)

    cats = ("moderate", "severe", "extreme")
    out = [per_cell(pm.drought_intensity, nn), per_cell(pm.drought_intensity, ref)]
    for series in (nn, ref):
        for c in cats:
            out.append(per_cell(lambda s, c=c: pm.drought_category_frequency(s)[c],
                               series))
    for i in range(3):  # nevents, maxdur, meandur -- metric-major, matching the names
        for series in (nn, ref):
            out.append(per_cell(lambda s, i=i: pm.drought_event_stats(s)[i], series))
    return np.stack(out, axis=-1)


IDX_METRIC_NAMES = ["yearmean_nn", "yearmean_ref", "yearmax_nn", "yearmax_ref",
                    "yearmin_nn", "yearmin_ref", "sdii_nn", "sdii_ref"]

IDX_LABELS = {
    # index label -> (source metric, applies-to predicate on var/var_file)
    "rx1day": ("yearmax", lambda v: is_precip(v)),
    "sdii": ("sdii", lambda v: is_precip(v)),
    "txx": ("yearmax", lambda v: "t2max" in str(v).lower() or "tasmax" in str(v).lower()),
    "tnn": ("yearmin", lambda v: "t2min" in str(v).lower() or "tasmin" in str(v).lower()),
}

IDX_DESCRIPTIONS = {
    "rx1day": "RX1day: annual maximum of daily precipitation; bias = NN minus reference per cell.",
    "sdii": "SDII: Simple Daily Intensity Index, mean precipitation on wet days; bias = NN minus reference.",
    "txx": "TXx: annual maximum of daily maximum temperature; bias = NN minus reference.",
    "tnn": "TNn: annual minimum of daily minimum temperature; bias = NN minus reference.",
    "interannual_var_ratio": "Interannual variability ratio per cell: variance of annual means (NN / reference); 1 = correct.",
}


def cell_index_stats(nn, ref, wet_thr):
    """Per-cell annual indices for one year (time axis LAST): annual mean,
    annual max (RX1day/TXx), annual min (TNn) and SDII (mean of wet days),
    for NN and reference. All reductions run over the last axis only, so the
    leading (grid) axes are preserved -- a pooled scalar here breaks the
    apply_ufunc output shape ('axes don't match array')."""
    nn = np.asarray(nn, dtype="float64")
    ref = np.asarray(ref, dtype="float64")
    vn = np.isfinite(nn)
    vr = np.isfinite(ref)

    def cellwise(func, v, ok):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slice
            return func(np.where(ok, v, np.nan), axis=-1)

    sdii_nn = np.full(nn.shape[:-1], np.nan)
    sdii_ref = np.full(ref.shape[:-1], np.nan)
    if wet_thr is not None:
        sdii_nn = cellwise(np.nanmean, nn, vn & (nn >= wet_thr))
        sdii_ref = cellwise(np.nanmean, ref, vr & (ref >= wet_thr))
    return np.stack([
        cellwise(np.nanmean, nn, vn), cellwise(np.nanmean, ref, vr),
        cellwise(np.nanmax, nn, vn), cellwise(np.nanmax, ref, vr),
        cellwise(np.nanmin, nn, vn), cellwise(np.nanmin, ref, vr),
        sdii_nn, sdii_ref,
    ], axis=-1)


def resolve_wet_threshold(spec, var, var_file, unit):
    """Wet-day threshold in the file unit, or None when disabled.
    'auto' -> 1 mm/day for precipitation variables only."""
    spec = str(spec).strip().lower()
    if spec in ("off", "none", "no", "0", "false"):
        return None
    if spec not in ("auto", ""):
        return float(spec)
    if not is_precip(var, var_file):
        return None
    u = unit.lower().replace(" ", "").replace("**", "")
    if u in ("m", "mofwaterequivalent", "m/day", "md-1", "mday-1"):
        return 1e-3
    if u.endswith("s-1") or u.endswith("/s"):
        return 1.0 / 86400.0          # flux kg m-2 s-1: 1 mm/day
    if u.endswith("h-1") or u.endswith("/h") or u.endswith("hr-1"):
        return 1.0 / 24.0
    return 1.0                        # mm, mm/day, kg m-2


def fgc_err(x, kind):
    """Point-wise error used by the fraction of gap closed."""
    return x ** 2 if kind == "mse" else np.abs(x)


TAIL_OPS = ("lt", "le", "gt", "ge")
RZWC_NAMES = {"rzwc", "vsw"}


def resolve_fgc_tail(spec, var, var_file, unit):
    """--fgc-tail 'auto' -> the default events of the drought focus: dry days
    (< 1 mm/day) and the driest quarter for precipitation, the driest 10 %
    for root-zone soil moisture, the highest 10 % for VPD; '' for any other
    variable. 'off'/'none'/'' -> ''. Anything else is returned unchanged."""
    s = str(spec or "").strip()
    if s.lower() in ("", "off", "none", "no", "0", "false"):
        return ""
    if s.lower() != "auto":
        return s
    names = {str(n).lower() for n in (var, var_file) if n}
    if is_precip(var, var_file):
        mm = resolve_wet_threshold("auto", var, var_file, unit) or 1.0
        return f"lt:abs:{mm:g},le:0.25"
    if names & RZWC_NAMES:
        return "le:0.1"
    if "vpd" in names:
        return "ge:0.9"
    return ""


def parse_fgc_tail(spec):
    """Parse --fgc-tail ('le:0.1,ge:0.9,lt:abs:1') into a list of dicts with
    op, q (quantile or None), value (fixed threshold or None), key (file-safe
    name) and label (for tables and titles)."""
    out = []
    for tok in str(spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        op = parts[0].strip().lower()
        if op not in TAIL_OPS or len(parts) not in (2, 3) \
                or (len(parts) == 3 and parts[1].strip().lower() != "abs"):
            raise ValueError(f"--fgc-tail: cannot parse {tok!r}; expected "
                             "OP:QUANTILE or OP:abs:VALUE with OP in "
                             f"{'/'.join(TAIL_OPS)}, e.g. le:0.1 or lt:abs:1")
        sym = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
        if len(parts) == 3:
            v = float(parts[2])
            out.append({"op": op, "q": None, "value": v,
                        "key": f"{op}_abs{v:g}".replace("-", "m"),
                        "label": f"{sym} {v:g}"})
        else:
            q = float(parts[1])
            if not 0 < q < 1:
                raise ValueError(f"--fgc-tail: quantile {q} in {tok!r} must lie "
                                 "in (0, 1); use OP:abs:VALUE for a fixed "
                                 "threshold")
            out.append({"op": op, "q": q, "value": None,
                        "key": f"{op}_{qlabel(q)}",
                        "label": f"{sym} {qlabel(q)}"})
    return out


def tail_event(da, thr, op):
    """Boolean tail-event field: da OP thr (thr scalar or per-cell map);
    NaN is never an event."""
    if op == "lt":
        return da < thr
    if op == "le":
        return da <= thr
    if op == "gt":
        return da > thr
    return da >= thr


def tail_thresholds(specs, years, files, chunks, var_file, var_file_nn,
                    keep_mask, rename_nn):
    """Per-cell thresholds of the --fgc-tail specs: reference quantiles over
    ALL evaluated years (one extra pass over the reference files), fixed
    values as floats. Returns one threshold per spec."""
    qs = sorted({s["q"] for s in specs if s["q"] is not None})
    qmap = {}
    if qs:
        print(f"--- --fgc-tail pre-pass: per-cell reference quantiles {qs} over "
              f"{len(years)} years ---")
        refs = [load_pair(str(files[y][0]), str(files[y][1]), chunks, var_file,
                          var_file_nn=var_file_nn, keep_mask=keep_mask,
                          rename_nn=rename_nn)[1] for y in years]
        ref_all = xr.concat(refs, dim="time")
        lat_n, lon_n = detect_spatial_names(ref_all)
        ref_all = ref_all.chunk({"time": -1, lat_n: 40, lon_n: 40})
        qda = ref_all.quantile(qs, dim="time", skipna=True).compute()
        for q in qs:
            qmap[q] = qda.sel(quantile=q, drop=True)
    thr = []
    for s in specs:
        if s["q"] is None:
            thr.append(float(s["value"]))
        else:
            m = qmap[s["q"]]
            thr.append(m)
            vals = m.values[np.isfinite(m.values)]
            if vals.size:
                print(f"  {s['label']}: per-cell threshold median "
                      f"{float(np.median(vals)):.4g}, range "
                      f"{float(vals.min()):.4g} .. {float(vals.max()):.4g}")
    return thr


def qlabel(q):
    """0.02 -> 'p02', 0.5 -> 'p50', 0.995 -> 'p99.5'."""
    v = q * 100
    return f"p{int(round(v)):02d}" if abs(v - round(v)) < 1e-9 else f"p{v:g}"


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# Probabilistic scores (hurdle-gamma parameters) and wet/dry spells
# ------------------------------------------------------------------
EMD_GRID = np.linspace(0.01, 0.99, 199)


def w1_1d(a, b):
    """1D Wasserstein distance (EMD) between two empirical distributions, via
    a common quantile grid."""
    return float(np.mean(np.abs(np.quantile(a, EMD_GRID) - np.quantile(b, EMD_GRID))))


def freq_gap_closed(f_nn, f_base, f_ref, min_gap):
    """Fraction of gap closed of an event frequency (numbers or maps):
    1 - |f_nn - f_ref| / |f_base - f_ref|; NaN where the baseline misses by
    less than min_gap x f_ref (as for the long spells)."""
    gap = np.abs(f_base - f_ref)
    ok = gap >= min_gap * np.abs(f_ref) + 1e-9
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = 1 - np.abs(f_nn - f_ref) / gap
    if isinstance(ratio, xr.DataArray):
        return ratio.where(ok)
    return float(ratio) if ok else np.nan


def point_fgc_rows(nn, ref, base, has_coarse, kind, min_gap, roc_qs,
                   wet_thr=None, tails=(), tail_min_days=1):
    """Fraction of gap closed per metric for one point / area.

    nn, ref, base: arrays (time, cell); base = coarse input, or the per-cell
    climatology when has_coarse is False (bias, variance ratio and dry-day
    frequency have no meaningful gap then -> NaN). tails: (label, op, thr)
    with thr a number or one threshold per cell. Only samples where all three
    fields are valid are used. Returns a list of dicts: metric (label of the
    domain table), nn / baseline (the score itself), fgc, n (samples)."""
    ok = np.isfinite(nn) & np.isfinite(ref) & np.isfinite(base)
    n_ok = int(ok.sum())
    if n_ok < 2:
        return []
    n, r, b = (np.asarray(v, dtype="float64")[ok] for v in (nn, ref, base))
    rows = []

    def add(metric, v_nn, v_base, fgc, count=n_ok):
        rows.append({"metric": metric, "nn": float(v_nn), "baseline": float(v_base),
                     "fgc": float(fgc), "n": int(count)})

    def closed(e_nn, e_base, min_e=1e-12):
        return 1 - abs(e_nn) / abs(e_base) if abs(e_base) >= min_e else np.nan

    sd = float(r.std())
    min_e = max(min_gap * sd, 1e-12)
    e_nn, e_b = fgc_err(n - r, kind), fgc_err(b - r, kind)
    add(kind.upper(), e_nn.mean(), e_b.mean(), closed(e_nn.mean(), e_b.mean()))
    d_nn, d_b = (n - r).mean(), (b - r).mean()
    add("Delta mean", d_nn, d_b, closed(d_nn, d_b, min_e) if has_coarse else np.nan)
    v_nn, v_b = ((n.var() / r.var(), b.var() / r.var()) if sd > 0
                 else (np.nan, np.nan))
    add("Var ratio", v_nn, v_b,
        closed(v_nn - 1, v_b - 1, max(min_gap, 1e-12)) if has_coarse else np.nan)
    p_nn, p_b = (np.quantile(v, 0.98) - np.quantile(r, 0.98) for v in (n, b))
    add("Delta p98", p_nn, p_b, closed(p_nn, p_b, min_e))
    w_nn, w_b = w1_1d(n, r), w1_1d(b, r)
    add("EMD", w_nn, w_b, closed(w_nn, w_b))
    if has_coarse:
        pss = []
        for q in roc_qs:
            thr = float(np.quantile(r, q))
            r_nn = roc_analysis(n, r > thr, thr)
            r_b = roc_analysis(b, r > thr, thr)
            if r_nn and r_b and r_b["pss"] < 1 - 1e-12:
                pss.append((r_nn["pss"], r_b["pss"],
                            (r_nn["pss"] - r_b["pss"]) / (1 - r_b["pss"])))
        if pss:
            add("PSS", *np.mean(pss, axis=0))
    if wet_thr is not None:
        f_nn, f_b, f_r = (float((v < wet_thr).mean()) for v in (n, b, r))
        add("Dry freq", 100 * (f_nn - f_r), 100 * (f_b - f_r) if has_coarse else np.nan,
            freq_gap_closed(f_nn, f_b, f_r, min_gap) if has_coarse else np.nan)
    e_nn, e_b = (fgc_err(np.where(ok, v - ref, 0.0), kind) for v in (nn, base))
    for label, op, thr in tails:
        ev_obs = ok & tail_event(ref, thr, op)
        ev_any = ok & (ev_obs | tail_event(nn, thr, op) | tail_event(base, thr, op))
        for ev, suffix in ((ev_obs, ""), (ev_any, " any")):
            cnt = int(ev.sum())
            m_nn, m_b = ((e_nn[ev].mean(), e_b[ev].mean()) if cnt
                         else (np.nan, np.nan))
            add(f"{kind.upper()} {label}{suffix}", m_nn, m_b,
                closed(m_nn, m_b) if cnt >= max(tail_min_days, 1) else np.nan, cnt)
    return rows


def point_fgc_lines(name, rows, domain, base_label):
    """Text table of point_fgc_rows next to the pooled domain values."""
    lines = [f"Fraction of gap closed per metric at {name} (vs {base_label}; NN / "
             "baseline = the score itself, dry freq = change in percentage points; "
             "domain = pooled over all cells; nan = no real gap or too few days):",
             f"  {'metric':<18s}{'NN':>12s}{'baseline':>12s}{'FGC':>10s}"
             f"{'domain':>10s}{'n':>9s}"]
    for r in rows:
        lines.append(f"  {r['metric']:<18s}{r['nn']:>12.4f}{r['baseline']:>12.4f}"
                     f"{r['fgc']:>10.4f}{domain.get(r['metric'], np.nan):>10.4f}"
                     f"{r['n']:>9d}")
    return lines


def hurdle_params_file(nn_file, suffix):
    """The <name>_hurdle_params.nc file written next to an output/sample file:
    the evaluated suffix (output/sample) is replaced by `suffix`."""
    name = Path(nn_file).name
    for kind in (NN_SUFFIX, "output", "sample"):
        i = name.rfind(f"_{kind}")
        if i >= 0:
            return Path(nn_file).with_name(name[:i] + f"_{suffix}"
                                           + name[i + len(kind) + 1:])
    return None


def hurdle_exceedance(t, p, k, mu, thr, shift):
    """P(X > t) of the hurdle-gamma predictive distribution: X = 0 with
    probability 1 - p, else s + Gamma(shape k, mean mu) with s = thr if the
    gamma models the excess over the threshold (--hurdle-shift), else 0."""
    from scipy import special
    s = thr if shift else 0.0
    k = np.maximum(k, 1e-3)
    theta = np.maximum(mu, 1e-6) / k
    return p * special.gammaincc(k, np.maximum(t - s, 0.0) / theta)


def hurdle_crps(y, p, k, mu, thr, shift):
    """Closed-form CRPS of the hurdle-gamma distribution (same definition as
    hurdle_exceedance), CRPS = E|X - y| - E|X - X'| / 2 with
      E|X - y|  = (1-p) |y| + p E|G - (y - s)|
      E|G - z|  = z (2 F_k(z) - 1) - mu (2 F_k+1(z) - 1)     (F = 0 for z < 0)
      E|X - X'| = 2 p (1-p) (s + mu) + p^2 2 theta / B(1/2, k)
    For a single-valued forecast the CRPS reduces to the absolute error."""
    from scipy import special
    s = thr if shift else 0.0
    k = np.maximum(k, 1e-3)
    mu = np.maximum(mu, 1e-6)
    theta = mu / k
    q = 1.0 - p
    z = y - s
    zc = np.maximum(z, 0.0) / theta
    e_gz = z * (2 * special.gammainc(k, zc) - 1) - mu * (2 * special.gammainc(k + 1, zc) - 1)
    return (q * np.abs(y) + p * e_gz - p * q * (s + mu)
            - p * p * theta / special.beta(0.5, k))


def spell_runs(state, value):
    """Runs of `value` along time in state (T, N) (1 wet, 0 dry, -1 missing;
    missing days end a run). Returns cell index, start and end (exclusive)."""
    m = state == value
    pad = np.zeros((1, m.shape[1]), dtype=bool)
    d = np.diff(np.concatenate([pad, m, pad]).astype(np.int8), axis=0).T
    n_s, t_s = np.nonzero(d == 1)
    _, t_e = np.nonzero(d == -1)
    return n_s, t_s, t_e


def spell_stats(state, value, min_len, year_idx, n_years):
    """Per-cell spell statistics of `value` (0 dry, 1 wet) and the (T, N)
    mask of days inside a spell of at least min_len days."""
    T, N = state.shape
    n, s, e = spell_runs(state, value)
    length = e - s
    long_ = length >= min_len
    events = np.bincount(n[long_], minlength=N) / n_years
    days = np.bincount(n[long_], weights=length[long_], minlength=N) / n_years
    annmax = np.zeros((n_years, N))
    # a spell counts for the year in which it ends (like a running CDD/CWD)
    np.maximum.at(annmax, (year_idx[e - 1], n), length)
    in_long = np.zeros((T + 1, N), dtype=np.int8)
    np.add.at(in_long, (s[long_], n[long_]), 1)
    np.add.at(in_long, (e[long_], n[long_]), -1)
    in_long = np.cumsum(in_long, axis=0, dtype=np.int8)[:-1] > 0
    valid = state >= 0
    freq = np.where(valid.any(0), (state == value).sum(0) / np.maximum(valid.sum(0), 1),
                    np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_len = np.where(events > 0, days / events, np.nan)
    none = ~valid.any(0)  # cells without any valid day of this field
    # VALUE AMS: median over the years of the annual longest spell (a year
    # without a long spell contributes 0, like for the mean)
    annmax_med = np.median(annmax, axis=0)
    annmax = annmax.mean(0)
    for a in (events, days, annmax, annmax_med):
        a[none] = np.nan
    return {"freq": freq, "events": events, "days": days,
            "annmax": annmax, "annmax_med": annmax_med,
            "mean_len": mean_len}, in_long


def contingency(pred, obs, valid):
    """POD, FAR, CSI, frequency bias and PSS of a yes/no event."""
    h = float((pred & obs & valid).sum())
    m = float((~pred & obs & valid).sum())
    f = float((pred & ~obs & valid).sum())
    c = float((~pred & ~obs & valid).sum())
    nan = float("nan")
    pod = h / (h + m) if h + m else nan
    pofd = f / (f + c) if f + c else nan
    return {"pod": pod,
            "far": f / (h + f) if h + f else nan,
            "csi": h / (h + m + f) if h + m + f else nan,
            "fbias": (h + f) / (h + m) if h + m else nan,
            "pss": pod - pofd}


def spell_probability(q, min_len, block=2000):
    """Probability that a day lies inside a spell of at least min_len days, from the
    probability q (T, N) that the single day is in that state (0 on missing days, which
    end a spell). Exact for draws that are independent between the days, like the
    network's sample: it is the average over infinitely many of them.

    P = q_t * sum f(m) g(n) over m + n + 1 >= min_len, with f / g the probability of
    exactly m / n such days directly before / after day t (the last class: or more)."""
    q = np.asarray(q)
    T, N = q.shape
    L = int(min_len)
    if L <= 1:
        return q.astype("float32")
    out_ = np.empty((T, N), dtype="float32")

    def before(x):
        """(T, n, L): probability of exactly m = 0 .. L-2, or >= L-1, days before t."""
        f = np.zeros((T, x.shape[1], L), dtype="float32")
        f[0, :, 0] = 1
        for t in range(1, T):
            y = x[t - 1][:, None]
            f[t, :, 1:] = y * f[t - 1, :, :-1]
            f[t, :, L - 1] += x[t - 1] * f[t - 1, :, L - 1]
            f[t, :, 0] = 1 - x[t - 1]
        return f

    for i in range(0, N, block):
        x = q[:, i:i + block].astype("float32")
        f, g = before(x), before(x[::-1])[::-1]
        # g summed from n = L - 1 - m on, for m = 0 .. L-1
        tail = np.cumsum(g[:, :, ::-1], axis=2)
        out_[:, i:i + block] = x * (f * tail).sum(axis=2)
    return np.clip(out_, 0, 1)


def spell_prob_block(out, maps, to_map, kind, L, p_wet, masks, st, n_years):
    """Scores of the predicted probability of being inside a long dry / wet spell."""
    # common days of the network, the reference and the coarse input
    ok = (st["reference"] >= 0) & np.isfinite(p_wet)
    p_day = np.where(ok, 1 - p_wet if kind == "dry" else p_wet, 0.0)
    prob = spell_probability(p_day, L)
    obs = masks["reference"]
    coarse = masks.get("coarse input")
    use = ok if coarse is None else ok & (st["coarse input"] >= 0)
    n = use.sum(0)
    N = n.sum()
    if not N:
        return
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(use, (prob - obs) ** 2, 0).sum(0)
        o = (obs & use).sum(0) / n
        clim = np.where(n > 0, n * o * (1 - o), 0.0)
        bs, bs_clim = se.sum() / N, clim.sum() / N
        maps[f"{kind}_spell_prob_bss_clim"] = to_map(np.where(clim > 0, 1 - se / clim, np.nan))
        maps[f"{kind}_spell_prob_days"] = to_map(
            np.where(n > 0, np.where(use, prob, 0).sum(0) / n_years, np.nan))
    out()
    out(f"Probability of being inside a {kind} spell >= {L} d (exact, all possible draws):")
    row = (lambda label, v: out(f"  {label + ':':44s}{v:10.3f}"))
    row("Brier score", bs)
    if bs_clim > 0:
        row("skill (BSS) vs climatology, 0 = none", 1 - bs / bs_clim)
    if coarse is not None:
        bs_c = np.where(use, coarse != obs, 0).sum() / N
        if bs_c > 0:
            row("skill (BSS) vs coarse input", 1 - bs / bs_c)
    yes = contingency(prob >= 0.5, obs, use)
    row("hit rate, probability >= 0.5", yes["pod"])
    row("false alarm ratio", yes["far"])
    row("critical success index", yes["csi"])
    row("days per year, reference", (obs & use).sum() / (n > 0).sum() / n_years)
    row("days per year, expected from probability",
        prob[use].sum() / (n > 0).sum() / n_years)
    out("  (if clearly fewer are expected than observed: the daily chance of the other state "
        "is too high, or the days are more linked than the network assumes)")
    edges = np.linspace(0, 1, 6)
    b = np.clip(np.digitize(prob[use], edges) - 1, 0, 4)
    c, sp, so = (np.bincount(b, weights=w, minlength=5) for w in (None, prob[use], obs[use]))
    out(f"  {'reliability:':14s}" + "".join(f"{f'{edges[i]:.1f}-{edges[i + 1]:.1f}':>10s}"
                                            for i in range(5)))
    for label, v in (("predicted", sp), ("observed", so)):
        out(f"  {label:14s}" + "".join(f"{v[i] / c[i]:10.3f}" if c[i] else f"{'-':>10s}"
                                       for i in range(5)))
    out(f"  {'share of days':14s}" + "".join(f"{v / N:10.3f}" for v in c))


def prob_and_spell_metrics(args, var, years, files, coarse_files,
                           chunks, var_file, var_file_nn, keep_mask, out_dir, tag, unit=""):
    """PASS 3 (per year): probabilistic scores of the hurdle-gamma predictive
    distribution (CRPS, Brier score, reliability) and wet/dry spell metrics,
    each next to the coarse input. Returns the lines for the stats file and
    the fraction-of-gap-closed rows of these scores (vs the coarse input) for
    the per-metric FGC table and heatmap: (label, pooled, per-cell map or
    None, list of components or None)."""
    lines = []
    fgc_extra = []
    m_gap = getattr(args, "fgc_min_gap", 0.05)

    def out(s=""):
        print(s)
        lines.append(s)

    param_files = {y: hurdle_params_file(files[y][0], args.hurdle_params_suffix)
                   for y in years}
    have_params = all(f is not None and f.exists() for f in param_files.values())
    if args.prob_metrics == "on" and not have_params:
        missing = [str(f) for f in param_files.values() if f is None or not f.exists()]
        print(f"WARNING: --prob-metrics on, but hurdle parameter files are missing "
              f"(e.g. {missing[:2]}); probabilistic scores skipped.")
    do_prob = have_params and args.prob_metrics != "off"
    precip = is_precip(var, var_file)
    temp_var = is_temperature(var, var_file)
    # VALUE AMS metrics: median of the annual longest spell; dry/wet for
    # precipitation (inside the dry/wet spell table), cold/warm (below/above
    # the per-cell 10th/90th reference percentile) for temperature
    do_ams = args.spell_days > 0 and args.ams_metrics != "off" \
        and (precip or temp_var)
    do_ams_temp = do_ams and temp_var
    do_spell = args.spell_days > 0 and (
        args.spell_metrics == "on"
        or (args.spell_metrics == "auto" and (have_params or precip))
        or (do_ams and precip))
    # 1 mm/day in the file unit (same conversion as --wet-threshold auto)
    mm_day = resolve_wet_threshold("auto", var, var_file, unit) if precip else None
    mm_day = mm_day or 1.0
    spell_thr = (mm_day if str(args.spell_threshold).strip().lower() == "auto"
                 else float(args.spell_threshold))
    if not (do_prob or do_spell or do_ams_temp):
        return lines, fgc_extra

    thr = 0.1
    shift = False
    if do_prob:
        with xr.open_dataset(str(param_files[years[0]])) as ds0:
            thr = float(ds0.attrs.get("hurdle_threshold", 0.1))
            shift_attr = ds0.attrs.get("hurdle_shift")
        if args.hurdle_shift != "auto":
            shift = args.hurdle_shift == "1"
        elif shift_attr is not None:
            shift = bool(int(shift_attr))
        else:
            print("WARNING: the hurdle parameter files carry no 'hurdle_shift' "
                  "attribute (written before it was recorded). Assuming no shift; "
                  "pass --hurdle-shift 1 if the run used --hurdle-shift.")
    brier_thr = []
    for tok in args.brier_thresholds.split(","):
        tok = tok.strip()
        if tok:
            # numbers are mm/day, converted to the file unit
            brier_thr.append(thr if tok == "hurdle" else float(tok) * mm_day)
    brier_thr = sorted(set(brier_thr))
    nb = 10
    edges = np.linspace(0, 1, nb + 1)

    have_coarse = bool(coarse_files)
    nn_label = f"NN {NN_SUFFIX}"
    fields = ["reference", nn_label] + (["NN P(wet)>0.5"] if do_prob else []) \
        + (["coarse input"] if have_coarse else [])
    map_names = {"reference": "reference", nn_label: f"nn_{NN_SUFFIX}",
                 "NN P(wet)>0.5": "nn_most_likely", "coarse input": "coarse"}
    states = {f: [] for f in fields}
    temp_series = {f: [] for f in fields}  # raw values for cold/warm spells
    p_wet_series = []  # P(X >= spell threshold), NaN = missing
    year_idx = []
    cells = None
    grid = None
    prev_last = None

    acc = None  # per-cell sums (probabilistic scores)
    rel = {t: np.zeros((3, nb)) for t in brier_thr}  # count, sum p, sum obs
    for iy, year in enumerate(years):
        print(f"--- year {year} (pass 3: probabilistic / spell metrics) ---")
        nn, ref = load_pair(str(files[year][0]), str(files[year][1]), chunks, var_file,
                            var_file_nn=var_file_nn, keep_mask=keep_mask,
                            rename_nn=args.rename_nn)
        coarse = None
        if year in coarse_files:
            coarse = load_coarse(str(coarse_files[year]), ref, chunks, var_file,
                                 keep_mask=keep_mask, interp=args.coarse_interp)
        if grid is None:
            lat_n, lon_n = detect_spatial_names(ref)
            grid = (lat_n, lon_n, ref[lat_n].values, ref[lon_n].values)
        ref_v = ref.transpose("time", grid[0], grid[1]).values
        T = ref_v.shape[0]
        if cells is None:
            cells = np.flatnonzero(np.isfinite(ref_v).any(axis=0).ravel())
            acc = {"n": np.zeros(cells.size), "crps_nn": np.zeros(cells.size),
                   "ae_nn": np.zeros(cells.size), "ae_c": np.zeros(cells.size)}
            for t in brier_thr:
                for key in ("o", "bs_nn", "bs_det", "bs_c"):
                    acc[f"{key}_{t}"] = np.zeros(cells.size)

        def flat(da):
            return da.transpose("time", grid[0], grid[1]).values.reshape(T, -1)[:, cells]

        y = ref_v.reshape(T, -1)[:, cells]
        x_nn = flat(nn)
        x_c = flat(coarse) if coarse is not None else None
        if do_prob:
            prm = {}
            for name in ("p_wet", "gamma_shape", "wet_mean"):
                prm[name] = flat(load_pair(str(param_files[year]), str(files[year][1]),
                                           chunks, var_file, var_file_nn=name,
                                           keep_mask=keep_mask,
                                           rename_nn=args.rename_nn)[0])
            p, k, mu = prm["p_wet"], prm["gamma_shape"], prm["wet_mean"]
            valid = np.isfinite(y) & np.isfinite(p) & np.isfinite(k) & np.isfinite(mu) \
                & np.isfinite(x_nn)
            if x_c is not None:
                valid &= np.isfinite(x_c)
            yv = np.where(valid, y, 0.0)
            pv = np.where(valid, p, 0.0)
            kv = np.where(valid, k, 1.0)
            mv = np.where(valid, mu, 1.0)
            acc["n"] += valid.sum(0)
            acc["crps_nn"] += np.where(valid, hurdle_crps(yv, pv, kv, mv, thr, shift), 0).sum(0)
            acc["ae_nn"] += np.where(valid, np.abs(x_nn - y), 0).sum(0)
            if x_c is not None:
                acc["ae_c"] += np.where(valid, np.abs(x_c - y), 0).sum(0)
            for t in brier_thr:
                obs = (y > t) & valid
                prob = hurdle_exceedance(t, pv, kv, mv, thr, shift)
                acc[f"o_{t}"] += obs.sum(0)
                acc[f"bs_nn_{t}"] += np.where(valid, (prob - obs) ** 2, 0).sum(0)
                acc[f"bs_det_{t}"] += np.where(valid, ((x_nn > t) != obs), 0).sum(0)
                if x_c is not None:
                    acc[f"bs_c_{t}"] += np.where(valid, ((x_c > t) != obs), 0).sum(0)
                b = np.clip(np.digitize(prob[valid], edges) - 1, 0, nb - 1)
                rel[t][0] += np.bincount(b, minlength=nb)
                rel[t][1] += np.bincount(b, weights=prob[valid], minlength=nb)
                rel[t][2] += np.bincount(b, weights=obs[valid], minlength=nb)
        if do_spell or do_ams_temp:
            st = spell_thr
            vals = {"reference": y, nn_label: x_nn}
            if do_prob:
                # most likely state: wet if P(X >= threshold) > 0.5
                pw = hurdle_exceedance(st, np.nan_to_num(p), np.nan_to_num(k, nan=1.0),
                                       np.nan_to_num(mu, nan=1.0), thr, shift)
                vals["NN P(wet)>0.5"] = np.where(np.isfinite(p),
                                                 np.where(pw > 0.5, st + 1.0, st - 1.0),
                                                 np.nan)
                pw_day = np.where(np.isfinite(p), pw, np.nan).astype("float32")
            if x_c is not None:
                vals["coarse input"] = x_c
            # a missing year in between breaks the spells
            first = pd.Timestamp(str(ref["time"].values[0])[:10])
            gap = prev_last is not None and (first - prev_last).days > 1
            prev_last = pd.Timestamp(str(ref["time"].values[-1])[:10])
            ok = np.isfinite(y)
            if do_spell and do_prob:
                if gap:
                    p_wet_series.append(np.full((1, cells.size), np.nan, dtype="float32"))
                p_wet_series.append(pw_day)
            for f in fields:
                v = vals[f]
                if do_ams_temp:
                    if gap:
                        temp_series[f].append(np.full((1, cells.size), np.nan))
                    temp_series[f].append(v)
                if do_spell:
                    s = np.where(ok & np.isfinite(v), (v >= st).astype(np.int8), -1).astype(np.int8)
                    if gap:
                        states[f].append(np.full((1, cells.size), -1, dtype=np.int8))
                    states[f].append(s)
            if gap:
                year_idx.append(np.array([iy]))
            year_idx.append(np.full(T, iy))

    # ---- probabilistic scores ---------------------------------------
    maps = {}
    nlat, nlon = grid[2].size, grid[3].size

    def to_map(v):
        m = np.full(nlat * nlon, np.nan)
        m[cells] = v
        return xr.DataArray(m.reshape(nlat, nlon), dims=(grid[0], grid[1]),
                            coords={grid[0]: grid[2], grid[1]: grid[3]})

    if do_prob:
        n = acc["n"]
        N = n.sum()
        cell_ok = n > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            out()
            out("=== Probabilistic scores of the hurdle-gamma predictive distribution ===")
            out(f"hurdle threshold {thr:g}, gamma on the excess over it: "
                f"{'yes' if shift else 'no'}; {int(N)} space-time points "
                + ("(common to NN, reference and coarse input)" if have_coarse else ""))
            crps_nn = acc["crps_nn"].sum() / N
            mae_nn = acc["ae_nn"].sum() / N
            mae_c = acc["ae_c"].sum() / N if have_coarse else np.nan
            out(f"{'':44s}{'NN distribution':>16s}{nn_label:>16s}"
                + (f"{'coarse input':>16s}" if have_coarse else ""))
            out(f"{'CRPS (= MAE for a single value):':44s}{crps_nn:16.4f}{mae_nn:16.4f}"
                + (f"{mae_c:16.4f}" if have_coarse else ""))
            if have_coarse:
                out(f"{'CRPS skill vs coarse input (1-CRPS/MAE_c):':44s}"
                    f"{1 - crps_nn / mae_c:16.4f}{1 - mae_nn / mae_c:16.4f}")
            out(f"{'CRPS skill vs ' + nn_label + ':':44s}{1 - crps_nn / mae_nn:16.4f}")
            maps["crps_nn"] = to_map(np.where(cell_ok, acc["crps_nn"] / n, np.nan))
            maps["mae_nn"] = to_map(np.where(cell_ok, acc["ae_nn"] / n, np.nan))
            if have_coarse:
                maps["mae_coarse"] = to_map(np.where(cell_ok, acc["ae_c"] / n, np.nan))
                maps["crpss_vs_coarse"] = to_map(1 - acc["crps_nn"] / acc["ae_c"])
                # CRPS of the distribution vs the coarse input's absolute error
                fgc_extra.append(("CRPS", 1 - crps_nn / mae_c if mae_c > 0 else np.nan,
                                  maps["crpss_vs_coarse"], None))

            out()
            out("Brier score of exceedance events (lower is better; BSS = 1 - BS/BS_ref).")
            out("Climatology = per-cell event frequency of the evaluation period "
                "(in-sample, slightly favours it); single values count as 0/1 "
                "probabilities.")
            hdr = f"{'threshold':>10s}{'freq':>8s}{'BS NN prob':>12s}{'BS ' + NN_SUFFIX + ' 0/1':>14s}"
            hdr += f"{'BS coarse':>11s}" if have_coarse else ""
            hdr += f"{'BS clim':>10s}{'BSS clim':>10s}" + (f"{'BSS coarse':>12s}" if have_coarse else "")
            out(hdr)
            bss_coarse = []
            for t in brier_thr:
                o = acc[f"o_{t}"]
                obar = np.where(cell_ok, o / np.maximum(n, 1), 0.0)
                bs_clim = (n * obar * (1 - obar)).sum() / N
                bs_nn = acc[f"bs_nn_{t}"].sum() / N
                bs_det = acc[f"bs_det_{t}"].sum() / N
                bs_c = acc[f"bs_c_{t}"].sum() / N if have_coarse else np.nan
                row = (f"{t:10g}{o.sum() / N:8.4f}{bs_nn:12.4f}{bs_det:14.4f}"
                       + (f"{bs_c:11.4f}" if have_coarse else "")
                       + f"{bs_clim:10.4f}{1 - bs_nn / bs_clim:10.4f}"
                       + (f"{1 - bs_nn / bs_c:12.4f}" if have_coarse else ""))
                out(row)
                if have_coarse and bs_c > 0:
                    bss_coarse.append(1 - bs_nn / bs_c)
                maps[f"bss_clim_{t:g}"] = to_map(
                    1 - acc[f"bs_nn_{t}"] / (n * obar * (1 - obar)))
            if bss_coarse:
                # Brier skill of the NN probability vs the coarse input's 0/1
                # forecast, one value per threshold
                fgc_extra.append(("Brier", float(np.mean(bss_coarse)), None, bss_coarse))
            out()
            out("Reliability (forecast probability bin -> mean forecast / observed "
                "frequency / share of points):")
            out(f"{'bin':>12s}" + "".join(f"{f'> {t:g}':>22s}" for t in brier_thr))
            for i in range(nb):
                row = f"{edges[i]:5.1f}-{edges[i + 1]:<5.1f} "
                for t in brier_thr:
                    c, sp, so = rel[t][:, i]
                    row += (f"{sp / c:7.3f}/{so / c:6.3f}/{c / rel[t][0].sum():6.3f} "
                            if c else f"{'-':>22s}")
                out(row)
            fig, ax = plt.subplots(figsize=(5.5, 5))
            ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
            for t in brier_thr:
                c, sp, so = rel[t]
                m = c > 0
                ax.plot(sp[m] / c[m], so[m] / c[m], marker="o", label=f"> {t:g}")
            ax.set_xlabel("forecast probability")
            ax.set_ylabel("observed frequency")
            ax.set_title(f"Reliability, {tag}")
            ax.legend(title="threshold")
            fig.tight_layout()
            fig.text(0.99, 0.005, METRIC_DESCRIPTIONS["reliability"], ha="right",
                     va="bottom", fontsize=7.5, style="italic", color="0.35")
            fig.savefig(out_dir / f"{tag}_reliability.png", dpi=150)
            plt.close(fig)

    # ---- spell metrics ------------------------------------------------
    if do_spell:
        L = args.spell_days
        yi = np.concatenate(year_idx)
        st = {f: np.concatenate(states[f]) for f in fields}
        ref_valid = st["reference"] >= 0
        out()
        out(f"=== Dry / wet spells (wet day: value >= {spell_thr:g} {unit}; "
            f"long spell: >= {L} consecutive days) ===")
        out("Spells run across consecutive years; missing days end a spell. The "
            "skill rows score each day as 'inside a long spell' against the "
            "reference. Note: a mean field (output) rarely falls below the "
            "threshold on drizzle days -> use --nn-suffix sample or the "
            "P(wet)>0.5 column for spells.")
        col_w = 16
        out(f"{'':46s}" + "".join(f"{f:>{col_w}s}" for f in fields))
        spell_pss_fgc = []
        for kind, value in (("dry", 0), ("wet", 1)):
            res, masks = {}, {}
            for f in fields:
                res[f], masks[f] = spell_stats(st[f], value, L, yi, len(years))
            rows = (("freq", f"{kind}-day frequency"),
                    ("events", f"{kind} spells >= {L} d per year"),
                    ("days", f"days per year in {kind} spells >= {L} d"),
                    ("mean_len", f"mean length of {kind} spells >= {L} d"),
                    ("annmax", f"mean annual longest {kind} spell (d)"),
                    ("annmax_med", f"median annual longest {kind} spell (d) "
                                  f"({'BDryAMS' if kind == 'dry' else 'BWetAMS'})"))
            for key, label in rows:
                with warnings.catch_warnings():  # all-NaN: no long spells at all
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out(f"{label + ':':46s}" + "".join(
                        f"{np.nanmean(res[f][key]):{col_w}.3f}" for f in fields))
                for f in fields:
                    maps[f"{kind}_{key}_{map_names[f]}"] = to_map(res[f][key])
            skill = {f: contingency(masks[f], masks["reference"],
                                    ref_valid & (st[f] >= 0)) for f in fields[1:]}
            for key, label in (("pod", "hit rate (POD)"), ("far", "false alarm ratio"),
                               ("csi", "critical success index"),
                               ("fbias", "frequency bias"), ("pss", "Peirce skill score")):
                out(f"{f'days in {kind} spells: {label}:':46s}{'':>{col_w}s}" + "".join(
                    f"{skill[f][key]:{col_w}.3f}" for f in fields[1:]))
            # fraction of gap closed of the evaluated field vs the coarse input:
            # days per year in long spells (1 - |NN - ref| / |coarse - ref|,
            # only where the coarse input misses by >= --fgc-min-gap x ref)
            # and the day-by-day PSS as a skill score ((S - S_c) / (1 - S_c))
            if "coarse input" in fields:
                r_ = res["reference"]["days"]
                n_ = res[nn_label]["days"]
                c_ = res["coarse input"]["days"]
                with np.errstate(invalid="ignore", divide="ignore"):
                    gap = np.abs(c_ - r_)
                    cell = np.where(gap >= m_gap * np.abs(r_) + 1e-9,
                                    1 - np.abs(n_ - r_) / gap, np.nan)
                    rm, nm, cm = (float(np.nanmean(v)) for v in (r_, n_, c_))
                    pooled = (1 - abs(nm - rm) / abs(cm - rm)
                              if abs(cm - rm) >= m_gap * abs(rm) + 1e-9 else np.nan)
                label_ = f"{kind.capitalize()} spells"
                fgc_extra.append((label_, pooled, to_map(cell), None))
                maps[f"{kind}_days_fgc"] = to_map(cell)
                p_nn, p_c = skill[nn_label]["pss"], skill["coarse input"]["pss"]
                if np.isfinite(p_nn) and np.isfinite(p_c) and p_c < 1 - 1e-12:
                    spell_pss_fgc.append((p_nn - p_c) / (1 - p_c))
                out(f"{f'fraction of gap closed, days in {kind} spells:':46s}"
                    f"{pooled:{col_w}.3f}")
            if do_prob:
                spell_prob_block(out, maps, to_map, kind, L, np.concatenate(p_wet_series),
                                 masks, st, len(years))
            out()
        if spell_pss_fgc:
            fgc_extra.append(("Spell PSS", float(np.mean(spell_pss_fgc)), None, spell_pss_fgc))

    # ---- cold / warm spells for temperature (VALUE BColdAMS / BWarmAMS) ----
    if do_ams_temp:
        L = args.spell_days
        yi = np.concatenate(year_idx)
        rv = np.concatenate(temp_series["reference"])
        ok = np.isfinite(rv)
        with np.errstate(invalid="ignore"):
            p10 = np.where(ok.any(0),
                           np.nanquantile(np.where(ok, rv, np.nan), 0.10, axis=0),
                           np.nan)
            p90 = np.where(ok.any(0),
                           np.nanquantile(np.where(ok, rv, np.nan), 0.90, axis=0),
                           np.nan)
        out()
        out(f"=== Cold / warm spells (VALUE BColdAMS/BWarmAMS; long spell: >= {L} "
            f"consecutive days; thresholds = per-cell 10th/90th percentile of the "
            f"reference over {years[0]}-{years[-1]}) ===")
        col_w = 16
        out(f"{'':46s}" + "".join(f"{f:>{col_w}s}" for f in fields))
        for kind, thr_arr, ams in (("cold", p10, "BColdAMS"), ("warm", p90, "BWarmAMS")):
            res = {}
            for f in fields:
                v = np.concatenate(temp_series[f])
                hit = (v < thr_arr) if kind == "cold" else (v > thr_arr)
                s = np.where(ok & np.isfinite(v), hit.astype(np.int8), -1).astype(np.int8)
                res[f], _ = spell_stats(s, 1, L, yi, len(years))
            rows = (("freq", f"{kind}-day frequency"),
                    ("events", f"{kind} spells >= {L} d per year"),
                    ("days", f"days per year in {kind} spells >= {L} d"),
                    ("mean_len", f"mean length of {kind} spells >= {L} d"),
                    ("annmax", f"mean annual longest {kind} spell (d)"),
                    ("annmax_med", f"median annual longest {kind} spell (d) ({ams})"))
            for key, label in rows:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out(f"{label + ':':46s}" + "".join(
                        f"{np.nanmean(res[f][key]):{col_w}.3f}" for f in fields))
                for f in fields:
                    maps[f"{kind}_{key}_{map_names[f]}"] = to_map(res[f][key])
            out()

    if maps:
        nc = out_dir / f"{tag}_prob_spell_maps.nc"
        ds = xr.Dataset(maps)
        ds.attrs.update({"hurdle_threshold": thr, "hurdle_shift": int(shift),
                         "spell_threshold": spell_thr,
                         "spell_days": args.spell_days,
                         "brier_thresholds": ",".join(f"{t:g}" for t in brier_thr)})
        ds.to_netcdf(nc)
        print(f"Probabilistic / spell maps written to {nc}")
    return lines, fgc_extra


def parse_int_list(spec):
    """'5,10,20' -> [5, 10, 20] (positive integers, sorted, unique)."""
    vals = sorted({int(s) for s in str(spec).split(",") if s.strip()})
    if any(v < 1 for v in vals):
        raise SystemExit(f"block sizes must be >= 1, got '{spec}'")
    return vals


def block_means(x, valid, b, min_frac):
    """Means of (T, H, W) over non-overlapping b x b blocks of the cells
    where `valid` is True; NaN for blocks with fewer than min_frac * b * b
    valid cells. The grid is cropped to a multiple of b (remainder dropped).
    Returns (T, H // b * W // b) float32."""
    T, H, W = x.shape
    hb, wb = H // b, W // b
    if hb == 0 or wb == 0:
        return np.full((T, 0), np.nan, dtype=np.float32)
    xs = np.where(valid, x, 0.0)[:, :hb * b, :wb * b].reshape(T, hb, b, wb, b)
    n = valid[:, :hb * b, :wb * b].reshape(T, hb, b, wb, b).sum(axis=(2, 4))
    s = xs.sum(axis=(2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n >= max(1, min_frac * b * b), s / n, np.nan)
    return m.reshape(T, -1).astype(np.float32)


def read_region_masks(path, var_name, ref):
    """Region masks for the area-mean statistics from a NetCDF file on the
    target grid: either one integer variable whose distinct positive values
    are the regions (e.g. catchment IDs), or a 0/1 variable (one region).
    Returns {name: bool array (lat, lon)}."""
    lat_n, lon_n = detect_spatial_names(ref)
    with xr.open_dataset(path) as ds:
        name = var_name or next(v for v in ds.data_vars if ds[v].ndim >= 2)
        da = ds[name].squeeze(drop=True)
        da = da.rename({detect_spatial_names(ds)[0]: lat_n,
                        detect_spatial_names(ds)[1]: lon_n})
        da = da.reindex_like(ref.isel(time=0, drop=True), method="nearest",
                             tolerance=1e-3).transpose(lat_n, lon_n)
        vals = np.nan_to_num(da.values.astype("float64"), nan=0.0)
        ids = [v for v in np.unique(vals) if v > 0]
    if len(ids) == 1:
        return {name: vals == ids[0]}
    return {f"{name}_{int(v) if float(v).is_integer() else v}": vals == v for v in ids}


def spatial_metrics(args, var, years, files, coarse_files,
                    chunks, var_file, var_file_nn,
                    keep_mask, out_dir, tag, unit=""):
    """PASS 4 (per year): spatial structure of the evaluated field next to the
    reference and the coarse input. Per-cell scores (CRPS, wet-day frequency,
    ...) cannot tell spatially independent from spatially coherent fields;
    these statistics can:
      * daily wet-area fraction (precipitation): share of the valid cells with
        value >= the wet-day threshold, per day -- its distribution and its
        day-by-day correlation with the reference;
      * scale dependence: means over b x b blocks of cells for every
        --spatial-block-sizes b and over the whole domain; per scale the
        variance ratio, relative biases of the p95/p99 and of the mean annual
        maximum of the block means, and the correlation with the reference.
        Independent per-cell noise shows up as a variance ratio that falls
        with the block size;
      * regions (--area-mask-file, e.g. catchments): the same statistics of
        each region's daily mean.
    All fields use the cells valid in all of them on each day. Run it on
    --nn-suffix sample to judge a random draw. Returns the lines for the
    stats file."""
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    precip = is_precip(var, var_file)
    mode = args.spatial_metrics
    if mode == "off" or (mode == "auto" and not precip):
        return lines
    min_frac = args.spatial_min_valid
    sizes = parse_int_list(args.spatial_block_sizes)
    wet_thr = None
    if precip:
        wet_thr = resolve_wet_threshold(args.wet_threshold, var, var_file, unit) \
            or resolve_wet_threshold("auto", var, var_file, unit) or 1.0

    have_coarse = bool(coarse_files)
    nn_label = f"NN {NN_SUFFIX}"
    fields = ["reference", nn_label] + (["coarse input"] if have_coarse else [])

    scales = {f"{b}x{b}": [] for b in sizes}
    scales["domain"] = []
    series = {s: {f: [] for f in fields} for s in scales}
    year_of = {s: [] for s in scales}
    wet_frac = {f: [] for f in fields}
    regions = None
    reg_series = None
    reg_year = []
    grid_km = None

    for year in years:
        print(f"--- year {year} (pass 4: spatial structure) ---")
        nn, ref = load_pair(str(files[year][0]), str(files[year][1]), chunks, var_file,
                            var_file_nn=var_file_nn, keep_mask=keep_mask,
                            rename_nn=args.rename_nn)
        coarse = None
        if year in coarse_files:
            coarse = load_coarse(str(coarse_files[year]), ref, chunks, var_file,
                                 keep_mask=keep_mask, interp=args.coarse_interp)
        lat_n, lon_n = detect_spatial_names(ref)
        if grid_km is None:
            la, lo = ref[lat_n].values, ref[lon_n].values
            dlat = float(np.abs(np.diff(la)).mean()) if la.size > 1 else np.nan
            dlon = float(np.abs(np.diff(lo)).mean()) if lo.size > 1 else np.nan
            grid_km = (dlat * 111.2, dlon * 111.2 * np.cos(np.deg2rad(float(np.mean(la)))))
        if args.area_mask_file and regions is None:
            regions = read_region_masks(args.area_mask_file, args.area_mask_var, ref)
            reg_series = {r: {f: [] for f in fields} for r in regions}

        vals = {"reference": ref, nn_label: nn}
        if coarse is not None:
            vals["coarse input"] = coarse
        arr = {f: vals[f].transpose("time", lat_n, lon_n).values.astype("float64")
               for f in fields if f in vals}
        if have_coarse and "coarse input" not in arr:
            # this year has no coarse file: keep the fields aligned with NaN
            arr["coarse input"] = np.full_like(arr["reference"], np.nan)
        valid = np.ones(arr["reference"].shape, dtype=bool)
        for f in fields:
            if f == "coarse input" and coarse is None:
                continue
            valid &= np.isfinite(arr[f])
        T = valid.shape[0]

        if precip:
            n_ok = valid.sum(axis=(1, 2))
            for f in fields:
                with np.errstate(invalid="ignore", divide="ignore"):
                    wf = np.where(n_ok > 0,
                                  (valid & (arr[f] >= wet_thr)).sum(axis=(1, 2)) / n_ok,
                                  np.nan)
                if f == "coarse input" and coarse is None:
                    wf = np.full(T, np.nan)
                wet_frac[f].append(wf)

        for b in sizes:
            s = f"{b}x{b}"
            for f in fields:
                series[s][f].append(block_means(arr[f], valid, b, min_frac))
            year_of[s].append(np.full(T, year))
        for f in fields:
            n = valid.sum(axis=(1, 2))
            with np.errstate(invalid="ignore", divide="ignore"):
                m = np.where(n > 0, np.where(valid, arr[f], 0.0).sum(axis=(1, 2)) / n,
                             np.nan)
            series["domain"][f].append(m[:, None].astype(np.float32))
        year_of["domain"].append(np.full(T, year))
        if regions:
            for r, msk in regions.items():
                v = valid & msk[None]
                n = v.sum(axis=(1, 2))
                ok = n >= max(1, min_frac * msk.sum())
                for f in fields:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        m = np.where(ok, np.where(v, arr[f], 0.0).sum(axis=(1, 2)) / n,
                                     np.nan)
                    reg_series[r][f].append(m)
            reg_year.append(np.full(T, year))

    def scale_stats(ser, yrs):
        """Pooled statistics of block-mean series {field: (time, blocks)}."""
        ref_ = ser["reference"]
        res = {}
        ok_all = np.isfinite(ref_)
        for f in fields:
            ok_all &= np.isfinite(ser[f]) | (f == "coarse input" and
                                             not np.isfinite(ser[f]).any())
        r = ref_[ok_all]
        if r.size < 3:
            return None
        ann_ref = annual_max(ref_, ok_all, yrs)
        for f in fields:
            x = ser[f][ok_all]
            if not np.isfinite(x).any():
                continue
            vr = float(np.var(x) / np.var(r)) if np.var(r) > 0 else np.nan
            d = {"mean_bias": float(x.mean() / r.mean() - 1) if r.mean() != 0 else np.nan,
                 "var_ratio": vr}
            for q in (0.95, 0.99):
                pr = float(np.quantile(r, q))
                d[f"p{int(q * 100)}"] = float(np.quantile(x, q) / pr - 1) if pr != 0 else np.nan
            ann = annual_max(ser[f], ok_all, yrs)
            d["annmax"] = float(np.nanmean(ann) / np.nanmean(ann_ref) - 1) \
                if np.nanmean(ann_ref) != 0 else np.nan
            d["corr"] = float(np.corrcoef(x, r)[0, 1]) if f != "reference" else 1.0
            res[f] = d
        res["_n"] = int(r.size)
        return res

    def annual_max(a, ok, yrs):
        """Mean over blocks of the annual maxima, per year -> (n_years,)."""
        out_ = []
        for y in np.unique(yrs):
            sel = yrs == y
            v = np.where(ok[sel], a[sel], -np.inf).max(axis=0)
            v = v[np.isfinite(v)]
            out_.append(v.mean() if v.size else np.nan)
        return np.array(out_)

    out()
    out("=== Spatial structure (pass 4; fields restricted to the cells valid in all of "
        "them on each day) ===")
    out(f"Evaluated field: {nn_label}. A spatially independent random draw keeps the "
        "per-cell statistics but loses variance when averaged over areas: watch the "
        "variance ratio and the p99 bias as the block size grows.")
    if grid_km:
        out(f"Grid spacing ~{grid_km[0]:.1f} km (N-S) x {grid_km[1]:.1f} km (E-W).")
    rows_csv = []
    show = [f for f in fields if f != "reference"]
    if precip:
        out()
        out(f"Daily wet-area fraction (share of cells >= {wet_thr:g} {unit}):")
        out(f"  {'field':<18s}{'mean':>8s}{'sd':>8s}{'p05':>8s}{'p50':>8s}{'p95':>8s}"
            f"{'<10%':>8s}{'>90%':>8s}{'corr':>8s}")
        wf_ref = np.concatenate(wet_frac["reference"])
        for f in fields:
            wf = np.concatenate(wet_frac[f])
            ok = np.isfinite(wf) & np.isfinite(wf_ref)
            if not ok.any():
                continue
            w = wf[ok]
            c = float(np.corrcoef(w, wf_ref[ok])[0, 1]) if f != "reference" else 1.0
            out(f"  {f:<18s}{w.mean():8.3f}{w.std():8.3f}{np.quantile(w, 0.05):8.3f}"
                f"{np.median(w):8.3f}{np.quantile(w, 0.95):8.3f}"
                f"{(w < 0.1).mean():8.3f}{(w > 0.9).mean():8.3f}{c:8.3f}")
            rows_csv.append({"scale": "wet_area_fraction", "field": f, "mean": w.mean(),
                             "sd": w.std(), "frac_below_0.1": (w < 0.1).mean(),
                             "frac_above_0.9": (w > 0.9).mean(), "corr": c})

    def table(title, results):
        out()
        out(title)
        out("  relative biases (NN / ref - 1) of the mean, p95, p99 and mean annual "
            "maximum of the area means; variance ratio var(NN) / var(ref)")
        out(f"  {'scale':<22s}{'field':<18s}{'n':>9s}{'mean':>8s}{'var_r':>8s}"
            f"{'p95':>8s}{'p99':>8s}{'annmax':>8s}{'corr':>8s}")
        for s, res in results.items():
            if res is None:
                out(f"  {s:<22s}(too few valid blocks)")
                continue
            for f in show:
                if f not in res:
                    continue
                d = res[f]
                out(f"  {s:<22s}{f:<18s}{res['_n']:9d}{d['mean_bias']:8.3f}"
                    f"{d['var_ratio']:8.3f}{d['p95']:8.3f}{d['p99']:8.3f}"
                    f"{d['annmax']:8.3f}{d['corr']:8.3f}")
                rows_csv.append({"scale": s, "field": f, "n": res["_n"], **d})

    scale_res = {}
    for s in scales:
        ser = {f: np.concatenate(series[s][f]) for f in fields}
        lab = s if s == "domain" or not grid_km else \
            f"{s} (~{int(s.split('x')[0]) * grid_km[0]:.0f}x{int(s.split('x')[0]) * grid_km[1]:.0f}km)"
        scale_res[lab] = scale_stats(ser, np.concatenate(year_of[s]))
    table("Area means over b x b blocks of cells and over the whole domain:", scale_res)
    if regions:
        yrs = np.concatenate(reg_year)
        reg_res = {}
        for r in regions:
            ser = {f: np.concatenate(reg_series[r][f])[:, None] for f in fields}
            reg_res[r] = scale_stats(ser, yrs)
        table(f"Region means ({args.area_mask_file}):", reg_res)

    if rows_csv:
        pd.DataFrame(rows_csv).to_csv(out_dir / f"{tag}_spatial.csv", index=False)
        out(f"(numbers also in {tag}_spatial.csv)")

    # figure: wet-area fraction histogram + variance ratio / p99 bias vs scale
    blk = [(k, v) for k, v in scale_res.items() if v is not None]
    ncol = 3 if precip else 2
    fig, axes = plt.subplots(1, ncol, figsize=(5 * ncol, 4))
    i = 0
    if precip:
        ax = axes[0]
        bins = np.linspace(0, 1, 21)
        for f in fields:
            wf = np.concatenate(wet_frac[f])
            wf = wf[np.isfinite(wf)]
            if wf.size:
                ax.hist(wf, bins=bins, histtype="step", density=True, lw=1.5, label=f)
        ax.set_xlabel("daily wet-area fraction")
        ax.set_ylabel("density")
        ax.legend(frameon=False)
        i = 1
    for j, (key, ylab_, ref_line) in enumerate((("var_ratio", "variance ratio NN / ref", 1.0),
                                               ("p99", "p99 relative bias", 0.0))):
        ax = axes[i + j]
        for f in show:
            xs = [k for k, v in blk if f in v]
            ys = [v[f][key] for k, v in blk if f in v]
            ax.plot(range(len(xs)), ys, marker="o", label=f)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels(xs, rotation=30, ha="right", fontsize=8)
        ax.axhline(ref_line, color="k", ls="--", lw=0.8)
        ax.set_ylabel(ylab_)
        ax.set_xlabel("averaging scale")
        ax.legend(frameon=False)
    fig.suptitle(f"Spatial structure, {tag}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}_spatial.png", dpi=150)
    plt.close(fig)
    return lines


def main() -> None:
    args = parse_args()
    global NN_SUFFIX
    NN_SUFFIX = args.nn_suffix
    apply_token_overrides(args)
    # full settings dump at the top of the log, so every run states exactly
    # what it was called with (defaults included)
    print("=== settings " + "=" * 44)
    for k in sorted(vars(args)):
        print(f"  --{k.replace('_', '-')}: {getattr(args, k)}")
    print("=" * 57)
    args.var_file = args.var_file or None
    args.var_file_nn = args.var_file_nn or None
    args.mask_file = args.mask_file or None
    args.output_dir = args.output_dir or None

    # dask: use the CPUs Slurm gave us
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    dask.config.set(scheduler="threads", num_workers=n_workers)

    chunks = {"time": args.chunk_time}
    error_quantiles = [float(q) for q in args.quantiles.split(",")]

    # ---- resolve inputs (config file or manual) ------------------------
    var, path_original, path_nn, files, mask_file, config_name, coarse_files, \
        fgc_label = resolve_inputs(args)

    # ---- output directory: --output-dir, else the experiment's evaluation
    # directory (<evaluation-dirs>/<config-name>/<run-name>/<output-subdir>,
    # i.e. next to the NN 'data' directory)
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        exp_dir = Path(path_nn)
        if exp_dir.name == "data":
            exp_dir = exp_dir.parent
        out_dir = exp_dir / args.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output dir: {out_dir}")
    # the mask path may contain {var}/{var_nc} tokens
    if mask_file and "{" in str(mask_file):
        mask_file = subst_tokens(mask_file, var)
        print(f"mask file : {mask_file}")
    years = sorted(files)
    tag = f"{var}_{years[0]}-{years[-1]}" + ("" if NN_SUFFIX == "output" else f"_{NN_SUFFIX}")
    print(f"=== Evaluation: {tag} ===")
    print(f"years     : {years}")
    print(f"config    : {config_name or 'manual mode'}")
    if not args.args_file:
        print(f"patterns  : nn='{args.file_pattern_nn}' "
              f"ref='{args.file_pattern_ref}'")
    # which files define the gap for the fraction of gap closed
    print(f"FGC baseline: {fgc_label}")
    for y, cf in coarse_files.items():
        print(f"  {y}: {cf}")

    # ---- sanity checks & auto-detection (fail fast, clear messages) ----
    check_files([f for pair in files.values() for f in pair]
                + [str(c) for c in coarse_files.values()])
    var_file = detect_var_file(args, files[years[0]][1])
    print(f"variable  : {var_file}")
    var_file_nn = detect_var_file_nn(args, str(files[years[0]][0]), var_file)
    # physical unit of the variable (for the plot metadata), if stored
    with xr.open_dataset(str(files[years[0]][1])) as ds0:
        unit = str(ds0[var_file].attrs.get("units", "")).strip()
    if unit:
        print(f"unit      : {unit}")
    if coarse_files:
        cf0 = coarse_files[years[0]]
        with xr.open_dataset(str(cf0)) as ds0:
            cv = coarse_variable(ds0, var_file, cf0)
            c_unit = str(ds0[cv].attrs.get("units", "")).strip()
            c_shape = "x".join(str(ds0.sizes[d]) for d in detect_spatial_names(ds0))
        print(f"FGC baseline variable: {cv} [{c_unit or 'no unit'}], {c_shape} cells")
        if unit and c_unit and c_unit != unit:
            print(f"WARNING: FGC baseline unit '{c_unit}' differs from the reference "
                  f"unit '{unit}'; no conversion is done, check that they are equivalent")

    # ---- VALUE-style metric settings ----------------------------------
    pct_qs = [float(q) for q in args.pct_bias_quantiles.split(",") if q.strip()]
    rocss_qs = [float(q) for q in args.rocss_quantiles.split(",") if q.strip()]
    wet_thr = resolve_wet_threshold(args.wet_threshold, var, var_file, unit)
    wet_on = wet_thr is not None
    if wet_on:
        print(f"wet-day threshold: {wet_thr:g} {unit} (value >= threshold)")
    # fixed-threshold day frequencies (VALUE BFB0/BFA20/BFA25); the median of
    # the first reference file decides whether temperature data is in Kelvin
    ref_med = None
    if is_temperature(var, var_file) and str(args.thr_freq).lower() != "off":
        with xr.open_dataset(str(files[years[0]][1])) as ds0:
            ref_med = float(np.nanmedian(ds0[var_file].values))
    thr_specs = resolve_thr_specs(args.thr_freq, var, var_file, unit, ref_med)
    for lab, val, mode in thr_specs:
        print(f"threshold-day frequency '{lab}': value "
              f"{'<' if mode == 'lt' else '>='} {val:g} {unit}")
    norm_pct = args.pct_bias_norm == "mean"
    if norm_pct and unit.lower() in ("degc", "°c", "c", "celsius", "deg_c"):
        print("WARNING: --pct-bias-norm mean with a temperature in degC: the "
              "reference mean can be ~0 and the normalised percentile biases "
              "blow up. Consider --pct-bias-norm none.")
    rank_names = (["spearman", "ref_mean"]
                  + [f"pctdiff_{qlabel(q)}" for q in pct_qs]
                  + [f"auc_q{int(round(q * 100)):02d}" for q in rocss_qs]
                  + ["wetfreq_nn", "wetfreq_ref", "auc_wet"]
                  + ["bac1_nn", "bac1_ref"]
                  + [f"freq_{lab}_{s}" for lab, _, _ in thr_specs
                     for s in ("nn", "ref")])

    # ---- deseasonalization settings -----------------------------------
    deseasonalize = args.deseasonalize
    if deseasonalize and len(years) < 2:
        print("WARNING: --deseasonalize with a single year is degenerate "
              "(each day is its own climatology -> zero anomalies). "
              "Skipping deseasonalization.")
        deseasonalize = False

    # ---- optional cell mask from a file -------------------------------
    keep_mask = build_keep_mask(args, mask_file, str(files[years[0]][1]))

    # ---- point / area (default Hamburg; all cells within radius) -------
    point_stats_on = not args.no_point_stats
    point_mask = None
    point_n_cells = 0
    point_cell = None  # (sel_lat, sel_lon) of the nearest cell (radius 0)
    if point_stats_on:
        with xr.open_dataset(str(files[years[0]][1])) as ds0:
            p_lat, p_lon = detect_spatial_names(ds0)
            point_mask = build_point_mask(ds0, p_lat, p_lon,
                                          args.point_lat, args.point_lon,
                                          args.point_radius_km)
        point_n_cells = int(point_mask.sum())
        if args.point_radius_km > 0:
            print(f"Area '{args.point_name}': {point_n_cells} grid cells "
                  f"within {args.point_radius_km} km of "
                  f"({args.point_lat}, {args.point_lon})")
        else:
            lat_vals = point_mask[p_lat].values
            lon_vals = point_mask[p_lon].values
            iy = int(np.argmin(np.abs(lat_vals - args.point_lat)))
            ix = int(np.argmin(np.abs(lon_vals - args.point_lon)))
            point_cell = (float(lat_vals[iy]), float(lon_vals[ix]))
            print(f"Point '{args.point_name}': requested "
                  f"({args.point_lat}, {args.point_lon}) -> grid cell "
                  f"({point_cell[0]:.4f}, {point_cell[1]:.4f})")
    # pooled moment accumulators (raw and deseasonalized) + area-mean series
    pt_keys = ("se", "sse", "sae", "sr", "ssr", "sn", "ssn", "cnr", "n")
    pt = dict.fromkeys(pt_keys, 0.0)
    pt_a = dict.fromkeys(pt_keys, 0.0)
    pt_nn_mean, pt_ref_mean = [], []
    pt_nn_mean_a, pt_ref_mean_a = [], []

    bias_maps, mse_maps, ev_maps, corr_maps = [], [], [], []
    var_ratio_maps, fgc_maps = [], []
    fgc_num_maps, fgc_den_maps = [], []
    fgc_bias_maps, fgc_vr_maps = [], []
    fgc_mom_maps = []  # per-year moment sums for the multi-year bias/var FGC
    rank_maps = []  # per-year cell_rank_stats (dim 'metric')
    q_maps = {q: [] for q in error_quantiles}
    kge_maps = []  # per-year per-cell KGE (Wang & Tian 2024)
    drought_maps = []  # per-year per-cell SPEI drought stats (dim 'metric')
    drought_af = {"nn": [], "ref": []}  # per-year drought area fraction series
    idx_maps = []  # per-year per-cell annual indices (dim 'metric')
    indices_on = str(args.annual_indices) == "1"
    paper_nn_parts, paper_ref_parts = [], []  # full-year pooled samples
    spei_on = pm is not None and is_spei(var, var_file)
    nn_qq_samples, ref_qq_samples, coarse_qq_samples = [], [], []
    sum_err = 0.0
    sum_sq = 0.0
    n_total = 0
    # same accumulators for the coarse-input baseline
    c_sum_err = 0.0
    c_sum_sq = 0.0
    c_n_total = 0
    pt_c = dict.fromkeys(MOMENT_KEYS + ("n",), 0.0)
    pt_c_a = dict.fromkeys(MOMENT_KEYS + ("n",), 0.0)

    # keys match the stats_members entries ("doy_*") of pass 1
    doy_acc = {"doy_sum_ref": None, "doy_cnt_ref": None,
               "doy_sum_nn": None, "doy_cnt_nn": None,
               "doy_sum_coarse": None, "doy_cnt_coarse": None}
    # per-season moment sums (--seasonal), accumulated over the years
    seas_acc = dict.fromkeys(SEASONAL_KEYS, None)
    year_rows = []   # pooled NN statistics per year (and season), see yearly_rows

    # ---- --fgc-tail: per-cell event thresholds (pre-pass) --------------
    tail_spec = resolve_fgc_tail(args.fgc_tail, var, var_file, unit)
    if tail_spec:
        print(f"--fgc-tail: {tail_spec}"
              + (" (auto)" if str(args.fgc_tail).strip().lower() == "auto" else ""))
    tail_specs = parse_fgc_tail(tail_spec)
    tail_thr = (tail_thresholds(tail_specs, years, files, chunks, var_file,
                                var_file_nn, keep_mask, args.rename_nn)
                if tail_specs else [])
    # multi-year sums per (spec index, conditioning): num, den, cnt
    tail_acc = {}
    # dry-day counts of NN, coarse input and reference on their common samples
    dry_acc = {}
    # daily series of the point / area cells (nn, ref, FGC baseline)
    pt_series = {"nn": [], "ref": [], "base": []}
    pt_sel = None
    if point_stats_on:
        pm_ = point_mask.stack(pt_cell=(p_lat, p_lon))
        pm_ = pm_[pm_.values.astype(bool)]
        pt_sel = {d: xr.DataArray(pm_[d].values, dims="pt_cell") for d in (p_lat, p_lon)}

    # ---------------- PASS 1: main loop over years (lazy) -------------
    for year in years:
        print(f"--- year {year} (pass 1) ---")
        # FIX (rev. 1): this call previously passed an undefined name
        # ('seasonalize') as a positional argument -> NameError.
        nn, ref = load_pair(str(files[year][0]), str(files[year][1]),
                            chunks, var_file, var_file_nn=var_file_nn,
                            keep_mask=keep_mask, rename_nn=args.rename_nn)
        coarse = None
        if year in coarse_files:
            coarse = load_coarse(str(coarse_files[year]), ref, chunks, var_file,
                                 keep_mask=keep_mask, interp=args.coarse_interp)
        err = nn - ref

        # per-grid-cell statistics (lazy)
        bias_y = err.mean("time")
        mse_y = (err ** 2).mean("time")
        ref_var = ref.var("time")
        ev_y = xr.where(ref_var > 1e-12, 1 - err.var("time") / ref_var, np.nan)

        nn_anom = nn - nn.mean("time")
        ref_anom = ref - ref.mean("time")
        corr_y = (nn_anom * ref_anom).mean("time") / (
            nn_anom.std("time") * ref_anom.std("time")
        )

        # per-cell KGE (Wang & Tian 2024): 1 - sqrt((r-1)^2+(a-1)^2+(b-1)^2);
        # undefined where the reference has no variance or a ~0 mean
        # (e.g. temperature in degC), like the EV / variance-ratio maps
        nn_std_y = nn.std("time")
        ref_std_y = ref.std("time")
        nn_mean_y = nn.mean("time")
        ref_mean_y = ref.mean("time")
        kge_y = xr.where(
            (ref_std_y > 1e-12) & (np.abs(ref_mean_y) > 1e-12),
            1 - np.sqrt((corr_y - 1) ** 2
                        + (nn_std_y / ref_std_y - 1) ** 2
                        + (nn_mean_y / ref_mean_y - 1) ** 2),
            np.nan)

        # distribution matching: variance ratio and fraction of gap closed
        # (gap = MAE of the coarse input around the ref; without coarse input
        #  files: MAE of the no-skill climatology baseline around the ref)
        var_ratio_y = xr.where(ref_var > 1e-12, nn.var("time") / ref_var, np.nan)
        gap_e = (coarse - ref) if coarse is not None else ref_anom
        fgc_ok = err.notnull() & gap_e.notnull()       # same samples for both
        fgc_num_y = fgc_err(err.where(fgc_ok), args.fgc_error).sum("time", min_count=1)
        fgc_den_y = fgc_err(gap_e.where(fgc_ok), args.fgc_error).sum("time", min_count=1)
        fgc_y = xr.where(fgc_den_y > 1e-12, 1 - fgc_num_y / fgc_den_y, np.nan)
        # --fgc-tail: the same error sums, restricted to the event days
        # (obs: reference in the tail; any: reference, NN or baseline)
        tail_members = {}
        if tail_specs:
            base_field = coarse if coarse is not None else ref.mean("time")
            for i, (spec, thr_i) in enumerate(zip(tail_specs, tail_thr)):
                ev_obs = tail_event(ref, thr_i, spec["op"])
                ev_any = (ev_obs | tail_event(nn, thr_i, spec["op"])
                          | tail_event(base_field, thr_i, spec["op"]))
                for cond, ev in (("obs", ev_obs), ("any", ev_any)):
                    ok_t = fgc_ok & ev
                    tail_members[f"tail{i}_{cond}_num"] = fgc_err(
                        err.where(ok_t), args.fgc_error).sum("time")
                    tail_members[f"tail{i}_{cond}_den"] = fgc_err(
                        gap_e.where(ok_t), args.fgc_error).sum("time")
                    tail_members[f"tail{i}_{cond}_cnt"] = ok_t.sum("time")
        # FGC for the bias (delta mean) and the variance ratio, per grid cell;
        # without a coarse input these stay NaN (no meaningful gap baseline)
        # The coarse input is often close to the ideal value of these metrics
        # (a conservative remap is nearly unbiased), so the ratio is only
        # computed where the coarse input has a real gap: |bias| >=
        # --fgc-min-gap * std(ref) and |var ratio - 1| >= --fgc-min-gap.
        # Yearly ratios are kept for --fgc-aggregate mean-of-ratios; the
        # default ratio-of-sums uses the multi-year moment sums below.
        fgc_mom_y = None
        if coarse is not None:
            m_gap = args.fgc_min_gap
            ok_ref = ref.where(fgc_ok)
            ref_sd_y = ok_ref.std("time")
            c_bias_y = gap_e.where(fgc_ok).mean("time")
            nn_bias_y = err.where(fgc_ok).mean("time")
            ref_var_ok = ok_ref.var("time")
            c_vr_y = xr.where(ref_var_ok > 1e-12,
                              coarse.where(fgc_ok).var("time") / ref_var_ok, np.nan)
            nn_vr_y = xr.where(ref_var_ok > 1e-12,
                               nn.where(fgc_ok).var("time") / ref_var_ok, np.nan)
            fgc_bias_y = xr.where(np.abs(c_bias_y) >= m_gap * ref_sd_y,
                                  1 - np.abs(nn_bias_y) / np.abs(c_bias_y), np.nan)
            fgc_vr_y = xr.where(np.abs(c_vr_y - 1) >= m_gap,
                                1 - np.abs(nn_vr_y - 1) / np.abs(c_vr_y - 1), np.nan)
            # multi-year moment sums on the same samples (float64: squares of
            # temperatures in K lose the variance in float32)
            f64 = {k: v.where(fgc_ok).astype("float64")
                   for k, v in (("n", nn), ("c", coarse), ("r", ref))}
            fgc_mom_y = {"cnt": fgc_ok.sum("time")}
            for k, v in f64.items():
                fgc_mom_y[f"s_{k}"] = v.sum("time")
                fgc_mom_y[f"s_{k}{k}"] = (v ** 2).sum("time")
        else:
            fgc_bias_y = xr.full_like(bias_y, np.nan)
            fgc_vr_y = xr.full_like(bias_y, np.nan)

        dry_members = {}
        if wet_on and coarse is not None:
            dry_members = {"dry_cnt": fgc_ok.sum("time"),
                           **{f"dry_{k}": (fgc_ok & (v < wet_thr)).sum("time")
                              for k, v in (("nn", nn), ("coarse", coarse), ("ref", ref))}}

        # VALUE-style per-cell metrics (Spearman, percentile biases, ROCSS,
        # wet-day frequencies): one numpy pass per cell over the year;
        # needs the whole year of a cell in one chunk -> rechunk time
        rank_y = xr.apply_ufunc(
            cell_rank_stats, nn.chunk({"time": -1}), ref.chunk({"time": -1}),
            kwargs={"pct_qs": pct_qs, "roc_qs": rocss_qs, "wet_thr": wet_thr,
                    "thr_specs": thr_specs},
            input_core_dims=[["time"], ["time"]],
            output_core_dims=[["metric"]],
            dask="parallelized", output_dtypes=[np.float64],
            dask_gufunc_kwargs={"output_sizes": {"metric": len(rank_names)}},
        ).assign_coords(metric=rank_names)

        # per-cell drought characteristics for SPEI variables (Wang & Tian 2024)
        drought_y = None
        if spei_on:
            drought_y = xr.apply_ufunc(
                cell_drought_stats, nn.chunk({"time": -1}), ref.chunk({"time": -1}),
                input_core_dims=[["time"], ["time"]],
                output_core_dims=[["metric"]],
                dask="parallelized", output_dtypes=[np.float64],
                dask_gufunc_kwargs={"output_sizes": {"metric": len(DROUGHT_METRIC_NAMES)}},
            ).assign_coords(metric=DROUGHT_METRIC_NAMES)
            # drought area fraction: share of valid cells with SPEI <= -1 per step
            drought_y_af = {
                "nn": (nn <= -1.0).where(nn.notnull()).mean(dim=[p_lat, p_lon]),
                "ref": (ref <= -1.0).where(ref.notnull()).mean(dim=[p_lat, p_lon]),
            }

        # per-cell annual indices (RX1day/SDII/TXx/TNn + annual means), one year
        idx_y = None
        if indices_on:
            idx_y = xr.apply_ufunc(
                cell_index_stats, nn.chunk({"time": -1}), ref.chunk({"time": -1}),
                kwargs={"wet_thr": wet_thr},
                input_core_dims=[["time"], ["time"]],
                output_core_dims=[["metric"]],
                dask="parallelized", output_dtypes=[np.float64],
                dask_gufunc_kwargs={"output_sizes": {"metric": len(IDX_METRIC_NAMES)}},
            ).assign_coords(metric=IDX_METRIC_NAMES)

        err_q = err.isel(time=slice(None, None, args.quantile_stride))
        q_y = {}
        for q in error_quantiles:
            qm = err_q.quantile(q, dim="time")
            if "quantile" in qm.coords:
                qm = qm.drop_vars("quantile")
            q_y[q] = qm

        se = err.sum()
        sse = (err ** 2).sum()
        cnt = err.count()

        nn_sub = nn.isel(time=slice(None, None, args.qq_stride))
        ref_sub = ref.isel(time=slice(None, None, args.qq_stride))
        coarse_sub = (coarse.isel(time=slice(None, None, args.qq_stride))
                      if coarse is not None else None)

        stats_members = {
            "bias": bias_y,
            "mse": mse_y,
            "ev": ev_y,
            "corr": corr_y,
            "kge": kge_y,
            "nn_full": nn,
            "ref_full": ref,
            "var_ratio": var_ratio_y,
            "fgc": fgc_y,
            "fgc_num": fgc_num_y,
            "fgc_den": fgc_den_y,
            **tail_members,
            **dry_members,
            "fgc_bias": fgc_bias_y,
            "fgc_vr": fgc_vr_y,
            # moment sums as flat variables (a Dataset cannot hold a dict)
            **({f"fgcm_{k}": v for k, v in fgc_mom_y.items()}
               if fgc_mom_y is not None else {}),
            "rank_stats": rank_y,
            **({"drought_stats": drought_y} if drought_y is not None else {}),
            **({f"drought_af_{k}": v for k, v in drought_y_af.items()}
               if spei_on else {}),
            **({"idx_stats": idx_y} if idx_y is not None else {}),
            **{f"q{int(q * 100)}": q_y[q] for q in error_quantiles},
            "se": se,
            "sse": sse,
            "cnt": cnt,
            "nn_sub": nn_sub,
            "ref_sub": ref_sub,
        }
        if coarse is not None:
            stats_members["coarse_sub"] = coarse_sub
            # full-field bias/RMSE of the coarse baseline on the NN's points
            err_c = (coarse - ref).where(err.notnull())
            stats_members["c_se"] = err_c.sum()
            stats_members["c_sse"] = (err_c ** 2).sum()
            stats_members["c_cnt"] = err_c.count()
            if point_stats_on:
                stats_members.update(moment_sums(
                    coarse.where(err.notnull()), ref, "ptc_", where=point_mask))
        # point/area pooled moments, computed in the same pass
        if point_stats_on:
            err_r = err.where(point_mask)
            ref_r = ref.where(point_mask)
            nn_r = nn.where(point_mask)
            stats_members["pt_se"] = err_r.sum()
            stats_members["pt_sse"] = (err_r ** 2).sum()
            stats_members["pt_sae"] = np.abs(err_r).sum()
            stats_members["pt_sr"] = ref_r.sum()
            stats_members["pt_ssr"] = (ref_r ** 2).sum()
            stats_members["pt_sn"] = nn_r.sum()
            stats_members["pt_ssn"] = (nn_r ** 2).sum()
            stats_members["pt_cnr"] = (nn_r * ref_r).sum()
            stats_members["pt_cnt"] = err_r.count()
            # baseline of the point FGC: coarse input, else the yearly mean per
            # cell (as in fgc_y); years without coarse files are left out when
            # other years have them
            base_pt = (coarse if coarse is not None
                       else (ref.mean("time") if not coarse_files else np.nan)
                       + 0 * ref)
            for k, v in (("nn", nn), ("ref", ref), ("base", base_pt)):
                stats_members[f"pts_{k}"] = (v.sel(pt_sel).transpose("time", "pt_cell")
                                             .reset_coords(drop=True))
            stats_members["pt_nn_mean"] = nn_r.mean(dim=[p_lat, p_lon])
            stats_members["pt_ref_mean"] = ref_r.mean(dim=[p_lat, p_lon])

        # day-of-year climatological sums (for pass 2), lazy
        # NOTE: group by the EXPLICIT day-of-year array, not the string
        # "time.dayofyear": string resolution only supports datetime64
        # time axes and fails for cftime (object) axes, e.g. calendar
        # "noleap" (AttributeError: 'IndexVariable' object has no
        # attribute 'dayofyear'). .dt.dayofyear supports both.
        # day-of-year sums: always for NN/reference (needed for the map
        # correlation of the DOY climatology), coarse only when deseasonalizing
        doy = ref["time"].dt.dayofyear
        stats_members["doy_sum_ref"] = ref.groupby(doy).sum()
        stats_members["doy_cnt_ref"] = ref.groupby(doy).count()
        stats_members["doy_sum_nn"] = nn.groupby(doy).sum()
        stats_members["doy_cnt_nn"] = nn.groupby(doy).count()
        if deseasonalize and coarse is not None:
            stats_members["doy_sum_coarse"] = coarse.groupby(doy).sum()
            stats_members["doy_cnt_coarse"] = coarse.groupby(doy).count()

        if fgc_mom_y is not None:
            stats_members.update({f"fgc_mom_{k}": v
                                  for k, v in fgc_mom_y.items()})

        # per-season pooled moment sums (--seasonal), same single pass;
        # season 0=DJF (Dec + Jan/Feb), 1=MAM, 2=JJA, 3=SON
        if args.seasonal:
            m = ref["time"].dt.month
            season_da = xr.where((m == 12) | (m <= 2), 0,
                                 xr.where(m <= 5, 1,
                                          xr.where(m <= 8, 2, 3))).astype("int32")
            season_da = season_da.rename("season")

            def seas_sum(da):
                # group by season, then sum over all remaining (spatial) dims
                g = da.groupby(season_da).sum()
                return g.sum(dim=[d for d in g.dims if d != "season"])

            valid = err.notnull()
            err_v = err.where(valid)
            ref_v = ref.where(valid)
            nn_v = nn.where(valid)
            stats_members["seas_se"] = seas_sum(err_v)
            stats_members["seas_sse"] = seas_sum(err_v ** 2)
            stats_members["seas_sae"] = seas_sum(np.abs(err_v))
            stats_members["seas_sr"] = seas_sum(ref_v)
            stats_members["seas_ssr"] = seas_sum(ref_v ** 2)
            stats_members["seas_sn"] = seas_sum(nn_v)
            stats_members["seas_ssn"] = seas_sum(nn_v ** 2)
            stats_members["seas_cnr"] = seas_sum(nn_v * ref_v)
            stats_members["seas_cnt"] = seas_sum(valid)
            if coarse is not None:
                # common points of NN, ref and coarse input (as the main FGC):
                # coarse sums and count, and the NN error on the same points
                valid_c = valid & coarse.notnull()
                c_v = coarse.where(valid_c)
                r_c = ref.where(valid_c)
                err_cv = c_v - r_c
                stats_members["seas_c_se"] = seas_sum(err_cv)
                stats_members["seas_c_sse"] = seas_sum(err_cv ** 2)
                stats_members["seas_c_sae"] = seas_sum(np.abs(err_cv))
                stats_members["seas_c_sr"] = seas_sum(r_c)
                stats_members["seas_c_ssr"] = seas_sum(r_c ** 2)
                stats_members["seas_c_sn"] = seas_sum(c_v)
                stats_members["seas_c_ssn"] = seas_sum(c_v ** 2)
                stats_members["seas_c_cnr"] = seas_sum(c_v * r_c)
                stats_members["seas_c_cnt"] = seas_sum(valid_c)
                stats_members["seas_fgc_num"] = seas_sum(np.abs(err.where(valid_c)))

        # one .compute() -> ONE pass over the data per year
        stats = xr.Dataset(stats_members).compute()

        bias_maps.append(stats["bias"])
        mse_maps.append(stats["mse"])
        ev_maps.append(stats["ev"])
        corr_maps.append(stats["corr"])
        var_ratio_maps.append(stats["var_ratio"])
        fgc_maps.append(stats["fgc"])
        fgc_num_maps.append(stats["fgc_num"])
        fgc_den_maps.append(stats["fgc_den"])
        for k in tail_members:
            v = stats[k].astype("float64")
            tail_acc[k] = v if k not in tail_acc else tail_acc[k] + v
        for k in dry_members:
            v = stats[k].astype("float64")
            dry_acc[k] = v if k not in dry_acc else dry_acc[k] + v
        if point_stats_on:
            for k in pt_series:
                pt_series[k].append(stats[f"pts_{k}"].values)
        fgc_bias_maps.append(stats["fgc_bias"])
        fgc_vr_maps.append(stats["fgc_vr"])
        if fgc_mom_y is not None:
            fgc_mom_maps.append({k: stats[f"fgcm_{k}"] for k in fgc_mom_y})
        if "fgc_mom_cnt" in stats.variables:
            fgc_mom_maps.append({k[len("fgc_mom_"):]: stats[k]
                                 for k in stats.variables
                                 if k.startswith("fgc_mom_")})
        rank_maps.append(stats["rank_stats"])
        kge_maps.append(stats["kge"])
        if "drought_stats" in stats.variables:
            drought_maps.append(stats["drought_stats"])
            if spei_on:
                drought_af["nn"].append(stats["drought_af_nn"].values)
                drought_af["ref"].append(stats["drought_af_ref"].values)
        if "idx_stats" in stats.variables:
            idx_maps.append(stats["idx_stats"])
        paper_nn_parts.append(stats["nn_full"].values.ravel().astype("float64"))
        paper_ref_parts.append(stats["ref_full"].values.ravel().astype("float64"))
        for q in error_quantiles:
            q_maps[q].append(stats[f"q{int(q * 100)}"])
        sum_err += float(stats["se"])
        sum_sq += float(stats["sse"])
        n_total += int(stats["cnt"])

        nn_qq_samples.append(stats["nn_sub"].values.ravel().astype("float32"))
        ref_qq_samples.append(stats["ref_sub"].values.ravel().astype("float32"))
        if coarse is not None:
            coarse_qq_samples.append(stats["coarse_sub"].values.ravel().astype("float32"))
            c_sum_err += float(stats["c_se"])
            c_sum_sq += float(stats["c_sse"])
            c_n_total += int(stats["c_cnt"])
            if point_stats_on:
                add_moments(pt_c, stats, "ptc_")
        if point_stats_on:
            for k, key in (("se", "pt_se"), ("sse", "pt_sse"),
                           ("sae", "pt_sae"), ("sr", "pt_sr"),
                           ("ssr", "pt_ssr"), ("sn", "pt_sn"),
                           ("ssn", "pt_ssn"), ("cnr", "pt_cnr"),
                           ("n", "pt_cnt")):
                pt[k] += float(stats[key])
            pt_nn_mean.append(stats["pt_nn_mean"])
            pt_ref_mean.append(stats["pt_ref_mean"])
        print(f"    valid points: {int(stats['cnt'])}")
        year_rows += yearly_rows(year, stats, args.seasonal)

        for k in doy_acc:
            if k not in stats:
                continue
            v = stats[k].astype("float64")
            doy_acc[k] = v if doy_acc[k] is None else doy_acc[k] + v
        if args.seasonal:
            for k in SEASONAL_KEYS:
                if k not in stats:
                    continue
                v = stats[k].astype("float64")
                seas_acc[k] = v if seas_acc[k] is None else seas_acc[k] + v

    # ---------------- aggregate across years ----------------------------
    def mean_over_years(maps):
        return xr.concat(maps, dim="year").assign_coords(year=years).mean("year")

    def fgc_over_years(ratio_maps, num_maps, den_maps):
        """Per-cell fraction of gap closed over the years (--fgc-aggregate).
        num/den are NaN in the same years, so the ratio of the multi-year
        means equals the ratio of the multi-year sums."""
        if args.fgc_aggregate == "mean-of-ratios":
            return mean_over_years(ratio_maps)
        num = mean_over_years(num_maps)
        den = mean_over_years(den_maps)
        return xr.where(den > 1e-12, 1 - num / den, np.nan)

    scale = args.scale
    bias_map = mean_over_years(bias_maps) * scale
    mse_map = mean_over_years(mse_maps)
    rmse_map = np.sqrt(mse_map) * scale
    # ubRMSE from the SAME multi-year mean MSE and bias as rmse_map/bias_map
    # (unscaled bias, then scaled like the RMSE map)
    ubrmse_map = ubrmse_from_moments(mse_map, mean_over_years(bias_maps)) * scale
    q_maps_mean = {q: mean_over_years(q_maps[q]) * scale for q in error_quantiles}
    ev_map = mean_over_years(ev_maps)
    corr_map = mean_over_years(corr_maps)
    r2_map = corr_map ** 2
    var_ratio_map = mean_over_years(var_ratio_maps)
    fgc_map = fgc_over_years(fgc_maps, fgc_num_maps, fgc_den_maps)
    # --fgc-tail: per-cell maps (ratio-of-sums over all years) and pooled
    # values (ratio of the sums over all cells and days)
    tail_results = []  # (spec, cond, map, pooled, event-days map)
    for i, spec in enumerate(tail_specs):
        for cond in ("obs", "any"):
            num = tail_acc[f"tail{i}_{cond}_num"]
            den = tail_acc[f"tail{i}_{cond}_den"]
            cnt = tail_acc[f"tail{i}_{cond}_cnt"]
            ok_c = (cnt >= args.fgc_tail_min_days) & (den > 1e-12)
            tmap = xr.where(ok_c, 1 - num / den, np.nan)
            d_sum = float(den.sum())
            pooled = 1 - float(num.sum()) / d_sum if d_sum > 1e-12 else np.nan
            tail_results.append((spec, cond, tmap, pooled, cnt))
    if args.fgc_aggregate == "mean-of-ratios" or not fgc_mom_maps:
        fgc_bias_map = mean_over_years(fgc_bias_maps)
        fgc_vr_map = mean_over_years(fgc_vr_maps)
    else:
        # ratio-of-sums: bias and variances of every cell over all years,
        # one ratio per cell (like the MAE fraction of gap closed)
        mom = {k: xr.concat([m[k] for m in fgc_mom_maps], dim="year").sum("year")
               for k in fgc_mom_maps[0]}
        cnt = mom["cnt"].where(mom["cnt"] > 1)
        mean_ = {k: mom[f"s_{k}"] / cnt for k in ("n", "c", "r")}
        var_ = {k: mom[f"s_{k}{k}"] / cnt - mean_[k] ** 2 for k in ("n", "c", "r")}
        r_ok = var_["r"] > 1e-12
        c_bias_m = mean_["c"] - mean_["r"]
        n_bias_m = mean_["n"] - mean_["r"]
        fgc_bias_map = xr.where(
            r_ok & (np.abs(c_bias_m) >= args.fgc_min_gap * np.sqrt(var_["r"])),
            1 - np.abs(n_bias_m) / np.abs(c_bias_m), np.nan)
        c_vr_m = xr.where(r_ok, var_["c"] / var_["r"], np.nan)
        n_vr_m = xr.where(r_ok, var_["n"] / var_["r"], np.nan)
        fgc_vr_map = xr.where(np.abs(c_vr_m - 1) >= args.fgc_min_gap,
                              1 - np.abs(n_vr_m - 1) / np.abs(c_vr_m - 1), np.nan)

    # ---- seasonal pooled statistics (--seasonal) ------------------------
    seasonal = None
    if args.seasonal and seas_acc["seas_se"] is not None:
        seasonal = {}
        for i, sname in enumerate(SEASON_NAMES):
            g = {k: (float(seas_acc[k].reindex(season=[i], fill_value=0.0)
                          .isel(season=0)) if seas_acc[k] is not None
                     else np.nan) for k in SEASONAL_KEYS}
            nn_s = pooled_stats(g["seas_se"], g["seas_sse"], g["seas_sae"],
                                g["seas_sr"], g["seas_ssr"], g["seas_sn"],
                                g["seas_ssn"], g["seas_cnr"], g["seas_cnt"])
            entry = {"nn": nn_s}
            if np.isfinite(g.get("seas_c_cnt", np.nan)) and g["seas_c_cnt"] >= 2:
                c_s = pooled_stats(g["seas_c_se"], g["seas_c_sse"],
                                   g["seas_c_sae"], g["seas_c_sr"], g["seas_c_ssr"],
                                   g["seas_c_sn"], g["seas_c_ssn"], g["seas_c_cnr"],
                                   g["seas_c_cnt"])
                entry["coarse"] = c_s
                # MAE fraction of gap closed on the common points
                if g["seas_c_sae"] > 0:
                    entry["fgc"] = 1 - g["seas_fgc_num"] / g["seas_c_sae"]
            seasonal[sname] = entry
        print("Seasonal statistics (pooled over all years and grid cells), NN"
              + (" | coarse RMSE/MAE and FGC (MAE)" if any("coarse" in seasonal[s] for s in SEASON_NAMES) else "") + ":")
        print(f"  {'season':<6s}{'n':>9s}{'bias':>9s}{'RMSE':>9s}{'MAE':>9s}"
              f"{'EV':>8s}{'corr':>8s}{'var_r':>8s}"
              + (f"{'cRMSE':>9s}{'cMAE':>9s}{'FGC':>8s}" if any("coarse" in seasonal[s] for s in SEASON_NAMES) else ""))
        for sname in SEASON_NAMES:
            e = seasonal[sname]
            nn_s = e["nn"]
            line = (f"  {sname:<6s}{nn_s['n']:>9d}{nn_s['bias']:>9.4f}"
                    f"{nn_s['rmse']:>9.4f}{nn_s['mae']:>9.4f}{nn_s['ev']:>8.3f}"
                    f"{nn_s['corr']:>8.3f}{nn_s['var_ratio']:>8.3f}")
            if "coarse" in e:
                line += (f"{e['coarse']['rmse']:>9.4f}{e['coarse']['mae']:>9.4f}"
                         f"{e.get('fgc', np.nan):>8.3f}")
            print(line)

    # ---- per-year (and per-year-and-season) pooled statistics ------------
    yearly_title = ("Statistics per year (pooled over all grid cells), NN"
                    + ("; season rows: DJF = Jan, Feb and Dec of that calendar year"
                       if any(r["season"] != "all" for r in year_rows) else "") + ":")
    print(yearly_title)
    print("\n".join(yearly_table_lines(year_rows)))
    pd.DataFrame(year_rows).to_csv(out_dir / f"{tag}_yearly.csv", index=False)

    # ---- VALUE-style per-cell maps (mean over the years) -----------------
    rank_mean = mean_over_years(rank_maps)
    rank_maps = None
    spearman_map = rank_mean.sel(metric="spearman", drop=True)
    ref_mean_map = rank_mean.sel(metric="ref_mean", drop=True)
    pct_abs_maps, pct_maps = {}, {}
    for q in pct_qs:
        d = rank_mean.sel(metric=f"pctdiff_{qlabel(q)}", drop=True)
        pct_abs_maps[q] = d
        pct_maps[q] = (xr.where(np.abs(ref_mean_map) > 1e-12,
                                d / np.abs(ref_mean_map), np.nan)
                       if norm_pct else d)
    rocss_maps = {q: 2 * rank_mean.sel(metric=f"auc_q{int(round(q * 100)):02d}",
                                       drop=True) - 1
                  for q in rocss_qs}
    wet_nn_map = wet_ref_map = wet_change_map = wet_rel_map = rocss_wet_map = None
    if wet_on:
        wet_nn_map = rank_mean.sel(metric="wetfreq_nn", drop=True)
        wet_ref_map = rank_mean.sel(metric="wetfreq_ref", drop=True)
        wet_change_map = 100 * (wet_nn_map - wet_ref_map)   # percentage points
        wet_rel_map = xr.where(wet_ref_map > 0,
                               100 * (wet_nn_map / wet_ref_map - 1), np.nan)
        rocss_wet_map = 2 * rank_mean.sel(metric="auc_wet", drop=True) - 1
    # dry days (value < threshold): complement of the wet days for NN and
    # reference; coarse input and FGC from the samples common to all three
    dry_maps = {}
    dry_change_c_s = dry_fgc_s = np.nan
    if wet_on:
        dry_nn_m, dry_ref_m = 1 - wet_nn_map, 1 - wet_ref_map
        dry_maps = {
            "dry_freq_nn": dry_nn_m,
            "dry_freq_ref": dry_ref_m,
            "dry_freq_change": 100 * (dry_nn_m - dry_ref_m),
            "dry_freq_change_rel": xr.where(
                dry_ref_m > 0, 100 * (dry_nn_m / dry_ref_m - 1), np.nan),
        }
    if dry_acc:
        cnt = dry_acc["dry_cnt"].where(dry_acc["dry_cnt"] > 0)
        f_n, f_c, f_r = (dry_acc[f"dry_{k}"] / cnt for k in ("nn", "coarse", "ref"))
        dry_maps["dry_freq_change_coarse"] = 100 * (f_c - f_r)
        dry_maps["fraction_gap_closed_dryfreq"] = freq_gap_closed(
            f_n, f_c, f_r, args.fgc_min_gap)
        tot = float(cnt.sum())
        if tot > 0:
            f_n, f_c, f_r = (float(dry_acc[f"dry_{k}"].sum()) / tot
                             for k in ("nn", "coarse", "ref"))
            dry_change_c_s = 100 * (f_c - f_r)
            dry_fgc_s = freq_gap_closed(f_n, f_c, f_r, args.fgc_min_gap)
    # lag-1 autocorrelation (VALUE BAC1) and fixed-threshold day frequencies
    # (VALUE BFB0/BFA20/BFA25)
    bac1_nn_map = rank_mean.sel(metric="bac1_nn", drop=True)
    bac1_ref_map = rank_mean.sel(metric="bac1_ref", drop=True)
    bac1_bias_map = bac1_nn_map - bac1_ref_map
    thr_maps = {}
    for lab, val, mode in thr_specs:
        nn_m = rank_mean.sel(metric=f"freq_{lab}_nn", drop=True)
        ref_m = rank_mean.sel(metric=f"freq_{lab}_ref", drop=True)
        thr_maps[lab] = (nn_m, ref_m, 100 * (nn_m - ref_m), val, mode)

    # ---- annual ETCCDI-style indices (RX1day/SDII/TXx/TNn + interannual) --
    index_maps = {}
    idx_labels = []
    if idx_maps:
        idx_mean = mean_over_years(idx_maps)
        var_keys = (str(var).lower(), str(var_file).lower())
        for label, (src, applies) in IDX_LABELS.items():
            if not any(applies(v) for v in var_keys):
                continue
            idx_labels.append(label)
            nn_m = idx_mean.sel(metric=f"{src}_nn", drop=True)
            ref_m = idx_mean.sel(metric=f"{src}_ref", drop=True)
            bias_m = nn_m - ref_m
            rel_m = xr.where(np.abs(ref_m) > 1e-12, bias_m / np.abs(ref_m), np.nan)
            index_maps[f"idx_{label}_nn"] = nn_m
            index_maps[f"idx_{label}_ref"] = ref_m
            index_maps[f"idx_{label}_bias"] = bias_m
            index_maps[f"idx_{label}_relbias"] = rel_m
        # interannual variability ratio: variance of the annual means over years
        ym_nn = xr.concat([m.sel(metric="yearmean_nn", drop=True) for m in idx_maps],
                          dim="year").assign_coords(year=years)
        ym_ref = xr.concat([m.sel(metric="yearmean_ref", drop=True) for m in idx_maps],
                           dim="year").assign_coords(year=years)
        index_maps["interannual_var_ratio"] = xr.where(
            ym_ref.var("year") > 1e-12,
            ym_nn.var("year") / ym_ref.var("year"), np.nan)
        print(f"Annual indices for {var}: {idx_labels + ['interannual_var_ratio']}")

    # ---- Wang & Tian (2024) paper-comparable metrics ----------------------
    kge_map = mean_over_years(kge_maps) if kge_maps else None
    drought_mean = mean_over_years(drought_maps) if drought_maps else None
    paper = {}
    if pm is not None and str(args.paper_metrics) == "1":
        nn_paper = np.concatenate(paper_nn_parts)
        ref_paper = np.concatenate(paper_ref_parts)
        paper["rmse"] = pm.rmse(nn_paper, ref_paper)
        paper["kge"] = pm.kge(nn_paper, ref_paper)
        paper["kss"] = pm.ks_statistic(nn_paper, ref_paper)
        paper["kge_map_mean"] = (float(kge_map.mean()) if kge_map is not None
                                 else float("nan"))
        pcts = tuple(float(x) for x in args.paper_percentiles.split(",")
                     if x.strip())
        if pcts and kge_map is not None:
            lat_n, lon_n = detect_spatial_names(kge_map)
            ngrid = kge_map.sizes[lat_n] * kge_map.sizes[lon_n]
            shape = (-1, kge_map.sizes[lat_n], kge_map.sizes[lon_n])
            binned = pm.percentile_binned_skill(
                nn_paper[: ngrid * (nn_paper.size // ngrid)].reshape(shape),
                ref_paper[: ngrid * (ref_paper.size // ngrid)].reshape(shape),
                percentiles=pcts)
            paper["percentile_bins"] = binned
        if doy_acc["doy_sum_nn"] is not None and doy_acc["doy_sum_ref"] is not None:
            clim_nn = doy_acc["doy_sum_nn"] / doy_acc["doy_cnt_nn"]
            clim_ref = doy_acc["doy_sum_ref"] / doy_acc["doy_cnt_ref"]
            doy_dim = clim_nn.dims[0]
            corrs = [pm.map_correlation(clim_nn.isel({doy_dim: d}),
                                        clim_ref.isel({doy_dim: d}))
                     for d in range(clim_nn.sizes[doy_dim])]
            paper["map_correlation_doy_climatology"] = float(np.nanmean(corrs))
        if drought_mean is not None:
            for m in DROUGHT_METRIC_NAMES:
                paper[f"drought_{m}"] = float(drought_mean.sel(metric=m, drop=True).mean())
            if drought_af["nn"]:
                paper["drought_area_fraction_nn"] = float(
                    np.nanmean(np.concatenate(drought_af["nn"])))
                paper["drought_area_fraction_ref"] = float(
                    np.nanmean(np.concatenate(drought_af["ref"])))
        print("\nWang & Tian (2024) paper metrics (pooled over all years/cells):")
        for k, v in paper.items():
            if k == "percentile_bins":
                for b, mv in v.items():
                    print(f"  {b:<10s} RMSE={mv['rmse']:.4f} KGE={mv['kge']:.4f} "
                          f"KSS={mv['kss']:.4f} (n={mv['n']})")
            else:
                print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    # ---------------- scalar stats (raw fields) --------------------------
    bias_scalar = sum_err / n_total
    rmse_scalar = np.sqrt(sum_sq / n_total)
    ubrmse_scalar = ubrmse_from_moments(sum_sq / n_total, bias_scalar)

    nn_all_raw = np.concatenate(nn_qq_samples)
    ref_all_raw = np.concatenate(ref_qq_samples)
    finite = np.isfinite(nn_all_raw) & np.isfinite(ref_all_raw)
    nn_all = nn_all_raw[finite]
    ref_all = ref_all_raw[finite]
    ev_scalar = 1 - np.var(nn_all - ref_all) / np.var(ref_all)
    pearson_scalar = float(np.corrcoef(ref_all, nn_all)[0, 1])
    r2_scalar = pearson_scalar ** 2
    var_ref_all = np.var(ref_all)
    var_ratio_scalar = (float(np.var(nn_all) / var_ref_all)
                        if var_ref_all > 0 else np.nan)
    mae_scalar = float(np.mean(np.abs(nn_all - ref_all)))
    fgc_base = "climatology baseline"
    if coarse_qq_samples:
        coarse_all = np.concatenate(coarse_qq_samples)[finite]
        ok = np.isfinite(coarse_all)
        gap_all = coarse_all[ok] - ref_all[ok]
        e_nn_all = nn_all[ok] - ref_all[ok]
        fgc_base = fgc_label
    else:
        gap_all = ref_all - ref_all.mean()
        e_nn_all = nn_all - ref_all
    e_nn_s = float(np.mean(fgc_err(e_nn_all, args.fgc_error)))
    e_gap_s = float(np.mean(fgc_err(gap_all, args.fgc_error)))
    fgc_scalar = float(1 - e_nn_s / e_gap_s) if e_gap_s > 0 else np.nan
    fgc_base += f", {args.fgc_error.upper()}"

    # ---- same scalar metrics for the coarse-input baseline -------------
    # bias/RMSE/ubRMSE from the full-field sums (like the NN), MAE/EV/R2/
    # variance ratio from the same pooled sub-sample as the NN values
    coarse_raw = {}
    cc = cr = None
    if coarse_qq_samples and c_n_total > 0:
        fc = np.isfinite(coarse_all)
        cc = coarse_all[fc]
        cr = ref_all[fc]
        c_bias = c_sum_err / c_n_total
        coarse_raw = {
            "bias": c_bias,
            "rmse": float(np.sqrt(c_sum_sq / c_n_total)),
            "ubrmse": ubrmse_from_moments(c_sum_sq / c_n_total, c_bias),
            "mae": float(np.mean(np.abs(cc - cr))),
            "ev": float(1 - np.var(cc - cr) / np.var(cr)),
            "r2": float(np.corrcoef(cr, cc)[0, 1] ** 2) if np.var(cc) > 0 else np.nan,
            "var_ratio": float(np.var(cc) / np.var(cr)) if np.var(cr) > 0 else np.nan,
        }
    show_c = bool(coarse_raw)

    raw_rows = [
        ("Mean bias (pred - reference):", bias_scalar, "bias"),
        ("Root Mean Squared Error (RMSE):", rmse_scalar, "rmse"),
        ("Unbiased RMSE (ubRMSE):", ubrmse_scalar, "ubrmse"),
        ("Mean Absolute Error (MAE):", mae_scalar, "mae"),
        ("Explained variance:", ev_scalar, "ev"),
        ("R2 (squared correlation):", r2_scalar, "r2"),
        ("Variance ratio (pred/ref):", var_ratio_scalar, "var_ratio"),
        (f"Fraction of gap closed (vs {fgc_base}):", fgc_scalar, None),
    ]
    if show_c:
        print(stat_header(show_c))
    for label, val, key in raw_rows:
        print(stat_line(label, val, coarse_raw.get(key) if key else None, show_c))
    print(f"  fraction of gap closed: {args.fgc_error.upper()} NN = {e_nn_s:.4f}, "
          f"baseline = {e_gap_s:.4f} (pooled); per-cell aggregation: "
          f"{args.fgc_aggregate}")

    # ROC / AUC / PSS for exceedance of reference quantiles (pooled samples);
    # the coarse baseline is scored against the same thresholds
    roc_results = []
    for q in (float(q) for q in args.roc_quantiles.split(",")):
        thr = float(np.quantile(ref_all, q))
        r = roc_analysis(nn_all, ref_all > thr, thr, args.roc_max_points)
        if r is None:
            print(f"ROC q={q:.2f}: degenerate event, skipped")
            continue
        r["q"] = q
        r["coarse"] = (roc_analysis(cc, cr > thr, thr, args.roc_max_points)
                       if show_c else None)
        roc_results.append(r)
        line = (f"ROC q={q:.2f} (threshold {thr:.4f}): "
                f"AUC={r['auc']:.4f}  ROCSS={r['rocss']:.4f}  PSS={r['pss']:.4f}")
        if r["coarse"] is not None:
            line += (f"   | coarse input: AUC={r['coarse']['auc']:.4f}  "
                     f"ROCSS={r['coarse']['rocss']:.4f}  PSS={r['coarse']['pss']:.4f}")
        print(line)

    # ---- fraction of gap closed per metric (NN vs coarse-input baseline) --
    # Each entry: (label, pooled FGC, per-cell FGC map or None, list of
    # per-quantile FGC values or None). FGC = 1 - err(NN)/err(baseline), so
    # 1 = gap fully closed, 0 = no gain over the coarse input, <0 = worse.
    fgc_rows = []  # (label, pooled value, per-cell map, per-quantile values)
    if show_c:
        # NN on exactly the pooled points where the coarse input exists
        # (cc, cr), so NN and baseline are compared on the same samples
        nc_ = nn_all[np.isfinite(coarse_all)]
        m_gap = args.fgc_min_gap
        sd_r = float(np.std(cr))
        c_bias = coarse_raw["bias"]
        c_vr = coarse_raw["var_ratio"]
        nn_vr_c = float(np.var(nc_) / np.var(cr)) if np.var(cr) > 0 else np.nan
        fgc_rows.append((args.fgc_error.upper(), fgc_scalar, fgc_map, None))
        # bias from the full-field sums (NN and coarse input alike); not
        # defined where the coarse input is (nearly) unbiased
        fgc_rows.append(("Delta mean",
                         (1 - abs(bias_scalar) / abs(c_bias))
                         if abs(c_bias) >= m_gap * sd_r else np.nan,
                         fgc_bias_map, None))
        fgc_rows.append(("Var ratio",
                         (1 - abs(nn_vr_c - 1) / abs(c_vr - 1))
                         if abs(c_vr - 1) >= m_gap else np.nan,
                         fgc_vr_map, None))
        p98_ref = float(np.quantile(cr, 0.98))
        dp_nn = float(np.quantile(nc_, 0.98)) - p98_ref
        dp_c = float(np.quantile(cc, 0.98)) - p98_ref
        fgc_rows.append(("Delta p98",
                         (1 - abs(dp_nn) / abs(dp_c))
                         if abs(dp_c) >= m_gap * sd_r else np.nan, None, None))
        emd_nn = w1_1d(nc_, cr)
        emd_c = w1_1d(cc, cr)
        fgc_rows.append(("EMD", (1 - emd_nn / emd_c) if emd_c > 1e-12 else np.nan,
                         None, None))
        pss_fgc = [(r["pss"] - r["coarse"]["pss"]) / (1 - r["coarse"]["pss"])
                   for r in roc_results
                   if r.get("coarse") is not None
                   and r["coarse"]["pss"] < 1 - 1e-12]
        if pss_fgc:
            fgc_rows.append(("PSS", float(np.mean(pss_fgc)), None, pss_fgc))
        if dry_acc:
            fgc_rows.append(("Dry freq", dry_fgc_s,
                             dry_maps["fraction_gap_closed_dryfreq"], None))
        print("Fraction of gap closed per metric (vs coarse input; NaN = the "
              f"coarse input has no real gap, < {m_gap:g} x std(ref) for "
              f"biases, |var ratio - 1| < {m_gap:g}):")
        for label, pooled, _, _ in fgc_rows:
            print(f"  {label:<12s} {pooled:.4f}")
        if NN_SUFFIX == "output":
            print("  Note: var ratio, p98 and EMD of a mean (output) field are "
                  "low by construction (members averaged); use --nn-suffix "
                  "sample for the distribution metrics.")
    else:
        # No coarse input files: per-metric FGC against the climatology
        # baseline (gap = ref - ref.mean, as for the main FGC). Bias and
        # variance-ratio gaps are zero by construction -> NaN; p98 and EMD
        # are still meaningful.
        base = ref_all - ref_all.mean()
        sd_r = float(np.std(ref_all))
        m_gap = args.fgc_min_gap
        fgc_rows.append((args.fgc_error.upper(), fgc_scalar, fgc_map, None))
        fgc_rows.append(("Delta mean", np.nan, fgc_bias_map, None))
        fgc_rows.append(("Var ratio", np.nan, fgc_vr_map, None))
        p98_ref = float(np.quantile(ref_all, 0.98))
        dp_nn = float(np.quantile(nn_all, 0.98)) - p98_ref
        dp_c = float(np.quantile(base, 0.98)) - p98_ref
        fgc_rows.append(("Delta p98",
                         (1 - abs(dp_nn) / abs(dp_c))
                         if abs(dp_c) >= m_gap * sd_r else np.nan, None, None))
        emd_nn = w1_1d(nn_all, ref_all)
        emd_c = w1_1d(base, ref_all)
        fgc_rows.append(("EMD", (1 - emd_nn / emd_c) if emd_c > 1e-12 else np.nan,
                         None, None))
        print("Fraction of gap closed per metric (vs climatology baseline, "
              "no coarse input files; bias/var-ratio gaps are zero by "
              "construction):")
        for label, pooled, _, _ in fgc_rows:
            print(f"  {label:<12s} {pooled:.4f}")

    if tail_results:
        e_lbl = args.fgc_error.upper()
        print(f"Fraction of gap closed on tail-event days (--fgc-tail, {e_lbl}; "
              "obs = reference in the tail, any = reference, NN or baseline):")
        for spec, cond, tmap, pooled, cnt in tail_results:
            label = f"{e_lbl} {spec['label']}" + (" any" if cond == "any" else "")
            fgc_rows.append((label, pooled, tmap, None))
            n_ev = float(cnt.sum())
            n_cells = int(np.isfinite(tmap.values).sum())
            print(f"  {label:<18s} {pooled:.4f}  ({n_ev:.0f} event cell-days, "
                  f"{n_cells} cells >= {args.fgc_tail_min_days} days)")

    # VALUE-style pooled scalars (on the pooled QQ samples)
    sp_pooled = cell_rank_stats(nn_all, ref_all, pct_qs, rocss_qs, wet_thr,
                                thr_specs=thr_specs)
    sp_pooled = dict(zip(rank_names, sp_pooled))
    spearman_scalar = float(sp_pooled["spearman"])
    ref_mean_scalar = float(sp_pooled["ref_mean"])
    pct_abs_scalar = {q: float(sp_pooled[f"pctdiff_{qlabel(q)}"]) for q in pct_qs}
    pct_scalar = {q: (v / abs(ref_mean_scalar) if abs(ref_mean_scalar) > 1e-12
                      else np.nan) if norm_pct else v
                  for q, v in pct_abs_scalar.items()}
    rocss_scalar = {q: 2 * float(sp_pooled[f"auc_q{int(round(q * 100)):02d}"]) - 1
                    for q in rocss_qs}
    wet_nn_s = wet_ref_s = wet_change_s = wet_rel_s = rocss_wet_s = np.nan
    dry_nn_s = dry_ref_s = dry_change_s = dry_rel_s = np.nan
    if wet_on:
        wet_nn_s = float(sp_pooled["wetfreq_nn"])
        wet_ref_s = float(sp_pooled["wetfreq_ref"])
        wet_change_s = 100 * (wet_nn_s - wet_ref_s)
        wet_rel_s = 100 * (wet_nn_s / wet_ref_s - 1) if wet_ref_s > 0 else np.nan
        rocss_wet_s = 2 * float(sp_pooled["auc_wet"]) - 1
        dry_nn_s, dry_ref_s = 1 - wet_nn_s, 1 - wet_ref_s
        dry_change_s = 100 * (dry_nn_s - dry_ref_s)
        dry_rel_s = 100 * (dry_nn_s / dry_ref_s - 1) if dry_ref_s > 0 else np.nan
    print(f"Spearman correlation (pooled): {spearman_scalar:.4f}")
    for q in pct_qs:
        print(f"Percentile bias {qlabel(q)}: {pct_abs_scalar[q]:.4f}"
              + (f"  (normalised by mean: {pct_scalar[q]:.4f})" if norm_pct else ""))
    for q in rocss_qs:
        print(f"ROCSS (pooled, q={q:.2f}):   {rocss_scalar[q]:.4f}")
    if wet_on:
        print(f"Wet-day frequency NN/ref:     {wet_nn_s:.4f} / {wet_ref_s:.4f}  "
              f"(change {wet_change_s:+.2f} pp, {wet_rel_s:+.1f} %)  "
              f"ROCSS wet = {rocss_wet_s:.4f}")
        print(f"Dry-day frequency NN/ref:     {dry_nn_s:.4f} / {dry_ref_s:.4f}  "
              f"(change {dry_change_s:+.2f} pp, {dry_rel_s:+.1f} %"
              + (f"; coarse input {dry_change_c_s:+.2f} pp, FGC {dry_fgc_s:.4f}"
                 if dry_acc else "") + ")")
    # mean over the grid cells: the pooled samples are raveled (time, lat, lon),
    # so a lag-1 there pairs neighbouring cells, not consecutive days
    bac1_nn_s = float(bac1_nn_map.mean())
    bac1_ref_s = float(bac1_ref_map.mean())
    print(f"Lag-1 autocorrelation NN/ref:  {bac1_nn_s:.4f} / {bac1_ref_s:.4f}  "
          f"(bias {bac1_nn_s - bac1_ref_s:+.4f})")
    thr_scalars = {}
    for lab, val, mode in thr_specs:
        nn_s = float(sp_pooled[f"freq_{lab}_nn"])
        ref_s = float(sp_pooled[f"freq_{lab}_ref"])
        thr_scalars[lab] = (nn_s, ref_s, 100 * (nn_s - ref_s))
        print(f"Threshold-day freq. '{lab}' ({'<' if mode == 'lt' else '>='} "
              f"{val:g} {unit}) NN/ref: {nn_s:.4f} / {ref_s:.4f}  "
              f"(change {100 * (nn_s - ref_s):+.2f} pp)")

    # ---------------- PASS 3: probabilistic scores, dry/wet spells -------
    prob_lines, prob_fgc = prob_and_spell_metrics(
        args, var, years, files, coarse_files, chunks, var_file, var_file_nn,
        keep_mask, out_dir, tag, unit=unit)
    # CRPS, Brier, spell scores join the per-metric FGC table and heatmap
    if prob_fgc and show_c:
        fgc_rows.extend(prob_fgc)
        print("Fraction of gap closed per metric, probabilistic / spell scores:")
        for label, pooled, _, _ in prob_fgc:
            print(f"  {label:<12s} {pooled:.4f}")

    # ---------------- PASS 4: spatial structure ------------------------
    spatial_lines = spatial_metrics(
        args, var, years, files, coarse_files, chunks, var_file, var_file_nn,
        keep_mask, out_dir, tag, unit=unit)

    # ---------------- PASS 2: deseasonalized EV / correlation -----------
    ev_anom_map = corr_anom_map = r2_anom_map = ubrmse_anom_map = None
    anom_rows = []
    coarse_anom_stats = {}
    ubrmse_anom_scalar = np.nan
    ev_anom_scalar = corr_anom_scalar = np.nan
    if deseasonalize:
        print("Building day-of-year climatology from all years ...")
        clim_ref = xr.where(doy_acc["doy_cnt_ref"] > 0,
                            doy_acc["doy_sum_ref"] / doy_acc["doy_cnt_ref"], np.nan)
        clim_nn = xr.where(doy_acc["doy_cnt_nn"] > 0,
                           doy_acc["doy_sum_nn"] / doy_acc["doy_cnt_nn"], np.nan)
        clim_coarse = None
        if doy_acc["doy_sum_coarse"] is not None:
            clim_coarse = xr.where(doy_acc["doy_cnt_coarse"] > 0,
                                   doy_acc["doy_sum_coarse"] / doy_acc["doy_cnt_coarse"],
                                   np.nan)
        doy_acc = None  # free the accumulators

        ev_anom_maps, corr_anom_maps = [], []
        var_ratio_a_maps, fgc_a_maps = [], []
        fgc_num_a_maps, fgc_den_a_maps = [], []
        bias_a_maps, mse_a_maps = [], []
        # pooled scalar moments on anomalies
        # FIX: also accumulate the NN-anomaly moments (s_n, ss_n, c_nr) so
        # that the scalar correlation is corr(NN anomaly, ref anomaly).
        s_e = ss_e = s_r = ss_r = s_n = ss_n = c_nr = 0.0
        s_sae = s_fgc_n = s_fgc_d = 0.0
        n_a = 0
        ca_acc = dict.fromkeys(MOMENT_KEYS + ("n",), 0.0)  # coarse anomalies
        coarse_files_any = any(y in coarse_files for y in years)

        for year in years:
            print(f"--- year {year} (pass 2, deseasonalized) ---")
            nn, ref = load_pair(str(files[year][0]), str(files[year][1]),
                                chunks, var_file, var_file_nn=var_file_nn,
                                keep_mask=keep_mask, rename_nn=args.rename_nn)
            coarse = None
            if year in coarse_files:
                coarse = load_coarse(str(coarse_files[year]), ref, chunks, var_file,
                                     keep_mask=keep_mask, interp=args.coarse_interp)

            doy = ref["time"].dt.dayofyear
            # per-cell climatology indexed back onto the time axis
            ref_anom = ref - clim_ref.sel(dayofyear=doy)
            nn_anom = nn - clim_nn.sel(dayofyear=doy)
            err_a = nn_anom - ref_anom
            coarse_anom = err_c_a = None
            if coarse is not None:
                coarse_anom = coarse - clim_coarse.sel(dayofyear=doy)
                err_c_a = coarse_anom - ref_anom

            ref_var_a = ref_anom.var("time")
            ev_a = xr.where(ref_var_a > 1e-12,
                            1 - err_a.var("time") / ref_var_a, np.nan)

            nn_an = nn_anom - nn_anom.mean("time")
            ref_an = ref_anom - ref_anom.mean("time")
            corr_a = (nn_an * ref_an).mean("time") / (
                nn_an.std("time") * ref_an.std("time")
            )

            # distribution matching on anomalies (gap = MAE of the coarse
            # input anomalies around the ref anomalies; else climatology)
            var_ratio_a = xr.where(ref_var_a > 1e-12,
                                   nn_anom.var("time") / ref_var_a, np.nan)
            gap_a = err_c_a if err_c_a is not None else ref_an
            ok_a = err_a.notnull() & gap_a.notnull()
            fgc_num_a = fgc_err(err_a.where(ok_a), args.fgc_error).sum(
                "time", min_count=1)
            fgc_den_a = fgc_err(gap_a.where(ok_a), args.fgc_error).sum(
                "time", min_count=1)
            fgc_a = xr.where(fgc_den_a > 1e-12, 1 - fgc_num_a / fgc_den_a, np.nan)

            # pooled moments for the scalar EV / correlation
            m = {
                "se": err_a.sum(),
                "sse": (err_a ** 2).sum(),
                "sr": ref_anom.sum(),
                "ssr": (ref_anom ** 2).sum(),
                "sn": nn_anom.sum(),
                "ssn": (nn_anom ** 2).sum(),
                "cnr": (nn_anom * ref_anom).sum(),
                "sae": np.abs(err_a).sum(),
                "cnt": err_a.count(),
                # pooled FGC sums (chosen error, jointly valid samples)
                "fgc_n": fgc_num_a.sum(),
                "fgc_d": fgc_den_a.sum(),
            }
            if err_c_a is not None:
                m["sae_c"] = np.abs(err_c_a).sum()
                c_anom_v = coarse_anom.where(err_a.notnull())
                m.update(moment_sums(c_anom_v, ref_anom, "ca_"))
                if point_stats_on:
                    m.update(moment_sums(c_anom_v, ref_anom, "ptca_",
                                         where=point_mask))
            # deseasonalized point/area pooled moments (same pass)
            if point_stats_on:
                err_a_r = err_a.where(point_mask)
                ref_a_r = ref_anom.where(point_mask)
                nn_a_r = nn_anom.where(point_mask)
                m["pt_se"] = err_a_r.sum()
                m["pt_sse"] = (err_a_r ** 2).sum()
                m["pt_sae"] = np.abs(err_a_r).sum()
                m["pt_sr"] = ref_a_r.sum()
                m["pt_ssr"] = (ref_a_r ** 2).sum()
                m["pt_sn"] = nn_a_r.sum()
                m["pt_ssn"] = (nn_a_r ** 2).sum()
                m["pt_cnr"] = (nn_a_r * ref_a_r).sum()
                m["pt_cnt"] = err_a_r.count()
                m["pt_nn_mean"] = nn_a_r.mean(dim=[p_lat, p_lon])
                m["pt_ref_mean"] = ref_a_r.mean(dim=[p_lat, p_lon])
            stats2 = xr.Dataset({"ev": ev_a, "corr": corr_a,
                                 "var_ratio_a": var_ratio_a, "fgc_a": fgc_a,
                                 "fgc_num_a": fgc_num_a, "fgc_den_a": fgc_den_a,
                                 "bias_a": err_a.mean("time"),
                                 "mse_a": (err_a ** 2).mean("time"),
                                 **m}).compute()

            ev_anom_maps.append(stats2["ev"])
            corr_anom_maps.append(stats2["corr"])
            var_ratio_a_maps.append(stats2["var_ratio_a"])
            fgc_a_maps.append(stats2["fgc_a"])
            fgc_num_a_maps.append(stats2["fgc_num_a"])
            fgc_den_a_maps.append(stats2["fgc_den_a"])
            bias_a_maps.append(stats2["bias_a"])
            mse_a_maps.append(stats2["mse_a"])
            s_e += float(stats2["se"])
            ss_e += float(stats2["sse"])
            s_r += float(stats2["sr"])
            ss_r += float(stats2["ssr"])
            s_n += float(stats2["sn"])
            ss_n += float(stats2["ssn"])
            c_nr += float(stats2["cnr"])
            s_sae += float(stats2["sae"])
            s_fgc_n += float(stats2["fgc_n"])
            s_fgc_d += float(stats2["fgc_d"])
            if "sae_c" in stats2:   # coarse anomalies present this year
                add_moments(ca_acc, stats2, "ca_")
                if point_stats_on:
                    add_moments(pt_c_a, stats2, "ptca_")
            n_a += int(stats2["cnt"])
            if point_stats_on:
                for k, key in (("se", "pt_se"), ("sse", "pt_sse"),
                               ("sae", "pt_sae"), ("sr", "pt_sr"),
                               ("ssr", "pt_ssr"), ("sn", "pt_sn"),
                               ("ssn", "pt_ssn"), ("cnr", "pt_cnr"),
                               ("n", "pt_cnt")):
                    pt_a[k] += float(stats2[key])
                pt_nn_mean_a.append(stats2["pt_nn_mean"])
                pt_ref_mean_a.append(stats2["pt_ref_mean"])

        ev_anom_map = mean_over_years(ev_anom_maps)
        corr_anom_map = mean_over_years(corr_anom_maps)
        r2_anom_map = corr_anom_map ** 2
        var_ratio_anom_map = mean_over_years(var_ratio_a_maps)
        fgc_anom_map = fgc_over_years(fgc_a_maps, fgc_num_a_maps, fgc_den_a_maps)
        ubrmse_anom_map = ubrmse_from_moments(mean_over_years(mse_a_maps),
                                              mean_over_years(bias_a_maps)) * scale

        # scalar EV / correlation from pooled anomaly moments
        var_e = (ss_e - s_e ** 2 / n_a) / (n_a - 1)
        var_r = (ss_r - s_r ** 2 / n_a) / (n_a - 1)
        var_n = (ss_n - s_n ** 2 / n_a) / (n_a - 1)
        cov_nr = (c_nr - s_n * s_r / n_a) / (n_a - 1)
        ev_anom_scalar = 1 - var_e / var_r
        corr_anom_scalar = cov_nr / np.sqrt(var_n * var_r)
        ubrmse_anom_scalar = ubrmse_from_moments(ss_e / n_a, s_e / n_a)

        var_ratio_anom_scalar = float(var_n / var_r) if var_r > 0 else np.nan
        fgc_anom_scalar = float(1 - s_fgc_n / s_fgc_d) if s_fgc_d > 0 else np.nan
        fgc_base_a = fgc_label if coarse_files_any else "climatology baseline"
        fgc_base_a += f", {args.fgc_error.upper()}"
        coarse_anom_stats = pooled_from(ca_acc) if ca_acc["n"] >= 2 else {}
        anom_rows = [
            ("Anomaly explained variance:", ev_anom_scalar, "ev"),
            ("Anomaly correlation:", corr_anom_scalar, "corr"),
            ("Anomaly ubRMSE:", ubrmse_anom_scalar, "ubrmse"),
            ("Anomaly variance ratio:", var_ratio_anom_scalar, "var_ratio"),
            (f"Anomaly fraction gap closed (vs {fgc_base_a}):",
             fgc_anom_scalar, None),
        ]
        for label, val, key in anom_rows:
            print(stat_line(label, val,
                            coarse_anom_stats.get(key) if key else None,
                            bool(coarse_anom_stats)))

    # ---------------- point / area statistics (e.g. Hamburg) ------------
    point_results = point_results_anom = None
    if point_stats_on:
        point_results = pooled_stats(pt["se"], pt["sse"], pt["sae"],
                                     pt["sr"], pt["ssr"], pt["sn"],
                                     pt["ssn"], pt["cnr"], pt["n"])
        if args.point_radius_km > 0:
            print(f"Area '{args.point_name}' ({point_n_cells} cells within "
                  f"{args.point_radius_km} km), raw fields:")
        else:
            print(f"Point '{args.point_name}' (grid cell "
                  f"{point_cell[0]:.4f}, {point_cell[1]:.4f}), raw fields:")
        print(f"  bias={point_results['bias']:.4f}  "
              f"RMSE={point_results['rmse']:.4f}  "
              f"ubRMSE={point_results['ubrmse']:.4f}  "
              f"MAE={point_results['mae']:.4f}")
        print(f"  EV={point_results['ev']:.4f}  "
              f"corr={point_results['corr']:.4f}  "
              f"R2={point_results['r2']:.4f}  "
              f"var_ratio={point_results['var_ratio']:.4f}  "
              f"(n={point_results['n']})")
        if pt_c["n"] >= 2:
            pc = pooled_from(pt_c)
            print(f"  coarse input: bias={pc['bias']:.4f}  RMSE={pc['rmse']:.4f}  "
                  f"ubRMSE={pc['ubrmse']:.4f}  MAE={pc['mae']:.4f}  "
                  f"EV={pc['ev']:.4f}  corr={pc['corr']:.4f}  "
                  f"var_ratio={pc['var_ratio']:.4f}")
        if point_results["n"] < 2:
            print(f"WARNING: '{args.point_name}' area has fewer than 2 "
                  "valid values (masked out?) -> statistics are NaN.")
        if deseasonalize:
            point_results_anom = pooled_stats(pt_a["se"], pt_a["sse"],
                                              pt_a["sae"], pt_a["sr"],
                                              pt_a["ssr"], pt_a["sn"],
                                              pt_a["ssn"], pt_a["cnr"],
                                              pt_a["n"])
            print(f"Area '{args.point_name}', deseasonalized:")
            print(f"  EV={point_results_anom['ev']:.4f}  "
                  f"corr={point_results_anom['corr']:.4f}  "
                  f"R2={point_results_anom['r2']:.4f}  "
                  f"bias={point_results_anom['bias']:.4f}  "
                  f"RMSE={point_results_anom['rmse']:.4f}  "
                  f"ubRMSE={point_results_anom['ubrmse']:.4f}  "
                  f"MAE={point_results_anom['mae']:.4f}  "
                  f"var_ratio={point_results_anom['var_ratio']:.4f}  "
                  f"(n={point_results_anom['n']})")
            if pt_c_a["n"] >= 2:
                pca = pooled_from(pt_c_a)
                print(f"  coarse input: EV={pca['ev']:.4f}  corr={pca['corr']:.4f}  "
                      f"RMSE={pca['rmse']:.4f}  MAE={pca['mae']:.4f}  "
                      f"var_ratio={pca['var_ratio']:.4f}")
    # fraction of gap closed per metric and dry-day frequency at the point,
    # from all its days
    point_lines, point_fgc = [], []
    if point_stats_on:
        ps = {k: np.concatenate(v) for k, v in pt_series.items()}
        tails_pt = [(spec["label"], spec["op"],
                     thr_i.sel(pt_sel).values if isinstance(thr_i, xr.DataArray)
                     else thr_i) for spec, thr_i in zip(tail_specs, tail_thr)]
        point_fgc = point_fgc_rows(
            ps["nn"], ps["ref"], ps["base"], bool(coarse_files), args.fgc_error,
            args.fgc_min_gap, [float(q) for q in args.roc_quantiles.split(",")],
            wet_thr=wet_thr if wet_on else None, tails=tails_pt,
            tail_min_days=args.fgc_tail_min_days)
        if point_fgc:
            point_lines = point_fgc_lines(args.point_name, point_fgc,
                                          {r[0]: r[1] for r in fgc_rows}, fgc_base)
        ok_p = np.isfinite(ps["nn"]) & np.isfinite(ps["ref"])
        if wet_on and ok_p.any():
            f_n, f_r = (float((ps[k][ok_p] < wet_thr).mean()) for k in ("nn", "ref"))
            rel = 100 * (f_n / f_r - 1) if f_r > 0 else np.nan
            point_lines.append(
                f"Dry-day frequency at {args.point_name} (< {wet_thr:g} {unit}), "
                f"NN / ref: {f_n:.4f} / {f_r:.4f}  (change {100 * (f_n - f_r):+.2f} pp, "
                f"{rel:+.1f} %)")
        print("\n".join(point_lines))
        if point_fgc:
            dom = {r[0]: r[1] for r in fgc_rows}
            pt_stem = (f"{tag}_{'area' if args.point_radius_km > 0 else 'point'}_"
                       + args.point_name.lower().replace(" ", "_") + "_fgc")
            pd.DataFrame([{**r, "fgc_domain": dom.get(r["metric"], np.nan)}
                          for r in point_fgc]).to_csv(
                out_dir / f"{pt_stem}.csv", index=False, float_format="%.6g")
    # coarse-baseline point/area stats for the stats file (empty if none)
    point_c = pooled_from(pt_c) if pt_c["n"] >= 2 else {}
    point_c_anom = pooled_from(pt_c_a) if pt_c_a["n"] >= 2 else {}

    # ---------------- skill threshold check (pass/fail criteria) --------
    skill_check, skill_src = [], ""
    if not args.no_skill_check:
        skill_metrics = {
            "bias": bias_scalar, "rmse": rmse_scalar, "ubrmse": ubrmse_scalar,
            "mae": mae_scalar, "ev": ev_scalar,
            "corr": pearson_scalar, "correlation": pearson_scalar,
            "r2": r2_scalar,
            "var_ratio": var_ratio_scalar, "variance_ratio": var_ratio_scalar,
            "fgc": fgc_scalar, "fraction_gap_closed": fgc_scalar,
            "spearman": spearman_scalar,
            **{f"rocss_q{int(round(q * 100)):02d}": rocss_scalar[q]
               for q in rocss_qs},
            "wet_freq_change_rel": wet_rel_s, "rocss_wet": rocss_wet_s,
            "dry_freq_change": dry_change_s, "dry_freq_change_rel": dry_rel_s,
            "fgc_dry_freq": dry_fgc_s,
        }
        if paper:
            skill_metrics["kge"] = paper.get("kge", np.nan)
            skill_metrics["kss"] = paper.get("kss", np.nan)
        rules, skill_src = parse_skill_thresholds(args.skill_thresholds, var)
        skill_check = run_skill_check(skill_metrics, rules)
        n_pass = sum(r["passed"] for r in skill_check)
        print(f"\nSkill threshold check ({skill_src}, variable '{var}', "
              f"{len(skill_check)} rules): {n_pass}/{len(skill_check)} passed"
              + ("  -- ALL PASSED" if skill_check and n_pass == len(skill_check)
                 else ""))
        for r in skill_check:
            status = "PASS" if r["passed"] else "FAIL"
            val = ("NaN" if not np.isfinite(r["value"]) else f"{r['value']:.4f}")
            print(f"  [{status}] {r['rule']:<30s} value={val}"
                  + (f"  ({r['note']})" if r.get("note") else ""))

    # ---------------- save maps + stats ---------------------------------
    maps = {
        "bias": bias_map,
        "mse": mse_map,
        "rmse": rmse_map,
        "ubrmse": ubrmse_map,
        "explained_variance": ev_map,
        "correlation": corr_map,
        "r2": r2_map,
        "variance_ratio": var_ratio_map,
        "fraction_gap_closed": fgc_map,
        "fraction_gap_closed_bias": fgc_bias_map,
        "fraction_gap_closed_varratio": fgc_vr_map,
        **{f"fraction_gap_closed_tail_{sp['key']}" + ("_any" if c == "any" else ""): m
           for sp, c, m, _, _ in tail_results},
        **{f"tail_{sp['key']}_days": n
           for sp, c, _, _, n in tail_results if c == "obs"},
        **{f"error_q{int(q * 100):02d}": q_maps_mean[q] for q in error_quantiles},
        "spearman": spearman_map,
        **({"kge": kge_map} if kge_map is not None else {}),
        **({f"drought_{m}": drought_mean.sel(metric=m, drop=True)
            for m in DROUGHT_METRIC_NAMES} if drought_mean is not None else {}),
        **index_maps,
        "ref_mean": ref_mean_map,
        **{f"pct_bias_{qlabel(q)}": pct_maps[q] for q in pct_qs},
        **{f"pct_bias_abs_{qlabel(q)}": pct_abs_maps[q] for q in pct_qs},
        **{f"rocss_q{int(round(q * 100)):02d}": rocss_maps[q] for q in rocss_qs},
        "bac1_nn": bac1_nn_map,
        "bac1_ref": bac1_ref_map,
        "bac1_bias": bac1_bias_map,
        **{f"freq_{lab}_{s}": thr_maps[lab][i]
           for lab in thr_maps for i, s in enumerate(("nn", "ref", "change"))},
    }
    if wet_on:
        maps.update({
            "wet_freq_nn": wet_nn_map,
            "wet_freq_ref": wet_ref_map,
            "wet_freq_change": wet_change_map,
            "wet_freq_change_rel": wet_rel_map,
            "rocss_wet": rocss_wet_map,
            **dry_maps,
        })
    if deseasonalize:
        maps.update({
            "ev_anomaly": ev_anom_map,
            "corr_anomaly": corr_anom_map,
            "r2_anomaly": r2_anom_map,
            "ubrmse_anomaly": ubrmse_anom_map,
            "variance_ratio_anomaly": var_ratio_anom_map,
            "fraction_gap_closed_anomaly": fgc_anom_map,
        })
    maps_ds = xr.Dataset(maps)
    nc_path = out_dir / f"{tag}_maps.nc"
    maps_ds.to_netcdf(nc_path)
    print(f"Maps written to {nc_path}")

    if paper:
        paper_path = out_dir / f"{tag}_paper_metrics.json"
        with paper_path.open("w") as f:
            json.dump(paper, f, indent=2)
        print(f"Paper metrics written to {paper_path}")

    if skill_check:
        n_pass = sum(r["passed"] for r in skill_check)
        skill_path = out_dir / f"{tag}_skill_check.json"
        with skill_path.open("w") as f:
            json.dump({"variable": str(var), "source": skill_src,
                       "n_rules": len(skill_check), "n_passed": n_pass,
                       "all_passed": n_pass == len(skill_check),
                       "checks": skill_check}, f, indent=2)
        print(f"Skill check written to {skill_path}")

    stats_path = out_dir / f"{tag}_stats.txt"
    with stats_path.open("w") as f:
        f.write(f"Evaluation: {tag}\n")
        f.write(f"variable:       {var_file}\n")
        f.write(f"NN variable:    {var_file_nn}\n")
        f.write(f"reference dir:  {path_original}\n")
        f.write(f"NN dir:         {path_nn}\n")
        f.write(f"output dir:     {out_dir}\n")
        f.write(f"args file:      {args.args_file}\n")
        f.write(f"mask file:      {mask_file}\n")
        f.write(f"FGC baseline:   {fgc_label}\n")
        for y, cf in coarse_files.items():
            f.write(f"  {y}: {cf}\n")
        f.write(f"quantiles:      {args.quantiles}\n")
        f.write(f"map scale:      {args.scale}\n")
        f.write(f"deseasonalized: {deseasonalize}\n\n")
        if show_c:
            f.write(stat_header(show_c) + "\n")
        for label, val, key in raw_rows:
            f.write(stat_line(label, val, coarse_raw.get(key) if key else None,
                              show_c, prec=6) + "\n")
        for label, val, key in anom_rows:
            f.write(stat_line(label, val,
                              coarse_anom_stats.get(key) if key else None,
                              show_c, prec=6) + "\n")
        if skill_check:
            n_pass = sum(r["passed"] for r in skill_check)
            f.write(f"\nSkill threshold check ({skill_src}, variable "
                    f"'{var}'): {n_pass}/{len(skill_check)} passed"
                    + ("  -- ALL PASSED\n" if n_pass == len(skill_check)
                       else "  -- FAILURES PRESENT\n"))
            for r in skill_check:
                val = ("NaN" if not np.isfinite(r["value"])
                       else f"{r['value']:.6f}")
                f.write(f"  [{'PASS' if r['passed'] else 'FAIL'}] "
                        f"{r['rule']:<30s} value={val}"
                        + (f"  ({r['note']})" if r.get("note") else "") + "\n")
        f.write(f"  {args.fgc_error.upper()} NN / baseline (pooled):  "
                f"{e_nn_s:.6f} / {e_gap_s:.6f}\n")
        f.write(f"  per-cell FGC aggregation over years: {args.fgc_aggregate}\n")
        if roc_results:
            f.write("\nROC/AUC/ROCSS/PSS (exceedance of reference quantiles):\n")
            for r in roc_results:
                line = (f"  q={r['q']:.2f} threshold={r['threshold']:.6f}: "
                        f"AUC={r['auc']:.6f}  ROCSS={r['rocss']:.6f}  "
                        f"PSS={r['pss']:.6f}")
                if r.get("coarse") is not None:
                    line += (f"   | coarse input: AUC={r['coarse']['auc']:.6f}  "
                             f"ROCSS={r['coarse']['rocss']:.6f}  PSS={r['coarse']['pss']:.6f}")
                f.write(line + "\n")
        if fgc_rows:
            f.write("\nFraction of gap closed per metric (vs coarse input; "
                    "1 = gap fully closed, 0 = no gain, <0 = worse; nan = no "
                    f"real gap, --fgc-min-gap {args.fgc_min_gap:g}; per-cell maps: "
                    f"{args.fgc_aggregate}):\n")
            if NN_SUFFIX == "output":
                f.write("  (evaluated field: output = mean; var ratio, p98 and "
                        "EMD favour --nn-suffix sample)\n")
            for label, pooled, cmap_, extra in fgc_rows:
                if extra is not None:
                    over = {"PSS": "ROC quantiles", "Brier": "thresholds",
                            "Spell PSS": "dry and wet spells"}.get(label, "components")
                    f.write(f"  {label:<12s} {pooled:.6f}  "
                            f"(mean+-std over {over}: "
                            f"{float(np.mean(extra)):.6f} +- "
                            f"{float(np.std(extra)):.6f})\n")
                elif cmap_ is not None:
                    vals = cmap_.values.ravel()
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        f.write(f"  {label:<12s} {pooled:.6f}  "
                                f"(mean+-std over grid cells: "
                                f"{float(vals.mean()):.6f} +- "
                                f"{float(vals.std()):.6f})\n")
                    else:
                        f.write(f"  {label:<12s} {pooled:.6f}\n")
                else:
                    f.write(f"  {label:<12s} {pooled:.6f}\n")
        if index_maps:
            f.write("\nAnnual ETCCDI-style indices (mean over grid cells, "
                    "NN | ref | bias NN-ref):\n")
            for label in idx_labels:
                nn_v = float(index_maps[f"idx_{label}_nn"].mean())
                ref_v = float(index_maps[f"idx_{label}_ref"].mean())
                b_v = float(index_maps[f"idx_{label}_bias"].mean())
                f.write(f"  {label:<8s} {nn_v:.6g} | {ref_v:.6g} | {b_v:.6g}\n")
            f.write(f"  interannual_var_ratio: "
                    f"{float(index_maps['interannual_var_ratio'].mean()):.6f}\n")
        if paper:
            f.write("\nWang & Tian (2024, doi:10.1007/s00382-024-07406-9) "
                    "paper metrics (pooled over all years/cells):\n")
            for k, v in paper.items():
                if k == "percentile_bins":
                    f.write("  percentile bins (RMSE / KGE / KSS):\n")
                    for b, mv in v.items():
                        f.write(f"    {b:<10s} RMSE={mv['rmse']:.6f} "
                                f"KGE={mv['kge']:.6f} KSS={mv['kss']:.6f} "
                                f"(n={mv['n']})\n")
                else:
                    f.write(f"  {k}: {v}\n")
        f.write("\nVALUE-style metrics (pooled samples | mean of grid cells):\n")
        f.write(f"  Spearman correlation:        {spearman_scalar:.6f} | "
                f"{float(spearman_map.mean()):.6f}\n")
        f.write(f"  Pearson correlation:         {pearson_scalar:.6f} | "
                f"{float(corr_map.mean()):.6f}\n")
        f.write(f"  percentile-bias normalisation: {args.pct_bias_norm}\n")
        for q in pct_qs:
            f.write(f"  Percentile bias {qlabel(q):<6}"
                    f"{'(rel.)' if norm_pct else f'[{unit}]'}: "
                    f"{pct_scalar[q]:.6f} | {float(pct_maps[q].mean()):.6f}"
                    f"   (abs. {pct_abs_scalar[q]:.6f} | "
                    f"{float(pct_abs_maps[q].mean()):.6f})\n")
        for q in rocss_qs:
            f.write(f"  ROCSS q={q:.2f}:               {rocss_scalar[q]:.6f} | "
                    f"{float(rocss_maps[q].mean()):.6f}\n")
        if wet_on:
            f.write(f"  wet-day threshold:           {wet_thr:g} {unit}\n")
            f.write(f"  Wet-day freq. NN:            {wet_nn_s:.6f} | "
                    f"{float(wet_nn_map.mean()):.6f}\n")
            f.write(f"  Wet-day freq. ref:           {wet_ref_s:.6f} | "
                    f"{float(wet_ref_map.mean()):.6f}\n")
            f.write(f"  Wet-day freq. change (pp):   {wet_change_s:.6f} | "
                    f"{float(wet_change_map.mean()):.6f}\n")
            f.write(f"  Wet-day freq. change (%):    {wet_rel_s:.6f} | "
                    f"{float(wet_rel_map.mean()):.6f}\n")
            f.write(f"  ROCSS wet days:              {rocss_wet_s:.6f} | "
                    f"{float(rocss_wet_map.mean()):.6f}\n")
            for lab, val, key in (
                    ("Dry-day freq. NN:", dry_nn_s, "dry_freq_nn"),
                    ("Dry-day freq. ref:", dry_ref_s, "dry_freq_ref"),
                    ("Dry-day freq. change (pp):", dry_change_s, "dry_freq_change"),
                    ("Dry-day freq. change (%):", dry_rel_s, "dry_freq_change_rel"),
                    ("Dry-day chg coarse (pp):", dry_change_c_s, "dry_freq_change_coarse"),
                    ("Dry-day freq. FGC:", dry_fgc_s, "fraction_gap_closed_dryfreq")):
                if key in dry_maps:
                    f.write(f"  {lab:<29s}{val:.6f} | "
                            f"{float(dry_maps[key].mean()):.6f}\n")
        f.write(f"  Lag-1 autocorr. NN (BAC1):   {bac1_nn_s:.6f} | "
                f"{float(bac1_nn_map.mean()):.6f}\n")
        f.write(f"  Lag-1 autocorr. ref:         {bac1_ref_s:.6f} | "
                f"{float(bac1_ref_map.mean()):.6f}\n")
        f.write(f"  BAC1 bias (NN - ref):        {bac1_nn_s - bac1_ref_s:.6f} | "
                f"{float(bac1_bias_map.mean()):.6f}\n")
        for lab, val, mode in thr_specs:
            nn_s, ref_s, chg_s = thr_scalars[lab]
            nn_m, ref_m, chg_m = thr_maps[lab][:3]
            f.write(f"  thr-day freq '{lab}' ({'<' if mode == 'lt' else '>='} "
                    f"{val:g} {unit}) NN: {nn_s:.6f} | {float(nn_m.mean()):.6f}\n")
            f.write(f"  thr-day freq '{lab}' ref:    {ref_s:.6f} | "
                    f"{float(ref_m.mean()):.6f}\n")
            f.write(f"  thr-day freq '{lab}' chg pp: {chg_s:.6f} | "
                    f"{float(chg_m.mean()):.6f}\n")
        if seasonal:
            f.write("\nSeasonal statistics (pooled over all years and grid cells), NN"
                    + (" | coarse RMSE/MAE and FGC (MAE)" if any("coarse" in seasonal[s] for s in SEASON_NAMES) else "") + ":\n")
            f.write(f"  {'season':<6s}{'n':>9s}{'bias':>9s}{'RMSE':>9s}{'MAE':>9s}"
                    f"{'EV':>8s}{'corr':>8s}{'var_r':>8s}"
                    + (f"{'cRMSE':>9s}{'cMAE':>9s}{'FGC':>8s}" if any("coarse" in seasonal[s] for s in SEASON_NAMES) else "") + "\n")
            for sname in SEASON_NAMES:
                e = seasonal[sname]
                nn_s = e["nn"]
                line = (f"  {sname:<6s}{nn_s['n']:>9d}{nn_s['bias']:>9.6f}"
                        f"{nn_s['rmse']:>9.6f}{nn_s['mae']:>9.6f}{nn_s['ev']:>8.4f}"
                        f"{nn_s['corr']:>8.4f}{nn_s['var_ratio']:>8.4f}")
                if "coarse" in e:
                    line += (f"{e['coarse']['rmse']:>9.6f}{e['coarse']['mae']:>9.6f}"
                             f"{e.get('fgc', np.nan):>8.4f}")
                f.write(line + "\n")
        f.write("\n" + yearly_title + "\n")
        f.write("\n".join(yearly_table_lines(year_rows, prec=6)) + "\n")
        f.write(f"(numbers also in {tag}_yearly.csv)\n")
        f.write(f"Valid space-time points:        {n_total}\n")
        if point_stats_on:
            if args.point_radius_km > 0:
                f.write(f"\nArea statistics ({args.point_name}, "
                        f"{point_n_cells} cells within "
                        f"{args.point_radius_km} km of "
                        f"{args.point_lat}/{args.point_lon}), raw fields:\n")
            else:
                f.write(f"\nPoint statistics ({args.point_name}, requested "
                        f"{args.point_lat}/{args.point_lon}, grid cell "
                        f"{point_cell[0]:.4f}/{point_cell[1]:.4f}), "
                        f"raw fields:\n")
            pc_show = bool(point_c)
            if pc_show:
                f.write(stat_header(pc_show) + "\n")
            for label, key in (("  Area bias (pred - reference):", "bias"),
                               ("  Area RMSE:", "rmse"),
                               ("  Area ubRMSE:", "ubrmse"),
                               ("  Area MAE:", "mae"),
                               ("  Area explained variance:", "ev"),
                               ("  Area correlation:", "corr"),
                               ("  Area R2 (squared corr.):", "r2"),
                               ("  Area variance ratio:", "var_ratio")):
                f.write(stat_line(label, point_results[key], point_c.get(key),
                                  pc_show, prec=6) + "\n")
            f.write(f"  Area valid space-time points:{point_results['n']:d}\n")
            if deseasonalize:
                f.write(f"Area statistics ({args.point_name}), deseasonalized:\n")
                pca_show = bool(point_c_anom)
                for label, key in (("  Area anomaly bias:", "bias"),
                                   ("  Area anomaly RMSE:", "rmse"),
                                   ("  Area anomaly ubRMSE:", "ubrmse"),
                                   ("  Area anomaly MAE:", "mae"),
                                   ("  Area anomaly EV:", "ev"),
                                   ("  Area anomaly correlation:", "corr"),
                                   ("  Area anomaly R2:", "r2"),
                                   ("  Area anomaly variance ratio:", "var_ratio")):
                    f.write(stat_line(label, point_results_anom[key],
                                      point_c_anom.get(key), pca_show,
                                      prec=6) + "\n")
        if point_lines:
            f.write("\n" + "\n".join(point_lines) + "\n")
        if prob_lines:
            f.write("\n" + "\n".join(prob_lines) + "\n")
        if spatial_lines:
            f.write("\n" + "\n".join(spatial_lines) + "\n")
    print(f"Stats written to {stats_path}")

    # ---------------- figures ------------------------------------------
    ylab = f"{years[0]}-{years[-1]}"
    # metadata line shown in the title of EVERY figure:
    # variable, unit, time span and config name
    meta_line = (f"{var} ({var_file})" + (f" [{unit}]" if unit else "")
                 + f", {ylab}, config: {config_name or 'manual mode'}"
                 + f", FGC ref: {fgc_base}")

    def with_meta(title):
        return f"{title}\n{meta_line}"

    def fig_note(fig, text):
        """Short 'what this figure says' footer on every plot."""
        fig.text(0.99, 0.005, text, ha="right", va="bottom", fontsize=7.5,
                 style="italic", color="0.35")

    def save_value_distribution(nn_values, ref_values, path, title,
                                baseline_values=None):
        fig = value_distribution_figure(
            nn_values, ref_values, var_file,
            args.dist_log or var_file in ("tp", "tp_startday"), with_meta(title),
            baseline_values)
        if fig is None:
            return
        fig_note(fig, METRIC_DESCRIPTIONS["value_distribution"])
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def draw_map(ax, da, cmap, vmin, vmax, unit_label):
        """Map of `da` with a colour bar of --cbar-levels discrete levels
        (0/1 = continuous)."""
        levels = int(getattr(args, "cbar_levels", 0) or 0)
        if levels > 1:
            vals = da.values.ravel()
            vals = vals[np.isfinite(vals)]
            if not vals.size:           # all-NaN map (metric undefined)
                vals = np.array([0.0, 1.0])
            lo = float(vmin) if vmin is not None else float(vals.min())
            hi = float(vmax) if vmax is not None else float(vals.max())
            if not (np.isfinite(lo) and np.isfinite(hi)):
                lo, hi = 0.0, 1.0
            if lo == hi:
                pad = abs(lo) * 0.05 or 0.5
                lo, hi = lo - pad, hi + pad
            cmap_obj, norm, bounds = discrete_cmap_norm(cmap, lo, hi,
                                                        levels, vals)
            da.plot(ax=ax, cmap=cmap_obj, norm=norm,
                    cbar_kwargs={"label": unit_label, "ticks": bounds})
        else:
            da.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
                    cbar_kwargs={"label": unit_label})
        # crop the panel to the valid (non-NaN, i.e. not steady-masked) cells
        # so the region of interest fills the map, and stretch the y axis by
        # 1/cos(mean latitude) so mid-latitude domains are not squeezed
        if args.map_zoom == "valid" and da.notnull().any():
            lat_name, lon_name = detect_spatial_names(da)
            lat_vals = da[lat_name].values
            lon_vals = da[lon_name].values
            lat_any = da.notnull().any(dim=lon_name).values
            lon_any = da.notnull().any(dim=lat_name).values
            if lat_any.any() and lon_any.any():
                lat_sel = lat_vals[lat_any]
                lon_sel = lon_vals[lon_any]
                pad_lat = 0.02 * max(float(lat_sel.max() - lat_sel.min()), 0.5)
                pad_lon = 0.02 * max(float(lon_sel.max() - lon_sel.min()), 0.5)
                ax.set_xlim(float(lon_sel.min()) - pad_lon,
                            float(lon_sel.max()) + pad_lon)
                ax.set_ylim(float(lat_sel.min()) - pad_lat,
                            float(lat_sel.max()) + pad_lat)
                mean_lat = float(np.mean(lat_sel))
                if args.map_aspect == "auto":
                    ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
                elif args.map_aspect != "equal":
                    ax.set_aspect(float(args.map_aspect))

    def map_and_hist(da, cmap, vmin, vmax, xlabel, unit_label, fname, title,
                     mean_line=True, extra_vlines=(), hist_title=None,
                     hist_range=None, zero_line=0.0):
        # size the map panel to the map's own aspect (after the 1/cos(lat)
        # y-stretch set in draw_map): a fixed 2:1 panel leaves large blank
        # margins beside a tall mid-latitude map
        fig_h, hist_w, map_w = 5.0, 3.4, 6.0
        if args.map_zoom == "valid" and da.notnull().any():
            lat_name, lon_name = detect_spatial_names(da)
            lat_any = da.notnull().any(dim=lon_name).values
            lon_any = da.notnull().any(dim=lat_name).values
            if lat_any.any() and lon_any.any():
                lat_sel = da[lat_name].values[lat_any]
                lon_sel = da[lon_name].values[lon_any]
                if args.map_aspect == "auto":
                    asp = 1.0 / np.cos(np.radians(float(np.mean(lat_sel))))
                elif args.map_aspect == "equal":
                    asp = 1.0
                else:
                    asp = float(args.map_aspect)
                dlat = max(float(lat_sel.max() - lat_sel.min()), 0.5) * 1.04
                dlon = max(float(lon_sel.max() - lon_sel.min()), 0.5) * 1.04
                map_w = max(3.0, (dlat * asp / dlon) * (fig_h - 1.3))
        fig, (ax_map, ax_hist) = plt.subplots(
            1, 2, figsize=(map_w + hist_w, fig_h),
            gridspec_kw={"width_ratios": [map_w, hist_w]}
        )
        draw_map(ax_map, da, cmap, vmin, vmax, unit_label)
        ax_map.set_title(with_meta(title))
        vals = da.values.ravel()
        vals = vals[np.isfinite(vals)]
        if len(vals):
            ax_hist.hist(vals, bins=51, color="C0", alpha=0.8,
                         range=hist_range)
            if mean_line:
                if zero_line is not None:
                    ax_hist.axvline(zero_line, color="k", lw=1)
                ax_hist.axvline(vals.mean(), color="C3", ls="--",
                                label=f"mean = {vals.mean():.4f}\n"
                                      f"median = {np.median(vals):.4f}")
            for x, kw in extra_vlines:
                ax_hist.axvline(x, **kw)
        ax_hist.set_yscale("log")
        ax_hist.set_xlabel(xlabel)
        ax_hist.set_ylabel("Number of grid cells")
        if hist_title:
            ax_hist.set_title(hist_title)
        if ax_hist.get_legend_handles_labels()[1]:
            ax_hist.legend(frameon=False)
        plt.tight_layout()
        fig_note(fig, metric_note(fname))
        fig.savefig(out_dir / f"{tag}_{fname}.png", dpi=150)
        plt.close(fig)

    # --- MSE, bias, RMSE -------------------------------------------------
    map_and_hist(mse_map, "viridis", None, None, "MSE", "MSE", "mse",
                 f"Mean MSE per grid cell, {ylab}",
                 mean_line=False, hist_title="Distribution of per-cell MSE")

    vmax = float(np.nanmax(np.abs(bias_map.values)))
    map_and_hist(bias_map, "RdBu_r", -vmax, vmax,
                 "Bias (NN - reference)", "Bias (NN - reference)",
                 "bias", f"Mean bias, {ylab}")

    rmse_vals = rmse_map.values.ravel()
    rmse_vals = rmse_vals[np.isfinite(rmse_vals)]
    global_rmse = float(np.sqrt(np.mean(rmse_vals ** 2)))
    map_and_hist(rmse_map, "viridis", None, None, "RMSE", "RMSE", "rmse",
                 f"RMSE per grid cell, {ylab}", mean_line=False,
                 extra_vlines=[(global_rmse, {"color": "C3", "ls": "--", "lw": 1,
                                             "label": f"global RMSE = {global_rmse:.4f}"})],
                 hist_title="Distribution of per-cell RMSE")

    ub_vals = ubrmse_map.values.ravel()
    ub_vals = ub_vals[np.isfinite(ub_vals)]
    global_ubrmse = float(np.sqrt(np.mean(ub_vals ** 2))) if ub_vals.size else np.nan
    map_and_hist(ubrmse_map, "viridis", None, None, "ubRMSE", "ubRMSE",
                 "ubrmse", f"Unbiased RMSE per grid cell, {ylab}",
                 mean_line=False,
                 extra_vlines=[(global_ubrmse, {"color": "C3", "ls": "--", "lw": 1,
                                               "label": f"RMS of cell ubRMSE = {global_ubrmse:.4f}"})],
                 hist_title="Distribution of per-cell ubRMSE")

    # --- error quantiles --------------------------------------------------
    vmax_q = max(float(np.nanmax(np.abs(m.values))) for m in q_maps_mean.values())
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, q in enumerate(error_quantiles):
        vals = q_maps_mean[q].values.ravel()
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=51, range=(-vmax_q, vmax_q),
                histtype="step", lw=1.5, color=f"C{i}", label=f"q={q:.2f}")
    ax.axvline(0, color="k", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Error quantile value (NN - reference)")
    ax.set_ylabel("Number of grid cells")
    ax.set_title(with_meta(f"Per-cell error quantiles, {ylab}"))
    ax.legend(frameon=False)
    plt.tight_layout()
    fig_note(fig, METRIC_DESCRIPTIONS["error_quantiles_hist"])
    fig.savefig(out_dir / f"{tag}_error_quantiles_hist.png", dpi=150)
    plt.close(fig)

    for q in error_quantiles:
        qlab = f"q{int(q * 100):02d} of error (NN - reference)"
        map_and_hist(q_maps_mean[q], "RdBu_r", -vmax_q, vmax_q, qlab, qlab,
                     f"q{int(q * 100):02d}",
                     f"Error quantile q={q:.2f} per grid cell, {ylab}",
                     hist_title=f"Distribution of per-cell error quantile (q={q:.2f})",
                     hist_range=(-vmax_q, vmax_q))

    # --- correlations: Pearson, R2, Spearman -------------------------------
    map_and_hist(corr_map, "RdBu_r", -1, 1, "Pearson correlation",
                 "Pearson correlation", "correlation",
                 f"Pearson correlation per grid cell, {ylab}", zero_line=None)
    map_and_hist(r2_map, "viridis", 0, 1, "R2 (squared Pearson correlation)",
                 "R2", "r2", f"R2 per grid cell, {ylab}", zero_line=None)
    map_and_hist(spearman_map, "RdBu_r", -1, 1, "Spearman correlation",
                 "Spearman correlation", "spearman",
                 f"Spearman rank correlation per grid cell, {ylab}",
                 zero_line=None)
    if kge_map is not None:
        map_and_hist(kge_map, "RdBu_r", -1, 1, "KGE (1 = perfect)",
                     "KGE", "kge",
                     f"KGE per grid cell, {ylab} (Wang & Tian 2024)",
                     zero_line=None)
    if drought_mean is not None:
        for m in DROUGHT_METRIC_NAMES:
            dm = drought_mean.sel(metric=m, drop=True)
            map_and_hist(dm, "viridis", None, None, m, m, f"drought_{m}",
                         f"Drought {m} per grid cell, {ylab} "
                         f"(Wang & Tian 2024)", mean_line=False,
                         hist_title=f"Distribution of per-cell {m}")
    for label in idx_labels:
        for suffix, cmap, vm in (("bias", "RdBu_r", None), ("relbias", "BrBG", None),
                                 ("nn", "viridis", None), ("ref", "viridis", None)):
            m = index_maps[f"idx_{label}_{suffix}"]
            if suffix in ("bias", "relbias"):
                vv = float(np.nanmax(np.abs(m.values))) if np.isfinite(m.values).any() else 1.0
                vv = vv if vv > 0 else 1.0
                map_and_hist(m, cmap, -vv, vv, f"idx {label} {suffix}",
                             f"{label} {suffix}", f"idx_{label}_{suffix}",
                             f"Annual index {label} {suffix} per grid cell, {ylab}",
                             mean_line=False)
            else:
                map_and_hist(m, cmap, None, None, f"idx {label} {suffix}",
                             f"{label} {suffix}", f"idx_{label}_{suffix}",
                             f"Annual index {label} ({suffix}) per grid cell, {ylab}",
                             mean_line=False)
    if "interannual_var_ratio" in index_maps:
        m = index_maps["interannual_var_ratio"]
        dev = float(np.nanpercentile(np.abs(m.values - 1), 95)) if np.isfinite(m.values).any() else 0.5
        dev = dev if dev > 0 else 0.5
        map_and_hist(m, "RdBu_r", 1 - dev, 1 + dev, "Interannual var. ratio",
                     "var(annual means) NN / ref", "interannual_var_ratio",
                     f"Interannual variability ratio per grid cell, {ylab}",
                     zero_line=None)

    # --- percentile biases ----------------------------------------------------
    pct_unit = "relative to ref. mean" if norm_pct else (unit or "variable units")
    for q in pct_qs:
        m = pct_maps[q]
        vm = float(np.nanpercentile(np.abs(m.values), 99)) if np.isfinite(m.values).any() else 1.0
        vm = vm if vm > 0 else 1.0
        lab = f"{qlabel(q).upper()} bias (NN - ref) [{pct_unit}]"
        map_and_hist(m, "RdBu_r", -vm, vm, lab, lab, f"pct_bias_{qlabel(q)}",
                     f"{qlabel(q).upper()} percentile bias"
                     + (" / reference mean" if norm_pct else "") + f", {ylab}")

    # --- per-cell ROCSS ---------------------------------------------------------
    for q in rocss_qs:
        map_and_hist(rocss_maps[q], "RdBu_r", -1, 1, "ROCSS", "ROCSS",
                     f"rocss_q{int(round(q * 100)):02d}",
                     f"ROCSS for ref > per-cell P{q * 100:g}, {ylab}")

    # --- rain frequency -----------------------------------------------------------
    if wet_on:
        vm = float(np.nanmax(np.abs(wet_change_map.values))) or 1.0
        map_and_hist(wet_change_map, "BrBG", -vm, vm,
                     "Wet-day frequency change NN - ref [pp]",
                     "Wet-day frequency change [percentage points]",
                     "wet_freq_change",
                     f"Wet-day (\u2265 {wet_thr:g} {unit}) frequency change, {ylab}")
        vm = float(np.nanpercentile(np.abs(wet_rel_map.values), 99)) \
            if np.isfinite(wet_rel_map.values).any() else 1.0
        map_and_hist(wet_rel_map, "BrBG", -vm, vm,
                     "Relative wet-day frequency change [%]",
                     "Wet-day frequency change [%]", "wet_freq_change_rel",
                     f"Relative wet-day frequency change (NN/ref - 1), {ylab}")
        map_and_hist(rocss_wet_map, "RdBu_r", -1, 1, "ROCSS (wet days)",
                     "ROCSS (wet days)", "rocss_wet",
                     f"ROCSS for wet-day occurrence, {ylab}")

    # --- dry-day frequency change (NN, coarse input) and its FGC ----------
    if wet_on:
        shown = [k for k in ("dry_freq_change", "dry_freq_change_coarse") if k in dry_maps]
        vals = np.concatenate([np.abs(dry_maps[k].values).ravel() for k in shown])
        vm = float(np.nanmax(vals)) if np.isfinite(vals).any() else 1.0
        vm = vm or 1.0                      # same scale for NN and coarse input
        for k in shown:
            who = "coarse input" if k.endswith("coarse") else "NN"
            map_and_hist(dry_maps[k], "BrBG_r", -vm, vm,
                         f"Dry-day frequency change {who} - ref [pp]",
                         "Dry-day frequency change [percentage points]", k,
                         f"Dry-day (< {wet_thr:g} {unit}) frequency change, {who}, {ylab}")
        rel = dry_maps["dry_freq_change_rel"]
        vm = (float(np.nanpercentile(np.abs(rel.values), 99))
              if np.isfinite(rel.values).any() else 1.0) or 1.0
        map_and_hist(rel, "BrBG_r", -vm, vm, "Relative dry-day frequency change [%]",
                     "Dry-day frequency change [%]", "dry_freq_change_rel",
                     f"Relative dry-day frequency change (NN/ref - 1), {ylab}")
        if "fraction_gap_closed_dryfreq" in dry_maps:
            map_and_hist(dry_maps["fraction_gap_closed_dryfreq"], "RdBu_r", -1, 1,
                         "Fraction of gap closed (dry-day frequency)",
                         "Fraction of gap closed", "fraction_gap_closed_dryfreq",
                         f"Fraction of gap closed, dry-day frequency, {ylab}")

    # --- explained variance (raw) -----------------------------------------
    map_and_hist(ev_map, "RdBu_r", -1, 1,
                 "Explained variance", "Explained variance",
                 "explained_variance",
                 f"Explained variance per grid cell, {ylab}")

    # --- deseasonalized EV / correlation -----------------------------------
    if deseasonalize:
        map_and_hist(ev_anom_map, "RdBu_r", -1, 1,
                     "Explained variance (anomalies)",
                     "Explained variance (deseasonalized)",
                     "ev_anomaly",
                     f"Explained variance of deseasonalized data, {ylab}")
        map_and_hist(corr_anom_map, "RdBu_r", -1, 1,
                     "Correlation (anomalies)",
                     "Correlation (deseasonalized)",
                     "corr_anomaly",
                     f"Correlation of deseasonalized data, {ylab}")
        map_and_hist(ubrmse_anom_map, "viridis", None, None,
                     "ubRMSE (anomalies)", "ubRMSE (deseasonalized)",
                     "ubrmse_anomaly",
                     f"Unbiased RMSE of deseasonalized data, {ylab}",
                     mean_line=False,
                     hist_title="Distribution of per-cell ubRMSE (anomalies)")

    # --- distribution matching: variance ratio & fraction of gap closed ---
    vr_vals = var_ratio_map.values.ravel()
    vr_vals = vr_vals[np.isfinite(vr_vals)]
    dev = float(np.max(np.abs(vr_vals - 1))) if vr_vals.size else 1.0
    dev = min(max(dev, 0.5), 2.0)  # symmetric colour range around 1
    map_and_hist(var_ratio_map, "RdBu_r", 1 - dev, 1 + dev,
                 "Variance ratio (NN/ref)", "Variance ratio (NN/ref)",
                 "variance_ratio",
                 f"Variance ratio per grid cell, {ylab}")
    map_and_hist(fgc_map, "RdBu_r", -1, 1,
                 "Fraction of gap closed", "Fraction of gap closed",
                 "fraction_gap_closed",
                 f"Fraction of gap closed per grid cell, {ylab}")
    for spec, cond, tmap, pooled, _ in tail_results:
        map_and_hist(tmap, "RdBu_r", -1, 1,
                     "Fraction of gap closed", "Fraction of gap closed",
                     f"fraction_gap_closed_tail_{spec['key']}"
                     + ("_any" if cond == "any" else ""),
                     f"FGC on tail days, {spec['label']} ({cond}), "
                     f"pooled {pooled:.3f}")
    if deseasonalize:
        map_and_hist(var_ratio_anom_map, "RdBu_r", 1 - dev, 1 + dev,
                     "Variance ratio (anomalies)", "Variance ratio (NN/ref, deseasonalized)",
                     "variance_ratio_anomaly",
                     f"Variance ratio of deseasonalized data, {ylab}")
        map_and_hist(fgc_anom_map, "RdBu_r", -1, 1,
                     "Fraction of gap closed (anomalies)",
                     "Fraction of gap closed (deseasonalized)",
                     "fraction_gap_closed_anomaly",
                     f"Fraction of gap closed of deseasonalized data, {ylab}")

    # --- fraction of gap closed per metric: variable x metric heatmap ------
    # One row per variable (this run), one column per metric; each cell shows
    # the FGC with the spread (std) across grid cells for the per-cell metrics
    # and across ROC quantiles for PSS. Ensemble members are already averaged
    # in the NN output by evaluate.py.
    if fgc_rows:
        labels = [r[0] for r in fgc_rows]
        means, stds = [], []
        for _, pooled, cmap_, extra in fgc_rows:
            if extra is not None:
                means.append(float(np.mean(extra)))
                stds.append(float(np.std(extra)))
            elif cmap_ is not None:
                vals = cmap_.values.ravel()
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    means.append(float(vals.mean()))
                    stds.append(float(vals.std()))
                else:
                    means.append(np.nan)
                    stds.append(np.nan)
            else:
                means.append(pooled)
                stds.append(np.nan)
        mat = np.array(means, dtype="float64")[None, :]
        fig, ax = plt.subplots(figsize=(max(7, 1.7 * len(labels)), 2.8))
        levels = int(getattr(args, "cbar_levels", 0) or 0)
        if levels > 1:
            cmap_obj, norm, _ = discrete_cmap_norm("RdBu_r", -1, 1, levels, mat)
            im = ax.imshow(mat, cmap=cmap_obj, norm=norm, aspect="auto")
        else:
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticks([0])
        ax.set_yticklabels([var])
        for j, (m, s) in enumerate(zip(means, stds)):
            txt = f"{m:.3f}" if not np.isfinite(s) else f"{m:.3f}\n±{s:.3f}"
            ax.text(j, 0, txt, ha="center", va="center", fontsize=9)
        ax.set_title(with_meta(f"Fraction of gap closed per metric, {ylab}\n"
                               "(cell = mean ± std; 1 = gap fully closed, "
                               "0 = no gain over coarse input, <0 = worse)"))
        fig.colorbar(im, ax=ax, label="Fraction of gap closed")
        plt.tight_layout()
        fig_note(fig, METRIC_DESCRIPTIONS["fgc_metrics"])
        fig.savefig(out_dir / f"{tag}_fgc_metrics.png", dpi=150)
        plt.close(fig)

    # --- seasonal statistics: bars per season, JJA highlighted -------------
    if seasonal:
        # all available metrics of the seasonal NN stats (every pooled_stats
        # key except the sample count), plus FGC (MAE) with the coarse input
        labels = {"bias": "Bias", "rmse": "RMSE", "ubrmse": "ubRMSE", "mae": "MAE",
                  "ev": "Explained variance", "corr": "Correlation", "r2": "R\u00b2",
                  "var_ratio": "Variance ratio"}
        metrics = [(k, labels.get(k, k)) for k in seasonal[SEASON_NAMES[0]]["nn"]
                   if k != "n"]
        if any("fgc" in seasonal[s] for s in SEASON_NAMES):
            metrics.append(("fgc", "FGC (MAE)"))
        ncols = min(len(metrics), 5)
        nrows = int(np.ceil(len(metrics) / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
        for ax, (key, label) in zip(axes.ravel(), metrics):
            vals = [seasonal[s]["nn"].get(key, np.nan) if key != "fgc"
                    else seasonal[s].get("fgc", np.nan) for s in SEASON_NAMES]
            colors = ["C3" if s == "JJA" else "C0" for s in SEASON_NAMES]
            ax.bar(SEASON_NAMES, vals, color=colors)
            if key == "fgc":
                ax.axhline(0, color="k", lw=0.8)
                ax.axhline(1, color="gray", lw=0.8, ls=":")
            elif key == "var_ratio":
                ax.axhline(1, color="gray", lw=0.8, ls=":")
            else:
                ax.axhline(0, color="k", lw=0.8)
            ax.set_ylabel(label)
            ax.set_title(label, fontsize=10)
        for ax in axes.ravel()[len(metrics):]:
            ax.axis("off")
        fig.suptitle(with_meta(f"Seasonal statistics (JJA = summer, red), {ylab}"))
        plt.tight_layout()
        fig_note(fig, METRIC_DESCRIPTIONS["seasonal"])
        fig.savefig(out_dir / f"{tag}_seasonal.png", dpi=150)
        plt.close(fig)

    # --- ROC curves for exceedance events (AUC / PSS) ----------------------
    if roc_results:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="no skill")
        for i, r in enumerate(roc_results):
            ax.plot(r["fpr"], r["tpr"], lw=1.5, color=f"C{i}",
                    label=f"q={r['q']:.2f}: AUC={r['auc']:.3f}, "
                          f"ROCSS={r['rocss']:.3f}, PSS={r['pss']:.3f}")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(with_meta("ROC curves for exceedance events"))
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        plt.tight_layout()
        fig_note(fig, METRIC_DESCRIPTIONS["roc"])
        fig.savefig(out_dir / f"{tag}_roc.png", dpi=150)
        plt.close(fig)

    # --- pooled QQ plot -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 6))
    nn_sorted = np.sort(nn_all)
    ref_sorted = np.sort(ref_all)
    n_pts = min(20000, len(nn_sorted))
    idx = np.unique(np.linspace(0, len(nn_sorted) - 1, n_pts).astype(int))
    lims = [min(ref_sorted.min(), nn_sorted.min()), max(ref_sorted.max(), nn_sorted.max())]
    ax.plot(lims, lims, "k--", lw=1, label="1:1")
    ax.plot(ref_sorted[idx], nn_sorted[idx], ".", ms=2, color="C0", alpha=0.5)
    ax.set_xlabel("Reference quantiles")
    ax.set_ylabel("NN quantiles")
    ax.set_title(with_meta(f"Pooled QQ plot, {ylab}"))
    ax.legend(frameon=False)
    plt.tight_layout()
    fig_note(fig, METRIC_DESCRIPTIONS["qq"])
    fig.savefig(out_dir / f"{tag}_qq.png", dpi=150)
    plt.close(fig)

    # --- distribution of values: NN vs reference --------------------------
    # Same pooled, stride-sub-sampled samples as the QQ plot (memory-safe
    # for many years). Left: normalized histograms overlaid; right: the
    # empirical CDFs, which make tail differences easy to see.
    save_value_distribution(nn_all, ref_all,
                            out_dir / f"{tag}_value_distribution.png", ylab,
                            coarse_all if show_c else None)

    # --- point / area time series (e.g. Hamburg and surroundings) ---------
    if point_stats_on:
        nn_pt_all = xr.concat(pt_nn_mean, dim="time")
        ref_pt_all = xr.concat(pt_ref_mean, dim="time")
        # cftime time axes (e.g. noleap) crash matplotlib -> convert first
        time_pt = plot_time(nn_pt_all["time"])
        pname = args.point_name.lower().replace(" ", "_")
        if args.point_radius_km > 0:
            kind = "area"
            area_lbl = (f"{point_n_cells} cells within "
                        f"{args.point_radius_km} km, area mean")
        else:
            kind = "point"
            area_lbl = f"grid cell {point_cell[0]:.2f}, {point_cell[1]:.2f}"
        dist_lbl = (f"{point_n_cells} cells within {args.point_radius_km} km"
                    if args.point_radius_km > 0 else area_lbl)
        save_value_distribution(
            ps["nn"], ps["ref"],
            out_dir / f"{tag}_{kind}_{pname}_value_distribution.png",
            f"{args.point_name} ({dist_lbl}), {ylab}",
            ps["base"] if coarse_files else None)
        fig, (ax_ts, ax_err) = plt.subplots(2, 1, figsize=(13, 7),
                                            sharex=True)
        ax_ts.plot(time_pt, ref_pt_all, color="C1", lw=0.8, alpha=0.6,
                   label="Reference")
        ax_ts.plot(time_pt, nn_pt_all, color="C0", lw=0.8, alpha=0.6,
                   label="NN")
        ax_ts.set_ylabel(var_file)
        ax_ts.set_title(with_meta(f"{args.point_name} ({area_lbl}), {ylab}"))
        ax_ts.legend(frameon=False)
        err_pt = nn_pt_all - ref_pt_all
        ax_err.plot(time_pt, err_pt, color="C3", lw=0.8, alpha=0.7)
        ax_err.axhline(0, color="k", lw=1)
        ax_err.set_ylabel("Error (NN - reference, area mean)")
        ax_err.set_xlabel("time")
        plt.tight_layout()
        fig_note(fig, METRIC_DESCRIPTIONS["timeseries"])
        fig.savefig(out_dir / f"{tag}_{kind}_{pname}_timeseries.png",
                    dpi=150)
        plt.close(fig)

    # --- fraction of gap closed per metric: point vs domain ----------------
    pt_rows = [r for r in point_fgc if np.isfinite(r["fgc"])]
    if pt_rows:
        dom = {r[0]: r[1] for r in fgc_rows}
        ypos = np.arange(len(pt_rows))[::-1]
        fig, ax = plt.subplots(figsize=(8, 1.8 + 0.42 * len(pt_rows)))
        ax.barh(ypos, [max(r["fgc"], -1.0) for r in pt_rows], height=0.6,
                color="C0", label=args.point_name)
        dv = np.array([dom.get(r["metric"], np.nan) for r in pt_rows], dtype=float)
        ax.plot(np.clip(dv, -1, None), ypos, "D", color="k", ms=5, ls="",
                label="domain (pooled)")
        for r, yy in zip(pt_rows, ypos):
            ax.text(1.03, yy, f"{r['fgc']:.2f}", va="center", fontsize=8)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlim(-1.02, 1.15)
        ax.set_yticks(ypos)
        ax.set_yticklabels([r["metric"] for r in pt_rows])
        ax.set_xlabel("Fraction of gap closed (values below -1 drawn at -1)")
        ax.set_title(with_meta(f"Fraction of gap closed at {args.point_name}"),
                     fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="upper center",
                  bbox_to_anchor=(0.5, -0.55 / (0.42 * len(pt_rows) + 0.6)), ncol=2)
        plt.tight_layout(rect=(0, 0.03, 1, 1))
        fig_note(fig, "1 = gap fully closed, 0 = no gain over the baseline, <0 = worse.")
        fig.savefig(out_dir / f"{pt_stem}.png", dpi=150)
        plt.close(fig)

    # --- VALUE-style summary: boxes over grid cells -------------------------
    # one panel per metric group; box = 25-75 %, whiskers = 5-95 % of the grid
    # cells, black bar = median, red diamond = value from the pooled samples;
    # dashed black line = the observational reference (perfect score).
    unit_s = unit or "variable units"
    if scale != 1:
        unit_s += f" \u00d7 {scale:g}"
    panels = [("Bias", f"[{unit_s}]", 0.0,
               [("bias", bias_map, bias_scalar * scale)])]
    panels.append(("Percentile biases",
                   "[unitless, / ref. mean]" if norm_pct else f"[{unit or 'variable units'}]",
                   0.0, [(qlabel(q).upper(), pct_maps[q], pct_scalar[q])
                         for q in pct_qs]))
    panels.append(("Correlation", "[unitless]", 1.0,
                   [("Pearson", corr_map, pearson_scalar),
                    ("R\u00b2", r2_map, r2_scalar),
                    ("Spearman", spearman_map, spearman_scalar)]))
    roc_entries = [(f"P{q * 100:g}", rocss_maps[q], rocss_scalar[q])
                   for q in rocss_qs]
    if wet_on:
        roc_entries.append(("wet", rocss_wet_map, rocss_wet_s))
    if roc_entries:
        panels.append(("ROCSS", "[unitless]", 1.0, roc_entries))
    if wet_on:
        panels.append(("Rain-frequency change", "[percentage points]", 0.0,
                       [("wet days", wet_change_map, wet_change_s),
                        ("dry days", dry_maps["dry_freq_change"], dry_change_s)]))
    panels.append(("Lag-1 autocorr. (BAC1)", "[unitless]", 1.0,
                   [("NN", bac1_nn_map, bac1_nn_s),
                    ("ref", bac1_ref_map, bac1_ref_s),
                    ("bias", bac1_bias_map, bac1_nn_s - bac1_ref_s)]))
    if thr_specs:
        panels.append(("Threshold-day freq.", "[percentage points, NN-ref]", 0.0,
                       [(lab, thr_maps[lab][2], thr_scalars[lab][2])
                        for lab in thr_maps]))
    panels = [pn for pn in panels if pn[3]]

    summary_rows = []
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(2.2 + 1.3 * sum(len(pn[3]) for pn in panels)
                                      + 1.0 * len(panels), 4.8),
                             squeeze=False)
    for ax, (ptitle, punit, ref_val, entries) in zip(axes[0], panels):
        data, labels, pooled = [], [], []
        for lab, m, pv in entries:
            v = m.values.ravel()
            v = v[np.isfinite(v)]
            data.append(v if v.size else np.array([np.nan]))
            labels.append(lab)
            pooled.append(pv)
            pc = (np.percentile(v, [5, 25, 50, 75, 95]) if v.size
                  else [np.nan] * 5)
            summary_rows.append({
                "metric": f"{ptitle}: {lab}", "unit": punit.strip("[]"),
                "reference": ref_val, "pooled": pv,
                "cell_mean": float(v.mean()) if v.size else np.nan,
                "cell_p05": pc[0], "cell_p25": pc[1], "cell_median": pc[2],
                "cell_p75": pc[3], "cell_p95": pc[4], "n_cells": int(v.size)})
        pos = np.arange(1, len(data) + 1)
        ax.boxplot(data, positions=pos, widths=0.6, whis=(5, 95),
                   showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#c6dbef", "edgecolor": "#4a4a4a"},
                   medianprops={"color": "k", "lw": 1.5},
                   whiskerprops={"color": "#4a4a4a"},
                   capprops={"color": "#4a4a4a"})
        ax.plot(pos, pooled, "D", color="C3", ms=5, zorder=3)
        ax.axhline(ref_val, color="k", ls="--", lw=1.2, zorder=1)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, rotation=30 if len(labels) > 2 else 0)
        ax.set_title(ptitle, fontsize=10)
        ax.set_ylabel(punit)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="k", ls="--", lw=1.2,
                      label="observational reference"),
               Line2D([], [], color="C3", marker="D", ls="", ms=5,
                      label="pooled samples"),
               Line2D([], [], color="k", lw=1.5,
                      label="median of grid cells (box 25-75 %, whiskers 5-95 %)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8)
    fig.suptitle(with_meta("Evaluation summary over grid cells"), fontsize=10)
    plt.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig_note(fig, METRIC_DESCRIPTIONS["value_summary"])
    fig.savefig(out_dir / f"{tag}_value_summary.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(summary_rows).to_csv(out_dir / f"{tag}_value_summary.csv",
                                      index=False, float_format="%.6g")

    # ---- collect all written figures into one PDF -------------------------
    # several figures per landscape page when they fit (shelf packing:
    # images keep their aspect ratio, new shelf when the width runs out,
    # new page when the height runs out)
    pngs = sorted(out_dir.glob(f"{tag}_*.png")) if str(args.figures_pdf) == "1" else []
    if pngs:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf_path = out_dir / f"{tag}_figures.pdf"
        PW, PH = 11.0, 8.5          # landscape letter
        M = 0.25                    # page margin (inches)
        TITLE_H = 0.3               # page title strip
        GAP = 0.15                  # gap between shelf images
        with PdfPages(pdf_path) as pdf:
            fig = None
            shelf_top = 0.0
            x = 0.0
            shelf_h = 0.0
            n_pages = 0

            def new_page():
                nonlocal fig, shelf_top, x, shelf_h, n_pages
                if fig is not None:
                    pdf.savefig(fig)
                    plt.close(fig)
                fig = plt.figure(figsize=(PW, PH))
                fig.suptitle(f"{tag} - evaluation figures "
                             f"(page {n_pages + 1})", fontsize=10)
                n_pages += 1
                shelf_top = PH - M - TITLE_H
                x = M
                shelf_h = 0.0

            for png in pngs:
                img = plt.imread(png)
                ih, iw = img.shape[:2]
                if fig is None:
                    new_page()
                # place on the current shelf, starting a new shelf (or page)
                # when the image does not fit; an image always fits a fresh
                # shelf because it is scaled to the available box
                for _ in range(4):
                    avail_w = PW - M - x
                    avail_h = shelf_top - M
                    if avail_h <= 0:
                        new_page()
                        continue
                    if avail_w <= 0 and x > M + 1e-9:
                        shelf_top -= shelf_h + GAP
                        x = M
                        shelf_h = 0.0
                        if shelf_top - M < 0.5:
                            new_page()
                        continue
                    s = min(avail_w / iw, avail_h / ih)
                    if s <= 0:
                        new_page()
                        continue
                    dw, dh = min(iw * s, avail_w), min(ih * s, avail_h)
                    break
                ax = fig.add_axes([x / PW, (shelf_top - dh) / PH, dw / PW, dh / PH])
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(png.name, fontsize=7)
                x += dw + GAP
                shelf_h = max(shelf_h, dh)
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)
        print(f"All figures written. Combined PDF: {pdf_path} "
              f"({len(pngs)} figures, {n_pages} pages)")

    # ---- optionally derive VPD from the temperature/dewpoint files and
    # evaluate it as an additional variable, then draw combined figures -----
    if str(args.derive_vpd) in ("1", "auto"):
        try:
            vpd_nn_dir, vpd_ref_dir = derive_vpd(var, files, out_dir, args)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            if str(args.derive_vpd) == "1":
                raise SystemExit(f"--derive-vpd: {exc}")
            print(f"--derive-vpd auto: skipped ({exc})")
        else:
            vpd_baseline_dir = (derive_era5_vpd_baseline(var, files, out_dir, args)
                                if args.fgc_baseline == "era5" else None)
            vpd_eval_dir = out_dir / "vpd"
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--path-original", str(vpd_ref_dir),
                   "--path-nn", str(vpd_nn_dir),
                   "--var", "vpd", "--var-file", "vpd",
                   "--file-pattern-nn", "vpd_{year}.nc",
                   "--file-pattern-ref", "vpd_{year}.nc",
                   "--year-min", str(years[0]), "--year-max", str(years[-1]),
                   "--output-dir", str(vpd_eval_dir)]
            baseline = (str(vpd_baseline_dir / "vpd_{year}.nc")
                        if vpd_baseline_dir is not None else "climatology")
            cmd += ["--fgc-baseline", baseline]
            # the RESOLVED mask of the main variable: in config mode it comes
            # from the args file, which the VPD run does not see
            if mask_file:
                cmd += ["--mask-file", str(mask_file),
                        "--mask-value", str(args.mask_value),
                        "--mask-mode", args.mask_mode]
                if args.mask_var:
                    cmd += ["--mask-var", args.mask_var]
            for flag in ("seasonal", "deseasonalize", "no_point_stats",
                         "no_skill_check"):
                if getattr(args, flag):
                    cmd.append("--" + flag.replace("_", "-"))
            for flag in ("nn_suffix", "cbar_levels", "roc_quantiles",
                         "pct_bias_quantiles", "pct_bias_norm",
                         "rocss_quantiles", "fgc_error", "fgc_aggregate",
                         "fgc_min_gap", "paper_metrics", "paper_percentiles",
                         "annual_indices", "figures_pdf", "skill_thresholds",
                         "map_zoom", "map_aspect", "quantiles", "scale",
                         "wet_threshold", "point_name", "point_lat",
                         "point_lon", "point_radius_km"):
                val = getattr(args, flag)
                if val is not None and val != "":
                    cmd += ["--" + flag.replace("_", "-"), str(val)]
            # 'auto' resolves to ge:0.9 for the vpd evaluation, 'off' disables
            cmd += ["--fgc-tail", args.fgc_tail_vpd or "off",
                    "--fgc-tail-min-days", str(args.fgc_tail_min_days)]
            print("Evaluating derived VPD:\n  " + " ".join(cmd))
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                msg = f"derived-VPD evaluation failed (exit {rc})"
                if str(args.derive_vpd) == "1":
                    raise SystemExit(msg)
                print(f"WARNING: {msg}")
            else:
                combined_metric_figures(out_dir, var, tag,
                                        vpd_eval_dir, years, args,
                                        fgc_base=fgc_base)


def run_climate_mode(argv) -> None:
    """--climate-mode: unpaired (distribution) evaluation, e.g. for MPI-GE runs,
    whose days do not correspond to the observed days. Delegates to
    4b_climate_evaluation.py with the remaining options (see its --help)."""
    path = Path(__file__).with_name("4b_climate_evaluation.py")
    spec = importlib.util.spec_from_file_location("climate_evaluation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(argv)


if __name__ == "__main__":
    if "--climate-mode" in sys.argv[1:]:
        run_climate_mode([x for x in sys.argv[1:] if x != "--climate-mode"])
    else:
        main()