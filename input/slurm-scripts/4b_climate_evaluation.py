"""Climate (unpaired) evaluation of downscaled fields, e.g. MPI-GE runs.

A free-running climate model (MPI-GE) has its own weather: its 1 March 1990 is
not the observed 1 March 1990. Every day-by-day score of the 4a script
(error, correlation, fraction of gap closed, CRPS, Brier, AUC, spell hit
rates, point time-series correlation) is therefore meaningless for it. This
script compares DISTRIBUTIONS over the same period instead (the historical run
as "pseudo-observations", as in Quesada-Chacon et al. 2023, Earth's Future,
Sect. 3.3), per season (ANN, DJF, MAM, JJA, SON) and per ensemble member.

Per-cell metrics (VALUE codes in brackets; all valid for unpaired series):
  all variables
    mean [M], standard deviation of the daily values [SD; bias as ratio RSD],
    quantiles --quantiles [P02, P98, ...], skewness [Skew], two-sample
    Kolmogorov-Smirnov statistic against the reference [KSS], quantile
    distance (mean |q_X - q_ref| over 49 levels, a Wasserstein-1 estimate),
    lag-1 autocorrelation [AC1] (pairs of consecutive days inside the season),
    interannual standard deviation of the seasonal means;
    ANN only: amplitude (max - min) and phase (day of the year of the maximum)
    of the 31-day smoothed mean annual cycle [AC amplitude / phase].
  precipitation (--precip, auto for tp/pr/tp_startday)
    wet-day frequency [R01], wet-day intensity [SDII], mean seasonal maximum
    [Rx1day], relative annual-cycle amplitude (amplitude / mean) [RAAC];
    ANN: dry/wet spells >= --spell-days (spells per year, days per year, mean
    annual longest) and the MEDIAN of the annual longest dry/wet spell
    [DryAMS / WetAMS].
  temperature-like variables (--temp-metrics, auto for t2m/tas/tmax/tmin/dewpoint)
    frequency of days below / above --temperature-thresholds [FB0, FA20, FA25]
    and the median annual longest cold (< reference P10 of the cell) / warm
    (> reference P90) spell [ColdAMS / WarmAMS] (ANN).
The KSS uses 199 quantile levels per cell and season (resolution ~0.005).

Each metric is given for the reference (HYRAS, CERRA, ...), the NN (mean, std,
min and max over members) and, optionally, the coarse input (e.g. the MPI 2 deg
field interpolated to the target grid), with a "gap closed" value
1 - |NN - ref| / |coarse - ref| (NaN where the coarse input is within
--fgc-min-gap x |ref| of the reference -- x the reference's daily standard
deviation for metrics in the variable's unit with an additive bias, e.g.
mean and quantiles of temperature; for KSS / quantile distance
1 - NN / coarse).

Figures (as in the paper's Figs. 5, A1 and 6):
  <tag>_climate_pdfs.png     PDFs of the daily values pooled over the cells,
                             per season (precipitation: wet days only, log axes)
  <tag>_climate_doy.png      day-of-year mean / P05 / P95 over the cells and
                             years (precipitation: wet days, sqrt axis); NN as
                             member range + member mean
  <tag>_climate_maps.png     maps (ANN): reference value, member-mean NN bias,
                             coarse bias, for the main VALUE metrics
  <tag>_climate_summary.png  seasonal area means (reference / NN members /
                             coarse)
  <tag>_value_metrics.pdf    (--value-pdf 1, default) definitions, the full
                             table of all metrics x seasons, and all figures

As in the 4a evaluation, where the comparison is valid without paired days
(climate_extras.py):
  <tag>_point_<name>.png         Hamburg (--point-*): monthly mean, wet days, Q-Q
  <tag>_climate_qq.png           quantiles P1 to P99.95 of all cells
  <tag>_climate_bias_boxes.png   bias of the metrics over the grid cells
  <tag>_climate_spatial.png      precipitation: daily wet area, block means
  <tag>_climate_gap_closed.png   gap closed per metric and season (--coarse)
As in CORDEX-ML-Bench:
  <tag>_climate_lhd_ralsd.png    histogram and spatial spectrum with the distances
                                 LHD (1 mm bins with > 10 values in both) and RALSD
                                 [dB]. The spectra are averaged over all days before
                                 they are compared, because the days are not paired;
                                 cells outside the mask are 0 in all data sets.
  <tag>_climate_bias.csv         relative bias [%] of the area means and RMSE of the
                                 climatology maps (e.g. SDII, Rx1day, P99)
The Hamburg and spatial tables are in <tag>_climate_stats.txt and the PDF.

The NN time axis: if its years match the {year} of the file name it is used;
otherwise the days are taken as 1 Jan .. 31 Dec of that year (365 days =
29 Feb dropped). Nothing is aligned day by day.

Other outputs (--out-dir): <tag>_climate_stats.txt, <tag>_climate_members.csv
(pooled value per member, metric, season), <tag>_climate_maps.nc
(member-mean maps of NN, reference, coarse).

Also reachable as `4a_analysis_script.py --climate-mode <these options>`.

Example (MPI-GE historical members against HYRAS, 1991-2014):
    python 4b_climate_evaluation.py --var tp --precip \\
        --nn "/work/.../mpige/r{member}/cerra_dm_tp_ger_{year}_crai_sample.nc" \\
        --members 1-30 --var-file-nn tp \\
        --ref "/work/.../hyras_01deg/tp/hyras_dm_tp_{year}_ger_01deg.nc" --var-file-ref tp \\
        --coarse "/work/.../mpige/r{member}/pr_{year}_2deg.nc" --var-file-coarse pr \\
        --years 1991-2014 --mask-file /work/.../mask/cerra_dm_tp_ger_steady_mask_01deg.nc \\
        --out-dir /work/.../analysis_climate --tag tp_mpige_hyras
Use the stochastic NN output (*_sample.nc) for the distributional metrics: the
mean of the predictive distribution is too narrow by construction.
"""
import argparse
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate_extras import SEASONS, Extras  # noqa: E402

# xarray repeats this for every file
warnings.filterwarnings("ignore", message=".*use_cftime.*")

QDIST_LEVELS = np.linspace(0.01, 0.99, 49)
KS_LEVELS = np.linspace(0.0025, 0.9975, 199)
TEMP_CELSIUS_UNITS = {"degc", "°c", "c", "celsius", "deg_c", "degree_celsius",
                      "degrees_celsius"}
TEMP_NAMES = ("t2", "tas", "tmax", "tmin", "temp", "2t", "dew", "td")
# metrics compared with the reference as a distance (reference value 0)
DISTANCE_METRICS = ("quantile_distance", "kss", "lhd", "ralsd")

# VALUE code, definition, unit, bias type ("diff" or "ratio") per metric key;
# keys not listed (quantiles) are filled in by metric_info()
METRIC_INFO = {
    "mean": ("M", "mean of the daily values", "var", "diff"),
    "std": ("SD(RSD)", "standard deviation of the daily values (bias: ratio)", "var", "ratio"),
    "skewness": ("Skew", "skewness of the daily values", "-", "diff"),
    "kss": ("KSS", "two-sample Kolmogorov-Smirnov statistic vs the reference", "-", "dist"),
    "quantile_distance": ("(W1)", "mean |q_X - q_ref| over 49 quantile levels", "var", "dist"),
    "lhd": ("LHD", "log. histogram distance, all days and cells pooled (heavy tail)", "dB", "dist"),
    "ralsd": ("RALSD", "log distance of the period-mean radial power spectra", "dB", "dist"),
    "ac1": ("AC1", "lag-1 autocorrelation of the daily values", "-", "diff"),
    "interannual_std": ("IAV", "std over the years of the seasonal means (bias: ratio)", "var", "ratio"),
    "ac_amplitude": ("AC ampl.", "max - min of the 31-day smoothed mean annual cycle (ANN)", "var", "ratio"),
    "ac_phase": ("AC phase", "day of the year of the annual-cycle maximum (ANN)", "doy", "diff"),
    "ac_rel_amplitude": ("RAAC", "annual-cycle amplitude / mean (precipitation, ANN)", "-", "diff"),
    "wet_day_freq": ("R01", "share of days >= wet threshold", "-", "ratio"),
    "wet_day_intensity": ("SDII", "mean of the wet-day values", "var", "ratio"),
    "rx1day": ("Rx1day", "mean over the years of the seasonal maximum", "var", "ratio"),
    "dry_spells_per_year": ("-", "dry spells >= spell-days per year (ANN)", "1/yr", "diff"),
    "dry_spell_days_per_year": ("-", "days per year in dry spells >= spell-days (ANN)", "d/yr", "diff"),
    "dry_annual_longest_spell": ("-", "mean annual longest dry spell (ANN)", "d", "diff"),
    "dry_annual_longest_spell_median": ("DryAMS", "median annual longest dry spell (ANN)", "d", "diff"),
    "wet_spells_per_year": ("-", "wet spells >= spell-days per year (ANN)", "1/yr", "diff"),
    "wet_spell_days_per_year": ("-", "days per year in wet spells >= spell-days (ANN)", "d/yr", "diff"),
    "wet_annual_longest_spell": ("-", "mean annual longest wet spell (ANN)", "d", "diff"),
    "wet_annual_longest_spell_median": ("WetAMS", "median annual longest wet spell (ANN)", "d", "diff"),
    "cold_annual_longest_spell_median": ("ColdAMS", "median annual longest spell < ref P10 of the cell (ANN)", "d", "diff"),
    "warm_annual_longest_spell_median": ("WarmAMS", "median annual longest spell > ref P90 of the cell (ANN)", "d", "diff"),
}
FREQ_DEFS = {}  # filled by temperature_setup()
NOT_UNPAIRED = ("RMSE, MAE, Pearson / Spearman correlation, ROCSS, explained variance and every\n"
                "other day-by-day score need the reference's own days and are left out "
                "(they are in 4a_analysis_script.py for paired runs).")


def metric_info(key):
    if key in METRIC_INFO:
        return METRIC_INFO[key]
    if key.startswith("q"):
        q = float(key[1:])
        lab = f"P{int(q):02d}" if q.is_integer() else f"P{q:g}"
        return (lab, f"{q:g} % quantile of the daily values", "var", "diff")
    if key.startswith("freq_"):
        return (key[5:].upper(), FREQ_DEFS.get(key, "share of days beyond a threshold"),
                "-", "diff")
    return ("-", key, "", "diff")


# ---------------------------------------------------------------- helpers
def parse_years(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def day_axis(times, year, n):
    """Dates of n daily steps of `year`: the file's own time axis if it is
    decodable and lies in that year, else 1 Jan ... (29 Feb dropped if n=365)."""
    try:
        t = pd.DatetimeIndex(pd.to_datetime([str(v)[:10] for v in times]))
        if len(t) == n and (t.year == year).all():
            return t
    except Exception:
        pass
    full = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    if n == len(full):
        return full
    no29 = full[~((full.month == 2) & (full.day == 29))]
    if n == len(no29):
        return no29
    raise ValueError(f"{n} time steps cannot be mapped onto the days of {year}")


def noleap_doy(dates):
    """Day of the year 1..365 with 29 Feb mapped to 0 (dropped by callers)."""
    doy = dates.dayofyear.values.copy()
    leap = dates.is_leap_year
    feb29 = (dates.month == 2) & (dates.day == 29)
    after = leap & (dates.month > 2)
    doy[after] -= 1
    doy[feb29] = 0
    return doy


def spell_runs(state, value):
    """Runs of `value` along time in state (T, N): cell, start, end (excl.)."""
    m = state == value
    pad = np.zeros((1, m.shape[1]), dtype=bool)
    d = np.diff(np.concatenate([pad, m, pad]).astype(np.int8), axis=0).T
    n_s, t_s = np.nonzero(d == 1)
    _, t_e = np.nonzero(d == -1)
    return n_s, t_s, t_e


def spell_summary(state, value, min_len, year_idx, n_years):
    """Per cell: long spells per year, days per year in them, mean and median
    annual longest spell (state: 1 wet, 0 dry, -1 missing; missing ends a
    spell). Years without any spell count as 0 days."""
    T, N = state.shape
    n, s, e = spell_runs(state, value)
    length = e - s
    long_ = length >= min_len
    events = np.bincount(n[long_], minlength=N) / n_years
    days = np.bincount(n[long_], weights=length[long_], minlength=N) / n_years
    annmax = np.zeros((n_years, N))
    np.maximum.at(annmax, (year_idx[e - 1], n), length)
    none = ~(state >= 0).any(0)
    out = {"spells_per_year": events, "spell_days_per_year": days,
           "annual_longest_spell": annmax.mean(0),
           "annual_longest_spell_median": np.median(annmax, axis=0)}
    for v in out.values():
        v[none] = np.nan
    return out


def ks_from_quantiles(qa, qb):
    """Two-sample KS statistic per cell from quantile functions on the same
    levels: qa, qb (L, N) sorted along axis 0. Each sample's CDF is the step
    function of its quantiles; ties (e.g. dry days) are handled by evaluating
    only at the last of equal values."""
    L, N = qa.shape
    if N == 0:
        return np.zeros(0)
    v = np.concatenate([qa, qb], axis=0)                     # (2L, N)
    lab = np.concatenate([np.ones((L, N)), -np.ones((L, N))], axis=0)
    bad = ~np.isfinite(v).all(0)
    v = np.where(np.isfinite(v), v, 0.0)
    order = np.argsort(v, axis=0, kind="stable")
    vs = np.take_along_axis(v, order, axis=0)
    diff = np.cumsum(np.take_along_axis(lab, order, axis=0), axis=0) / L
    last = np.ones_like(vs, dtype=bool)
    last[:-1] = vs[1:] != vs[:-1]
    ks = np.where(last, np.abs(diff), 0.0).max(axis=0)
    ks[bad] = np.nan
    return ks


def lag1_autocorr(x, ok_pairs, chunk=2048):
    """Lag-1 autocorrelation per cell over the pairs (t, t+1) in ok_pairs
    (in blocks of cells to keep the memory use low)."""
    if x.shape[1] > chunk:
        return np.concatenate([lag1_autocorr(x[:, i:i + chunk], ok_pairs, chunk)
                               for i in range(0, x.shape[1], chunk)])
    a, b = x[:-1][ok_pairs].astype("float64"), x[1:][ok_pairs].astype("float64")
    valid = np.isfinite(a) & np.isfinite(b)
    n = valid.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.where(valid, a, 0).sum(0) / n
        mb = np.where(valid, b, 0).sum(0) / n
        da = np.where(valid, a - ma, 0)
        db = np.where(valid, b - mb, 0)
        r = (da * db).sum(0) / np.sqrt((da ** 2).sum(0) * (db ** 2).sum(0))
    return np.where(n >= 3, r, np.nan)


def annual_cycle(x, dates, window=31):
    """(365, N) mean annual cycle smoothed with a circular running mean."""
    doy = noleap_doy(dates)
    N = x.shape[1]
    s = np.zeros((365, N))
    c = np.zeros((365, N))
    ok = np.isfinite(x)
    for k in range(1, 366):
        sel = doy == k
        if sel.any():
            s[k - 1] = np.where(ok[sel], x[sel], 0).sum(0)
            c[k - 1] = ok[sel].sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        clim = s / c
    h = window // 2
    ext = np.concatenate([clim[-h:], clim, clim[:h]], axis=0)
    cs = np.concatenate([np.zeros((1, N)), np.cumsum(ext, axis=0)], axis=0)
    return (cs[window:] - cs[:-window]) / window


def fast_nanquantile(x, q, chunk=4096):
    """np.nanquantile(x, q, axis=0). nanquantile loops over the cells in Python;
    cells without missing days are computed together (same result, much faster)."""
    q = np.asarray(q, dtype="float64")
    out = np.full(q.shape + (x.shape[1],), np.nan, dtype="float64")
    for i in range(0, x.shape[1], chunk):
        part = x[:, i:i + chunk]
        ok = np.isfinite(part).all(0) if part.shape[0] else np.zeros(part.shape[1], bool)
        res = np.full(q.shape + (part.shape[1],), np.nan, dtype="float64")
        if ok.any():
            # sorted along contiguous memory, linear interpolation as np.quantile
            v = np.sort(np.ascontiguousarray(part[:, ok].T), axis=1)
            pos = q * (v.shape[1] - 1)
            lo = np.floor(pos).astype(int)
            hi = np.minimum(lo + 1, v.shape[1] - 1)
            res[..., ok] = (v[:, lo] * (1 - (pos - lo)) + v[:, hi] * (pos - lo)).T
        if (~ok).any():
            res[..., ~ok] = np.nanquantile(part[:, ~ok], q, axis=0)
        out[..., i:i + chunk] = res
    return out


def season_metrics(x, dates, years, quantiles, precip, wet_thr, ref=None,
                   temp=None):
    """x (T, N) daily values of the valid cells. Returns {season: {metric:
    per-cell array}}. Keys starting with '_' are helper arrays: the reference
    keeps them (quantile functions, P10/P90) for the KSS, the quantile
    distance and the cold/warm spells of the other data sets, which drop them.
    temp: None or dict(thresholds=[(label, op, value)]) for temperature metrics."""
    res = {}
    months = dates.month.values
    yrs_all = dates.year.values
    consecutive = np.diff(dates.values).astype("timedelta64[D]").astype(int) == 1
    for sname, mons in SEASONS.items():
        sel = np.isin(months, mons)
        xs = x[sel]
        m = {}
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m["mean"] = np.nanmean(xs, axis=0)
            m["std"] = np.nanstd(xs, axis=0)
            m3 = np.zeros(xs.shape[1])
            for i in range(0, xs.shape[1], 2048):
                d = xs[:, i:i + 2048] - m["mean"][i:i + 2048]
                m3[i:i + 2048] = np.nanmean(d.astype("float64") ** 3, axis=0)
            m["skewness"] = m3 / m["std"] ** 3
            qs = fast_nanquantile(xs, quantiles)
            for q, v in zip(quantiles, qs):
                m[f"q{q * 100:g}"] = v
            m["_qlev"] = fast_nanquantile(xs, QDIST_LEVELS)
            m["_qks"] = fast_nanquantile(xs, KS_LEVELS)
            pairs = consecutive & sel[:-1] & sel[1:]
            m["ac1"] = lag1_autocorr(x, pairs)
            ys = yrs_all[sel]
            ymeans = [np.nanmean(xs[ys == y], axis=0) for y in np.unique(ys)]
            m["interannual_std"] = (np.nanstd(np.stack(ymeans), axis=0)
                                    if len(ymeans) > 1 else np.full(x.shape[1], np.nan))
            if precip:
                wet = xs >= wet_thr
                valid = np.isfinite(xs)
                m["wet_day_freq"] = wet.sum(0) / np.maximum(valid.sum(0), 1)
                m["wet_day_intensity"] = (np.where(wet, xs, 0).sum(0)
                                          / np.maximum(wet.sum(0), 1))
                m["wet_day_intensity"][wet.sum(0) == 0] = np.nan
                # mean over years of the seasonal maximum (Rx1day)
                mx = [np.nanmax(xs[ys == y], axis=0) for y in np.unique(ys)
                      if (ys == y).any()]
                m["rx1day"] = np.nanmean(np.stack(mx), axis=0) if mx else np.nan
            if temp:
                valid = np.isfinite(xs)
                for label, op, val in temp["thresholds"]:
                    hit = (xs < val) if op == "lt" else (xs > val)
                    m[f"freq_{label}"] = (hit & valid).sum(0) / np.maximum(valid.sum(0), 1)
            if sname == "ANN":
                m["_p10"] = fast_nanquantile(xs, 0.1)
                m["_p90"] = fast_nanquantile(xs, 0.9)
        if ref is not None:
            m["kss"] = ks_from_quantiles(m["_qks"], ref[sname]["_qks"])
            m["quantile_distance"] = np.nanmean(np.abs(m["_qlev"] - ref[sname]["_qlev"]), axis=0)
        res[sname] = m

    # annual cycle (ANN)
    ac = annual_cycle(x, dates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        amp = np.nanmax(ac, axis=0) - np.nanmin(ac, axis=0)
        res["ANN"]["ac_amplitude"] = amp
        ok = np.isfinite(ac).any(0)
        phase = np.full(x.shape[1], np.nan)
        phase[ok] = np.nanargmax(ac[:, ok], axis=0) + 1
        res["ANN"]["ac_phase"] = phase
        if precip:
            res["ANN"]["ac_rel_amplitude"] = amp / np.nanmean(ac, axis=0)

    yidx = np.searchsorted(np.array(sorted(set(years))), dates.year.values)
    ny = len(set(years))
    if precip:
        state = np.where(np.isfinite(x), (x >= wet_thr).astype(np.int8), -1).astype(np.int8)
        for kind, value in (("dry", 0), ("wet", 1)):
            for k, v in spell_summary(state, value, ARGS.spell_days, yidx, ny).items():
                res["ANN"][f"{kind}_{k}"] = v
    if temp:
        thr = ref["ANN"] if ref is not None else res["ANN"]
        for kind, cond in (("cold", x < thr["_p10"]), ("warm", x > thr["_p90"])):
            state = np.where(np.isfinite(x), cond.astype(np.int8), -1).astype(np.int8)
            s = spell_summary(state, 1, ARGS.spell_days, yidx, ny)
            res["ANN"][f"{kind}_annual_longest_spell_median"] = s["annual_longest_spell_median"]
    if ref is not None:
        for m in res.values():
            for k in [k for k in m if k.startswith("_")]:
                del m[k]
    return res


def pooled_hist(x, dates, bins, precip, wet_thr):
    """Histogram counts of the daily values pooled over the cells, per season
    (precipitation: wet days only)."""
    out = {}
    months = dates.month.values
    for sname, mons in SEASONS.items():
        v = x[np.isin(months, mons)].ravel()
        v = v[np.isfinite(v)]
        if precip:
            v = v[v >= wet_thr]
        out[sname] = np.histogram(v, bins=bins)[0].astype("float64")
    return out


def doy_stats(x, dates, precip, wet_thr, max_cells, seed=0):
    """(3, 365): mean, P05, P95 per day of the year over the years and (at
    most max_cells, a fixed random subset of) cells; precipitation: wet days."""
    if x.shape[1] > max_cells:
        idx = np.random.default_rng(seed).choice(x.shape[1], max_cells, replace=False)
        x = x[:, np.sort(idx)]
    doy = noleap_doy(dates)
    out = np.full((3, 365), np.nan)
    for k in range(1, 366):
        v = x[doy == k].ravel()
        v = v[np.isfinite(v)]
        if precip:
            v = v[v >= wet_thr]
        if v.size:
            out[0, k - 1] = v.mean()
            out[1:, k - 1] = np.percentile(v, [5, 95])
    return out


def gap_closed(nn, ref, coarse, min_gap, scale=None):
    """1 - |nn - ref| / |coarse - ref|, NaN where the coarse input has no
    real gap (|coarse - ref| < min_gap * scale, scale = |ref| by default;
    for metrics in the variable's unit with an additive bias the caller
    passes the reference's daily standard deviation, so that e.g. Kelvin
    temperatures are not judged against their absolute value)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.abs(np.asarray(coarse) - np.asarray(ref))
        scale = np.abs(np.asarray(ref)) if scale is None else scale
        ok = gap >= min_gap * scale + 1e-12
        return np.where(ok, 1 - np.abs(np.asarray(nn) - np.asarray(ref)) / gap, np.nan)


# ------------------------------------------------------------------- I/O
def open_series(pattern, years, var_name, member=None, grid=None, mask=None,
                offset=0.0, label=""):
    """(T, N) array of the valid cells + dates + lat/lon of the grid. With
    `grid` (lat, lon arrays of the reference), fields on another grid are
    interpolated bilinearly onto it."""
    import xarray as xr
    chunks, dates = [], []
    lat_lon = None
    whole = None        # a pattern without {year}: one file with all years
    if "{year}" not in pattern:
        files = sorted(glob.glob(pattern.format(member=member if member is not None else "")))
        if len(files) != 1:
            raise FileNotFoundError(f"{len(files)} files instead of one for {pattern} "
                                    f"(member {member})")
        whole = xr.open_dataset(files[0], decode_times=True, use_cftime=True)
    for year in years:
        if whole is not None:
            tname = [d for d in whole.dims if "time" in d.lower()][0]
            ds = whole.isel({tname: np.where(whole[tname].dt.year.values == year)[0]})
            if ds.sizes[tname] == 0:
                raise ValueError(f"{files[0]} has no data for {year}")
        else:
            fn = pattern.format(year=year, member=member if member is not None else "")
            try:
                ds = xr.open_dataset(fn, decode_times=True, use_cftime=True)
            except Exception:
                ds = xr.open_dataset(fn, decode_times=False)
        name = var_name or [v for v in ds.data_vars if ds[v].ndim >= 3][0]
        da = ds[name].squeeze(drop=True)
        tdim = [d for d in da.dims if "time" in d.lower()][0]
        lat_n = [d for d in da.dims if d.lower() in ("lat", "latitude", "rlat", "y")][0]
        lon_n = [d for d in da.dims if d.lower() in ("lon", "longitude", "rlon", "x")][0]
        da = da.transpose(tdim, lat_n, lon_n)
        if grid is not None and (da.sizes[lat_n] != len(grid[0]) or da.sizes[lon_n] != len(grid[1])
                                 or not np.allclose(da[lat_n].values, grid[0])
                                 or not np.allclose(da[lon_n].values, grid[1])):
            da = da.interp({lat_n: grid[0], lon_n: grid[1]}, method="linear")
        units = str(da.attrs.get("units", "")).strip().lower()
        vals = da.values.astype("float32") + offset
        if offset == 0.0 and units in TEMP_CELSIUS_UNITS and ARGS.temperature_k:
            vals = vals + 273.15
        chunks.append(vals.reshape(vals.shape[0], -1))
        dates.append(day_axis(da[tdim].values, year, vals.shape[0]))
        if lat_lon is None:
            lat_lon = (da[lat_n].values, da[lon_n].values)
        if whole is None:
            ds.close()
    x = np.concatenate(chunks)
    if mask is not None:
        x = x[:, mask]
    return x, pd.DatetimeIndex(np.concatenate([d.values for d in dates])), lat_lon


def load_mask(path, var, shape):
    import xarray as xr
    with xr.open_dataset(path) as ds:
        name = var or list(ds.data_vars)[0]
        m = ds[name].squeeze(drop=True)
        while m.ndim > 2:
            m = m.isel({m.dims[0]: 0})
        m = np.asarray(m.values)
    m = np.isfinite(m) & (m > 0)
    if m.size != int(np.prod(shape)):
        raise ValueError(f"mask {path} has {m.size} cells, the grid {np.prod(shape)}")
    return m.ravel()


def temperature_setup(a, x_ref):
    """Temperature thresholds in the data's unit (K if the reference median
    is > 200), or None if the temperature metrics are off."""
    on = a.temp_metrics == "on" or (
        a.temp_metrics == "auto" and not a.precip
        and any(t in a.var.lower() for t in TEMP_NAMES))
    if not on:
        return None
    kelvin = float(np.nanmedian(x_ref[::max(1, x_ref.shape[0] // 50)])) > 200
    thr = []
    for tok in a.temperature_thresholds.split(","):
        tok = tok.strip()
        if not tok:
            continue
        op, val = tok.split(":")
        v = float(val) + (273.15 if kelvin else 0.0)
        label = {"lt": "fb", "gt": "fa"}[op] + f"{float(val):g}".replace("-", "m")
        thr.append((label, op, v))
        FREQ_DEFS[f"freq_{label}"] = (f"share of days {'<' if op == 'lt' else '>'} "
                                      f"{float(val):g} degC")
    return {"thresholds": thr, "kelvin": kelvin}


# -------------------------------------------------------------------- main
ARGS = None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--var", required=True, help="Variable name (labels; tp/pr -> precipitation)")
    p.add_argument("--nn", required=True, help="NN file pattern, tokens {year} and {member}")
    p.add_argument("--members", default="", help="e.g. 1-30 or 1,2,5; empty = no {member}")
    p.add_argument("--member-format", default="{}", help="e.g. '{:03d}' for zero padding")
    p.add_argument("--var-file-nn", default=None)
    p.add_argument("--ref", required=True, help="Reference file pattern, token {year}")
    p.add_argument("--var-file-ref", default=None)
    p.add_argument("--ref-years", default=None, help="Reference years (default --years)")
    p.add_argument("--coarse", default=None,
                   help="Optional coarse-input pattern ({year}, {member}), e.g. the MPI "
                        "2 deg field; interpolated bilinearly onto the reference grid")
    p.add_argument("--var-file-coarse", default=None)
    p.add_argument("--years", required=True, help="NN (and coarse) years, e.g. 1991-2014")
    p.add_argument("--mask-file", default=None, help="1 = evaluate (e.g. a steady mask)")
    p.add_argument("--mask-var", default=None)
    p.add_argument("--quantiles", default="0.02,0.1,0.5,0.9,0.98")
    p.add_argument("--precip", action="store_true",
                   help="Precipitation metrics (default: on for tp/pr/precip)")
    p.add_argument("--wet-threshold", type=float, default=1.0,
                   help="Wet day: value >= threshold (file units, e.g. mm/day)")
    p.add_argument("--spell-days", type=int, default=10)
    p.add_argument("--temp-metrics", choices=("auto", "on", "off"), default="auto",
                   help="Threshold frequencies and cold/warm spells; auto: on for "
                        "temperature-like variable names (t2m, tas, tmax, tmin, dewpoint)")
    p.add_argument("--temperature-thresholds", default="lt:0,gt:20,gt:25",
                   help="op:value in degC (converted to K for Kelvin data): lt = share "
                        "of days below, gt = above (VALUE FB0, FA20, FA25)")
    p.add_argument("--temperature-k", action="store_true",
                   help="Convert fields whose units attribute says degC to K")
    p.add_argument("--ref-offset", type=float, default=0.0,
                   help="Added to the reference (e.g. 273.15 for degC -> K)")
    p.add_argument("--fgc-min-gap", type=float, default=0.05,
                   help="Gap closed is NaN where |coarse - ref| < this x |ref| (x the "
                        "reference's daily std for additive metrics in the variable's unit)")
    p.add_argument("--doy-max-cells", type=int, default=5000,
                   help="Cells (random fixed subset) for the day-of-year percentiles")
    p.add_argument("--hist-bins", type=int, default=60)
    p.add_argument("--point-name", default="Hamburg")
    p.add_argument("--point-lat", type=float, default=53.5511)
    p.add_argument("--point-lon", type=float, default=9.9937)
    p.add_argument("--point-radius-km", type=float, default=0.0,
                   help="use all cells within this radius (0 = nearest valid cell)")
    p.add_argument("--no-point-stats", dest="point_stats", action="store_false")
    p.add_argument("--spatial-block-sizes", default="5,10,20,40",
                   help="precipitation: edge lengths (cells) of the block means")
    p.add_argument("--lhd-bin-width", type=float, default=0.0,
                   help="bin width of the LHD histogram in file units "
                        "(default: 1 for precipitation, else 0.5)")
    p.add_argument("--value-pdf", default="1", choices=("0", "1"),
                   help="1: write <tag>_value_metrics.pdf (definitions, table, figures)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)
    # also derived names such as tp_startday
    if a.var.lower().split("_")[0] in ("tp", "pr", "precip", "precipitation"):
        a.precip = True
    a.tag = a.tag or f"{a.var}_climate"
    return a


def main(argv=None):
    global ARGS
    ARGS = a = parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    years = parse_years(a.years)
    ref_years = parse_years(a.ref_years) if a.ref_years else years
    quantiles = [float(q) for q in a.quantiles.split(",") if q.strip()]
    if a.precip and 0.99 not in quantiles:
        quantiles = sorted(quantiles + [0.99])
    members = ([a.member_format.format(m) for m in parse_years(a.members)]
               if a.members else [None])

    # reference first: defines the grid and the valid cells
    print(f"reference: {len(ref_years)} years")
    x_ref, d_ref, (lat, lon) = open_series(a.ref, ref_years, a.var_file_ref,
                                           offset=a.ref_offset, label="ref")
    shape = (len(lat), len(lon))
    mask = np.isfinite(x_ref).any(0)
    if a.mask_file:
        mask &= load_mask(a.mask_file, a.mask_var, shape)
    x_ref = x_ref[:, mask]
    print(f"  {int(mask.sum())} valid cells")
    temp = temperature_setup(a, x_ref)
    ref_m = season_metrics(x_ref, d_ref, list(d_ref.year), quantiles, a.precip,
                           a.wet_threshold, temp=temp)
    # histogram bins from the reference range
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if a.precip:
            hi = float(np.nanmax(x_ref)) * 1.5
            bins = np.geomspace(a.wet_threshold, max(hi, a.wet_threshold * 10), a.hist_bins + 1)
        else:
            lo, hi = float(np.nanmin(x_ref)), float(np.nanmax(x_ref))
            pad = 0.15 * (hi - lo)
            bins = np.linspace(lo - pad, hi + pad, a.hist_bins + 1)
    ref_hist = pooled_hist(x_ref, d_ref, bins, a.precip, a.wet_threshold)
    ref_doy = doy_stats(x_ref, d_ref, a.precip, a.wet_threshold, a.doy_max_cells)
    extras = Extras(a, lat, lon, mask, quantiles)
    ex_ref = extras.add("reference", x_ref, d_ref, season_metrics)
    del x_ref

    def evaluate(source, pattern, var_file, member):
        x, d, _ = open_series(pattern, years, var_file, member=member,
                              grid=(lat, lon))
        x = x[:, mask]
        m = season_metrics(x, d, list(d.year), quantiles, a.precip, a.wet_threshold,
                           ref=ref_m, temp=temp)
        h = pooled_hist(x, d, bins, a.precip, a.wet_threshold)
        dy = doy_stats(x, d, a.precip, a.wet_threshold, a.doy_max_cells)
        extras.add(source, x, d, season_metrics, ref=ex_ref)
        return m, h, dy

    nn_ms, c_ms, nn_h, c_h, nn_doy, c_doy = [], [], [], [], [], []
    for mem in members:
        print(f"NN member {mem if mem is not None else '-'}")
        m, h, dy = evaluate("NN", a.nn, a.var_file_nn, mem)
        nn_ms.append(m), nn_h.append(h), nn_doy.append(dy)
        if a.coarse:
            m, h, dy = evaluate("coarse", a.coarse, a.var_file_coarse, mem)
            c_ms.append(m), c_h.append(h), c_doy.append(dy)

    # ---- pooled values (area mean over the valid cells) ----------------
    rows = []
    table = []
    metrics = [k for k in ref_m["ANN"] if not k.startswith("_")] + list(DISTANCE_METRICS)
    lines = [f"Climate (unpaired) evaluation: {a.var}, NN years {years[0]}-{years[-1]}, "
             f"reference years {ref_years[0]}-{ref_years[-1]}, {len(members)} member(s), "
             f"{int(mask.sum())} cells",
             "Values are area means over the valid cells; NN = mean (std) over members; "
             "gap closed = 1 - |NN - ref| / |coarse - ref| (from the member-mean values; "
             "KSS / quantile distance: 1 - NN / coarse).",
             "KSS = Kolmogorov-Smirnov statistic vs the reference, quantile distance = mean "
             "|q_X - q_ref| over 49 levels (both 0 = identical distributions).", ""]
    hdr = f"{'metric':<34s}{'season':>7s}{'reference':>12s}{'NN':>12s}{'(std)':>10s}"
    hdr += f"{'coarse':>12s}{'gap closed':>12s}" if c_ms else ""
    lines.append(hdr)
    maps = {}

    def area(v):
        v = np.asarray(v, dtype="float64")
        return float(np.nanmean(v)) if v.size and np.isfinite(v).any() else np.nan

    ref_std = area(ref_m["ANN"]["std"])
    for metric in metrics:
        for sname in SEASONS:
            if metric not in nn_ms[0][sname]:
                continue
            is_dist = metric in DISTANCE_METRICS
            r_val = 0.0 if is_dist else area(ref_m[sname][metric])
            nn_vals = [area(m[sname][metric]) for m in nn_ms]
            c_vals = [area(m[sname][metric]) for m in c_ms]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nn_map = np.nanmean([m[sname][metric] for m in nn_ms], axis=0)
                if not is_dist:
                    maps[f"ref_{metric}_{sname}"] = ref_m[sname][metric]
                if c_ms:
                    maps[f"coarse_{metric}_{sname}"] = np.nanmean(
                        [m[sname][metric] for m in c_ms], axis=0)
            maps[f"nn_{metric}_{sname}"] = nn_map
            nn_mean = float(np.nanmean(nn_vals))
            nn_std = float(np.nanstd(nn_vals)) if len(nn_vals) > 1 else np.nan
            c_mean = float(np.nanmean(c_vals)) if c_vals else np.nan
            if is_dist:
                gc = (1 - nn_mean / c_mean) if c_vals and c_mean > 0 else np.nan
            else:
                _, _, u, btype = metric_info(metric)
                scale = ref_std if (u == "var" and btype == "diff") else None
                gc = (float(gap_closed(nn_mean, r_val, c_mean, a.fgc_min_gap, scale))
                      if c_vals else np.nan)
            line = f"{metric:<34s}{sname:>7s}{r_val:12.4f}{nn_mean:12.4f}{nn_std:10.4f}"
            line += f"{c_mean:12.4f}{gc:12.3f}" if c_ms else ""
            lines.append(line)
            table.append(dict(metric=metric, season=sname, ref=r_val, nn=nn_mean,
                              nn_std=nn_std, nn_min=float(np.nanmin(nn_vals)),
                              nn_max=float(np.nanmax(nn_vals)), coarse=c_mean, gap=gc))
            for i, v in enumerate(nn_vals):
                rows.append(dict(metric=metric, season=sname, source="nn",
                                 member=members[i], value=v))
            for i, v in enumerate(c_vals):
                rows.append(dict(metric=metric, season=sname, source="coarse",
                                 member=members[i], value=v))
            rows.append(dict(metric=metric, season=sname, source="reference",
                             member=None, value=r_val))

    # LHD and RALSD: one value per member for the pooled days / mean spectrum
    for metric, sname, nn_vals, c_vals in extras.distances():
        nn_mean = float(np.mean(nn_vals))
        nn_std = float(np.std(nn_vals)) if len(nn_vals) > 1 else np.nan
        c_mean = float(np.mean(c_vals)) if c_vals else np.nan
        gc = 1 - nn_mean / c_mean if c_vals and c_mean > 0 else np.nan
        line = f"{metric:<34s}{sname:>7s}{0.0:12.4f}{nn_mean:12.4f}{nn_std:10.4f}"
        lines.append(line + (f"{c_mean:12.4f}{gc:12.3f}" if c_ms else ""))
        table.append(dict(metric=metric, season=sname, ref=0.0, nn=nn_mean, nn_std=nn_std,
                          nn_min=float(np.min(nn_vals)), nn_max=float(np.max(nn_vals)),
                          coarse=c_mean, gap=gc))
        for src, vals in (("nn", nn_vals), ("coarse", c_vals)):
            rows += [dict(metric=metric, season=sname, source=src, member=members[i], value=v)
                     for i, v in enumerate(vals)]
        rows.append(dict(metric=metric, season=sname, source="reference", member=None, value=0.0))

    bias_lines, bias_rows = bias_table(table, maps, a.precip)
    pd.DataFrame(bias_rows).to_csv(out_dir / f"{a.tag}_climate_bias.csv", index=False)

    def gap(metric, nn, ref, coarse, ref_sd):
        """gap closed of one value, as in the table above"""
        if not np.isfinite(coarse):
            return np.nan
        if metric in DISTANCE_METRICS:
            return 1 - nn / coarse if coarse > 0 else np.nan
        _, _, u, btype = metric_info(metric)
        return float(gap_closed(nn, ref, coarse, a.fgc_min_gap,
                                ref_sd if (u == "var" and btype == "diff") else None))

    extra_lines = bias_lines + extras.text(gap)
    lines += extra_lines
    text = "\n".join(lines)
    print(text)
    (out_dir / f"{a.tag}_climate_stats.txt").write_text(text + "\n")
    pd.DataFrame(rows).to_csv(out_dir / f"{a.tag}_climate_members.csv", index=False)

    # ---- maps -------------------------------------------------------------
    def full_map(v):
        m = np.full(mask.size, np.nan, dtype="float32")
        m[mask] = np.asarray(v, dtype="float32")
        return m.reshape(shape)

    try:
        import xarray as xr
        full = {k: xr.DataArray(full_map(v), dims=("lat", "lon"),
                                coords={"lat": lat, "lon": lon}) for k, v in maps.items()}
        xr.Dataset(full).to_netcdf(out_dir / f"{a.tag}_climate_maps.nc")
    except Exception as e:
        print(f"WARNING: maps not written ({e})")

    # ---- figures ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []

    def save(fig, name):
        path = out_dir / f"{a.tag}_{name}.png"
        fig.savefig(path, dpi=150)
        figs.append(fig)
        print(f"  figure {path.name}")

    unit = "mm/day" if a.precip else ("K" if temp and temp["kelvin"] else "")
    try:
        df = pd.DataFrame(rows)
        show = ["mean", "std", f"q{quantiles[-1] * 100:g}", "kss"]
        if a.precip:
            show += ["wet_day_freq", "rx1day"]
        seasons = [s for s in SEASONS if s != "ANN"]
        fig, axes = plt.subplots(1, len(show), figsize=(3.4 * len(show), 3.4))
        axes = np.atleast_1d(axes)
        x = np.arange(len(seasons))
        for ax, metric in zip(axes, show):
            sub = df[(df.metric == metric) & df.season.isin(seasons)]
            ref_v = [sub[(sub.source == "reference") & (sub.season == s)].value.mean() for s in seasons]
            nn_v = [sub[(sub.source == "nn") & (sub.season == s)].value for s in seasons]
            ax.plot(x, ref_v, "k_", ms=18, mew=2, label="reference")
            nn_arr = [np.asarray(v, dtype="float64") for v in nn_v]
            parts = ax.violinplot(nn_arr, positions=x - 0.12, widths=0.22,
                                  showmeans=True, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor("C0")
                body.set_alpha(0.5)
                body.set_edgecolor("C0")
            parts["cmeans"].set_color("C0")
            parts["cmeans"].set_linewidth(1.5)
            if c_ms:
                c_v = [sub[(sub.source == "coarse") & (sub.season == s)].value.mean() for s in seasons]
                ax.plot(x + 0.12, c_v, "s", color="C1", label="coarse input")
            ax.set_xticks(x)
            ax.set_xticklabels(seasons)
            ax.set_title(f"{metric_info(metric)[0]}  ({metric})", fontsize=9)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{a.tag}: seasonal area means (violin = NN member distribution)")
        fig.tight_layout()
        save(fig, "climate_summary")
    except Exception as e:
        print(f"WARNING: summary figure not written ({e})")

    # PDFs of the daily values (paper Fig. 5)
    try:
        centers = np.sqrt(bins[1:] * bins[:-1]) if a.precip else 0.5 * (bins[1:] + bins[:-1])
        width = np.diff(bins)
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
        for ax, sname in zip(axes, SEASONS):
            def dens(h):
                return h / max(h.sum(), 1) / width
            for i, h in enumerate(nn_h):
                ax.plot(centers, dens(h[sname]), color="C0", lw=0.6, alpha=0.35,
                        label="NN members" if i == 0 else None)
            ax.plot(centers, dens(np.mean([h[sname] for h in nn_h], axis=0)), color="C0",
                    lw=1.8, label="NN member mean")
            if c_h:
                ax.plot(centers, dens(np.mean([h[sname] for h in c_h], axis=0)), color="C1",
                        lw=1.5, ls="--", label="coarse input")
            ax.plot(centers, dens(ref_hist[sname]), color="k", lw=1.8, label="reference")
            ax.set_yscale("log")
            if a.precip:
                ax.set_xscale("log")
            ax.set_title(sname)
            ax.set_xlabel(f"{a.var} [{unit}]" + (f"  (>= {a.wet_threshold:g})" if a.precip else ""))
        axes[0].set_ylabel("density")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{a.tag}: PDFs of the daily values, all valid cells pooled")
        fig.tight_layout()
        save(fig, "climate_pdfs")
    except Exception as e:
        print(f"WARNING: PDF figure not written ({e})")

    # day-of-year mean / P05 / P95 (paper Fig. A1)
    try:
        doy = np.arange(1, 366)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        for j, (lab, lw) in enumerate((("mean", 1.8), ("P05", 1.0), ("P95", 1.0))):
            arr = np.array([d[j] for d in nn_doy])
            ax.fill_between(doy, np.nanmin(arr, 0), np.nanmax(arr, 0), color="C0",
                            alpha=0.2, lw=0, label="NN member range" if j == 0 else None)
            ax.plot(doy, np.nanmean(arr, 0), color="C0", lw=lw,
                    label="NN member mean" if j == 0 else None)
            if c_doy:
                ax.plot(doy, np.nanmean([d[j] for d in c_doy], 0), color="C1", lw=lw,
                        ls="--", label="coarse input" if j == 0 else None)
            ax.plot(doy, ref_doy[j], color="k", lw=lw, label="reference" if j == 0 else None)
        if a.precip:
            ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)),
                                                 lambda v: v ** 2))
        ax.set_xlim(1, 365)
        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(list("JFMAMJJASOND"))
        ax.set_ylabel(f"{a.var} [{unit}]" + (" (wet days, sqrt axis)" if a.precip else ""))
        ax.set_title(f"{a.tag}: day-of-year mean (thick), P05 and P95 (thin) over cells and years")
        ax.legend(fontsize=8, ncol=4)
        fig.tight_layout()
        save(fig, "climate_doy")
    except Exception as e:
        print(f"WARNING: day-of-year figure not written ({e})")

    # maps (paper Fig. 6): reference, NN bias, coarse bias
    try:
        map_metrics = ["mean", f"q{quantiles[0] * 100:g}", f"q{quantiles[-1] * 100:g}", "std",
                       "kss", "ac1"]
        if a.precip:
            map_metrics += ["wet_day_freq", "wet_day_intensity",
                            "dry_annual_longest_spell_median", "wet_annual_longest_spell_median"]
        if temp:
            map_metrics += [f"freq_{lab}" for lab, _, _ in temp["thresholds"]]
            map_metrics += ["cold_annual_longest_spell_median", "warm_annual_longest_spell_median"]
        def informative(m):
            # skip metrics that are constant everywhere (e.g. P02 = 0 for precipitation)
            vals = [np.asarray(v, dtype="float64") for k, v in maps.items()
                    if k.endswith(f"_{m}_ANN")]
            return any(np.isfinite(v).any() and np.nanmax(v) > np.nanmin(v) for v in vals)
        map_metrics = [m for m in map_metrics if f"nn_{m}_ANN" in maps and informative(m)]
        ncol = 3 if c_ms else 2
        per_page = 5
        for p0 in range(0, len(map_metrics), per_page):
            chunk = map_metrics[p0:p0 + per_page]
            fig, axes = plt.subplots(len(chunk), ncol, figsize=(4.2 * ncol, 3.3 * len(chunk)),
                                     squeeze=False)
            for r, metric in enumerate(chunk):
                code, _, _, btype = metric_info(metric)
                is_dist = metric in DISTANCE_METRICS
                ref_map = None if is_dist else full_map(maps[f"ref_{metric}_ANN"])
                panels = []
                if is_dist:
                    panels.append(("(distance: 0 = identical)", None))
                else:
                    panels.append((f"reference {code}", ref_map))
                for src in ["nn"] + (["coarse"] if c_ms else []):
                    v = full_map(maps[f"{src}_{metric}_ANN"])
                    if is_dist:
                        panels.append((f"{'NN' if src == 'nn' else 'coarse'} {code}", v))
                    elif btype == "ratio":
                        with np.errstate(invalid="ignore", divide="ignore"):
                            panels.append((f"{'NN' if src == 'nn' else 'coarse'} {code} ratio",
                                           v / ref_map))
                    else:
                        panels.append((f"{'NN' if src == 'nn' else 'coarse'} {code} bias",
                                       v - ref_map))
                bias_vals = np.concatenate([np.ravel(p[1]) for p in panels[1:]])
                bias_vals = bias_vals[np.isfinite(bias_vals)]
                for c, (title, v) in enumerate(panels):
                    ax = axes[r, c]
                    if v is None:
                        ax.axis("off")
                        ax.text(0.5, 0.5, f"{code}\n{title}", ha="center", va="center",
                                transform=ax.transAxes)
                        continue
                    if c == 0 and not is_dist:
                        cmap = "viridis"
                        vmin, vmax = np.nanpercentile(v, [2, 98])
                    elif is_dist:
                        cmap = "magma_r"
                        vmin, vmax = 0, (np.percentile(bias_vals, 98) if bias_vals.size else 1)
                    elif btype == "ratio":
                        cmap = "BrBG" if a.precip else "RdBu_r"
                        d = np.percentile(np.abs(np.log(np.clip(bias_vals, 1e-6, None))), 98) \
                            if bias_vals.size else 0.5
                        vmin, vmax = np.exp(-d), np.exp(d)
                    else:
                        cmap = "BrBG" if a.precip else "RdBu_r"
                        d = np.percentile(np.abs(bias_vals), 98) if bias_vals.size else 1
                        vmin, vmax = -d, d
                    im = ax.pcolormesh(lon, lat, v, cmap=cmap, vmin=vmin, vmax=vmax,
                                       shading="auto")
                    fig.colorbar(im, ax=ax, shrink=0.8)
                    mean_v = np.nanmean(v) if np.isfinite(v).any() else np.nan
                    ax.set_title(f"{title}\n(area mean {mean_v:.3g})", fontsize=8)
                    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat))))
                    ax.tick_params(labelsize=6)
            fig.suptitle(f"{a.tag}: ANN maps (NN = member mean)", fontsize=10)
            fig.tight_layout()
            save(fig, f"climate_maps{'' if p0 == 0 else p0 // per_page + 1}")
    except Exception as e:
        print(f"WARNING: maps figure not written ({e})")

    extras.figures(save, unit, maps, table, metric_info)

    # ---- VALUE PDF ----------------------------------------------------------
    if a.value_pdf == "1":
        try:
            write_value_pdf(out_dir / f"{a.tag}_value_metrics.pdf", a, table, figs,
                            years, ref_years, members, int(mask.sum()), bool(c_ms), temp, unit,
                            extra_lines)
        except Exception as e:
            print(f"WARNING: VALUE PDF not written ({e})")
    for f in figs:
        plt.close(f)
    print(f"written to {out_dir}")


def bias_table(table, maps, precip):
    """Relative bias of the area means [%] and RMSE of the climatology maps
    (statistic per cell and member, averaged over the members, then RMSE over the
    cells: errors of opposite sign do not cancel). No percentage for quantities
    without a natural zero (temperature) or a reference close to 0."""
    have_coarse = any(k.startswith("coarse_") for k in maps)
    scale = {r["season"]: abs(r["ref"]) for r in table if r["metric"] == "mean"}
    out = ["", "=== Relative bias of the area mean [%] and RMSE of the maps ===",
           f"{'metric':<34s}{'season':>7s}{'NN %':>10s}{'NN RMSE':>12s}"
           + (f"{'coarse %':>10s}{'coarse RMSE':>12s}{'gap RMSE':>10s}" if have_coarse else "")]
    rows = []
    for r in table:
        metric, s = r["metric"], r["season"]
        _, _, u, btype = metric_info(metric)
        if btype == "dist":
            continue
        rel = btype == "ratio" or (precip and u == "var")
        floor = 0.05 * scale[s] if u == "var" else 1e-6
        ref_map = np.asarray(maps[f"ref_{metric}_{s}"], dtype="float64")
        row = dict(metric=metric, season=s)
        for src in ("nn", "coarse") if have_coarse else ("nn",):
            row[f"{src}_bias_percent"] = (100 * (r[src] / r["ref"] - 1)
                                          if rel and abs(r["ref"]) > floor else np.nan)
            d = np.asarray(maps[f"{src}_{metric}_{s}"], dtype="float64") - ref_map
            if metric == "ac_phase":            # days of the year are circular
                d = (d + 182.5) % 365 - 182.5
            d = d[np.isfinite(d)]
            row[f"{src}_map_rmse"] = float(np.sqrt(np.mean(d ** 2))) if d.size else np.nan
        line = (f"{metric:<34s}{s:>7s}{row['nn_bias_percent']:10.1f}{row['nn_map_rmse']:12.4f}")
        if have_coarse:
            c = row["coarse_map_rmse"]
            row["gap_closed_map_rmse"] = 1 - row["nn_map_rmse"] / c if c > 0 else np.nan
            line += (f"{row['coarse_bias_percent']:10.1f}{c:12.4f}"
                     f"{row['gap_closed_map_rmse']:10.3f}")
        out.append(line)
        rows.append(row)
    return out, rows


def write_value_pdf(path, a, table, figs, years, ref_years, members, n_cells,
                    have_coarse, temp, unit, extra_lines=()):
    """Definitions page, all metric x season rows as a table, then the figures."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def text_pages(pdf, title, lines, per_page=58, size=7.2):
        for p0 in range(0, max(len(lines), 1), per_page):
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.04, 0.96, title + ("" if p0 == 0 else " (cont.)"), fontsize=12,
                     weight="bold", va="top")
            fig.text(0.04, 0.92, "\n".join(lines[p0:p0 + per_page]), family="monospace",
                     fontsize=size, va="top")
            pdf.savefig(fig)
            plt.close(fig)

    keys = list(dict.fromkeys(r["metric"] for r in table))
    defs = [f"Variable: {a.var}   NN years {years[0]}-{years[-1]}   reference years "
            f"{ref_years[0]}-{ref_years[-1]}   members: {len(members)}   valid cells: {n_cells}"
            f"   unit: {unit or 'file unit'}", "",
            "Unpaired (climatological) comparison of distributions: the days of the NN / "
            "coarse runs are not the reference's days.",
            NOT_UNPAIRED, "",
            "Bias columns: 'diff' = NN - ref, 'ratio' = NN / ref (VALUE uses ratios for "
            "precipitation amounts and the standard deviation);",
            "KSS and quantile distance are distances to the reference (0 = identical); gap "
            "closed = 1 - |NN - ref| / |coarse - ref| (distances: 1 - NN / coarse).", "",
            f"{'metric key':<34s}{'VALUE':<10s}{'bias':<7s}{'unit':<9s}definition"]
    for k in keys:
        code, d, u, b = metric_info(k)
        u = unit if u == "var" else u
        defs.append(f"{k:<34s}{code:<10s}{b:<7s}{u:<9s}{d}")
    if a.precip:
        defs += ["", f"Wet day: >= {a.wet_threshold:g}; long spells: >= {a.spell_days} days. "
                 "Not computed: 20-year return level (VALUE extremes)."]
    if temp:
        defs += ["", "Temperature thresholds: " + ", ".join(
            f"{lab} ({'<' if op == 'lt' else '>'} {v:g})" for lab, op, v in temp["thresholds"])]
    hdr = (f"{'metric':<34s}{'VALUE':<9s}{'seas':<5s}{'reference':>11s}{'NN':>11s}"
           f"{'NN std':>10s}{'NN min':>11s}{'NN max':>11s}{'NN bias':>11s} ")
    hdr += f"{'coarse':>11s}{'c. bias':>11s} {'gap cl.':>8s}" if have_coarse else ""
    rows = [hdr, "-" * len(hdr)]
    last = None
    for r in table:
        code, _, _, b = metric_info(r["metric"])
        with np.errstate(invalid="ignore", divide="ignore"):
            if b == "dist":
                nb, cb = r["nn"], r["coarse"]
            elif b == "ratio":
                nb, cb = r["nn"] / r["ref"], r["coarse"] / r["ref"]
            else:
                nb, cb = r["nn"] - r["ref"], r["coarse"] - r["ref"]
        if last is not None and r["metric"] != last:
            rows.append("")
        last = r["metric"]
        line = (f"{r['metric']:<34s}{code:<9s}{r['season']:<5s}{r['ref']:11.4g}{r['nn']:11.4g}"
                f"{r['nn_std']:10.3g}{r['nn_min']:11.4g}{r['nn_max']:11.4g}"
                f"{nb:11.4g}{'x' if b == 'ratio' else ' '}")
        if have_coarse:
            line += f"{r['coarse']:11.4g}{cb:11.4g}{'x' if b == 'ratio' else ' '}{r['gap']:8.2f}"
        rows.append(line)
    rows += ["", "x = bias as ratio NN / ref (1 = perfect); otherwise NN - ref (0 = perfect). "
             "NN = mean of the members' area means; std/min/max over members."]
    with PdfPages(path) as pdf:
        text_pages(pdf, f"VALUE metrics, climate evaluation: {a.tag}", defs, size=7.5)
        text_pages(pdf, f"All metrics (area means over the valid cells): {a.tag}", rows,
                   size=6.6)
        if extra_lines:
            text_pages(pdf, f"Relative bias, map RMSE, point and spatial statistics: {a.tag}", list(extra_lines)[1:])
        for f in figs:
            pdf.savefig(f)
    print(f"VALUE metrics PDF written to {path}")


if __name__ == "__main__":
    main()
