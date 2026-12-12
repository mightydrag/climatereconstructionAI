"""Climate (unpaired) evaluation of downscaled fields, e.g. MPI-GE runs.

A free-running climate model (MPI-GE) has its own weather: its 1 March 1990 is
not the observed 1 March 1990. Every day-by-day score of the 4a script
(error, correlation, fraction of gap closed, CRPS, Brier, AUC, spell hit
rates, point time-series correlation) is therefore meaningless for it. This
script compares DISTRIBUTIONS over the same period instead, per season (ANN,
DJF, MAM, JJA, SON) and per ensemble member:

  mean, standard deviation of the daily values, quantiles (--quantiles),
  quantile distance (mean |q_NN - q_ref| over 49 levels, a per-cell
  Wasserstein-1 estimate), and for precipitation: wet-day frequency, wet-day
  intensity (mean on wet days), mean seasonal maximum (Rx1day), and dry/wet
  spells >= --spell-days (frequency, days per year, annual longest; ANN only).

Each metric is given for the reference (HYRAS, CERRA, ...), the NN (mean and
std over members) and, optionally, the coarse input (e.g. the MPI 2 deg field
interpolated to the target grid), with a "gap closed" value
1 - |NN - ref| / |coarse - ref| (NaN where the coarse input is within
--fgc-min-gap x |ref| of the reference).

The NN time axis: if its years match the {year} of the file name it is used;
otherwise the days are taken as 1 Jan .. 31 Dec of that year (365 days =
29 Feb dropped). Nothing is aligned day by day.

Outputs (--out-dir): <tag>_climate_stats.txt, <tag>_climate_members.csv
(pooled value per member, metric, season), <tag>_climate_maps.nc
(member-mean maps of NN, reference, coarse), <tag>_climate_summary.png.

Also reachable as `4a_analysis_script.py --climate-mode <these options>`.

Example (MPI-GE historical members against HYRAS, 1991-2014):
    python 4b_climate_evaluation.py --var tp --precip \\
        --nn "/work/.../mpige/r{member}/cerra_dm_tp_ger_{year}_crai_sample.nc" \\
        --members 1-30 --var-file-nn tp \\
        --ref "/work/.../hyras_01deg/tp/hyras_dm_tp_{year}_ger_01deg.nc" --var-file-ref tp \\
        --coarse "/work/.../mpige/r{member}/pr_{year}_2deg.nc" --var-file-coarse pr \\
        --years 1991-2014 --mask-file /work/.../mask/cerra_dm_tp_ger_steady_mask_01deg.nc \\
        --out-dir /work/.../analysis_climate --tag tp_mpige_hyras
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = {"ANN": tuple(range(1, 13)), "DJF": (12, 1, 2), "MAM": (3, 4, 5),
           "JJA": (6, 7, 8), "SON": (9, 10, 11)}
QDIST_LEVELS = np.linspace(0.01, 0.99, 49)
TEMP_CELSIUS_UNITS = {"degc", "°c", "c", "celsius", "deg_c", "degree_celsius",
                      "degrees_celsius"}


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


def spell_runs(state, value):
    """Runs of `value` along time in state (T, N): cell, start, end (excl.)."""
    m = state == value
    pad = np.zeros((1, m.shape[1]), dtype=bool)
    d = np.diff(np.concatenate([pad, m, pad]).astype(np.int8), axis=0).T
    n_s, t_s = np.nonzero(d == 1)
    _, t_e = np.nonzero(d == -1)
    return n_s, t_s, t_e


def spell_summary(state, value, min_len, year_idx, n_years):
    """Per cell: long spells per year, days per year in them, mean annual
    longest spell (state: 1 wet, 0 dry, -1 missing; missing ends a spell)."""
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
           "annual_longest_spell": annmax.mean(0)}
    for v in out.values():
        v[none] = np.nan
    return out


def season_metrics(x, dates, years, quantiles, precip, wet_thr):
    """x (T, N) daily values of the valid cells. Returns {season: {metric:
    per-cell array}} and, for precipitation, the 'qlev' quantiles at the
    QDIST_LEVELS for the quantile distance."""
    res = {}
    months = dates.month.values
    for sname, mons in SEASONS.items():
        sel = np.isin(months, mons)
        xs = x[sel]
        m = {}
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m["mean"] = np.nanmean(xs, axis=0)
                m["std"] = np.nanstd(xs, axis=0)
                qs = np.nanquantile(xs, quantiles, axis=0)
                for q, v in zip(quantiles, qs):
                    m[f"q{q * 100:g}"] = v
                m["_qlev"] = np.nanquantile(xs, QDIST_LEVELS, axis=0)
                if precip:
                    wet = xs >= wet_thr
                    valid = np.isfinite(xs)
                    m["wet_day_freq"] = wet.sum(0) / np.maximum(valid.sum(0), 1)
                    m["wet_day_intensity"] = (np.where(wet, xs, 0).sum(0)
                                              / np.maximum(wet.sum(0), 1))
                    m["wet_day_intensity"][wet.sum(0) == 0] = np.nan
                    # mean over years of the seasonal maximum (Rx1day)
                    yrs = dates.year.values[sel]
                    mx = [np.nanmax(xs[yrs == y], axis=0) for y in np.unique(yrs)
                          if (yrs == y).any()]
                    m["rx1day"] = np.nanmean(np.stack(mx), axis=0) if mx else np.nan
        res[sname] = m
    if precip:
        state = np.where(np.isfinite(x), (x >= wet_thr).astype(np.int8), -1).astype(np.int8)
        yidx = np.searchsorted(np.array(sorted(set(years))), dates.year.values)
        for kind, value in (("dry", 0), ("wet", 1)):
            for k, v in spell_summary(state, value, ARGS.spell_days, yidx,
                                      len(set(years))).items():
                res["ANN"][f"{kind}_{k}"] = v
    return res


def gap_closed(nn, ref, coarse, min_gap):
    """1 - |nn - ref| / |coarse - ref|, NaN where the coarse input has no
    real gap (|coarse - ref| < min_gap * |ref|)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.abs(np.asarray(coarse) - np.asarray(ref))
        ok = gap >= min_gap * np.abs(np.asarray(ref)) + 1e-12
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
    for year in years:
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
    p.add_argument("--temperature-k", action="store_true",
                   help="Convert fields whose units attribute says degC to K")
    p.add_argument("--ref-offset", type=float, default=0.0,
                   help="Added to the reference (e.g. 273.15 for degC -> K)")
    p.add_argument("--fgc-min-gap", type=float, default=0.05)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)
    if a.var.lower() in ("tp", "pr", "precip", "precipitation"):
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
    ref_m = season_metrics(x_ref, d_ref, list(d_ref.year), quantiles, a.precip,
                           a.wet_threshold)
    del x_ref

    def evaluate(pattern, var_file, member):
        x, d, _ = open_series(pattern, years, var_file, member=member,
                              grid=(lat, lon))
        x = x[:, mask]
        return season_metrics(x, d, list(d.year), quantiles, a.precip, a.wet_threshold)

    nn_ms, c_ms = [], []
    for mem in members:
        print(f"NN member {mem if mem is not None else '-'}")
        nn_ms.append(evaluate(a.nn, a.var_file_nn, mem))
        if a.coarse:
            c_ms.append(evaluate(a.coarse, a.var_file_coarse, mem))

    # ---- pooled values (area mean over the valid cells) ----------------
    rows = []
    metrics = [k for k in ref_m["ANN"] if not k.startswith("_")]
    lines = [f"Climate (unpaired) evaluation: {a.var}, NN years {years[0]}-{years[-1]}, "
             f"reference years {ref_years[0]}-{ref_years[-1]}, {len(members)} member(s), "
             f"{int(mask.sum())} cells",
             "Values are area means over the valid cells; NN = mean (std) over members; "
             "gap closed = 1 - |NN - ref| / |coarse - ref| (from the member-mean values).",
             "Quantile distance = mean |q_X - q_ref| over 49 quantile levels per cell "
             "(a Wasserstein-1 estimate; 0 = identical distributions).", ""]
    hdr = f"{'metric':<28s}{'season':>7s}{'reference':>12s}{'NN':>12s}{'(std)':>10s}"
    hdr += f"{'coarse':>12s}{'gap closed':>12s}" if c_ms else ""
    lines.append(hdr)
    maps = {}

    def area(v):
        v = np.asarray(v, dtype="float64")
        return float(np.nanmean(v)) if v.size else np.nan

    for metric in metrics + ["quantile_distance"]:
        for sname in SEASONS:
            if metric != "quantile_distance" and metric not in ref_m[sname]:
                continue
            if metric == "quantile_distance":
                r_val = 0.0
                nn_vals = [area(np.nanmean(np.abs(m[sname]["_qlev"] - ref_m[sname]["_qlev"]), 0))
                           for m in nn_ms]
                c_vals = [area(np.nanmean(np.abs(m[sname]["_qlev"] - ref_m[sname]["_qlev"]), 0))
                          for m in c_ms]
                nn_map = np.nanmean([np.nanmean(np.abs(m[sname]["_qlev"] - ref_m[sname]["_qlev"]), 0)
                                     for m in nn_ms], axis=0)
            else:
                r_val = area(ref_m[sname][metric])
                nn_vals = [area(m[sname][metric]) for m in nn_ms]
                c_vals = [area(m[sname][metric]) for m in c_ms]
                nn_map = np.nanmean([m[sname][metric] for m in nn_ms], axis=0)
                maps[f"ref_{metric}_{sname}"] = ref_m[sname][metric]
                if c_ms:
                    maps[f"coarse_{metric}_{sname}"] = np.nanmean(
                        [m[sname][metric] for m in c_ms], axis=0)
            maps[f"nn_{metric}_{sname}"] = nn_map
            nn_mean = float(np.nanmean(nn_vals))
            nn_std = float(np.nanstd(nn_vals)) if len(nn_vals) > 1 else np.nan
            c_mean = float(np.nanmean(c_vals)) if c_vals else np.nan
            if metric == "quantile_distance":
                gc = (1 - nn_mean / c_mean) if c_vals and c_mean > 0 else np.nan
            else:
                gc = float(gap_closed(nn_mean, r_val, c_mean, a.fgc_min_gap)) if c_vals else np.nan
            line = f"{metric:<28s}{sname:>7s}{r_val:12.4f}{nn_mean:12.4f}{nn_std:10.4f}"
            line += f"{c_mean:12.4f}{gc:12.3f}" if c_ms else ""
            lines.append(line)
            for i, v in enumerate(nn_vals):
                rows.append(dict(metric=metric, season=sname, source="nn",
                                 member=members[i], value=v))
            for i, v in enumerate(c_vals):
                rows.append(dict(metric=metric, season=sname, source="coarse",
                                 member=members[i], value=v))
            rows.append(dict(metric=metric, season=sname, source="reference",
                             member=None, value=r_val))

    text = "\n".join(lines)
    print(text)
    (out_dir / f"{a.tag}_climate_stats.txt").write_text(text + "\n")
    pd.DataFrame(rows).to_csv(out_dir / f"{a.tag}_climate_members.csv", index=False)

    # ---- maps -------------------------------------------------------------
    try:
        import xarray as xr
        full = {}
        for k, v in maps.items():
            m = np.full(mask.size, np.nan, dtype="float32")
            m[mask] = np.asarray(v, dtype="float32")
            full[k] = xr.DataArray(m.reshape(shape), dims=("lat", "lon"),
                                   coords={"lat": lat, "lon": lon})
        xr.Dataset(full).to_netcdf(out_dir / f"{a.tag}_climate_maps.nc")
    except Exception as e:
        print(f"WARNING: maps not written ({e})")

    # ---- summary figure ----------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df = pd.DataFrame(rows)
        show = ["mean", "std", f"q{quantiles[-1] * 100:g}"]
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
            ax.errorbar(x - 0.12, [v.mean() for v in nn_v],
                        yerr=[v.std() if len(v) > 1 else 0 for v in nn_v],
                        fmt="o", color="C0", label="NN (members)")
            if c_ms:
                c_v = [sub[(sub.source == "coarse") & (sub.season == s)].value.mean() for s in seasons]
                ax.plot(x + 0.12, c_v, "s", color="C1", label="coarse input")
            ax.set_xticks(x)
            ax.set_xticklabels(seasons)
            ax.set_title(metric)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{a.tag}: climate comparison (area means)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{a.tag}_climate_summary.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"WARNING: figure not written ({e})")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
