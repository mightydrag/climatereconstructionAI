"""Compare downscaled fields with a station time series (e.g. Hamburg).

Reads a station series -- a DWD CDC daily climate file
(produkt_klima_tag_*.txt: ';'-separated, MESS_DATUM = yyyymmdd, -999 =
missing) or any CSV with a date and a value column -- and the downscaled
fields at the station: the nearest grid cell, or the mean over all cells
within --radius-km (great circle). Optionally also a gridded reference
(CERRA, HYRAS, ...) and the coarse input at the same place, so the station's
representativeness is visible (a 0.1 deg cell mean is not a point: even a
perfect model has less day-to-day variance than a rain gauge).

Two modes:
  paired   (CERRA- or reanalysis-driven runs, same real days): per season
           n, bias, RMSE, MAE, correlation, std ratio; precipitation also
           wet-day frequencies and the Peirce skill score of wet/dry days.
           Each source (NN, gridded reference, coarse input) against the
           station.
  climate  (MPI-GE and other free-running models): distributions only, per
           season: mean, std, quantiles, wet-day frequency; members as
           mean (std). Nothing is matched day by day.

DWD station variables (daily KL, column names in the file): TMK (mean T,
degC), TXK (max), TNK (min), RSK (precipitation, mm), UPM (relative humidity,
%), VPM (vapour pressure, hPa); TD = dewpoint from VPM with the FAO-56 curve.
Temperatures are converted to K when the model is in K (auto from the
units attribute; --model-units to force). Check the precipitation day of
the station (DWD: the day's total is dated by the measurement convention of
the network) against the daily window of the model; --shift-days moves the
station series.

Outputs (--out-dir): <tag>_station_stats.txt, <tag>_station_series.csv
(paired mode), <tag>_station.png.

Example (Hamburg, paired, CERRA-driven test years):
    python notebooks/station_evaluation.py --station-file produkt_klima_tag_..._01975.txt \\
        --station-var TMK --lat 53.63 --lon 9.99 --name Hamburg \\
        --nn "<run>/data/cerra_dm_t2m_ger_{year}_crai_output.nc" --var-file-nn 2t \\
        --gridded-ref "/work/.../cerra_data/t2m/cerra_dm_t2m_{year}_remapcon_land_thr0.5_ger_01deg.nc" \\
        --years 2015-2020 --mode paired --out-dir <run>/analysis --tag t2m_hamburg
(use the station's own coordinates from the DWD station list.)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = {"ANN": tuple(range(1, 13)), "DJF": (12, 1, 2), "MAM": (3, 4, 5),
           "JJA": (6, 7, 8), "SON": (9, 10, 11)}
DWD_TEMP = {"TMK", "TXK", "TNK", "TGK", "TD"}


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


def dewpoint_from_vapour_pressure(vp_hpa):
    """FAO-56 curve inverted: Td (degC) from the actual vapour pressure (hPa)."""
    ea = np.asarray(vp_hpa, dtype="float64") / 10.0
    with np.errstate(divide="ignore", invalid="ignore"):
        l = np.log(ea / 0.6108)
        return 237.3 * l / (17.27 - l)


def read_station(path, var, date_col=None, value_col=None, sep=None):
    """pandas Series indexed by day (DatetimeIndex), NaN for missing."""
    path = Path(path)
    if date_col is None:   # DWD CDC daily KL format
        df = pd.read_csv(path, sep=";", skipinitialspace=True, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        dates = pd.to_datetime(df["MESS_DATUM"].str.strip(), format="%Y%m%d")

        def col(name):
            v = pd.to_numeric(df[name].str.strip(), errors="coerce")
            return v.where(v > -999)

        if var == "TD":
            vals = dewpoint_from_vapour_pressure(col("VPM"))
        else:
            vals = col(var)
        s = pd.Series(np.asarray(vals, dtype="float64"), index=dates)
    else:
        df = pd.read_csv(path, sep=sep or ",")
        s = pd.Series(pd.to_numeric(df[value_col], errors="coerce").values,
                      index=pd.to_datetime(df[date_col]))
    s = s[~s.index.duplicated()].sort_index()
    s.index = s.index.normalize()
    return s


def day_axis(times, year, n):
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


def haversine_km(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = (np.sin((lat2 - lat1) * r / 2) ** 2
         + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def cell_weights(lat, lon, plat, plon, radius_km):
    """Boolean selection (lat x lon) of the nearest cell or the cells within
    radius_km of the point."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    d = haversine_km(la, lo, plat, plon)
    if radius_km and radius_km > 0:
        sel = d <= radius_km
        if sel.any():
            return sel
    sel = np.zeros_like(d, dtype=bool)
    sel[np.unravel_index(np.nanargmin(d), d.shape)] = True
    return sel


def model_series(pattern, years, var_file, plat, plon, radius_km, member=None,
                 to_kelvin_if_celsius=False):
    """Area-mean (or nearest-cell) daily series of a gridded file set at the
    point; returns (Series, units)."""
    import xarray as xr
    parts, units = [], ""
    for year in years:
        fn = pattern.format(year=year, member=member if member is not None else "")
        try:
            ds = xr.open_dataset(fn, use_cftime=True)
        except Exception:
            ds = xr.open_dataset(fn, decode_times=False)
        name = var_file or [v for v in ds.data_vars if ds[v].ndim >= 3][0]
        da = ds[name].squeeze(drop=True)
        tdim = [d for d in da.dims if "time" in d.lower()][0]
        lat_n = [d for d in da.dims if d.lower() in ("lat", "latitude")][0]
        lon_n = [d for d in da.dims if d.lower() in ("lon", "longitude")][0]
        da = da.transpose(tdim, lat_n, lon_n)
        sel = cell_weights(da[lat_n].values, da[lon_n].values, plat, plon, radius_km)
        vals = da.values[:, sel]
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                v = np.nanmean(vals, axis=1)
        units = str(da.attrs.get("units", "")).strip()
        parts.append(pd.Series(v.astype("float64"),
                               index=day_axis(da[tdim].values, year, len(v))))
        ds.close()
    s = pd.concat(parts)
    return s[~s.index.duplicated()].sort_index(), units


def paired_stats(model, obs, precip, wet_thr):
    j = pd.concat([model.rename("m"), obs.rename("o")], axis=1).dropna()
    out = {"n": len(j)}
    if len(j) < 3:
        return out
    e = j.m - j.o
    out.update(bias=e.mean(), rmse=float(np.sqrt((e ** 2).mean())), mae=e.abs().mean(),
               corr=float(np.corrcoef(j.m, j.o)[0, 1]),
               std_ratio=j.m.std() / j.o.std() if j.o.std() > 0 else np.nan)
    if precip:
        wm, wo = j.m >= wet_thr, j.o >= wet_thr
        out.update(wet_freq_model=wm.mean(), wet_freq_obs=wo.mean())
        h, m, f, c = (wm & wo).sum(), (~wm & wo).sum(), (wm & ~wo).sum(), (~wm & ~wo).sum()
        pod = h / (h + m) if h + m else np.nan
        pofd = f / (f + c) if f + c else np.nan
        out["pss_wet"] = pod - pofd
    return out


def dist_stats(s, quantiles, precip, wet_thr):
    s = s.dropna()
    out = {"n": len(s), "mean": s.mean(), "std": s.std()}
    for q in quantiles:
        out[f"q{q * 100:g}"] = s.quantile(q)
    if precip:
        out["wet_day_freq"] = (s >= wet_thr).mean()
        wet = s[s >= wet_thr]
        out["wet_day_intensity"] = wet.mean() if len(wet) else np.nan
    return out


def season_slice(s, months):
    return s[s.index.month.isin(months)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--station-file", required=True)
    p.add_argument("--station-var", default="TMK",
                   help="DWD column (TMK, TXK, TNK, RSK, UPM, VPM) or TD (dewpoint from VPM)")
    p.add_argument("--csv-date-col", default=None, help="Generic CSV: date column")
    p.add_argument("--csv-value-col", default=None, help="Generic CSV: value column")
    p.add_argument("--csv-sep", default=None)
    p.add_argument("--station-units", default=None,
                   help="degC, K, mm, ... (default: degC for DWD temperatures)")
    p.add_argument("--shift-days", type=int, default=0,
                   help="Move the station dates by this many days (precipitation day)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--name", default="station")
    p.add_argument("--radius-km", type=float, default=0.0,
                   help="0 = nearest grid cell; > 0 = mean over the cells within it")
    p.add_argument("--nn", required=True, help="NN file pattern ({year}, {member})")
    p.add_argument("--var-file-nn", default=None)
    p.add_argument("--members", default="", help="e.g. 1-30 (climate mode)")
    p.add_argument("--member-format", default="{}")
    p.add_argument("--gridded-ref", default=None,
                   help="Optional gridded reference pattern ({year}), e.g. CERRA or HYRAS")
    p.add_argument("--var-file-ref", default=None)
    p.add_argument("--coarse", default=None, help="Optional coarse-input pattern ({year}, {member})")
    p.add_argument("--var-file-coarse", default=None)
    p.add_argument("--years", required=True)
    p.add_argument("--mode", choices=("paired", "climate"), required=True)
    p.add_argument("--model-units", default=None, help="Force K or degC for the model")
    p.add_argument("--precip", action="store_true", help="default: on for RSK")
    p.add_argument("--wet-threshold", type=float, default=1.0)
    p.add_argument("--quantiles", default="0.02,0.1,0.5,0.9,0.98")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)
    precip = a.precip or a.station_var.upper() == "RSK"
    years = parse_years(a.years)
    quantiles = [float(q) for q in a.quantiles.split(",") if q.strip()]
    tag = a.tag or f"{a.name}_{a.station_var}"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    obs = read_station(a.station_file, a.station_var.upper(), a.csv_date_col,
                       a.csv_value_col, a.csv_sep)
    if a.shift_days:
        obs.index = obs.index + pd.Timedelta(days=a.shift_days)
    obs = obs[obs.index.year.isin(years)]
    st_units = a.station_units or ("degC" if a.station_var.upper() in DWD_TEMP else "")

    members = ([a.member_format.format(m) for m in parse_years(a.members)]
               if a.members else [None])
    sources = {}
    units = {}
    for mem in members:
        s, u = model_series(a.nn, years, a.var_file_nn, a.lat, a.lon, a.radius_km, mem)
        sources.setdefault("NN", []).append(s)
        units["NN"] = u
        if a.coarse:
            s, u = model_series(a.coarse, years, a.var_file_coarse, a.lat, a.lon,
                                a.radius_km, mem)
            sources.setdefault("coarse input", []).append(s)
            units["coarse input"] = u
    if a.gridded_ref:
        s, u = model_series(a.gridded_ref, years, a.var_file_ref, a.lat, a.lon, a.radius_km)
        sources["gridded reference"] = [s]
        units["gridded reference"] = u

    # station temperatures in degC -> K when the model is in K
    model_k = (a.model_units or units.get("NN", "")).strip().lower() in ("k", "kelvin")
    if st_units.lower() in ("degc", "c", "celsius") and model_k:
        obs = obs + 273.15
    for k in sources:
        u = units.get(k, "").strip().lower()
        if model_k and u in ("degc", "c", "celsius", "°c"):
            sources[k] = [s + 273.15 for s in sources[k]]

    lines = [f"Station evaluation: {a.name} ({a.lat:.4f}N, {a.lon:.4f}E), {a.station_var}, "
             f"{'nearest cell' if not a.radius_km else f'cells within {a.radius_km:g} km'}, "
             f"years {years[0]}-{years[-1]}, mode {a.mode}, {len(members)} member(s)", ""]
    series_out = {"station": obs}
    if a.mode == "paired":
        lines.append("Each source against the station, matched day by day.")
        keys = ["n", "bias", "rmse", "mae", "corr", "std_ratio"] + (
            ["wet_freq_model", "wet_freq_obs", "pss_wet"] if precip else [])
        lines.append(f"{'source':<20s}{'season':>7s}" + "".join(f"{k:>12s}" for k in keys))
        for src, lst in sources.items():
            for i, s in enumerate(lst):
                label = src if len(lst) == 1 else f"{src} {members[i]}"
                series_out[label] = s
                for sname, mons in SEASONS.items():
                    st = paired_stats(season_slice(s, mons), season_slice(obs, mons),
                                      precip, a.wet_threshold)
                    lines.append(f"{label:<20s}{sname:>7s}" + "".join(
                        f"{st.get(k, np.nan):12.4f}" if k != "n" else f"{st.get('n', 0):12d}"
                        for k in keys))
        pd.DataFrame(series_out).to_csv(out / f"{tag}_station_series.csv")
    else:
        lines.append("Distributions only (no day-by-day matching); members: mean (std) of "
                     "the member values.")
        keys = ["mean", "std"] + [f"q{q * 100:g}" for q in quantiles] + (
            ["wet_day_freq", "wet_day_intensity"] if precip else [])
        lines.append(f"{'source':<20s}{'season':>7s}" + "".join(f"{k:>16s}" for k in keys))
        for sname, mons in SEASONS.items():
            st = dist_stats(season_slice(obs, mons), quantiles, precip, a.wet_threshold)
            lines.append(f"{'station':<20s}{sname:>7s}" + "".join(
                f"{st.get(k, np.nan):16.4f}" for k in keys))
            for src, lst in sources.items():
                vals = [dist_stats(season_slice(s, mons), quantiles, precip, a.wet_threshold)
                        for s in lst]
                cells = []
                for k in keys:
                    v = np.array([x.get(k, np.nan) for x in vals], dtype="float64")
                    cells.append(f"{np.nanmean(v):9.4f}" + (f" ({np.nanstd(v):.3f})"
                                                            if len(v) > 1 else " " * 7))
                lines.append(f"{src:<20s}{sname:>7s}" + "".join(f"{c:>16s}" for c in cells))
    text = "\n".join(lines)
    print(text)
    (out / f"{tag}_station_stats.txt").write_text(text + "\n")

    # figure: paired -> last year as a time series + scatter; climate ->
    # mean seasonal cycle (monthly means) with the member range
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        if a.mode == "paired":
            y = years[-1]
            ax = axes[0]
            ax.plot(obs[obs.index.year == y], "k-", lw=1, label="station")
            for i, (src, lst) in enumerate(sources.items()):
                s = lst[0]
                ax.plot(s[s.index.year == y], lw=1, color=f"C{i}", label=src)
            ax.set_title(f"{a.name}, {y}")
            ax.legend(fontsize=8)
            ax = axes[1]
            s = sources["NN"][0]
            j = pd.concat([s.rename("m"), obs.rename("o")], axis=1).dropna()
            ax.plot(j.o, j.m, ".", ms=2, alpha=0.5)
            lim = [np.nanmin(j.values), np.nanmax(j.values)] if len(j) else [0, 1]
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.set_xlabel("station")
            ax.set_ylabel("NN")
            ax.set_title("NN vs station (all days)")
        else:
            months = np.arange(1, 13)
            ax = axes[0]
            ax.plot(months, [obs[obs.index.month == m].mean() for m in months], "k-o",
                    label="station")
            for i, (src, lst) in enumerate(sources.items()):
                cyc = np.array([[s[s.index.month == m].mean() for m in months] for s in lst])
                ax.plot(months, cyc.mean(0), "-o", color=f"C{i}", label=src)
                if len(lst) > 1:
                    ax.fill_between(months, cyc.min(0), cyc.max(0), color=f"C{i}", alpha=0.2)
            ax.set_xticks(months)
            ax.set_title(f"{a.name}: mean seasonal cycle")
            ax.legend(fontsize=8)
            ax = axes[1]
            qs = np.linspace(0.01, 0.99, 99)
            ax.plot(np.quantile(obs.dropna(), qs), np.quantile(obs.dropna(), qs), "k--", lw=0.8)
            for i, (src, lst) in enumerate(sources.items()):
                for s in lst:
                    ax.plot(np.quantile(obs.dropna(), qs), np.quantile(s.dropna(), qs),
                            color=f"C{i}", lw=0.8, alpha=0.6)
            ax.set_xlabel("station quantiles")
            ax.set_ylabel("model quantiles")
            ax.set_title("QQ (all days)")
        fig.tight_layout()
        fig.savefig(out / f"{tag}_station.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"WARNING: figure not written ({e})")


if __name__ == "__main__":
    main()
