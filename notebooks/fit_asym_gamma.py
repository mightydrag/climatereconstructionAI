#!/usr/bin/env python3
"""Fit the per-cell gamma distributions of wet-day precipitation used by the
ASYM loss (climatereconstructionai/loss/asym_loss.py, --asym-params).

    python3 notebooks/fit_asym_gamma.py \\
        --target "/work/uo1075/u244085/cerra_data/tp/cerra_dm_tp_{year}_remapcon_land_thr0.5_ceu_0125deg.nc" \\
        --years 1985-2005 --var tp --out data/asym_tp_ceu_0125deg.npz

For every grid cell a gamma distribution is fitted (scipy.stats.gamma.fit) to
the days with precipitation >= --wet-threshold (1 mm as in the reference
code). Default: one fit per cell on all training years pooled; --per-year fits
each year separately and averages the parameters (the reference procedure,
~N_years times slower). Cells with fewer than --min-wet wet days get NaN
(the loss then gives them weight ~0). Output: npz with shape, loc, scale
(lat, lon), lat, lon, and the fit settings.
"""
import argparse
import glob

import numpy as np
import scipy.stats
import xarray as xr


def expand_years(spec):
    years = []
    for part in spec.split(","):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            years += list(range(min(a, b), max(a, b) + 1))
        else:
            years.append(int(part))
    return years


def fit_cell(x, thr, min_wet):
    x = x[np.isfinite(x)]
    x = x[x >= thr]
    if x.size < min_wet:
        return np.nan, np.nan, np.nan
    try:
        shape, loc, scale = scipy.stats.gamma.fit(x)
    except Exception:
        return np.nan, np.nan, np.nan
    return shape, loc, scale


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="target file template with {year} (glob ok)")
    ap.add_argument("--years", required=True, help="training years, e.g. 1985-2005")
    ap.add_argument("--var", default="tp")
    ap.add_argument("--wet-threshold", type=float, default=1.0)
    ap.add_argument("--min-wet", type=int, default=20)
    ap.add_argument("--per-year", action="store_true",
                    help="fit per year and average (reference procedure); default: pooled")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    years = expand_years(a.years)
    files = []
    for y in years:
        hits = sorted(glob.glob(a.target.format(year=y)))
        if not hits:
            raise SystemExit(f"no file for {y}: {a.target.format(year=y)}")
        files.append(hits[0])

    def fit_array(da):
        lat_n = next(d for d in da.dims if d.lower().startswith("lat"))
        lon_n = next(d for d in da.dims if d.lower().startswith("lon"))
        arr = da.transpose("time", lat_n, lon_n).values.astype("f8")
        out = np.apply_along_axis(lambda v: np.array(fit_cell(v, a.wet_threshold, a.min_wet)),
                                  0, arr)                      # (3, lat, lon)
        return out, da[lat_n].values, da[lon_n].values

    if a.per_year:
        params = []
        for f in files:
            print(f"fitting {f}")
            with xr.open_dataset(f) as ds:
                p, lat, lon = fit_array(ds[a.var].load())
            params.append(p)
        params = np.nanmean(np.stack(params), axis=0)
    else:
        print(f"loading {len(files)} files ...")
        ds = xr.open_mfdataset(files, combine="by_coords")
        p_all, lat, lon = fit_array(ds[a.var].load())
        params = p_all

    shape, loc, scale = params
    ok = np.isfinite(shape)
    print(f"fitted {ok.sum()} of {ok.size} cells; shape median {np.nanmedian(shape):.2f}, "
          f"scale median {np.nanmedian(scale):.2f} mm")
    np.savez(a.out, shape=shape.astype("f4"), loc=loc.astype("f4"), scale=scale.astype("f4"),
             lat=lat, lon=lon, wet_threshold=a.wet_threshold, years=np.array(years),
             per_year=a.per_year)
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
