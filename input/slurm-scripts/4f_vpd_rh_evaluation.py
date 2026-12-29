#!/usr/bin/env python3
"""Evaluate VPD derived from the t2min, t2max and relative humidity outputs
of three individual runs against a target VPD.

The NN output of a run does not contain VPD directly; this script combines,
per year, the t2min, t2max and relative_humidity output files of three
separate runs (one per variable, possibly different experiments) and computes
VPD after FAO-56 (Allen et al. 1998):

    es  = (e0(Tmax) + e0(Tmin)) / 2          (Eq. 12, T in degC)
    ea  = rh/100 * es                         (rh in %)
    VPD = es - ea                             (clipped at 0), in kPa

The derived VPD is compared with the target (reference) VPD: pooled and per-cell
bias / RMSE / MAE / correlation, written to <out-dir>/vpd_rh_summary.json and
<out-dir>/vpd_rh_maps.nc; the per-year derived fields go to
<out-dir>/vpd_rh_nn/vpd_<year>.nc.

Example (CERRA-style per-year output files, one run per variable, years
2016-2020):

    python3 input/slurm-scripts/4f_vpd_rh_evaluation.py \
        --years 2016-2020 \
        --tmin-pattern "/runs/tmin_run/eval/*_t2min_*_{year}_*_output.nc" \
        --tmax-pattern "/runs/tmax_run/eval/*_t2max_*_{year}_*_output.nc" \
        --rh-pattern   "/runs/rh_run/eval/*_relative_humidity_*_{year}_*_output.nc" \
        --vpd-ref-pattern "/data/test/vpd/cerra_dm_vpd_ger_{year}.nc" \
        --out-dir evaluations/vpd_rh_2016-2020

Each pattern must contain the token {year} (glob characters allowed); exactly
one file must match per year. Variable names default to the file's only data
variable, override with --tmin-var/--tmax-var/--rh-var/--vpd-ref-var.
Temperatures in Kelvin are recognised by the units attribute or by the
values (median > 150), as in the 4a --derive-vpd path; RH in % likewise
(--rh-unit auto|percent|fraction); the reference VPD is converted to kPa
from its units attribute (kPa/Pa/hPa).
"""

import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]

# FAO-56 vapour pressure / VPD (utils/humidity.py), loaded by path so the
# compute node does not need the package (torch); same for paper_metrics.
hum = None
try:
    _spec = importlib.util.spec_from_file_location(
        "humidity",
        REPO_ROOT / "climatereconstructionai" / "utils" / "humidity.py")
    hum = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(hum)
except Exception as exc:
    raise SystemExit(f"could not load humidity module: {exc}")


def parse_years(spec):
    years = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            years.extend(range(int(a), int(b) + 1))
        else:
            years.append(int(tok))
    if not years:
        raise ValueError(f"no years in {spec!r}")
    return sorted(set(years))


def one_file(pattern, year):
    matches = sorted(glob.glob(pattern.replace("{year}", str(year))))
    if not matches:
        raise FileNotFoundError(
            f"no file matches {pattern!r} for year {year}")
    if len(matches) > 1:
        print(f"WARNING: {len(matches)} files match {pattern!r} for year "
              f"{year}; using the first: {matches[0]}")
    return matches[0]


def load_field(path, var):
    with xr.open_dataset(path) as ds:
        name = var or next(iter(ds.data_vars))
        return ds[name].load(), str(ds[name].attrs.get("units", "")).strip().lower()


def to_celsius(da, unit):
    if unit in ("k", "kelvin"):
        return da - 273.15, True
    if unit in ("c", "degc", "deg_c", "celsius", "degree_celsius",
                "degrees_celsius", "°c"):
        return da, False
    vals = da.values[np.isfinite(da.values)]
    return (da - 273.15, True) if vals.size and np.median(vals) > 150 else (da, False)


def rh_fraction(da, unit, mode):
    """Relative humidity as a 0..1 fraction. mode: auto|percent|fraction."""
    if mode == "fraction":
        return da
    if mode == "percent":
        return da / 100.0
    if unit in ("%", "percent", "percentage"):
        return da / 100.0
    if unit in ("1", "fraction", "0-1"):
        return da
    vals = da.values[np.isfinite(da.values)]
    return da / 100.0 if vals.size and np.median(vals) > 1.5 else da


def ref_vpd_kpa(da, unit):
    if unit in ("kpa", "kilopascal", "kilopascals"):
        return da
    if unit in ("pa", "pascal", "pascals"):
        return da / 1000.0
    if unit in ("hpa", "hectopascal", "hectopascals", "mbar", "millibar"):
        return da / 10.0
    vals = da.values[np.isfinite(da.values)]
    return da / 1000.0 if vals.size and np.median(vals) > 10 else da


def detect_spatial_names(ds):
    lat = next((d for d in ("lat", "latitude", "y")
                if d in ds.dims or d in ds.coords), None)
    lon = next((d for d in ("lon", "longitude", "x")
                if d in ds.dims or d in ds.coords), None)
    if lat is None or lon is None:
        raise ValueError(f"could not detect spatial dims of {ds}")
    return lat, lon


def main():
    p = argparse.ArgumentParser(
        description="VPD from t2min+t2max of one run and RH of another run, "
                    "evaluated against a target VPD (FAO-56)")
    p.add_argument("--years", required=True,
                   help="comma-separated years or range, e.g. 2016-2020")
    p.add_argument("--tmin-pattern", required=True,
                   help="glob of the t2min NN output files, with {year}")
    p.add_argument("--tmax-pattern", required=True,
                   help="glob of the t2max NN output files, with {year}")
    p.add_argument("--rh-pattern", required=True,
                   help="glob of the relative_humidity NN output files, with {year}")
    p.add_argument("--vpd-ref-pattern", required=True,
                   help="glob of the target VPD files, with {year}")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tmin-var", default="", help="variable name in the t2min files")
    p.add_argument("--tmax-var", default="", help="variable name in the t2max files")
    p.add_argument("--rh-var", default="", help="variable name in the RH files")
    p.add_argument("--vpd-ref-var", default="", help="variable name in the target VPD files")
    p.add_argument("--rh-unit", choices=("auto", "percent", "fraction"),
                   default="auto",
                   help="RH unit of the input files (default auto: units "
                        "attribute, else median > 1.5 means percent)")
    p.add_argument("--no-write-nn", action="store_true",
                   help="do not write the per-year derived VPD files")
    args = p.parse_args()

    years = parse_years(args.years)
    out_dir = Path(args.out_dir)
    nn_dir = out_dir / "vpd_rh_nn"
    if not args.no_write_nn:
        nn_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # per-cell moment accumulators over all years: n, sum err, sum err^2,
    # sum |err|, sum ref, sum ref^2, sum nn, sum nn^2, sum nn*ref
    acc = None
    lat_n = lon_n = None
    rows = []
    for y in years:
        f_tmin = one_file(args.tmin_pattern, y)
        f_tmax = one_file(args.tmax_pattern, y)
        f_rh = one_file(args.rh_pattern, y)
        f_ref = one_file(args.vpd_ref_pattern, y)
        tmin, u1 = load_field(f_tmin, args.tmin_var)
        tmax, u2 = load_field(f_tmax, args.tmax_var)
        rh, u3 = load_field(f_rh, args.rh_var)
        ref, u4 = load_field(f_ref, args.vpd_ref_var)
        tmin_c, k1 = to_celsius(tmin, u1)
        tmax_c, k2 = to_celsius(tmax, u2)
        print(f"{y}: tmin {f_tmin} ({'K' if k1 else 'C'}), tmax {f_tmax} "
              f"({'K' if k2 else 'C'}), rh {f_rh} (unit {u3 or 'auto'}), "
              f"ref {f_ref} (unit {u4 or 'auto'})")
        rh_frac = rh_fraction(rh, u3, args.rh_unit)
        ref_kpa = ref_vpd_kpa(ref, u4)
        tmax_c, tmin_c, rh_frac, ref_kpa = xr.align(
            tmax_c, tmin_c, rh_frac, ref_kpa, join="exact")
        vpd = hum.vapour_pressure_deficit_from_rh([tmax_c, tmin_c], rh_frac,
                                                   rh_is_percent=False)
        vpd.name = "vpd"
        vpd.attrs = {"units": "kPa", "long_name": "vapour pressure deficit",
                     "method": "FAO-56 Eq. 11/12 + ea = rh * es",
                     "references": hum.FAO56_REFERENCE}
        if not args.no_write_nn:
            vpd.to_dataset().to_netcdf(nn_dir / f"vpd_{y}.nc")

        lat_n, lon_n = detect_spatial_names(vpd)
        e = (vpd - ref_kpa).where(np.isfinite(vpd) & np.isfinite(ref_kpa))
        nn_v, ref_v = vpd.where(np.isfinite(e)), ref_kpa.where(np.isfinite(e))
        sums = {
            "n": np.isfinite(e).sum(),
            "sum_e": e.sum(), "sum_e2": (e * e).sum(), "sum_ae": np.abs(e).sum(),
            "sum_r": ref_v.sum(), "sum_r2": (ref_v * ref_v).sum(),
            "sum_n": nn_v.sum(), "sum_n2": (nn_v * nn_v).sum(),
            "sum_nr": (nn_v * ref_v).sum(),
        }
        if acc is None:
            acc = {k: v for k, v in sums.items()}
        else:
            for k in acc:
                acc[k] = acc[k] + sums[k]
        n = float(sums["n"])
        rows.append({
            "year": y,
            "rmse": float(np.sqrt(sums["sum_e2"] / n)) if n else float("nan"),
            "bias": float(sums["sum_e"] / n) if n else float("nan"),
            "mae": float(sums["sum_ae"] / n) if n else float("nan"),
            "corr": (float((sums["sum_nr"] - sums["sum_n"] * sums["sum_r"] / n)
                           / np.sqrt((sums["sum_n2"] - sums["sum_n"] ** 2 / n)
                                     * (sums["sum_r2"] - sums["sum_r"] ** 2 / n)))
                     if n > 1 else float("nan")),
            "n": int(n),
        })

    if acc is None or float(acc["n"]) == 0:
        raise SystemExit("no valid (finite) points in any year")

    n = float(acc["n"])
    pooled = {
        "rmse": float(np.sqrt(acc["sum_e2"] / n)),
        "bias": float(acc["sum_e"] / n),
        "mae": float(acc["sum_ae"] / n),
        "corr": float((acc["sum_nr"] - acc["sum_n"] * acc["sum_r"] / n)
                      / np.sqrt((acc["sum_n2"] - acc["sum_n"] ** 2 / n)
                                * (acc["sum_r2"] - acc["sum_r"] ** 2 / n))),
        "n": int(n),
    }
    maps = xr.Dataset({
        "bias": acc["sum_e"] / acc["n"],
        "rmse": np.sqrt(acc["sum_e2"] / acc["n"]),
        "mae": acc["sum_ae"] / acc["n"],
        "corr": ((acc["sum_nr"] - acc["sum_n"] * acc["sum_r"] / acc["n"])
                 / np.sqrt((acc["sum_n2"] - acc["sum_n"] ** 2 / acc["n"])
                           * (acc["sum_r2"] - acc["sum_r"] ** 2 / acc["n"]))),
    })
    maps_path = out_dir / "vpd_rh_maps.nc"
    maps.to_netcdf(maps_path)
    summary = {
        "years": years,
        "patterns": {k: getattr(args, k) for k in
                     ("tmin_pattern", "tmax_pattern", "rh_pattern",
                      "vpd_ref_pattern")},
        "pooled": pooled,
        "per_year": rows,
        "maps": str(maps_path),
    }
    summary_path = out_dir / "vpd_rh_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print("\nVPD (t2min/t2max/RH from three runs) vs target VPD:")
    print(f"  {'year':>6s} {'RMSE':>8s} {'bias':>8s} {'MAE':>8s} {'corr':>7s} {'n':>9s}")
    for r in rows:
        print(f"  {r['year']:>6d} {r['rmse']:8.4f} {r['bias']:+8.4f} "
              f"{r['mae']:8.4f} {r['corr']:7.4f} {r['n']:9d}")
    print(f"  {'pooled':>6s} {pooled['rmse']:8.4f} {pooled['bias']:+8.4f} "
          f"{pooled['mae']:8.4f} {pooled['corr']:7.4f} {pooled['n']:9d}")
    print(f"summary written to {summary_path}")
    print(f"maps written to {maps_path}")


if __name__ == "__main__":
    main()
