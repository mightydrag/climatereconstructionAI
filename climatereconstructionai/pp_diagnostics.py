"""Perfect-prognosis (PP) assumption diagnostics for the predictor transfer.

The downscaling models are trained under perfect prognosis: ERA5 (or CERRA)
predictors paired with CERRA targets, and at inference driven with bias-corrected
MPI-GE predictors (QDM against the same reference). Quesada-Chacon et al. (2023,
Earth's Future, doi:10.1029/2023EF003531) test the three PP assumptions of
Maraun & Widmann (2018) before trusting the projected ensemble. This module
implements the two predictor-side checks on the 2 deg input grid:

1. "the predictors need to be realistically and bias-free simulated" (first PP
   assumption): for every variable and ensemble member, the RAW and the
   QDM-CORRECTED driving fields of the calibration period are compared against the
   reference (ERA5) fields with the portrait-plot metrics of the paper --
   relative mean bias, variance ratio, and the two-sample Kolmogorov-Smirnov
   statistic with its p-value. The ideal values are 0, 1, and "no symbol"
   (p >= 0.05), respectively; the corrected fields should be clearly closer to
   the ideal than the raw ones.

2. "the predictors should explain a large portion of the variability"
   (informativeness; with the third assumption this is time-invariance):
   range coverage -- the fraction of inference-time (driving) values that fall
   inside the [min, max] range of the reference training period, per variable
   (pooled, and per grid cell with --maps-out). A variable whose units or grid
   differ between the datasets (the paper's total-cloud-cover [0,1] vs [0,100]
   anecdote) shows coverage near 0; values of a future climate outside the
   training range show up here as coverage < 1.

Both datasets must be on the same grid (the 2 deg input grid of the model).
All statistics pool all grid cells and time steps of the period (NaNs are
masked); the KS test is subsampled to --ks-max-points values (fixed seed) to
stay fast on 30-year daily fields.

With --category-summary an additional report groups the variables by category
(surface vs upper-air at 850/700/500 hPa, from climatereconstructionai/
variables.py) and compares the member+variable means per group, showing
whether the upper-air MPI fields sit closer to the ERA5 reference than the
surface fields (smaller |rel_bias|, var_ratio nearer 1, higher KS p-value).

Example
-------
  python -m climatereconstructionai.pp_diagnostics \\
      --ref "/work/uo1075/u244085/era5_data/{key}/era5_dm_{var}_*_{reg}_2deg.nc" \\
      --mod "/work/mpige_2deg/{key}/{key}_day_MPI-ESM1-2-LR_historical_*.nc" \\
      --qdm-mod "/work/mpige_2deg_qdm/{key}/{key}_day_MPI-ESM1-2-LR_historical_*_qdm.nc" \\
      --vars 2t:t2m,tp:tp,q:850 --keys auto \\
      --period 1985-2014 --time-floor D \\
      --out pp_diagnostics.csv --maps-out pp_coverage.nc \\
      --category-summary

--vars takes MOD_NAME[:REF_NAME] as in quantile_mapping.ensemble (folder keys of
climatereconstructionai/variables.py work, e.g. --vars t2m,tp reads the files
as 2t,tp). --mod/--qdm-mod are glob templates with {var} (variable name in the
files) and {key} (folder key); ensemble members are grouped by --member-regex
from the file names. The reference template has {var}/{key} but no member.
"""

import argparse
import csv
import os

import numpy as np

from . import variables as vartab
from .quantile_mapping.ensemble import (
    DEFAULT_MEMBER_REGEX,
    expand,
    open_members,
    open_var,
    parse_keys,
    parse_vars,
    parse_years,
    to_datetime_index,
)

PP_REFERENCE = (
    "Maraun, D., & Widmann, M. (2018). Perfect prognosis: Unrealistic, but "
    "useful. Climatic Change, 146(1-2), 71-83. https://doi.org/10.1007/s10584-017-2071-9; "
    "assumption tests as in Quesada-Chacon et al. (2023, "
    "doi:10.1029/2023EF003531), Fig. 4"
)

CSV_FIELDS = [
    "var", "member", "dataset", "n",
    "bias", "rel_bias", "var_ratio", "ks_d", "ks_p", "coverage",
]


# ------------------------------------------------------------ pure stats ---
def _valid(*arrs):
    """Combined mask of finite values of all arrays."""
    mask = np.ones(np.broadcast_shapes(*[a.shape for a in arrs]), dtype=bool)
    for a in arrs:
        mask &= np.isfinite(a)
    return mask


def mean_bias(ref, x):
    """Pooled mean(x) - mean(ref) over the valid values (NaN-safe)."""
    m = _valid(ref, x)
    if not m.any():
        return np.nan
    return float(np.mean(x[m]) - np.mean(ref[m]))


def relative_mean_bias(ref, x, floor=1e-12):
    """(mean(x) - mean(ref)) / |mean(ref)|, NaN where |mean(ref)| < floor.

    The paper's relative mean bias; undefined for near-zero-mean variables
    (e.g. u/v wind components) -- use mean_bias there.
    """
    m = _valid(ref, x)
    if not m.any():
        return np.nan
    mr = float(np.mean(ref[m]))
    if abs(mr) < floor:
        return np.nan
    return float((np.mean(x[m]) - mr) / abs(mr))


def variance_ratio(ref, x):
    """Pooled var(x) / var(ref) (population variance, NaN-safe)."""
    m = _valid(ref, x)
    if m.sum() < 2:
        return np.nan
    vr = float(np.var(ref[m]))
    if vr == 0.0:
        return np.nan
    return float(np.var(x[m]) / vr)


def ks_2samp(ref, x, max_points=None, seed=0):
    """Two-sample Kolmogorov-Smirnov (D, p) of the pooled valid values.

    With max_points set, both samples are subsampled to that size (fixed seed)
    before the test, to keep it fast on 30-year daily fields; the statistic of
    the subsample is an unbiased estimate of the full-sample one at that size.
    """
    from scipy import stats

    m = _valid(ref, x)
    r, v = ref[m], x[m]
    if max_points is not None and (len(r) > max_points or len(v) > max_points):
        rng = np.random.default_rng(seed)
        if len(r) > max_points:
            r = rng.choice(r, max_points, replace=False)
        if len(v) > max_points:
            v = rng.choice(v, max_points, replace=False)
    if len(r) == 0 or len(v) == 0:
        return np.nan, np.nan
    res = stats.ks_2samp(r, v)
    return float(res.statistic), float(res.pvalue)


def range_coverage(ref, x):
    """Fraction of the valid values of x inside [min(ref), max(ref)]."""
    mr = _valid(ref)
    if not mr.any():
        return np.nan
    lo, hi = float(np.min(ref[mr])), float(np.max(ref[mr]))
    mx = _valid(x)
    if not mx.any():
        return np.nan
    return float(np.mean((x[mx] >= lo) & (x[mx] <= hi)))


def range_coverage_per_cell(ref, x):
    """Per-cell fraction of valid x inside the cell's [min(ref), max(ref)]."""
    ref2, x2 = np.broadcast_arrays(ref, x)
    valid = np.isfinite(ref2) & np.isfinite(x2)
    lo = np.nanmin(np.where(np.isfinite(ref2), ref2, np.nan), axis=0)
    hi = np.nanmax(np.where(np.isfinite(ref2), ref2, np.nan), axis=0)
    inside = valid & (x2 >= lo) & (x2 <= hi)
    n = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = np.where(n > 0, inside.sum(axis=0) / np.maximum(n, 1), np.nan)
    return cov


def diagnose_pair(ref, x, ks_max_points=None, seed=0):
    """All diagnostic metrics of one driving field against the reference."""
    m = _valid(ref, x)
    ks_d, ks_p = ks_2samp(ref, x, max_points=ks_max_points, seed=seed)
    return {
        "n": int(m.sum()),
        "bias": mean_bias(ref, x),
        "rel_bias": relative_mean_bias(ref, x),
        "var_ratio": variance_ratio(ref, x),
        "ks_d": ks_d,
        "ks_p": ks_p,
        "coverage": range_coverage(ref, x),
    }


def diagnose_variable(var, ref, raw_members, qdm_members=None, ks_max_points=None):
    """Rows (CSV_FIELDS) for one variable: every raw and corrected member."""
    rows = []
    datasets = [("raw", raw_members)]
    if qdm_members:
        datasets.append(("qdm", qdm_members))
    for dataset, members in datasets:
        for member in sorted(members):
            stats = diagnose_pair(ref, members[member], ks_max_points)
            rows.append(dict(var=var, member=member, dataset=dataset, **stats))
    return rows


# ------------------------------------------------------------------- I/O ---
def _load_reference(args, ref_name, key, years):
    ref = open_var(expand(args.ref, ref_name, key), ref_name, years, args.time_floor)
    if ref.ndim != 3 or ref.dims[0] != "time":
        raise ValueError("reference must be (time, lat, lon), got {}".format(ref.dims))
    return ref


def _common_time(ref, members):
    common = to_datetime_index(ref)
    for da in members.values():
        common = common.intersection(to_datetime_index(da))
    if len(common) == 0:
        raise RuntimeError("No common time steps of reference and members (different "
                           "time stamps per day? try --time-floor D)")
    return common


def run_diagnostics(args):
    """All rows (list of dicts) plus the per-cell coverage maps."""
    keys = parse_keys(args.keys)
    var_map = parse_vars(args.vars)
    years = parse_years(args.period)
    rows, maps = [], {}
    for mod_name, ref_name in var_map.items():
        print("=== {} (reference: {}) ===".format(mod_name, ref_name))
        key = keys.get(mod_name)
        ref = _load_reference(args, ref_name, key, years)
        raw = open_members(args.mod, mod_name, args.member_regex, years,
                           args.time_floor, key)
        qdm = None
        if args.qdm_mod:
            qdm = open_members(args.qdm_mod, mod_name, args.member_regex, years,
                               args.time_floor, key)
            missing = sorted(set(raw) - set(qdm))
            if missing:
                print("  WARNING: no corrected files for member(s) {}".format(
                    ", ".join(missing)))
            extra = sorted(set(qdm) - set(raw))
            if extra:
                print("  WARNING: ignoring corrected member(s) without raw files: "
                      "{}".format(", ".join(extra)))
            qdm = {k: v for k, v in qdm.items() if k in raw}
        common = _common_time(ref, raw)
        for da in ([*raw.values()] + ([*qdm.values()] if qdm else [])):
            if da.shape[1:] != ref.shape[1:]:
                raise ValueError("grid {} != reference grid {}: regrid to the same "
                                 "grid first".format(da.shape[1:], ref.shape[1:]))
        print("  {} members x {} common steps ({} .. {})".format(
            len(raw), len(common), common[0].date(), common[-1].date()))
        ref_v = ref.sel(time=common).values.astype(np.float64)
        raw_v = {m: da.sel(time=common).values.astype(np.float64)
                 for m, da in raw.items()}
        qdm_v = ({m: da.sel(time=common).values.astype(np.float64)
                  for m, da in qdm.items()} if qdm else None)
        rows += diagnose_variable(mod_name, ref_v, raw_v, qdm_v,
                                  ks_max_points=args.ks_max_points)
        if args.maps_out:
            cov_raw = {m: range_coverage_per_cell(ref_v, x)
                       for m, x in raw_v.items()}
            maps[mod_name] = {"raw": cov_raw}
            if qdm_v:
                maps[mod_name]["qdm"] = {m: range_coverage_per_cell(ref_v, x)
                                        for m, x in qdm_v.items()}
    return rows, maps


def write_csv(rows, path):
    if path is None:
        import sys
        fh = sys.stdout
        close = False
    else:
        fh = open(path, "w", newline="")
        close = True
    try:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    finally:
        if close:
            fh.close()


def write_maps(maps, path):
    """Per-cell range-coverage maps: cov_<var>_<dataset> with a member dim."""
    import xarray as xr

    data_vars = {}
    for var, datasets in maps.items():
        for dataset, members in datasets.items():
            arr = np.stack([members[m] for m in sorted(members)])
            data_vars["cov_{}_{}".format(var, dataset)] = (
                ("member", "lat", "lon"), arr,
                {"long_name": "fraction of values inside the reference [min,max]",
                 "pp_assumption": "informativeness / time-invariance (Maraun & "
                                  "Widmann 2018), range coverage",
                 "members": ",".join(sorted(members))})
    ds = xr.Dataset(data_vars)
    ds.attrs["history"] = "PP assumption diagnostics (range coverage)\n" + PP_REFERENCE
    ds.to_netcdf(path)
    return path


def print_summary(rows):
    """Portrait-plot style summary: per variable and dataset, the member means."""
    print("\nsummary (member means; ideal: rel_bias 0, var_ratio 1, ks p >= 0.05, "
          "coverage 1)")
    hdr = "{:<10s} {:<6s} {:>10s} {:>10s} {:>8s} {:>8s} {:>9s}".format(
        "var", "set", "rel_bias", "var_ratio", "ks_d", "ks_p", "coverage")
    print(hdr)
    for var in sorted({r["var"] for r in rows}):
        for dataset in ("raw", "qdm"):
            sel = [r for r in rows if r["var"] == var and r["dataset"] == dataset]
            if not sel:
                continue
            mean = lambda f: float(np.nanmean([r[f] for r in sel]))
            print("{:<10s} {:<6s} {:>10.4f} {:>10.4f} {:>8.4f} {:>8.4f} {:>9.4f}"
                  .format(var, dataset, mean("rel_bias"), mean("var_ratio"),
                          mean("ks_d"), mean("ks_p"), mean("coverage")))


def _category_label(group, level_hpa):
    if group == "upper_air" and level_hpa is not None:
        return "upper_air_{}hPa".format(level_hpa)
    return group


def category_summary(rows):
    """Group rows by variable category (surface / upper_air@level) and dataset.

    Returns {category: {dataset: {metric: mean_value}}} with the member- and
    variable-mean of each metric, plus the count of contributing rows."""
    groups = {}
    for r in rows:
        group, level = vartab.variable_category(r["var"])
        cat = _category_label(group, level)
        ds = r["dataset"]
        g = groups.setdefault(cat, {}).setdefault(ds, {"n": 0, "vars": set()})
        g["n"] += 1
        g["vars"].add(r["var"])
        for metric in ("bias", "rel_bias", "var_ratio", "ks_d", "ks_p", "coverage"):
            g.setdefault(metric, []).append(r[metric])
    out = {}
    for cat, datasets in groups.items():
        out[cat] = {}
        for ds, g in datasets.items():
            entry = {"n_rows": g["n"], "n_vars": len(g["vars"]),
                     "vars": sorted(g["vars"])}
            for metric in ("bias", "rel_bias", "var_ratio", "ks_d", "ks_p", "coverage"):
                vals = g.get(metric, [])
                entry[metric] = float(np.nanmean(vals)) if vals else np.nan
            out[cat][ds] = entry
    return out


def print_category_summary(rows):
    """Print the category-grouped summary: surface vs upper-air (850/700/500 hPa).

    Shows whether upper-air MPI fields sit closer to the ERA5 reference than
    surface fields (smaller |rel_bias|, var_ratio nearer 1, higher ks_p)."""
    summary = category_summary(rows)
    if not summary:
        return
    print("\ncategory summary (member+variable means; ideal: |rel_bias| 0, "
          "var_ratio 1, ks_p >= 0.05, coverage 1)")
    hdr = "{:<18s} {:<6s} {:>6s} {:>6s} {:>10s} {:>10s} {:>8s} {:>8s} {:>9s}".format(
        "category", "set", "n_vars", "n_rows", "rel_bias", "var_ratio",
        "ks_d", "ks_p", "coverage")
    print(hdr)
    order = sorted(summary, key=lambda c: (c != "surface", c))
    for cat in order:
        for ds in ("raw", "qdm"):
            e = summary[cat].get(ds)
            if e is None:
                continue
            print("{:<18s} {:<6s} {:>6d} {:>6d} {:>10.4f} {:>10.4f} {:>8.4f} "
                  "{:>8.4f} {:>9.4f}".format(
                      cat, ds, e["n_vars"], e["n_rows"], e["rel_bias"],
                      e["var_ratio"], e["ks_d"], e["ks_p"], e["coverage"]))
    surface = summary.get("surface", {})
    upper = {c: v for c, v in summary.items() if c.startswith("upper_air")}
    if surface and upper:
        print("\nupper-air vs surface (raw MPI vs ERA5):")
        for metric, better in (("rel_bias", "abs_lower"), ("var_ratio", "closer_to_1"),
                               ("ks_p", "higher")):
            s = surface.get("raw", {}).get(metric, np.nan)
            u_vals = [v.get("raw", {}).get(metric, np.nan) for v in upper.values()]
            u = float(np.nanmean(u_vals)) if u_vals else np.nan
            if not (np.isfinite(s) and np.isfinite(u)):
                continue
            if better == "abs_lower":
                verdict = "upper-air closer" if abs(u) < abs(s) else "surface closer"
                print("  {:<10s} surface={:>8.4f}  upper-air={:>8.4f}  -> {}".format(
                    metric, s, u, verdict))
            elif better == "closer_to_1":
                verdict = ("upper-air closer" if abs(u - 1) < abs(s - 1)
                           else "surface closer")
                print("  {:<10s} surface={:>8.4f}  upper-air={:>8.4f}  -> {}".format(
                    metric, s, u, verdict))
            else:
                verdict = "upper-air closer" if u > s else "surface closer"
                print("  {:<10s} surface={:>8.4f}  upper-air={:>8.4f}  -> {}".format(
                    metric, s, u, verdict))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.pp_diagnostics",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True,
                   help="glob of the reference files (e.g. ERA5 2deg); {var} -> "
                        "REF_NAME, {key} -> folder key")
    p.add_argument("--mod", required=True,
                   help="glob of the raw driving files (e.g. MPI-GE historical); "
                        "{var} -> MOD_NAME, {key} -> folder key; members are grouped "
                        "by --member-regex in the file names")
    p.add_argument("--qdm-mod", default=None,
                   help="glob of the QDM-corrected driving files (same layout as "
                        "--mod); without it only the raw fields are diagnosed")
    p.add_argument("--vars", required=True,
                   help="comma separated MOD_NAME[:REF_NAME] (folder keys of "
                        "climatereconstructionai/variables.py work, e.g. t2m -> 2t)")
    p.add_argument("--keys", default="auto",
                   help="'auto' or NAME=KEY,... mapping variable names to folder keys")
    p.add_argument("--period", required=True, help="reference/calibration period YYYY-YYYY")
    p.add_argument("--time-floor", default=None, help="e.g. D to floor time stamps to days")
    p.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX)
    p.add_argument("--ks-max-points", type=int, default=200000,
                   help="subsample size for the KS test (default 200000; 0 = all)")
    p.add_argument("--out", default=None, help="CSV output path (default: stdout)")
    p.add_argument("--maps-out", default=None,
                   help="optional NetCDF with the per-cell range-coverage maps")
    p.add_argument("--category-summary", action="store_true",
                   help="also print a summary grouped by variable category "
                        "(surface vs upper-air 850/700/500 hPa) to show whether "
                        "upper-air MPI fields sit closer to ERA5 than surface fields")
    args = p.parse_args(argv)
    args.ks_max_points = args.ks_max_points or None

    rows, maps = run_diagnostics(args)
    write_csv(rows, args.out)
    if args.out:
        print("wrote {} ({} rows)".format(args.out, len(rows)))
    if args.maps_out and maps:
        write_maps(maps, args.maps_out)
        print("wrote {}".format(args.maps_out))
    print_summary(rows)
    if args.category_summary:
        print_category_summary(rows)
    print("\nreference: " + PP_REFERENCE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
