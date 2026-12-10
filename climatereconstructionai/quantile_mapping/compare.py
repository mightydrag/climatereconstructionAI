"""Compare driving data (e.g. raw and QDM-corrected MPI-GE) with the reference (CERRA).

Climate-model members are not in phase with the observed weather, so the
comparison is distributional, per grid cell, over one period: mean bias, std
ratio, bias of quantiles, monthly mean bias (seasonal cycle), interannual
variability, whether CERRA's period mean lies inside the ensemble range, and
for multiplicative variables (precipitation and its sums) wet-day frequency
and intensity. Members are pooled along time; every dataset must be on the
reference grid.

Example: 2015-2025, raw vs corrected ssp370 members

  python -m climatereconstructionai.quantile_mapping.compare \\
      --ref "$WORK/cerra_data/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc" \\
      --mod "raw=$WORK/mpige_2deg/{key}/{key}_day_MPI-ESM1-2-LR_ssp370_*.nc" \\
      --mod "qdm=$WORK/mpige_2deg_qdm/{key}/{key}_day_MPI-ESM1-2-LR_ssp370_*_qdm.nc" \\
      --vars t2m,tp --period 2015-2025 --out-dir $WORK/qdm_mpige/compare_2015-2025

--ref, --mod, --vars and --keys work as in quantile_mapping.ensemble ({key},
{var}, comma separated patterns, MOD_NAME[:REF_NAME], folder keys such as t2m
accepted in --vars, the d01 file variant preferred).

Writes to --out-dir:
  summary.csv            one row per variable, dataset and metric
  <var>_monthly.csv      domain-mean seasonal cycle of the reference and each dataset
  <var>_maps.nc          per-cell maps (mean bias, std ratio, quantile bias, ...)
  <var>_overview.png     seasonal cycle, quantile bias, mean-bias maps

Domain means are weighted by cos(latitude). Biases are dataset minus reference;
for multiplicative variables they are also given relative to the reference (%).
"""

import argparse
import csv
import os
import warnings
from collections import OrderedDict

import numpy as np

from .ensemble import (
    DEFAULT_MEMBER_REGEX,
    expand,
    open_members,
    open_var,
    parse_keys,
    parse_ratio_vars,
    parse_vars,
    parse_years,
    to_datetime_index,
)
from .quantile_mapping import DEFAULT_PRECIP_NAMES

DEFAULT_QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
LAT_NAMES = ("lat", "latitude")
LON_NAMES = ("lon", "longitude")
REF_COLOR = "#191919"
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")  # fixed order
DIVERGING = ("#1757ac", "#efefef", "#c93535")                 # blue - gray - red


# ------------------------------------------------------------ metrics (numpy) ---
def _quiet(fn, *a, **k):
    """nan-reductions over all-NaN cells (e.g. masked sea) return NaN silently."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(divide="ignore", invalid="ignore"):
            return fn(*a, **k)


def area_weights(lat, grid):
    """cos(latitude) weights on a (lat, lon) grid; equal weights without latitudes."""
    if lat is None:
        return np.ones(grid)
    lat = np.asarray(lat, dtype=float)
    if lat.shape == tuple(grid):
        w = np.cos(np.deg2rad(lat))
    elif lat.ndim == 1 and lat.size == grid[0]:
        w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], grid)
    else:
        return np.ones(grid)
    return np.clip(w, 0.0, None)


def wmean(field, w):
    """Weighted mean over the last two axes, ignoring NaN cells."""
    field = np.asarray(field, dtype=float)
    ok = np.isfinite(field)
    den = np.where(ok, w, 0.0).sum(axis=(-2, -1))
    num = (np.where(ok, field, 0.0) * w).sum(axis=(-2, -1))
    return _quiet(np.where, den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def monthly_mean(x, months):
    """(time, lat, lon) -> (12, lat, lon) mean per calendar month."""
    out = np.full((12,) + x.shape[1:], np.nan)
    for m in range(1, 13):
        sel = months == m
        if sel.any():
            out[m - 1] = _quiet(np.nanmean, x[sel], axis=0)
    return out


def annual_means(x, years):
    return np.stack([_quiet(np.nanmean, x[years == y], axis=0)
                     for y in np.unique(years)])


def field_stats(members, months, years, qs, trace=None):
    """Statistics of one dataset given as a list of (time, lat, lon) members.

    The reference is one member. Distributional statistics use all members
    pooled; interannual variability is computed per member and averaged.
    """
    x = np.concatenate(members, axis=0)
    mo, yr = np.concatenate(months), np.concatenate(years)
    s = OrderedDict()
    s["mean"] = _quiet(np.nanmean, x, axis=0)
    s["std"] = _quiet(np.nanstd, x, axis=0)
    s["quantiles"] = _quiet(np.nanquantile, x, qs, axis=0)
    s["monthly"] = monthly_mean(x, mo)
    s["member_monthly"] = np.stack([monthly_mean(m, o) for m, o in zip(members, months)])
    s["member_means"] = np.stack([_quiet(np.nanmean, m, axis=0) for m in members])
    s["iav"] = _quiet(np.nanmean, np.stack(
        [_quiet(np.nanstd, annual_means(m, y), axis=0) for m, y in zip(members, years)]),
        axis=0)
    s["years"] = (int(yr.min()), int(yr.max()))
    s["n_members"] = len(members)
    if trace is not None:
        valid = np.isfinite(x)
        wet = valid & (np.nan_to_num(x, nan=-np.inf) >= trace)
        s["wet_freq"] = _quiet(np.divide, wet.sum(0), valid.sum(0))
        s["wet_intensity"] = _quiet(np.nanmean, np.where(wet, x, np.nan), axis=0)
    return s


def _ratio(a, b):
    return _quiet(np.where, np.abs(b) > 1e-12, a / np.where(np.abs(b) > 1e-12, b, 1.0),
                  np.nan)


def compare_stats(ref, ds, qs, w, multiplicative=False):
    """Maps and domain-mean scores of one dataset against the reference."""
    maps = OrderedDict()
    maps["mean_bias"] = ds["mean"] - ref["mean"]
    maps["std_ratio"] = _ratio(ds["std"], ref["std"])
    maps["quantile_bias"] = ds["quantiles"] - ref["quantiles"]
    maps["monthly_bias"] = ds["monthly"] - ref["monthly"]
    maps["iav_ratio"] = _ratio(ds["iav"], ref["iav"])
    lo = _quiet(np.nanmin, ds["member_means"], axis=0)
    hi = _quiet(np.nanmax, ds["member_means"], axis=0)
    inside = (ref["mean"] >= lo) & (ref["mean"] <= hi)
    maps["ref_in_ens_range"] = np.where(np.isfinite(ref["mean"]) & np.isfinite(lo),
                                        inside.astype(float), np.nan)
    if multiplicative:
        maps["mean_bias_rel"] = 100.0 * _ratio(maps["mean_bias"], ref["mean"])
        maps["quantile_bias_rel"] = 100.0 * _ratio(maps["quantile_bias"], ref["quantiles"])
        if "wet_freq" in ds and "wet_freq" in ref:
            maps["wet_freq_diff"] = 100.0 * (ds["wet_freq"] - ref["wet_freq"])
            maps["wet_intensity_ratio"] = _ratio(ds["wet_intensity"], ref["wet_intensity"])

    sc = OrderedDict()
    sc["mean_bias"] = wmean(maps["mean_bias"], w)
    sc["mean_abs_bias"] = wmean(np.abs(maps["mean_bias"]), w)
    sc["monthly_mae"] = _quiet(np.nanmean, wmean(np.abs(maps["monthly_bias"]), w))
    sc["std_ratio"] = wmean(maps["std_ratio"], w)
    sc["iav_ratio"] = wmean(maps["iav_ratio"], w)
    for q, f in zip(qs, maps["quantile_bias"]):
        sc["q{:g}_bias".format(100 * q)] = wmean(f, w)
    sc["ref_in_ens_range"] = wmean(maps["ref_in_ens_range"], w)
    if multiplicative:
        sc["mean_bias_rel_pct"] = 100.0 * float(_ratio(
            wmean(ds["mean"], w), wmean(ref["mean"], w))) - 100.0
        for q, f in zip(qs, maps["quantile_bias_rel"]):
            sc["q{:g}_bias_rel_pct".format(100 * q)] = wmean(f, w)
        if "wet_freq_diff" in maps:
            sc["wet_freq_diff_pp"] = wmean(maps["wet_freq_diff"], w)
            sc["wet_intensity_ratio"] = wmean(maps["wet_intensity_ratio"], w)
    return maps, OrderedDict((k, float(v)) for k, v in sc.items())


def reference_scores(ref, qs, w):
    sc = OrderedDict()
    sc["mean"] = wmean(ref["mean"], w)
    sc["std"] = wmean(ref["std"], w)
    for q, f in zip(qs, ref["quantiles"]):
        sc["q{:g}".format(100 * q)] = wmean(f, w)
    if "wet_freq" in ref:
        sc["wet_freq_pct"] = 100.0 * wmean(ref["wet_freq"], w)
        sc["wet_intensity"] = wmean(ref["wet_intensity"], w)
    return OrderedDict((k, float(v)) for k, v in sc.items())


# ------------------------------------------------------------------ I/O ---
def _coord(da, names):
    for n in names:
        if n in da.coords:
            return np.asarray(da.coords[n].values)
    return None


def _as_arrays(da_list, time_floor=None):
    vals, months, years = [], [], []
    for da in da_list:
        idx = to_datetime_index(da, time_floor)
        vals.append(np.asarray(da.values, dtype=np.float32))
        months.append(np.asarray(idx.month))
        years.append(np.asarray(idx.year))
    return vals, months, years


def _check_years(name, years, period):
    got = (int(min(y.min() for y in years)), int(max(y.max() for y in years)))
    if got != tuple(period):
        print("  WARNING: {} covers {}-{} of {}-{}".format(name, got[0], got[1], *period))


def parse_mods(specs):
    """['raw=/a/{key}*.nc', '/b/*.nc'] -> {'raw': '/a/{key}*.nc', 'mod2': '/b/*.nc'}"""
    out = OrderedDict()
    for i, spec in enumerate(specs, 1):
        name, sep, pattern = spec.partition("=")
        if not sep or "/" in name or "{" in name or "*" in name:
            name, pattern = "mod{}".format(i), spec
        out[name.strip()] = pattern.strip()
    return out


def write_maps(path, ref_da, ref, maps_by_ds, qs):
    import xarray as xr

    sdims = ref_da.dims[1:]
    coords = {k: c for k, c in ref_da.coords.items() if "time" not in c.dims}
    names = list(maps_by_ds)
    out = xr.Dataset(coords=coords)
    out = out.assign_coords(dataset=names, quantile=list(qs), month=np.arange(1, 13))
    out["ref_mean"] = (sdims, ref["mean"])
    out["ref_std"] = (sdims, ref["std"])
    for key in maps_by_ds[names[0]]:
        arr = np.stack([maps_by_ds[n][key] for n in names])
        extra = ()
        if arr.ndim == len(sdims) + 2:
            extra = ("month",) if key.startswith("monthly") else ("quantile",)
        out[key] = (("dataset",) + extra + sdims, arr.astype(np.float32))
    out.attrs["description"] = "dataset minus reference unless the name says ratio"
    out.to_netcdf(path)


def write_monthly(path, ref, stats, w):
    rows = [["month", "reference"] + list(stats)]
    ref_m = wmean(ref["monthly"], w)
    ds_m = {n: wmean(s["monthly"], w) for n, s in stats.items()}
    for m in range(12):
        rows.append([m + 1, "{:.6g}".format(ref_m[m])]
                    + ["{:.6g}".format(ds_m[n][m]) for n in stats])
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


def plot_overview(path, var, units, period, ref, stats, maps, qs, w, lat, lon,
                  multiplicative):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    names = list(stats)
    n = len(names)
    fig = plt.figure(figsize=(max(9.0, 3.6 * n), 7.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2 * n)
    ax_cyc = fig.add_subplot(gs[0, :n])
    ax_q = fig.add_subplot(gs[0, n:])
    months = np.arange(1, 13)
    per = "{}-{}".format(*period)

    ax_cyc.plot(months, wmean(ref["monthly"], w), color=REF_COLOR, lw=2,
                label="reference")
    for i, name in enumerate(names):
        c = SERIES_COLORS[i % len(SERIES_COLORS)]
        mm = wmean(stats[name]["member_monthly"], w)          # (members, 12)
        if mm.shape[0] > 1:
            ax_cyc.fill_between(months, np.nanmin(mm, 0), np.nanmax(mm, 0), color=c,
                                alpha=0.15, lw=0)
        ax_cyc.plot(months, wmean(stats[name]["monthly"], w), color=c, lw=2,
                    label="{} ({} members)".format(name, stats[name]["n_members"]))
    ax_cyc.set_xticks(months)
    ax_cyc.set_xticklabels("JFMAMJJASOND")
    ax_cyc.set_ylabel(units)
    ax_cyc.set_title("{}: domain-mean seasonal cycle, {} (band: member range)".format(
        var, per), fontsize=10)
    ax_cyc.legend(frameon=False, fontsize=8)

    key = "quantile_bias_rel" if multiplicative else "quantile_bias"
    ax_q.axhline(0, color="#9c9c9c", lw=1)
    for i, name in enumerate(names):
        ax_q.plot(100 * np.asarray(qs), wmean(maps[name][key], w), marker="o", ms=4,
                  lw=2, color=SERIES_COLORS[i % len(SERIES_COLORS)], label=name)
    ax_q.set_xlabel("quantile (%)")
    ax_q.set_ylabel("bias (%)" if multiplicative else "bias ({})".format(units))
    ax_q.set_title("Quantile bias vs reference (domain mean)", fontsize=10)
    ax_q.legend(frameon=False, fontsize=8)

    mkey = "mean_bias_rel" if multiplicative else "mean_bias"
    fields = [maps[nm][mkey] for nm in names]
    vmax = max([np.nanmax(np.abs(f)) for f in fields if np.isfinite(f).any()] or [1.0])
    vmax = vmax if vmax > 0 else 1.0
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    axes = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(n)]
    for ax, nm, f in zip(axes, names, fields):
        if lat is not None and lon is not None:
            ax.pcolormesh(lon, lat, f, cmap=cmap, norm=norm, shading="auto")
            ax.set_aspect("equal")
        else:
            ax.imshow(f, origin="lower", cmap=cmap, norm=norm)
        ax.set_title("{}: mean bias vs reference ({:+.2f}{})".format(
            nm, wmean(f, w), "%" if multiplicative else " " + units), fontsize=10)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes, shrink=0.85,
                 label="mean bias (%)" if multiplicative else "mean bias ({})".format(units))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- command ---
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.quantile_mapping.compare",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="glob of the reference files (CERRA)")
    p.add_argument("--mod", action="append", required=True,
                   help="NAME=GLOB of one driving dataset (repeat: raw=..., qdm=...); "
                        "several globs of one dataset separated by commas")
    p.add_argument("--vars", required=True, help="comma separated MOD_NAME[:REF_NAME]")
    p.add_argument("--keys", default="auto", help="as in ensemble (default auto)")
    p.add_argument("--period", required=True, help="evaluation period YYYY-YYYY")
    p.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX)
    p.add_argument("--time-floor", default="D")
    p.add_argument("--quantiles", default=",".join("{:g}".format(q)
                                                   for q in DEFAULT_QUANTILES))
    p.add_argument("--ratio-vars", default="auto",
                   help="multiplicative variables (relative biases, wet days); "
                        "'auto' as in ensemble fit")
    p.add_argument("--precip-trace", type=float, default=0.1,
                   help="wet-day threshold of the multiplicative variables")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    years = parse_years(args.period)
    qs = tuple(float(q) for q in args.quantiles.split(","))
    mods = parse_mods(args.mod)
    var_map = parse_vars(args.vars)
    keys = parse_keys(args.keys)
    ratio = parse_ratio_vars(args.ratio_vars, list(var_map))
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    for mod_name, ref_name in var_map.items():
        key = keys.get(mod_name)
        mult = mod_name in ratio or mod_name in DEFAULT_PRECIP_NAMES
        trace = args.precip_trace if mult else None
        print("=== {} (reference: {}, {}) ===".format(
            mod_name, ref_name, "multiplicative" if mult else "additive"))

        ref_da = open_var(expand(args.ref, ref_name, key), ref_name, years,
                          args.time_floor).load()
        units = ref_da.attrs.get("units", "")
        rv, rm, ry = _as_arrays([ref_da], args.time_floor)
        _check_years("reference", ry, years)
        grid = rv[0].shape[1:]
        lat, lon = _coord(ref_da, LAT_NAMES), _coord(ref_da, LON_NAMES)
        w = area_weights(lat, grid)
        ref = field_stats(rv, rm, ry, qs, trace)
        for k, v in reference_scores(ref, qs, w).items():
            rows.append([mod_name, "reference", k, v])

        stats, maps = OrderedDict(), OrderedDict()
        for name, pattern in mods.items():
            members = open_members(pattern, mod_name, args.member_regex, years,
                                   args.time_floor, key)
            for k, da in members.items():
                if da.shape[1:] != grid:
                    raise ValueError("{} member {} grid {} != reference grid {}".format(
                        name, k, da.shape[1:], grid))
            vals, mo, yr = _as_arrays(list(members.values()), args.time_floor)
            _check_years(name, yr, years)
            stats[name] = field_stats(vals, mo, yr, qs, trace)
            del vals
            maps[name], scores = compare_stats(ref, stats[name], qs, w, mult)
            print("  {:<8s} {:3d} members | mean bias {:+.3f} {} | |bias| {:.3f} | "
                  "monthly MAE {:.3f} | std ratio {:.2f} | q5/q50/q95 bias "
                  "{:+.2f}/{:+.2f}/{:+.2f} | reference in ensemble range {:.0%}".format(
                      name, len(members), scores["mean_bias"], units,
                      scores["mean_abs_bias"], scores["monthly_mae"], scores["std_ratio"],
                      scores.get("q5_bias", np.nan), scores.get("q50_bias", np.nan),
                      scores.get("q95_bias", np.nan), scores["ref_in_ens_range"]))
            if mult and "wet_freq_diff_pp" in scores:
                print("           relative mean bias {:+.1f}% | wet-day frequency {:+.1f} pp "
                      "| wet-day intensity ratio {:.2f}".format(
                          scores["mean_bias_rel_pct"], scores["wet_freq_diff_pp"],
                          scores["wet_intensity_ratio"]))
            for k, v in scores.items():
                rows.append([mod_name, name, k, v])

        base = os.path.join(args.out_dir, mod_name)
        write_maps(base + "_maps.nc", ref_da, ref, maps, qs)
        write_monthly(base + "_monthly.csv", ref, stats, w)
        if not args.no_plots:
            plot_overview(base + "_overview.png", mod_name, units, years, ref, stats,
                          maps, qs, w, lat, lon, mult)
        print("  wrote {}_maps.nc, _monthly.csv{}".format(
            base, "" if args.no_plots else ", _overview.png"))

    path = os.path.join(args.out_dir, "summary.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable", "dataset", "metric", "value"])
        wr.writerows([r[:3] + ["{:.6g}".format(r[3])] for r in rows])
    print("saved {}".format(path))


if __name__ == "__main__":
    main()
