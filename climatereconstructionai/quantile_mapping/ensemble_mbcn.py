"""Multivariate bias correction with MBCn (xsdba) -- joint alternative to the
per-variable QDM of ``climatereconstructionai.quantile_mapping.ensemble``.

MBCn (Cannon 2018, doi:10.1175/JCLI-D-17-0334.1) corrects ALL requested
variables together: the N-dimensional quantiles of the modelled multivariate
distribution are mapped onto the reference's with randomly rotated axes, so
inter-variable dependence is preserved. One MBCn is trained per reference
(CERRA 2deg for the PRE_VARS, the ERA5 product for the ERA5-trained inputs),
not one per variable.

  fit    trains one MBCn from the reference and ALL historical members pooled
         (a "realization" dimension, as in ensemble_xsdba). Saves
         <out stem>.nc (the trained xsdba dataset) and <out stem>.json
         (variables, units, dry-day threshold, members).
  apply  adjusts every member jointly over all variables. Like
         ensemble_xsdba, a scenario is adjusted in sliding windows
         (--window, --step); --window 0 adjusts each member in one piece
         (historical data).

Differences / limitations to the univariate QDM:
  * one --kind ("+" or "*") for all variables of a fit -- MBCn shares the base
    QDM settings; run precipitation in its own fit with --kind "*" if needed;
  * dry days: jitter_under_thresh per precipitation variable (--precip-trace),
    values below the trace are set to 0 after adjusting.

Requires xarray and xsdba (pip install xsdba); for xclim < 0.55 you can use
--use-xclim to import xclim.sdba instead.

Examples
--------
  python -m climatereconstructionai.quantile_mapping.ensemble_mbcn fit \\
      --ref "/work/.../era5_data/*/era5_dm_{key}_[12][0-9][0-9][0-9]_*_ger32_2deg.nc" \\
      --mod "/work/.../mpi-ge/{key}/{key}_day_MPI-ESM1-2-LR_historical_*.nc" \\
      --vars 2t,msl,u,v,tp --keys auto --period 1985-2015 --group month \\
      --precip-trace 0.1 --time-floor D --out /work/.../qdm_mpige/mbcn.nc

  # ERA5-trained inputs, one --ref per variable (zipped with --vars):
  python -m climatereconstructionai.quantile_mapping.ensemble_mbcn fit \\
      --ref "/work/.../era5_data/q/era5_dm_q_*_ger32_2deg.nc" \\
      --vars q850:q,q700:q --mod "/work/.../mpi-ge/{key}/{key}_day_*_*.nc" \\
      --keys auto --period 1985-2015 --group month --time-floor D \\
      --out /work/.../qdm_mpige/era5/mbcn.nc

  python -m climatereconstructionai.quantile_mapping.ensemble_mbcn apply \\
      --qdm /work/.../qdm_mpige/mbcn.nc \\
      --mod "/work/.../mpi-ge/{key}/{key}_day_MPI-ESM1-2-LR_ssp370_*.nc" \\
      --vars 2t,msl,tp --keys auto --window 30 --step 10 --time-floor D \\
      --out-dir /work/.../mpige_2deg_mbcn
"""

import argparse
import json
import os

import numpy as np

from .ensemble import (
    DEFAULT_MEMBER_REGEX,
    assign_years,
    expand,
    group_by_member,
    make_windows,
    open_members,
    open_var,
    parse_keys,
    parse_ratio_vars,
    parse_vars,
    parse_years,
    to_datetime_index,
)
from .quantile_mapping import DEFAULT_PRECIP_NAMES

CITATION = ("MBCn multivariate quantile mapping (Cannon 2018, "
            "doi:10.1175/JCLI-D-17-0334.1) with xsdba.MBCn")


def _sdba(use_xclim=False):
    if use_xclim:
        from xclim import sdba
        return sdba
    import xsdba
    return xsdba


def _stem(path):
    return path[:-3] if path.endswith(".nc") else path


def _is_ratio(var, args):
    ratio = set(DEFAULT_PRECIP_NAMES) | set(parse_ratio_vars(args.ratio_vars, [var]))
    return var in ratio


def _grouper(sdba, group, pooled):
    g = "time" if group == "none" else "time.{}".format(group)
    return sdba.Grouper(g, add_dims=["realization"]) if pooled else sdba.Grouper(g)


def _thresh(trace, units):
    return "{} {}".format(trace, units)


def _pair_refs(refs, var_map):
    """--ref given once -> same glob (with {var}/{key}) for all vars; given once
    per var -> zipped with --vars in order."""
    if len(refs) == 1:
        return {mod: refs[0] for mod in var_map}
    if len(refs) != len(var_map):
        raise ValueError("give one --ref for all variables or exactly one per "
                         "--vars entry ({} refs for {} vars)".format(
                             len(refs), len(var_map)))
    return dict(zip(var_map, refs))


# ---------------------------------------------------------------------- fit ---
def cmd_fit(args):
    import xarray as xr

    sdba = _sdba(args.use_xclim)
    var_map = parse_vars(args.vars)
    refs = _pair_refs(args.ref, var_map)
    keys = parse_keys(args.keys)
    hist_years = parse_years(args.period)
    stem = _stem(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)

    print("=== MBCn fit over {} (references: {}) ===".format(
        ", ".join(var_map), ", ".join(sorted(set(refs.values())))))
    ref, members = {}, {}
    common = None
    for mod_name, ref_name in var_map.items():
        key = keys.get(mod_name)
        r = open_var(expand(refs[mod_name], ref_name, key), ref_name, hist_years,
                     args.time_floor)
        m = open_members(args.mod, mod_name, args.member_regex, hist_years,
                         args.time_floor, key)
        idx = to_datetime_index(r)
        for name, da in m.items():
            if da.shape[1:] != r.shape[1:]:
                raise ValueError("member {} grid {} != reference grid {}".format(
                    name, da.shape[1:], r.shape[1:]))
            idx = idx.intersection(to_datetime_index(da))
        if len(idx) == 0:
            raise RuntimeError("no common time steps (try --time-floor D)")
        common = idx if common is None else common.intersection(idx)
        ref[mod_name] = r
        members[mod_name] = m
    if len(common) == 0:
        raise RuntimeError("no common time steps across variables (try --time-floor D)")
    names = list(next(iter(members.values())))
    print("  {} members x {} common steps ({} .. {})".format(
        len(names), len(common), common[0].date(), common[-1].date()))

    units, ref_ds, hist_ds = {}, {}, {}
    for mod_name in var_map:
        ref_c = ref[mod_name].sel(time=common).load()
        mod0 = next(iter(members[mod_name].values()))
        ru, mu = ref_c.attrs.get("units"), mod0.attrs.get("units")
        if ru is None:
            raise ValueError("reference {} has no 'units' attribute".format(mod_name))
        if mu != ru:
            print("  NOTE: {}: model units {!r} set to reference units {!r} -- make "
                  "sure the data were converted (preprocessing)".format(mod_name, mu, ru))
        units[mod_name] = ru
        hist = xr.concat(
            [members[mod_name][n].sel(time=common).load().assign_coords(
                lat=ref_c.lat, lon=ref_c.lon) for n in names],
            dim=xr.DataArray(names, dims="realization", name="realization"))
        hist_ds[mod_name] = hist.rename(mod_name).assign_attrs(units=ru)
        ref_ds[mod_name] = ref_c.rename(mod_name).assign_attrs(units=ru)

    ref_ds = xr.Dataset(ref_ds).transpose("time", "lat", "lon")
    hist_ds = xr.Dataset(hist_ds).transpose("realization", "time", "lat", "lon")

    if args.precip_trace:
        for mod_name in var_map:
            if not _is_ratio(mod_name, args):
                continue
            thr = _thresh(args.precip_trace, units[mod_name])
            ref_ds[mod_name] = sdba.processing.jitter_under_thresh(
                ref_ds[mod_name], thresh=thr)
            hist_ds[mod_name] = sdba.processing.jitter_under_thresh(
                hist_ds[mod_name], thresh=thr)
            if args.adapt_freq:
                hist_ds[mod_name], _, _ = sdba.processing.adapt_freq(
                    ref_ds[mod_name].expand_dims(realization=names),
                    hist_ds[mod_name], thresh=thr,
                    group=_grouper(sdba, args.group, True))

    group = _grouper(sdba, args.group, pooled=True)
    mbcn = sdba.MBCn.train(
        ref_ds.chunk({"time": -1}), hist_ds.chunk({"time": -1, "realization": -1}),
        group=group, base=sdba.QuantileDeltaMapping,
        base_kws=dict(nquantiles=args.n_quantiles, kind=args.kind))
    mbcn.ds.load().to_netcdf(stem + ".nc")
    with open(stem + ".json", "w") as fh:
        json.dump(dict(
            variables=list(var_map), kind=args.kind,
            precip_trace=args.precip_trace, units=units, hist_period=list(hist_years),
            group=args.group, n_quantiles=args.n_quantiles, members=names,
            method=CITATION), fh, indent=2)
    print("  saved {} ({} variables, kind {!r})".format(stem + ".nc", len(var_map),
                                                        args.kind))


# -------------------------------------------------------------------- apply ---
def _adjust(sdba, mbcn, sim, args):
    scen = mbcn.adjust(sim.chunk({"time": -1}), interp=args.interp,
                       extrapolation="constant")
    return scen.transpose(*sim.dims).load()


def adjust_member(sdba, mbcn, attrs, sim, args):
    """Adjust one member's dataset (all variables jointly), windowed if
    args.window > 0. sim: Dataset with (time, lat, lon) data vars."""
    for var in attrs["variables"]:
        if var not in sim:
            raise KeyError("variable {!r} not in member data (has {})".format(
                var, list(sim.data_vars)))
        sim[var] = sim[var].assign_attrs(units=attrs["units"][var])
    trace = float(attrs.get("precip_trace") or -1.0)
    if trace > 0:
        for var in attrs["variables"]:
            if _is_ratio(var, args):
                sim[var] = sdba.processing.jitter_under_thresh(
                    sim[var], thresh=_thresh(trace, attrs["units"][var]))
    sim = sim.load()

    years = np.asarray(to_datetime_index(sim).year)
    first, last = int(years.min()), int(years.max())
    if args.window and last - first + 1 > args.window:
        windows = make_windows(first, last, args.window, args.step)
        assigned = assign_years(windows, first, last)
        out = sim.copy(deep=True)
        for var in sim.data_vars:
            out[var].values[:] = np.nan
        for i, (a, b) in enumerate(windows):
            runs = [r for j, r in assigned if j == i]
            if not runs:
                continue
            sel_w = (years >= a) & (years <= b)
            scen = _adjust(sdba, mbcn, sim.isel(time=np.where(sel_w)[0]), args)
            wy = years[sel_w]
            for ra, rb in runs:
                take = (wy >= ra) & (wy <= rb)
                idx = np.where((years >= ra) & (years <= rb))[0]
                for var in scen.data_vars:
                    out[var].values[idx] = scen[var].isel(time=np.where(take)[0]).values
    else:
        out = _adjust(sdba, mbcn, sim, args)
    if trace > 0:
        for var in attrs["variables"]:
            if _is_ratio(var, args):
                out[var] = out[var].where(
                    out[var].isnull() | (out[var] >= trace), 0.0)
    for var in out.data_vars:
        out[var] = out[var].transpose("time", *[d for d in sim[var].dims if d != "time"])
    return out


def cmd_apply(args):
    import xarray as xr

    sdba = _sdba(args.use_xclim)
    stem = _stem(args.qdm)
    mbcn = sdba.MBCn.from_dataset(xr.open_dataset(stem + ".nc").load())
    with open(stem + ".json") as fh:
        attrs = json.load(fh)
    keys = parse_keys(args.keys)
    var_names = list(parse_vars(args.vars))
    if set(var_names) != set(attrs["variables"]):
        raise ValueError("--vars {} do not match the fitted variables {}".format(
            var_names, attrs["variables"]))
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    groups, unmatched = group_by_member(
        expand(args.mod, var_names[0], keys.get(var_names[0])), args.member_regex)
    if unmatched:
        print("  WARNING: ignoring {} file(s) without member id".format(len(unmatched)))
    for member, _ in groups.items():
        sim = xr.Dataset({
            v: open_var(expand(args.mod, v, keys.get(v)), v, None, args.time_floor)
            for v in var_names})
        scen = adjust_member(sdba, mbcn, attrs, sim, args)
        for var in var_names:
            key = keys.get(var, var)
            out_dir = os.path.join(args.out_dir, key) if args.out_dir else None
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            files = expand(args.mod, var, keys.get(var))
            member_files = [f for f in files if member in os.path.basename(f)]
            src = member_files[0] if member_files else files[0]
            stem_f, ext = os.path.splitext(os.path.basename(src))
            if len(member_files) > 1:  # one output per member covering all its files
                stem_f = "{}_{}".format(var, member)
            out_file = os.path.join(out_dir or os.path.dirname(src),
                                    "{}{}{}".format(stem_f, args.suffix, ext))
            if os.path.abspath(out_file) in map(os.path.abspath, files):
                raise ValueError("output would overwrite input: {}".format(out_file))
            if os.path.exists(out_file) and not args.overwrite:
                print("  skip (exists) {}".format(out_file))
                continue
            da = scen[var].astype(np.float32).assign_attrs(sim[var].attrs)
            da.attrs["units"] = attrs["units"][var]
            out = da.to_dataset(name=var)
            out.attrs["history"] = "{} ({} windows: {}/{})".format(
                CITATION, "with" if args.window else "without", args.window, args.step)
            tmp = out_file + ".tmp"
            out.to_netcdf(tmp)
            os.replace(tmp, out_file)
            print("  {} {} -> {}".format(var, member, out_file))


# --------------------------------------------------------------------- main ---
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.quantile_mapping.ensemble_mbcn",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--mod", required=True,
                        help="glob of the driving files; {var}/{key} placeholders")
        sp.add_argument("--vars", required=True, help="MOD_NAME[:REF_NAME],...")
        sp.add_argument("--keys", default="auto",
                        help="'auto' (from climatereconstructionai/variables.py, "
                             "default) or VAR=KEY pairs for {key}")
        sp.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX)
        sp.add_argument("--time-floor", default=None, help="e.g. D")
        sp.add_argument("--use-xclim", action="store_true",
                        help="import xclim.sdba instead of xsdba")

    sf = sub.add_parser("fit", help="train one joint MBCn over all variables")
    common(sf)
    sf.add_argument("--ref", required=True, action="append",
                    help="glob(s) of the reference files; repeat once per --vars "
                         "entry to give each variable its own reference")
    sf.add_argument("--period", required=True, help="calibration period YYYY-YYYY")
    sf.add_argument("--group", default="month", choices=["month", "season", "none"],
                    help="separate transfer functions per (default: %(default)s)")
    sf.add_argument("--kind", default="+", choices=["+", "*"],
                    help="base QDM kind for ALL variables of this fit "
                         "(default: %(default)s)")
    sf.add_argument("--n-quantiles", type=int, default=100)
    sf.add_argument("--ratio-vars", default="auto",
                    help="extra precipitation-like variables besides the default "
                         "ones: 'auto' (default), 'none' or a list")
    sf.add_argument("--precip-trace", type=float, default=None,
                    help="dry-day threshold in data units (jitter + zero below); "
                         "only applied to precipitation variables")
    sf.add_argument("--adapt-freq", action="store_true",
                    help="adapt the model's dry-day frequency (needs --precip-trace)")
    sf.add_argument("--out", required=True, help="output stem, e.g. mbcn.nc")

    sa = sub.add_parser("apply", help="adjust every member jointly over all variables")
    common(sa)
    sa.add_argument("--qdm", required=True, help="the --out of fit")
    sa.add_argument("--window", type=int, default=30,
                    help="window length in years; 0 = whole member at once")
    sa.add_argument("--step", type=int, default=10)
    sa.add_argument("--interp", default="linear", choices=["linear", "nearest", "cubic"])
    sa.add_argument("--out-dir", default=None,
                    help="root of the per-variable output folders (<out-dir>/<key>)")
    sa.add_argument("--suffix", default="_mbcn")
    sa.add_argument("--overwrite", action="store_true")

    args = p.parse_args(argv)
    {"fit": cmd_fit, "apply": cmd_apply}[args.command](args)


if __name__ == "__main__":
    main()
