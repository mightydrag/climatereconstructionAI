"""Pooled ensemble QDM with xsdba (the former xclim.sdba) -- alternative to
``climatereconstructionai.quantile_mapping.ensemble``.

Same inputs, file layout and member grouping as the in-house version, but the
transfer functions are trained and applied by ``xsdba.QuantileDeltaMapping``
(Cannon et al. 2015). Useful on its own (a widely used, citable implementation)
or to validate the in-house QDM against it.

  fit    trains one QDM per variable from the reference (e.g. CERRA on the
         input grid) and ALL historical members pooled: members and the
         (repeated) reference get a "realization" dimension on their common
         time steps and xsdba.Grouper(add_dims=["realization"]) pools it.
         Saves <out stem>_<var>.nc (the trained xsdba dataset) and
         <out stem>_<var>.json (variable, units, dry-day threshold, members).
  apply  adjusts every member. xsdba ranks a value within the data passed to
         `adjust`, so a scenario is adjusted in sliding windows (--window,
         --step): each window of a member is adjusted as a whole and each
         year is taken from the window whose centre is closest. --window 0
         adjusts each member in one piece (historical data).

Differences to the in-house version (expect small deviations when comparing):
  * the scenario rank is taken within each member's own window, the in-house
    version ranks within the window of ALL members pooled;
  * xsdba places nquantiles equally spaced quantiles incl. end handling and
    interpolates with --interp (default "linear", as in-house);
  * dry days: jitter_under_thresh (+ optional adapt_freq on the model), and
    values below --precip-trace are set to 0 after adjusting.

Requires xarray and xsdba (pip install xsdba); for xclim < 0.55 you can use
--use-xclim to import xclim.sdba instead.

Examples
--------
  python -m climatereconstructionai.quantile_mapping.ensemble_xsdba fit \\
      --ref "/work/.../cerra_data/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc" \\
      --mod "/work/.../mpige_2deg/{key}/{key}_day_MPI-ESM1-2-LR_historical_*.nc" \\
      --vars 2t,dewpoint,msl,u,v,tp --keys 2t=t2m,msl=mslp \\
      --period 1985-2014 --group month --precip-trace 0.1 --time-floor D \\
      --out /work/.../qdm_xsdba/qdm.nc   # -> qdm_2t.nc, qdm_tp.nc, ...

  python -m climatereconstructionai.quantile_mapping.ensemble_xsdba apply \\
      --qdm /work/.../qdm_xsdba/qdm.nc \\
      --mod "/work/.../mpige_2deg/{key}/{key}_day_MPI-ESM1-2-LR_ssp585_*.nc" \\
      --vars 2t,tp --keys 2t=t2m --window 30 --step 10 --time-floor D \\
      --out-dir /work/.../mpige_2deg_qdm_xsdba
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

CITATION = ("Quantile delta mapping (Cannon et al. 2015, doi:10.1175/JCLI-D-14-00754.1) "
            "with xsdba.QuantileDeltaMapping")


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


def _units(ref, mod, var):
    """xsdba checks units: give the model the reference's units string."""
    ru, mu = ref.attrs.get("units"), mod.attrs.get("units")
    if ru is None:
        raise ValueError("reference {} has no 'units' attribute".format(var))
    if mu != ru:
        print("  NOTE: {}: model units {!r} set to reference units {!r} -- make sure "
              "the data were converted (preprocessing)".format(var, mu, ru))
    return ru


def _thresh(trace, units):
    return "{} {}".format(trace, units)


# ---------------------------------------------------------------------- fit ---
def cmd_fit(args):
    import xarray as xr

    sdba = _sdba(args.use_xclim)
    var_map = parse_vars(args.vars)
    keys = parse_keys(args.keys)
    hist_years = parse_years(args.period)
    stem = _stem(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)

    for mod_name, ref_name in var_map.items():
        print("=== {} (reference: {}) ===".format(mod_name, ref_name))
        key = keys.get(mod_name)
        ref = open_var(expand(args.ref, ref_name, key), ref_name, hist_years,
                       args.time_floor)
        members = open_members(args.mod, mod_name, args.member_regex, hist_years,
                               args.time_floor, key)
        common = to_datetime_index(ref)
        for name, da in members.items():
            if da.shape[1:] != ref.shape[1:]:
                raise ValueError("member {} grid {} != reference grid {}".format(
                    name, da.shape[1:], ref.shape[1:]))
            common = common.intersection(to_datetime_index(da))
        if len(common) == 0:
            raise RuntimeError("no common time steps (try --time-floor D)")
        names = list(members)
        print("  {} members x {} common steps ({} .. {})".format(
            len(names), len(common), common[0].date(), common[-1].date()))

        ref_c = ref.sel(time=common).load()
        units = _units(ref_c, next(iter(members.values())), mod_name)
        # identical coordinates for ref and hist: (realization, time, lat, lon)
        hist = xr.concat(
            [members[n].sel(time=common).load().assign_coords(
                lat=ref_c.lat, lon=ref_c.lon) for n in names],
            dim=xr.DataArray(names, dims="realization", name="realization"))
        hist = hist.rename(mod_name).assign_attrs(units=units)
        refp = ref_c.rename(mod_name).expand_dims(realization=names).copy()
        refp = refp.assign_attrs(units=units).transpose(*hist.dims)

        ratio = _is_ratio(mod_name, args)
        if ratio and args.precip_trace:
            thr = _thresh(args.precip_trace, units)
            refp = sdba.processing.jitter_under_thresh(refp, thresh=thr)
            hist = sdba.processing.jitter_under_thresh(hist, thresh=thr)
            if args.adapt_freq:
                hist, _, _ = sdba.processing.adapt_freq(
                    refp, hist, thresh=thr, group=_grouper(sdba, args.group, True))

        group = _grouper(sdba, args.group, pooled=True)
        qdm = sdba.QuantileDeltaMapping.train(
            refp.chunk({"time": -1, "realization": -1}),
            hist.chunk({"time": -1, "realization": -1}),
            nquantiles=args.n_quantiles, group=group, kind="*" if ratio else "+")
        path = "{}_{}.nc".format(stem, mod_name)
        qdm.ds.load().to_netcdf(path)
        # our metadata next to the xsdba file (kept out of its attrs on purpose)
        with open(path[:-3] + ".json", "w") as fh:
            json.dump(dict(
                variable=mod_name, kind="*" if ratio else "+",
                precip_trace=args.precip_trace if (ratio and args.precip_trace) else None,
                units=units, hist_period=list(hist_years), group=args.group,
                n_quantiles=args.n_quantiles, members=names, method=CITATION),
                fh, indent=2)
        print("  saved {} ({})".format(path, "multiplicative" if ratio else "additive"))


# -------------------------------------------------------------------- apply ---
def _adjust(sdba, qdm, sim, args):
    scen = qdm.adjust(sim.chunk({"time": -1}), interp=args.interp,
                      extrapolation="constant")
    return scen.transpose(*sim.dims).load()


def adjust_member(sdba, qdm, attrs, sim, args):
    """Adjust one member (time, lat, lon), windowed if args.window > 0."""
    units = attrs["units"]
    var = attrs["variable"]
    trace = float(attrs.get("precip_trace") or -1.0)
    sim = sim.rename(var).assign_attrs(units=units).load()
    if trace > 0:
        sim = sdba.processing.jitter_under_thresh(sim, thresh=_thresh(trace, units))

    years = np.asarray(to_datetime_index(sim).year)
    first, last = int(years.min()), int(years.max())
    if args.window and last - first + 1 > args.window:
        windows = make_windows(first, last, args.window, args.step)
        assigned = assign_years(windows, first, last)
        out = sim.copy(data=np.full(sim.shape, np.nan, dtype=np.float64))
        for i, (a, b) in enumerate(windows):
            runs = [r for j, r in assigned if j == i]
            if not runs:
                continue
            sel_w = (years >= a) & (years <= b)
            scen = _adjust(sdba, qdm, sim.isel(time=np.where(sel_w)[0]), args)
            wy = years[sel_w]
            for ra, rb in runs:
                take = (wy >= ra) & (wy <= rb)
                idx = np.where((years >= ra) & (years <= rb))[0]
                out[idx] = scen.isel(time=np.where(take)[0]).values
    else:
        out = _adjust(sdba, qdm, sim, args)
    if trace > 0:
        out = out.where(out.isnull() | (out >= trace), 0.0)
    return out.transpose(*sim.dims)


def cmd_apply(args):
    import xarray as xr

    sdba = _sdba(args.use_xclim)
    stem = _stem(args.qdm)
    keys = parse_keys(args.keys)
    var_names = list(parse_vars(args.vars))
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    for var in var_names:
        path = "{}_{}.nc".format(stem, var)
        qdm = sdba.QuantileDeltaMapping.from_dataset(xr.open_dataset(path).load())
        with open(path[:-3] + ".json") as fh:
            attrs = json.load(fh)
        groups, unmatched = group_by_member(expand(args.mod, var, keys.get(var)),
                                            args.member_regex)
        if unmatched:
            print("  WARNING: ignoring {} file(s) without member id".format(len(unmatched)))
        for member, files in groups.items():
            out_dir = args.out_dir or os.path.dirname(files[0])
            stem_f, ext = os.path.splitext(os.path.basename(files[0]))
            out_file = os.path.join(out_dir, "{}{}{}".format(stem_f, args.suffix, ext))
            if len(files) > 1:  # one output per member covering all its files
                out_file = os.path.join(out_dir, "{}_{}{}{}".format(
                    var, member, args.suffix, ext))
            if os.path.abspath(out_file) in map(os.path.abspath, files):
                raise ValueError("output would overwrite input: {}".format(out_file))
            if os.path.exists(out_file) and not args.overwrite:
                print("  skip (exists) {}".format(out_file))
                continue
            sim = open_var(files, var, None, args.time_floor)
            scen = adjust_member(sdba, qdm, attrs, sim, args)
            scen = scen.astype(np.float32).assign_attrs(sim.attrs)
            scen.attrs["units"] = attrs["units"]
            out = scen.to_dataset(name=var)
            out.attrs["history"] = "{} ({} windows: {}/{})".format(
                CITATION, "with" if args.window else "without", args.window, args.step)
            tmp = out_file + ".tmp"
            out.to_netcdf(tmp)
            os.replace(tmp, out_file)
            print("  {} {} -> {}".format(var, member, out_file))


# --------------------------------------------------------------------- main ---
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.quantile_mapping.ensemble_xsdba",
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

    sf = sub.add_parser("fit", help="train one pooled QDM per variable")
    common(sf)
    sf.add_argument("--ref", required=True, help="glob of the reference files")
    sf.add_argument("--period", required=True, help="calibration period YYYY-YYYY")
    sf.add_argument("--group", default="month", choices=["month", "season", "none"],
                    help="separate transfer functions per (default: %(default)s)")
    sf.add_argument("--n-quantiles", type=int, default=100)
    sf.add_argument("--ratio-vars", default="auto",
                    help="extra multiplicative variables besides precipitation: "
                         "'auto' (from the variable table, default), 'none' or a list")
    sf.add_argument("--precip-trace", type=float, default=None,
                    help="dry-day threshold in data units (jitter + zero below)")
    sf.add_argument("--adapt-freq", action="store_true",
                    help="adapt the model's dry-day frequency (needs --precip-trace)")
    sf.add_argument("--out", required=True, help="output stem, e.g. qdm.nc")

    sa = sub.add_parser("apply", help="adjust every member")
    common(sa)
    sa.add_argument("--qdm", required=True, help="the --out of fit")
    sa.add_argument("--window", type=int, default=30,
                    help="window length in years; 0 = whole member at once")
    sa.add_argument("--step", type=int, default=10)
    sa.add_argument("--interp", default="linear", choices=["linear", "nearest", "cubic"])
    sa.add_argument("--out-dir", default=None)
    sa.add_argument("--suffix", default="_qdm_xsdba")
    sa.add_argument("--overwrite", action="store_true")

    args = p.parse_args(argv)
    {"fit": cmd_fit, "apply": cmd_apply}[args.command](args)


if __name__ == "__main__":
    main()
