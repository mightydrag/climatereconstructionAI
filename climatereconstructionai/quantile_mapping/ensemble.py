"""Pooled QDM for multi-member ensembles (e.g. the MPI Grand Ensemble).

``python -m climatereconstructionai.quantile_mapping fit`` takes ONE driving
dataset whose (time, lat, lon) shape equals the reference. This module fits one
transfer function per variable and grid cell from ALL ensemble members pooled,
and optionally does so in sliding windows over a scenario period:

  list   print how the driving files are grouped into members (check first)
  fit    historical calibration: every member and the reference (e.g. CERRA
         coarsened to the input grid) are put on the common time steps, the
         members are stacked along time and the reference is repeated once per
         member (its quantiles are unchanged by that).
         Without --fut-mod: one EQM file (--out), for historical data.
         With --fut-mod: one QDM file per scenario window
         (<out stem>_<YYYY>-<YYYY>.npz) plus <out stem>_windows.json, which maps
         every scenario year to the window whose centre is closest.
  apply  corrects every member file; with a *_windows.json index each year is
         corrected with the QDM of its window.

Pooling keeps the members' individual values (each member is corrected with its
own x), so the ensemble spread survives, while the quantiles and the scenario
change at each quantile are estimated from the whole ensemble.

Both datasets must be on the SAME grid (e.g. the 2deg input grid of the model).

Examples
--------
  python -m climatereconstructionai.quantile_mapping.ensemble list \\
      --mod "/work/mpige_2deg/{var}/{var}_day_MPI-ESM_historical_*.nc" --vars tas

  # historical EQM, 1985-2005
  python -m climatereconstructionai.quantile_mapping.ensemble fit \\
      --ref "/work/cerra_2deg/{var}/cerra_dm_{var}_*_2deg.nc" \\
      --mod "/work/mpige_2deg/{var}/{var}_day_MPI-ESM_historical_*.nc" \\
      --vars tas:t2m,pr:tp --period 1985-2005 --precip-trace 0.05 \\
      --out qdm_hist.npz

  # scenario QDM in 30-year windows moved by 10 years
  python -m climatereconstructionai.quantile_mapping.ensemble fit \\
      --ref ... --mod ... --vars tas:t2m,pr:tp --period 1985-2005 \\
      --fut-mod "/work/mpige_2deg/{var}/{var}_day_MPI-ESM_rcp85_*.nc" \\
      --fut-period 2006-2100 --window 30 --step 10 --precip-trace 0.05 \\
      --out qdm_rcp85.npz            # -> qdm_rcp85_2006-2035.npz, ..., qdm_rcp85_windows.json

  python -m climatereconstructionai.quantile_mapping.ensemble apply \\
      --qdm qdm_rcp85_windows.json \\
      --mod "/work/mpige_2deg/{var}/{var}_day_MPI-ESM_rcp85_*.nc" \\
      --vars tas,pr --out-dir /work/mpige_2deg_qdm

--vars takes MOD_NAME[:REF_NAME]. The transfer functions are stored under
MOD_NAME (the name in the driving files, which `apply` looks up); REF_NAME is
the variable name in the reference files if it differs. MOD_NAME may also be
a folder key of climatereconstructionai/variables.py (--vars t2m,relative_humidity
is read as --vars 2t,2r; {key} is still t2m, relative_humidity).
"""

import argparse
import glob
import json
import os
import re
from collections import OrderedDict

import numpy as np

from .. import variables as variable_table
from .quantile_mapping import (
    DEFAULT_N_QUANTILES,
    DEFAULT_PRECIP_NAMES,
    QDM_REFERENCE,
    QuantileDeltaMapping,
    apply_qdm_to_netcdf,
    load_qdm,
)

DEFAULT_MEMBER_REGEX = r"(r\d+i\d+p\d+(?:f\d+)?)"
MEMBER_DIMS = ("member", "ensemble", "realization", "ens", "member_id")


# ------------------------------------------------------------ pure helpers ---
def short_name(name):
    """Variable name in the files for a folder key of climatereconstructionai/
    variables.py ('t2m' -> '2t', 'relative_humidity' -> '2r'); other names
    (CERRA short names, CMIP names such as 'tas') are returned unchanged."""
    try:
        return variable_table.short_of(name)
    except KeyError:
        return name


def parse_vars(spec):
    """'tas:t2m,pr' -> OrderedDict(tas='t2m', pr='pr')

    MOD_NAME may also be a folder key of the variable table: 't2m' is read as
    '2t' and 'relative_humidity' as '2r', so '--vars t2m,relative_humidity'
    equals '--vars 2t,2r'. An explicit REF_NAME is used as given.
    """
    out = OrderedDict()
    for item in spec.split(","):
        item = item.strip()
        if item:
            mod_name, _, ref_name = item.partition(":")
            mod_name = short_name(mod_name)
            out[mod_name] = ref_name or mod_name
    return out


def parse_years(period):
    """'1985-2005' -> (1985, 2005); '1990' -> (1990, 1990)"""
    a, _, b = period.partition("-")
    return int(a), int(b or a)


def year_slice(years):
    return ("{}-01-01".format(years[0]), "{}-12-31T23:59:59".format(years[1]))


def group_by_member(files, member_regex=DEFAULT_MEMBER_REGEX):
    """Group paths by the first regex group found in the file name."""
    rx = re.compile(member_regex)
    groups, unmatched = OrderedDict(), []
    for f in files:
        m = rx.search(os.path.basename(f))
        if m is None:
            unmatched.append(f)
            continue
        groups.setdefault(m.group(1) if m.groups() else m.group(0), []).append(f)
    return groups, unmatched


def make_windows(start, end, length, step):
    """Windows of `length` years moved by `step`, covering start..end.

    The last window is aligned to `end` if the regular steps do not reach it.
    A period shorter than `length` gives one window over the whole period.
    """
    if end - start + 1 <= length:
        return [(start, end)]
    starts = list(range(start, end - length + 2, step))
    if starts[-1] + length - 1 < end:
        starts.append(end - length + 1)
    return [(s, s + length - 1) for s in starts]


def assign_years(windows, start, end):
    """Map each year start..end to the containing window with the closest centre.

    Returns [(window_index, (first_year, last_year)), ...] as contiguous runs.
    """
    runs = []
    for y in range(start, end + 1):
        best = None
        for i, (a, b) in enumerate(windows):
            if a <= y <= b:
                d = abs(y - (a + b) / 2.0)
                if best is None or d < best[0]:
                    best = (d, i)
        if best is None:
            raise ValueError("year {} is not covered by any window".format(y))
        i = best[1]
        if runs and runs[-1][0] == i and runs[-1][1][1] == y - 1:
            runs[-1] = (i, (runs[-1][1][0], y))
        else:
            runs.append((i, (y, y)))
    return runs


def pool_members(ref, members):
    """Stack members along time and repeat ref once per member.

    ref: (t, lat, lon); members: list of (t, lat, lon) with the same shape.
    """
    for i, m in enumerate(members):
        if m.shape != ref.shape:
            raise ValueError(
                "member {} has shape {}, reference {}".format(i, m.shape, ref.shape)
            )
    n = len(members)
    return np.tile(ref, (n, 1, 1)), np.concatenate(members, axis=0)


# ------------------------------------------------------------- I/O helpers ---
class _AutoKeys(dict):
    """--keys auto: folder key of each variable from climatereconstructionai/variables.py."""

    def get(self, name, default=None):
        return variable_table.key_of(name)


def parse_keys(spec):
    """'2t=t2m,z500=z500' -> {'2t': 't2m', 'z500': 'z500'}; 'auto' -> from the
    variable table (2t -> t2m, msl -> mslp, ...; unknown names stay as they are)."""
    if spec is not None and spec.strip() == "auto":
        return _AutoKeys()
    out = {}
    for item in (spec or "").split(","):
        if item.strip():
            name, _, key = item.strip().partition("=")
            out[name] = key or name
    return out


PREFERRED_VARIANT = "d01"
_YEAR_VARIANT = re.compile(r"^(.*_)((?:1|2)\d{3})_(.+)\.nc$")


def prefer_variant(files, prefer=PREFERRED_VARIANT):
    """Keep one processing variant per year.

    If the same year exists in several variants, e.g.
    cerra_dm_t2m_1989_remapcon_d01_ger_2deg.nc and
    cerra_dm_t2m_1989_remapcon_land_thr0.5_ger_2deg.nc, only the file whose
    variant contains `prefer` is kept. Years with a single file and file names
    without a _YYYY_ part are left unchanged.
    """
    if not prefer:
        return files
    groups = OrderedDict()
    for f in files:
        m = _YEAR_VARIANT.match(os.path.basename(f))
        groups.setdefault((m.group(1), m.group(2)) if m else f, []).append(f)
    out, dropped = [], []
    for fs in groups.values():
        pref = [f for f in fs if len(fs) > 1
                and prefer in _YEAR_VARIANT.match(os.path.basename(f)).group(3)]
        if pref:
            out.extend(pref)
            dropped.extend(f for f in fs if f not in pref)
        else:
            out.extend(fs)
    if dropped:
        print("  using the '{}' variant, ignoring {} other file(s), e.g. {}".format(
            prefer, len(dropped), os.path.basename(dropped[0])))
    return out


def expand(pattern, var, key=None, prefer=PREFERRED_VARIANT):
    """Glob pattern(s) with {var} (variable name) and {key} (folder key).

    Several patterns can be given separated by commas, e.g. the historical and
    the SSP files of the same members to extend a calibration period past 2014;
    files of one member are then joined along time. If a year matches several
    processing variants, the one containing `prefer` (default 'd01') is used.
    """
    files, empty = [], []
    for part in pattern.split(","):
        part = part.strip()
        if not part:
            continue
        pat = part.format(var=var, key=key or var)
        found = glob.glob(pat)
        if not found:
            empty.append(pat)
        files.extend(found)
    if empty:
        raise FileNotFoundError("No files match {}".format(
            ", ".join(repr(p) for p in empty)))
    return prefer_variant(sorted(set(files)), prefer)


def to_datetime_index(da, time_floor=None):
    import pandas as pd

    idx = da.indexes["time"]
    if not isinstance(idx, pd.DatetimeIndex):  # CFTimeIndex
        try:
            idx = idx.to_datetimeindex(unsafe=True, time_unit="ns")
        except TypeError:
            idx = idx.to_datetimeindex()
    return idx.floor(time_floor) if time_floor else idx


def open_var(files, var, years=None, time_floor=None):
    """Lazily open one member (or the reference) as (time, lat, lon)."""
    import xarray as xr

    try:
        ds = xr.open_mfdataset(files, combine="by_coords")
    except Exception as exc:
        raise RuntimeError(
            "cannot read input file(s):\n  {}\n({}: {})".format(
                "\n  ".join(files), type(exc).__name__, exc)
        ) from exc
    if var not in ds:
        raise KeyError("Variable {!r} not in input file(s):\n  {}\n(has {})".format(
            var, "\n  ".join(files), list(ds.data_vars)))
    da = ds[var]
    da = da.assign_coords(time=to_datetime_index(da, time_floor))
    if years is not None:
        da = da.sel(time=slice(*year_slice(years)))
    if da.indexes["time"].has_duplicates:
        raise ValueError("Duplicate time steps in {} ... (overlapping files or too "
                         "coarse --time-floor?)".format(files[0]))
    return da


def open_members(pattern, var, member_regex, years=None, time_floor=None, key=None):
    groups, unmatched = group_by_member(expand(pattern, var, key), member_regex)
    if unmatched:
        print("  WARNING: ignoring {} file(s) without member id, e.g. {}".format(
            len(unmatched), unmatched[0]))
    members = OrderedDict()
    for key, files in groups.items():
        da = open_var(files, var, years, time_floor)
        dim = next((d for d in MEMBER_DIMS if d in da.dims), None)
        if dim is None:
            members[key] = da
        else:  # all members in one file
            for i, v in enumerate(da[dim].values):
                members["{}_{}".format(key, v)] = da.isel({dim: i}).drop_vars(
                    dim, errors="ignore")
    if not members:
        raise RuntimeError("No ensemble members found for {}".format(var))
    for key, da in members.items():
        if da.ndim != 3 or da.dims[0] != "time":
            raise ValueError("member {} must be (time, lat, lon), got {}".format(
                key, da.dims))
    return members


# ----------------------------------------------------------------- commands ---
def cmd_list(args):
    keys = parse_keys(args.keys)
    for var in parse_vars(args.vars):
        groups, unmatched = group_by_member(expand(args.mod, var, keys.get(var)),
                                            args.member_regex)
        print("[{}] {} members".format(var, len(groups)))
        for k, fs in groups.items():
            print("  {:<20s} {:4d} file(s)  {} ... {}".format(
                k, len(fs), os.path.basename(fs[0]), os.path.basename(fs[-1])))
        if unmatched:
            print("  WARNING: {} file(s) without member id, e.g. {}".format(
                len(unmatched), unmatched[0]))


def _load_hist(args, mod_name, ref_name, hist_years):
    import pandas as pd

    key = parse_keys(args.keys).get(mod_name)
    ref = open_var(expand(args.ref, ref_name, key), ref_name, hist_years,
                   args.time_floor)
    if ref.ndim != 3 or ref.dims[0] != "time":
        raise ValueError("reference must be (time, lat, lon), got {}".format(ref.dims))
    members = open_members(args.mod, mod_name, args.member_regex, hist_years,
                           args.time_floor, key)
    common = to_datetime_index(ref)
    for key, da in members.items():
        if da.shape[1:] != ref.shape[1:]:
            raise ValueError("member {} grid {} != reference grid {}: regrid both to "
                             "the same grid first".format(key, da.shape[1:],
                                                          ref.shape[1:]))
        common = common.intersection(to_datetime_index(da))
    if len(common) == 0:
        raise RuntimeError("No common time steps of reference and members (different "
                           "time stamps per day? try --time-floor D)")
    print("  historical: {} members x {} common steps ({} .. {}), {} reference steps "
          "dropped".format(len(members), len(common), common[0].date(),
                           common[-1].date(), len(ref.time) - len(common)))
    ref_v = ref.sel(time=common).values.astype(np.float64)
    mem_v = [da.sel(time=common).values.astype(np.float64) for da in members.values()]
    ref_p, mod_p = pool_members(ref_v, mem_v)
    time_p = np.tile(pd.DatetimeIndex(common).values, len(mem_v))
    return ref_p, mod_p, time_p


def _load_window(members, years, grid):
    vals, times = [], []
    for key, da in members.items():
        w = da.sel(time=slice(*year_slice(years)))
        if w.sizes["time"] == 0:
            raise RuntimeError("member {} has no data in {}-{}".format(key, *years))
        got = sorted(set(to_datetime_index(w).year))
        if got[0] != years[0] or got[-1] != years[1]:
            print("  WARNING: member {} covers only {}-{} of window {}-{}".format(
                key, got[0], got[-1], *years))
        if w.shape[1:] != grid:
            raise ValueError("member {} grid {} != reference grid {}".format(
                key, w.shape[1:], grid))
        vals.append(w.values.astype(np.float64))
        times.append(to_datetime_index(w).values)
    return np.concatenate(vals, axis=0), np.concatenate(times)


def parse_ratio_vars(spec, names=()):
    """'tp_10dsum,tp_30dsum' -> {'tp_10dsum': True, 'tp_30dsum': True};
    'auto' -> the variables of `names` marked multiplicative in the variable
    table (precipitation and its rolling sums); 'none' or empty -> {}."""
    spec = (spec or "").strip()
    if spec == "auto":
        return {v: True for v in names if variable_table.is_multiplicative(v)}
    if spec == "none":
        return {}
    return {v.strip(): True for v in spec.split(",") if v.strip()}


def _new_qdm(args, var_map):
    ratio = parse_ratio_vars(getattr(args, "ratio_vars", None), list(var_map))
    unknown = sorted(set(ratio) - set(var_map))
    if unknown:
        raise SystemExit("--ratio-vars {} not in --vars".format(unknown))
    return QuantileDeltaMapping(
        list(var_map), n_quantiles=args.n_quantiles,
        group_by_month=args.group_by_month, precip_names=DEFAULT_PRECIP_NAMES,
        trace=args.precip_trace, ratio=ratio)


def cmd_fit(args):
    var_map = parse_vars(args.vars)
    hist_years = parse_years(args.period)
    stem = args.out[:-4] if args.out.endswith(".npz") else args.out

    if not args.fut_mod:
        qdm = _new_qdm(args, var_map)
        for mod_name, ref_name in var_map.items():
            print("=== {} (reference: {}) ===".format(mod_name, ref_name))
            ref_p, mod_p, time_p = _load_hist(args, mod_name, ref_name, hist_years)
            qdm.fit(mod_name, ref_p, mod_p, time=time_p)
        qdm.save(stem + ".npz")
        print("saved {}.npz (EQM, for data of the calibration climate)".format(stem))
        return

    if not args.fut_period:
        raise SystemExit("--fut-mod requires --fut-period")
    fut_years = parse_years(args.fut_period)
    windows = make_windows(fut_years[0], fut_years[1], args.window, args.step)
    print("scenario windows: {}".format(
        ", ".join("{}-{}".format(a, b) for a, b in windows)))
    qdms = [_new_qdm(args, var_map) for _ in windows]

    for mod_name, ref_name in var_map.items():
        print("=== {} (reference: {}) ===".format(mod_name, ref_name))
        ref_p, mod_p, time_p = _load_hist(args, mod_name, ref_name, hist_years)
        fut_members = open_members(args.fut_mod, mod_name, args.member_regex,
                                   fut_years, args.time_floor,
                                   parse_keys(args.keys).get(mod_name))
        # read every member ONCE: the windows overlap (30 y, step 10), so lazy
        # slicing would decompress each year from disk ~3 times
        fut_members = OrderedDict((k, da.load()) for k, da in fut_members.items())
        first = None
        for qdm, years in zip(qdms, windows):
            fut_v, fut_t = _load_window(fut_members, years, ref_p.shape[1:])
            # the calibration quantiles are the same for every window
            qdm.fit(mod_name, ref_p, mod_p, time=time_p, mod_fut=fut_v,
                    fut_time=fut_t, hist_from=first)
            if first is None:
                first = qdm
            print("  window {}-{}: {} members x {} steps".format(
                years[0], years[1], len(fut_members),
                fut_v.shape[0] // len(fut_members)))
        del ref_p, mod_p

    entries = []
    runs = assign_years(windows, fut_years[0], fut_years[1])
    for i, (qdm, years) in enumerate(zip(qdms, windows)):
        path = "{}_{}-{}.npz".format(stem, years[0], years[1])
        qdm.save(path)
        apply_runs = [list(r) for j, r in runs if j == i]
        entries.append({"file": os.path.basename(path), "fit_years": list(years),
                        "apply_years": apply_runs})
    index = {"hist_period": list(hist_years), "fut_period": list(fut_years),
             "window": args.window, "step": args.step, "variables": list(var_map),
             "windows": entries, "reference": QDM_REFERENCE}
    index_path = stem + "_windows.json"
    with open(index_path, "w") as fh:
        json.dump(index, fh, indent=2)
    for e in entries:
        print("  {}: fitted on {}-{}, applied to {}".format(
            e["file"], e["fit_years"][0], e["fit_years"][1],
            ", ".join("{}-{}".format(a, b) for a, b in e["apply_years"])))
    print("saved {}".format(index_path))


def apply_windowed(in_path, out_path, index_path, var_names=None):
    """Apply per-window QDMs (from a *_windows.json index) to one NetCDF file."""
    import xarray as xr

    with open(index_path) as fh:
        index = json.load(fh)
    base = os.path.dirname(os.path.abspath(index_path))
    cache = {}

    def get(i):
        if i not in cache:
            cache[i] = load_qdm(os.path.join(base, index["windows"][i]["file"]))
        return cache[i]

    ds = xr.open_dataset(in_path)
    out = ds.copy()
    for var in var_names or index["variables"]:
        if var not in ds:
            continue
        da = ds[var]
        if da.ndim != 3 or da.dims[0] != "time":
            raise ValueError("{} must be (time, lat, lon), got {}".format(var, da.dims))
        tidx = to_datetime_index(da)
        years = np.asarray(tidx.year)
        vals = da.values.astype(np.float64)
        res = np.full_like(vals, np.nan)
        done = np.zeros(len(years), dtype=bool)
        for i, entry in enumerate(index["windows"]):
            for a, b in entry["apply_years"]:
                sel = (years >= a) & (years <= b)
                if not sel.any():
                    continue
                qdm = get(i)
                t = tidx.values[sel] if qdm.group_by_month else None
                res[sel] = qdm.apply(var, vals[sel], time=t)
                done |= sel
        if not done.all():
            raise ValueError("{}: years {} of {} are outside the scenario period {}-{} "
                             "of {}".format(var, sorted(set(years[~done]))[:5], in_path,
                                            *index["fut_period"], index_path))
        out[var] = (da.dims, res.astype(da.dtype, copy=False), da.attrs)
    out.attrs["history"] = "Input bias-corrected with windowed quantile delta " \
        "mapping (QDM; {}) using {}\n{}".format(
            QDM_REFERENCE, os.path.basename(index_path), out.attrs.get("history", ""))
    out.to_netcdf(out_path)
    return out_path


def cmd_apply(args):
    windowed = args.qdm.endswith(".json")
    if args.vars:
        var_names = list(parse_vars(args.vars))
    elif windowed:
        with open(args.qdm) as fh:
            var_names = json.load(fh)["variables"]
    else:
        var_names = load_qdm(args.qdm).data_types
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    keys = parse_keys(args.keys)
    for var in var_names:
        for f in expand(args.mod, var, keys.get(var)):
            stem, ext = os.path.splitext(os.path.basename(f))
            out = os.path.join(args.out_dir or os.path.dirname(f),
                               "{}{}{}".format(stem, args.suffix, ext))
            if os.path.abspath(out) == os.path.abspath(f):
                raise ValueError("output would overwrite input: {}".format(f))
            if os.path.exists(out) and not args.overwrite:
                print("  skip (exists) {}".format(out))
                continue
            try:
                if windowed:
                    apply_windowed(f, out, args.qdm, [var])
                else:
                    apply_qdm_to_netcdf(f, out, args.qdm, data_types=[var])
            except Exception as exc:
                raise RuntimeError(
                    "error while correcting input file:\n  {}\n"
                    "({}: {})".format(f, type(exc).__name__, exc)
                ) from exc
            print("  {} -> {}".format(os.path.basename(f), out))


# ------------------------------------------------------------------- main ---
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.quantile_mapping.ensemble",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, vars_required=True):
        sp.add_argument("--mod", required=True,
                        help="glob of the driving files, several separated by commas "
                             "(e.g. historical,ssp); {var} -> variable name, "
                             "{key} -> folder key (see --keys)")
        sp.add_argument("--keys", default="auto",
                        help="folder key per variable for the {key} placeholder: "
                             "'auto' (default) takes it from "
                             "climatereconstructionai/variables.py (2t -> t2m, "
                             "msl -> mslp, ...; other names stay as they are), or "
                             "explicit VAR=KEY pairs, e.g. 2t=t2m,z500=z500")
        sp.add_argument("--vars", required=vars_required,
                        help="comma separated MOD_NAME[:REF_NAME]; folder keys of "
                             "climatereconstructionai/variables.py are accepted "
                             "too (t2m -> 2t, relative_humidity -> 2r, ...)")
        sp.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX,
                        help="regex on the file name, first group = member id "
                             "(default %(default)s, e.g. r1i1p1f1, r001i1850p3)")

    common(sub.add_parser("list", help="show the member grouping"))

    sf = sub.add_parser("fit", help="fit a pooled EQM / windowed QDM")
    common(sf)
    sf.add_argument("--ref", required=True,
                    help="glob of the reference files (e.g. CERRA on the input "
                         "grid); {var} -> REF_NAME, {key} -> folder key")
    sf.add_argument("--period", required=True,
                    help="calibration period YYYY-YYYY (overlap of ref and --mod)")
    sf.add_argument("--fut-mod", default=None,
                    help="glob of the scenario files (members pooled per window)")
    sf.add_argument("--fut-period", default=None, help="scenario period YYYY-YYYY")
    sf.add_argument("--window", type=int, default=30, help="window length in years")
    sf.add_argument("--step", type=int, default=10, help="window step in years")
    sf.add_argument("--n-quantiles", type=int, default=DEFAULT_N_QUANTILES)
    sf.add_argument("--group-by-month", action="store_true",
                    help="12 transfer functions per cell (pre-apply with 'apply'; "
                         "the training loader rejects monthly fits)")
    sf.add_argument("--ratio-vars", default="auto",
                    help="variables corrected multiplicatively in addition to "
                         "precipitation (tp, pr, precip, prate): 'auto' (default) "
                         "= those marked qdm='mul' in climatereconstructionai/"
                         "variables.py (e.g. tp_10dsum, tp_30dsum), 'none', or a "
                         "comma separated list")
    sf.add_argument("--precip-trace", type=float, default=None,
                    help="dry-day threshold of the multiplicative variables in "
                         "data units, e.g. 0.05 for mm/day (recommended)")
    sf.add_argument("--time-floor", default=None,
                    help="floor time stamps before matching, e.g. D")
    sf.add_argument("--out", required=True,
                    help="output .npz (with --fut-mod: prefix of the window files)")

    sa = sub.add_parser("apply", help="apply to every member file")
    common(sa, vars_required=False)
    sa.add_argument("--qdm", required=True,
                    help=".npz (EQM) or *_windows.json (scenario windows)")
    sa.add_argument("--out-dir", default=None,
                    help="output directory (default: next to each input)")
    sa.add_argument("--suffix", default="_qdm")
    sa.add_argument("--overwrite", action="store_true")

    args = p.parse_args(argv)
    {"list": cmd_list, "fit": cmd_fit, "apply": cmd_apply}[args.command](args)


if __name__ == "__main__":
    main()
