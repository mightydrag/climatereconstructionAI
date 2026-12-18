"""Multivariate bias correction with MBCn -- joint alternative to the
per-variable QDM of ``climatereconstructionai.quantile_mapping.ensemble``.

MBCn (Cannon 2018, doi:10.1007/s00382-017-3580-6) corrects ALL requested
variables together, in two parts per grid cell and month:

  1. a univariate QDM per variable (multiplicative for precipitation, specific
     humidity, ... as in the variable table, additive for the others), which
     sets the values and keeps the projected change of every variable;
  2. an N-dimensional quantile mapping on randomly rotated axes, which sets only
     the ORDER of those values in time, so that the dependence between the
     variables follows the reference.

  fit    trains part 2 from the reference and ALL calibration members pooled and
         stores the calibration data, which part 1 needs again at apply time:
           <out stem>.json       variables, kinds, members, settings
           <out stem>.npz        rotations and transfer functions of part 2
           <out stem>_calib.nc   reference and pooled members (large:
                                 4 byte x variables x cells x days x members)
  apply  adjusts every member over all variables at once. The values of a member
         are ranked within its own window, as in ensemble_xsdba: a scenario is
         adjusted in sliding windows (--window, --step), --window 0 adjusts each
         member in one piece (historical data).

Notes
  * Plain numpy instead of xsdba.MBCn, which cannot do this: it supports neither
    monthly groups nor pooled members, up to version 0.7 the data to adjust must
    be as long as the calibration data, and in 0.8 / 0.9 it leaves the dependence
    uncorrected (ranks of the rotated data not scaled to 0..1). For equally long
    data both give the same result (tests/test_ensemble_mbcn.py, xsdba < 0.8).
  * Only members that have every variable are used (a dependence between variables
    needs all of them); the others are listed and skipped.
  * Dry days: only for precipitation (--precip-trace), values below the trace are
    replaced by small random ones before and set to 0 after adjusting.
  * A variable that is missing in a whole cell (e.g. soil water over sea) stays
    missing there; the other variables of the cell are still adjusted.
  * Correct only variables together whose dependence matters, e.g. the inputs of
    one experiment. With dozens of variables the rotations mix everything with
    everything and the result gets worse.

Examples
--------
  # inputs trained on ERA5, one --ref per variable (in the order of --vars)
  python -m climatereconstructionai.quantile_mapping.ensemble_mbcn fit \\
      --ref "/work/.../era5_data/q/era5_dm_q_lev85000_*_ger32_2deg.nc" \\
      --ref "/work/.../era5_data/t/era5_dm_t_lev85000_*_ger32_2deg.nc" \\
      --vars q850_era5:q,t850_era5:t --keys auto --period 1985-2015 --time-floor D \\
      --mod "/work/.../mpi-ge/{key}/{key}_day_*_historical_*.nc,/work/.../mpi-ge/{key}/{key}_day_*_ssp370_*.nc" \\
      --jobs 32 --out /work/.../qdm_mpige/era5/mbcn

  python -m climatereconstructionai.quantile_mapping.ensemble_mbcn apply \\
      --qdm /work/.../qdm_mpige/era5/mbcn --vars q850_era5,t850_era5 --keys auto \\
      --mod "/work/.../mpi-ge/{key}/{key}_day_MPI-ESM1-2-LR_ssp370_*.nc" \\
      --window 30 --step 10 --time-floor D --jobs 32 --out-dir /work/.../mpige_2deg_mbcn
"""

import argparse
import contextlib
import json
import multiprocessing
import os

import numpy as np

from .. import variables as variable_table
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
            "doi:10.1007/s00382-017-3580-6)")
GROUPS = {
    "month": {"m{:02d}".format(m): (m,) for m in range(1, 13)},
    "season": {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)},
    "none": {"all": tuple(range(1, 13))},
}


# ------------------------------------------------------------------ helpers ---
def _stem(path):
    root, ext = os.path.splitext(path)
    return root if ext in (".nc", ".npz", ".json") else path


def is_precip(var):
    """Precipitation incl. its rolling sums and ERA5 twins: gets the dry-day
    treatment. Other multiplicative variables (humidity, radiation) do not."""
    return var in DEFAULT_PRECIP_NAMES or str(variable_table.key_of(var)).startswith("tp")


def var_kinds(names, ratio_vars):
    """{variable: "*" or "+"} of the univariate QDM."""
    ratio = parse_ratio_vars(ratio_vars, names)
    unknown = sorted(set(ratio) - set(names))
    if unknown:
        raise SystemExit("--ratio-vars {} not in --vars".format(unknown))
    return {v: "*" if v in ratio or is_precip(v) else "+" for v in names}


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


def common_members(per_var):
    """Members present for every variable. per_var: {variable: iterable}."""
    sets = {v: set(m) for v, m in per_var.items()}
    names = [m for m in next(iter(per_var.values()))
             if all(m in s for s in sets.values())]
    for m in sorted(set().union(*sets.values()) - set(names)):
        print("  WARNING: member {} skipped, no data for {}".format(
            m, ", ".join(v for v in sets if m not in sets[v])))
    if not names:
        raise RuntimeError("no member has all variables")
    return names


def jitter(x, trace, rng):
    """Values below trace -> uniform random in (0, trace); NaN stays NaN."""
    noise = trace * (1.0 - rng.random(x.shape, dtype=np.float32)) * 0.999
    with np.errstate(invalid="ignore"):
        return np.where(x < trace, noise.astype(x.dtype), x)


def same_grid(a, b, what):
    if a.shape[1:] != b.shape[1:]:
        raise ValueError("{}: grid {} != reference grid {}".format(
            what, a.shape[1:], b.shape[1:]))
    for d1, d2 in zip(a.dims[1:], b.dims[1:]):
        if d1 in a.coords and d2 in b.coords and not np.allclose(
                a[d1].values, b[d2].values, atol=1e-3):
            raise ValueError("{}: {} differs from the reference grid".format(what, d1))


# -------------------------------------------------------------- MBCn (numpy) ---
# Arrays end in (..., step). Transfer functions are stored at `nodes` quantile
# levels; a value is corrected by the function at its own rank (QDM).
def quantile_nodes(n):
    """n equally spaced levels, half a step away from 0 and 1."""
    return (np.arange(n) + 0.5) / n


def _interp_sorted(y, pos):
    """Linear interpolation of y (..., n) at fractional indices pos."""
    lo = np.clip(np.floor(pos).astype(int), 0, y.shape[-1] - 2)
    w = pos - lo
    return y[..., lo] * (1 - w) + y[..., lo + 1] * w


def quantiles(x, nodes):
    return _interp_sorted(np.sort(x, axis=-1), nodes * (x.shape[-1] - 1))


def _at_ranks(table, n_steps, nodes):
    """table (..., node) at the levels of n_steps ranked values; constant
    beyond the outer nodes."""
    tau = np.linspace(0.0, 1.0, n_steps)
    pos = np.clip(tau * len(nodes) - 0.5, 0, len(nodes) - 1)
    return _interp_sorted(table, pos)


def _put_by_rank(values, order):
    """values sorted along ranks -> the steps with these ranks."""
    out = np.empty(order.shape)
    np.put_along_axis(out, order, np.broadcast_to(values, order.shape), axis=-1)
    return out


def rotations(n_iter, n_var, rng):
    """Random orthogonal matrices (Mezzadri 2007): (iteration, n_var, n_var)."""
    q, r = np.linalg.qr(rng.standard_normal((n_iter, n_var, n_var)))
    return q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]


def standardize(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)


def _rotate(rot, x):
    return np.tensordot(rot, x, axes=(1, 0))


def npdf_train(ref, hist, rots, nodes):
    """ref, hist (var, cell, step) -> additive functions (iter, var, cell, node)."""
    ref, hist = standardize(ref), standardize(hist)
    table = np.empty((len(rots),) + ref.shape[:2] + (len(nodes),), dtype=np.float32)
    back = np.eye(ref.shape[0])
    for k, rot in enumerate(rots):
        ref, hist = _rotate(rot @ back, ref), _rotate(rot @ back, hist)
        order = np.argsort(hist, axis=-1)
        hist_sorted = np.take_along_axis(hist, order, -1)
        table[k] = quantiles(ref, nodes) - _interp_sorted(
            hist_sorted, nodes * (hist.shape[-1] - 1))
        hist = _put_by_rank(hist_sorted + _at_ranks(table[k], hist.shape[-1], nodes), order)
        back = rot.T
    return table


def npdf_adjust(sim, table, rots, nodes):
    """sim (var, cell, period, step), ranked within every period."""
    sim = standardize(sim)
    back = np.eye(sim.shape[0])
    for k, rot in enumerate(rots):
        sim = _rotate(rot @ back, sim)
        order = np.argsort(sim, axis=-1)
        add = _at_ranks(table[k], sim.shape[-1], nodes)[:, :, None]
        sim = sim + _put_by_rank(add, order)
        back = rot.T
    return _rotate(back, sim)


def qdm(ref, hist, sim, kind, nodes):
    """Univariate QDM: ref, hist (cell, step), sim (cell, period, step). Returns
    the corrected values sorted along the last axis."""
    rq, hq = quantiles(ref, nodes), quantiles(hist, nodes)
    if kind == "*":
        table = rq / np.where(hq > 0, hq, np.inf)
    else:
        table = rq - hq
    factor = _at_ranks(table, sim.shape[-1], nodes)[:, None]
    sim = np.sort(sim, axis=-1)
    return np.sort(sim * factor if kind == "*" else sim + factor, axis=-1)


def _fill_missing(missing, *arrays):
    """Independent noise for variables missing in a whole cell: it does not
    influence the order of the other variables. missing: (var, cell)."""
    rng = np.random.default_rng(0)
    for x in arrays:
        iv, ic = np.where(missing)
        x[iv, ic] = 10.0 + rng.standard_normal((len(iv),) + x.shape[2:])


def _prepare(ref, hist):
    """float64 copies with the members (var, cell, member, step) strung together,
    and the (var, cell) pairs without complete data."""
    ref = np.array(ref, dtype=np.float64)
    hist = np.array(hist, dtype=np.float64).reshape(hist.shape[:2] + (-1,))
    return ref, hist, ~np.isfinite(ref).all(-1) | ~np.isfinite(hist).all(-1)


def train_block(task):
    """Part 2 of one group and block of cells."""
    ref, hist, rots, nodes = task
    ref, hist, missing = _prepare(ref, hist)
    _fill_missing(missing, ref, hist)
    return npdf_train(ref, hist, rots, nodes)


def adjust_block(task):
    """Adjust sim (var, cell, period, step) -> same shape."""
    table, rots, nodes, ref, hist, sim, names, kinds = task
    ref, hist, missing = _prepare(ref, hist)
    sim = np.array(sim, dtype=np.float64)
    bad = ~np.isfinite(sim).all((-1, -2)) & ~missing
    if bad.any():
        raise ValueError("missing values in the data to adjust: {}".format(
            ", ".join(names[i] for i in np.where(bad.any(-1))[0])))
    _fill_missing(missing, ref, hist, sim)
    order = np.argsort(npdf_adjust(sim, table, rots, nodes), axis=-1)
    out = np.empty(sim.shape, dtype=np.float32)
    for i, v in enumerate(names):
        out[i] = _put_by_rank(qdm(ref[i], hist[i], sim[i], kinds[v], nodes), order[i])
    out[missing] = np.nan
    return out


def _cell_blocks(n_cells, jobs):
    return [b for b in np.array_split(np.arange(n_cells), max(1, min(jobs, n_cells)))]


def _init_worker():
    # one thread per process
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


@contextlib.contextmanager
def worker_map(jobs):
    """map() over blocks of cells, in `jobs` processes. Opened before any data
    file: the processes are forked."""
    if jobs <= 1:
        yield lambda f, tasks: [f(t) for t in tasks]
        return
    with multiprocessing.Pool(jobs, initializer=_init_worker) as pool:
        yield lambda f, tasks: pool.map(f, tasks, chunksize=1)


# ---------------------------------------------------------------------- fit ---
def cmd_fit(args):
    with worker_map(args.jobs) as run:
        _fit(args, run)


def _fit(args, run):
    import xarray as xr

    var_map = parse_vars(args.vars)
    names = list(var_map)
    if len(names) < 2:
        raise SystemExit("MBCn needs at least two variables, got {}".format(names))
    kinds = var_kinds(names, args.ratio_vars)
    refs = _pair_refs(args.ref, var_map)
    keys = parse_keys(args.keys)
    years = parse_years(args.period)
    stem = _stem(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)

    print("=== MBCn fit: {} ===".format(
        ", ".join("{} ({})".format(v, kinds[v]) for v in names)))
    ref, members = {}, {}
    for v, ref_name in var_map.items():
        ref[v] = open_var(expand(refs[v], ref_name, keys.get(v)), ref_name, years,
                          args.time_floor)
        members[v] = open_members(args.mod, v, args.member_regex, years,
                                  args.time_floor, keys.get(v))
    mems = common_members(members)
    first = ref[names[0]]
    common = to_datetime_index(first)
    for v in names:
        same_grid(ref[v], first, "reference {}".format(v))
        common = common.intersection(to_datetime_index(ref[v]))
        for m in mems:
            same_grid(members[v][m], first, "{} {}".format(v, m))
            common = common.intersection(to_datetime_index(members[v][m]))
    if len(common) == 0:
        raise RuntimeError("no common time steps (try --time-floor D)")
    print("  {} members x {} common steps ({} .. {})".format(
        len(mems), len(common), common[0].date(), common[-1].date()))

    units = {}
    rng = np.random.default_rng(args.seed)
    lat, lon = first.dims[1:]
    shape = (len(names), len(common)) + first.shape[1:]
    ref_a = np.empty(shape, dtype=np.float32)
    hist_a = np.empty((len(names), len(mems)) + shape[1:], dtype=np.float32)
    for i, v in enumerate(names):
        units[v] = ref[v].attrs.get("units")
        mu = members[v][mems[0]].attrs.get("units")
        if units[v] is None:
            raise ValueError("reference {} has no 'units' attribute".format(v))
        if mu != units[v]:
            print("  NOTE: {}: model units {!r} set to reference units {!r} -- make "
                  "sure the data were converted (preprocessing)".format(v, mu, units[v]))
        ref_a[i] = ref[v].sel(time=common).values
        for j, m in enumerate(mems):
            hist_a[i, j] = members[v][m].sel(time=common).values
        if args.precip_trace and is_precip(v):
            ref_a[i] = jitter(ref_a[i], args.precip_trace, rng)
            hist_a[i] = jitter(hist_a[i], args.precip_trace, rng)
        ok = np.isfinite(ref_a[i]).all(0) & np.isfinite(hist_a[i]).all((0, 1))
        if not ok.any():
            raise ValueError("{}: every cell has missing values".format(v))
        if not ok.all():
            print("  NOTE: {}: {} of {} cells have missing values and stay "
                  "missing".format(v, int((~ok).sum()), ok.size))

    nodes = quantile_nodes(args.n_quantiles)
    rots = rotations(args.n_iter, len(names), np.random.default_rng(args.seed))
    tables = {}
    months = np.asarray(common.month)
    n_cells = shape[-1] * shape[-2]
    blocks = _cell_blocks(n_cells, args.jobs)
    for label, group in GROUPS[args.group].items():
        t = np.where(np.isin(months, group))[0]
        if not len(t):
            print("  {}: no data, skipped".format(label))
            continue
        r = np.moveaxis(ref_a[:, t].reshape(len(names), len(t), n_cells), 1, -1)
        h = np.moveaxis(hist_a[:, :, t].reshape(
            len(names), len(mems), len(t), n_cells), -1, 1)
        parts = run(train_block, [(r[:, b], h[:, b], rots, nodes) for b in blocks])
        tables[label] = np.concatenate(parts, axis=2)
        print("  trained {} ({} steps x {} members)".format(label, len(t), len(mems)),
              flush=True)

    calib = xr.Dataset(
        {"ref": (("variable", "time", "lat", "lon"), ref_a),
         "hist": (("variable", "member", "time", "lat", "lon"), hist_a)},
        coords={"variable": names, "member": mems, "time": common,
                "lat": first[lat].values, "lon": first[lon].values})
    calib.to_netcdf(stem + "_calib.nc")
    np.savez(stem + ".npz", rotations=rots, nodes=nodes, **tables)
    with open(stem + ".json", "w") as fh:
        json.dump(dict(
            variables=names, kinds=kinds, units=units, precip_trace=args.precip_trace,
            hist_period=list(years), group=args.group, members=mems, method=CITATION,
            n_quantiles=args.n_quantiles, n_iter=args.n_iter, seed=args.seed),
            fh, indent=2)
    print("  saved {0}.json, {0}.npz, {0}_calib.nc".format(stem))


# -------------------------------------------------------------------- apply ---
def plan_periods(years, window, step):
    """[(index array of the window, boolean mask of the steps to keep), ...]"""
    first, last = int(years.min()), int(years.max())
    if not window or last - first + 1 <= window:
        return [(np.arange(len(years)), np.ones(len(years), dtype=bool))]
    windows = make_windows(first, last, window, step)
    assigned = assign_years(windows, first, last)
    plan = []
    for i, (a, b) in enumerate(windows):
        idx = np.where((years >= a) & (years <= b))[0]
        keep = np.zeros(len(idx), dtype=bool)
        for j, (ra, rb) in assigned:
            if j == i:
                keep |= (years[idx] >= ra) & (years[idx] <= rb)
        if keep.any():
            plan.append((idx, keep))
    return plan


def adjust_member(sim, time, calib, models, attrs, args, run):
    """sim: (variable, time, lat, lon) of one member -> adjusted copy."""
    names, kinds = attrs["variables"], attrs["kinds"]
    n_var, n_time = sim.shape[:2]
    flat = sim.reshape(n_var, n_time, -1)
    n_cells = flat.shape[-1]
    out = np.full(flat.shape, np.nan, dtype=np.float32)
    blocks = _cell_blocks(n_cells, args.jobs)
    months, years = np.asarray(time.month), np.asarray(time.year)
    cal_months = calib["time"].dt.month.values
    plan = plan_periods(years, args.window, args.step)
    for label, group in GROUPS[attrs["group"]].items():
        # windows of the same length are adjusted together (leap days differ)
        by_len = {}
        for idx, keep in plan:
            sel = np.isin(months[idx], group)
            if keep[sel].any():
                by_len.setdefault(int(sel.sum()), []).append((idx[sel], keep[sel]))
        if not by_len:
            continue
        if label not in models:
            raise ValueError("no transfer function for {}".format(label))
        t = np.where(np.isin(cal_months, group))[0]
        cal = calib.isel(time=t).load()
        r = np.moveaxis(cal["ref"].values.reshape(n_var, len(t), n_cells), 1, -1)
        h = np.moveaxis(cal["hist"].values.reshape(
            n_var, -1, len(t), n_cells), -1, 1)
        table = models[label]
        for periods in by_len.values():
            # (variable, cell, period, step)
            x = np.stack([np.moveaxis(flat[:, idx], 1, -1) for idx, _ in periods], axis=2)
            parts = run(adjust_block, [
                (table[:, :, b], models["rotations"], models["nodes"],
                 r[:, b], h[:, b], x[:, b], names, kinds)
                for b in blocks])
            res = np.concatenate(parts, axis=1)
            for p, (idx, keep) in enumerate(periods):
                out[:, idx[keep]] = np.moveaxis(res[:, :, p][..., keep], -1, 1)
    return out.reshape(sim.shape)


def cmd_apply(args):
    with worker_map(args.jobs) as run:
        _apply(args, run)


def _apply(args, run):
    import xarray as xr

    stem = _stem(args.qdm)
    with open(stem + ".json") as fh:
        attrs = json.load(fh)
    names = attrs["variables"]
    if set(parse_vars(args.vars)) != set(names):
        raise ValueError("--vars {} do not match the fitted variables {}".format(
            list(parse_vars(args.vars)), names))
    with np.load(stem + ".npz") as f:
        models = {k: f[k] for k in f.files}
    calib = xr.open_dataset(stem + "_calib.nc")
    keys = parse_keys(args.keys)
    trace = attrs.get("precip_trace")

    files = {}
    for v in names:
        files[v], unmatched = group_by_member(
            expand(args.mod, v, keys.get(v)), args.member_regex)
        if unmatched:
            print("  WARNING: {}: ignoring {} file(s) without member id".format(
                v, len(unmatched)))
    for member in common_members(files):
        targets = {}
        for v in names:
            src = files[v][member]
            base, ext = os.path.splitext(os.path.basename(src[0]))
            if len(src) > 1:  # one output per member covering all its files
                base = "{}_{}".format(v, member)
            folder = (os.path.join(args.out_dir, keys.get(v, v)) if args.out_dir
                      else os.path.dirname(src[0]))
            targets[v] = os.path.join(folder, base + args.suffix + ext)
            if os.path.abspath(targets[v]) in map(os.path.abspath, src):
                raise ValueError("output would overwrite input: {}".format(targets[v]))
        # all variables of a member belong together: skip only complete members
        if not args.overwrite and all(os.path.exists(f) for f in targets.values()):
            print("  skip (exists) {}".format(member))
            continue
        try:
            sim = {v: open_var(files[v][member], v, None, args.time_floor)
                   for v in names}
        except Exception as exc:
            raise RuntimeError(
                "error while reading the input files of member {}:\n  {}\n"
                "({}: {})".format(
                    member,
                    "\n  ".join("{}".format(", ".join(files[v][member]))
                                for v in names),
                    type(exc).__name__, exc)
            ) from exc
        first = sim[names[0]]
        time = to_datetime_index(first)
        same_grid(first, calib["ref"].isel(variable=0), member)
        for v in names:
            same_grid(sim[v], first, "{} {}".format(v, member))
            time = time.intersection(to_datetime_index(sim[v]))
        if not len(time):
            raise RuntimeError("{}: no common time steps".format(member))
        if len(time) < max(da.sizes["time"] for da in sim.values()):
            print("  WARNING: {}: variables cover different periods, using {} .. {}".format(
                member, time[0].date(), time[-1].date()))
        x = np.stack([sim[v].sel(time=time).values.astype(np.float32) for v in names])
        rng = np.random.default_rng(attrs["seed"])
        wet = [i for i, v in enumerate(names) if trace and is_precip(v)]
        for i in wet:
            x[i] = jitter(x[i], trace, rng)
        y = adjust_member(x, time, calib, models, attrs, args, run)
        for i in wet:
            with np.errstate(invalid="ignore"):
                y[i][y[i] < trace] = 0.0
        for i, v in enumerate(names):
            os.makedirs(os.path.dirname(targets[v]) or ".", exist_ok=True)
            da = sim[v].sel(time=time).copy(data=y[i]).assign_attrs(units=attrs["units"][v])
            out = da.to_dataset(name=v)
            out.attrs["history"] = "{} jointly over {} (window {}, step {})".format(
                CITATION, ",".join(names), args.window, args.step)
            tmp = targets[v] + ".tmp"
            out.to_netcdf(tmp)
            os.replace(tmp, targets[v])
        print("  {} -> {} file(s)".format(member, len(targets)), flush=True)
    calib.close()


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
        sp.add_argument("--jobs", type=int, default=1,
                        help="parallel processes over the grid cells")

    sf = sub.add_parser("fit", help="train one joint MBCn over all variables")
    common(sf)
    sf.add_argument("--ref", required=True, action="append",
                    help="glob(s) of the reference files; repeat once per --vars "
                         "entry to give each variable its own reference")
    sf.add_argument("--period", required=True, help="calibration period YYYY-YYYY")
    sf.add_argument("--group", default="month", choices=list(GROUPS),
                    help="separate transfer functions per (default: %(default)s)")
    sf.add_argument("--n-quantiles", type=int, default=100)
    sf.add_argument("--n-iter", type=int, default=20,
                    help="number of random rotations (default: %(default)s)")
    sf.add_argument("--ratio-vars", default="auto",
                    help="multiplicative variables besides precipitation: 'auto' "
                         "(from the variable table, default), 'none' or a list")
    sf.add_argument("--precip-trace", type=float, default=None,
                    help="dry-day threshold in data units; precipitation only")
    sf.add_argument("--seed", type=int, default=0, help="rotations and dry-day noise")
    sf.add_argument("--out", required=True, help="output stem, e.g. qdm_mpige/mbcn")

    sa = sub.add_parser("apply", help="adjust every member jointly over all variables")
    common(sa)
    sa.add_argument("--qdm", required=True, help="the --out of fit")
    sa.add_argument("--window", type=int, default=30,
                    help="window length in years; 0 = whole member at once")
    sa.add_argument("--step", type=int, default=10)
    sa.add_argument("--out-dir", default=None,
                    help="root of the per-variable output folders (<out-dir>/<key>)")
    sa.add_argument("--suffix", default="_mbcn")
    sa.add_argument("--overwrite", action="store_true")

    args = p.parse_args(argv)
    {"fit": cmd_fit, "apply": cmd_apply}[args.command](args)


if __name__ == "__main__":
    main()
