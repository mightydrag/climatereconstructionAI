"""Multivariate bias correction MBCn (Cannon 2018) on top of the in-house QDM.

Cannon, A. J. (2018). Multivariate quantile mapping bias correction: an
N-dimensional probability density function transform for climate model
simulations of multiple variables. Climate Dynamics, 50, 31-49.
https://doi.org/10.1007/s00382-017-3580-6

Univariate QDM corrects each variable's distribution but leaves the model's
dependence between variables (e.g. temperature vs dew point, rain vs
pressure) untouched. MBCn also transfers the reference's joint distribution:

  1. QDM per variable (change-preserving marginals; multiplicative with a
     dry-day threshold for precipitation)
  2. standardise reference, calibration and projection data
  3. repeat n_iter times: random orthogonal rotation, additive QDM along each
     rotated axis, rotate back (N-dimensional pdf transform, N-pdft)
  4. reorder the QDM values of each variable by the ranks of the N-pdft
     result: every variable keeps exactly its QDM distribution (incl. the
     projected change), the day-to-day combinations come from the N-pdft

As in Cannon's MBC::MBCn the calibration data are corrected with QDM against
themselves (EQM) and the projection data with QDM (tau from the projection's
own distribution). Convergence is monitored with the energy distance
between reference and corrected calibration data (standardised space).

mbcn() works on plain (time, variable) arrays; mbcn_fields() loops over grid
cells and calendar months; the command line (``run``) reads the member files
like quantile_mapping.ensemble and writes corrected files per member and
variable.
"""

import argparse
import json
import os

import numpy as np

from .quantile_mapping import QDM_REFERENCE, QuantileDeltaMapping

MBCN_REFERENCE = (
    "Cannon, A. J. (2018). Multivariate quantile mapping bias correction: an "
    "N-dimensional probability density function transform for climate model "
    "simulations of multiple variables. Climate Dynamics, 50, 31-49. "
    "https://doi.org/10.1007/s00382-017-3580-6"
)


# ---------------------------------------------------------------- numerics ---
def random_rotations(n_iter, n_vars, seed=0):
    """n_iter random orthogonal (n_vars x n_vars) matrices (Haar distributed)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_iter, n_vars, n_vars))
    for i in range(n_iter):
        q, r = np.linalg.qr(rng.normal(size=(n_vars, n_vars)))
        out[i] = q * np.sign(np.diag(r))[None, :]
    return out


def energy_distance(x, y, n_max=1000, seed=0):
    """Energy distance between samples x (n, d) and y (m, d) (Szekely & Rizzo).

    0 for identical distributions; subsampled to n_max rows for speed.
    """
    rng = np.random.default_rng(seed)
    if len(x) > n_max:
        x = x[rng.choice(len(x), n_max, replace=False)]
    if len(y) > n_max:
        y = y[rng.choice(len(y), n_max, replace=False)]

    def mean_dist(a, b):
        return np.mean(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)))

    return 2 * mean_dist(x, y) - mean_dist(x, x) - mean_dist(y, y)


def _qdm_columns(ref, hist, fut, n_quantiles, ratio=False, trace=None):
    """Additive/multiplicative QDM for every column: (hist corrected, fut corrected).

    ref, hist: (n, d) of equal length; fut: (m, d) or None.
    """
    d = ref.shape[1]
    name = "x"
    q = QuantileDeltaMapping([name], n_quantiles=n_quantiles,
                             ratio={name: bool(ratio)}, trace=trace)
    r3, h3 = ref[:, None, :], hist[:, None, :]
    hist_c = q.fit(name, r3, h3).apply(name, h3)[:, 0, :]
    fut_c = None
    if fut is not None:
        q2 = QuantileDeltaMapping([name], n_quantiles=n_quantiles,
                                  ratio={name: bool(ratio)}, trace=trace)
        f3 = fut[:, None, :]
        fut_c = q2.fit(name, r3, h3, mod_fut=f3).apply(name, f3)[:, 0, :]
    assert hist_c.shape == hist.shape and d == hist.shape[1]
    return hist_c, fut_c


def _additive_qdm_fast(ref, hist, fut, n_quantiles):
    """Additive QDM per column with np.quantile/np.interp (rotation steps).

    Same transfer function as QuantileDeltaMapping (tau grid (i+0.5)/n, linear
    interpolation, tau clipped to the outermost quantiles, excess beyond the
    range kept) but much faster for long 1-D series.
    """
    tau = (np.arange(n_quantiles) + 0.5) / n_quantiles
    q_ref = np.quantile(ref, tau, axis=0)
    q_mod = np.quantile(hist, tau, axis=0)
    hist_c = np.empty_like(hist)
    fut_c = None if fut is None else np.empty_like(fut)
    q_fut = None if fut is None else np.quantile(fut, tau, axis=0)
    for j in range(hist.shape[1]):
        t = np.interp(hist[:, j], q_mod[:, j], tau)
        hist_c[:, j] = (np.interp(t, tau, q_ref[:, j])
                        + hist[:, j] - np.interp(t, tau, q_mod[:, j]))
        if fut is not None:
            t = np.interp(fut[:, j], q_fut[:, j], tau)
            fut_c[:, j] = (np.interp(t, tau, q_ref[:, j])
                           + fut[:, j] - np.interp(t, tau, q_mod[:, j]))
    return hist_c, fut_c


def _reorder(values, order_by):
    """Column-wise: the k-th smallest of order_by gets the k-th smallest of values."""
    out = np.empty_like(values)
    for j in range(values.shape[1]):
        idx = np.argsort(order_by[:, j], kind="stable")
        out[idx, j] = np.sort(values[:, j])
    return out


def mbcn(ref, hist, fut=None, ratio=None, trace=None, n_iter=30, n_quantiles=201,
         rotations=None, seed=0, n_escore=0):
    """MBCn for one location / group.

    ref, hist: (n, d) reference and model data of the calibration period, same
    length n (pool ensemble members by repeating ref, see ensemble.pool_members).
    fut: (m, d) model data of the projection period (a scenario window) or None.
    ratio: d booleans, multiplicative QDM marginals (precipitation); trace: dry-day
    threshold for those. Rows with a NaN anywhere are left NaN.

    Returns (hist_corrected, fut_corrected or None, info) with
    info["escore"] = energy distance per iteration (if n_escore > 0).
    """
    ref = np.asarray(ref, dtype=np.float64)
    hist = np.asarray(hist, dtype=np.float64)
    fut = None if fut is None else np.asarray(fut, dtype=np.float64)
    if ref.shape != hist.shape or ref.ndim != 2:
        raise ValueError("ref and hist must be (n, d) of equal shape, got {} and {}"
                         .format(ref.shape, hist.shape))
    n, d = hist.shape
    if fut is not None and (fut.ndim != 2 or fut.shape[1] != d):
        raise ValueError("fut must be (m, {}), got {}".format(d, fut.shape))
    ratio = np.zeros(d, bool) if ratio is None else np.asarray(ratio, bool)
    if rotations is None:
        rotations = random_rotations(n_iter, d, seed)

    out_h = np.full_like(hist, np.nan)
    out_f = None if fut is None else np.full_like(fut, np.nan)
    ok = np.isfinite(ref).all(1) & np.isfinite(hist).all(1)
    ok_f = None if fut is None else np.isfinite(fut).all(1)
    info = {"escore": [], "n": int(ok.sum())}
    if ok.sum() < 10:
        return out_h, out_f, info
    o, c = ref[ok], hist[ok]
    p = None if fut is None else fut[ok_f]

    # 1. QDM marginals per variable
    qdm_c = np.empty_like(c)
    qdm_p = None if p is None else np.empty_like(p)
    for j in range(d):
        hc, hp = _qdm_columns(o[:, [j]], c[:, [j]], None if p is None else p[:, [j]],
                              n_quantiles, ratio=ratio[j], trace=trace)
        qdm_c[:, j] = hc[:, 0]
        if p is not None:
            qdm_p[:, j] = hp[:, 0]
    if d == 1:
        out_h[ok] = qdm_c
        if p is not None:
            out_f[ok_f] = qdm_p
        return out_h, out_f, info

    # 2. jitter zeros of ratio variables (no ties), standardise
    rng = np.random.default_rng(seed + 1)

    def jitter(a):
        a = a.copy()
        for j in np.where(ratio)[0]:
            if trace:
                dry = a[:, j] < trace
                a[dry, j] = rng.uniform(0, trace, int(dry.sum()))
        return a

    o, c = jitter(o), jitter(c)
    p = None if p is None else jitter(p)
    mo, so = o.mean(0), o.std(0)
    mc, sc = c.mean(0), c.std(0)
    so[so == 0], sc[sc == 0] = 1.0, 1.0
    zo, zc = (o - mo) / so, (c - mc) / sc
    zp = None if p is None else (p - mc) / sc

    # 3. N-pdft: rotate, additive QDM along every rotated axis, rotate back
    for rot in rotations[:n_iter]:
        ro, rc = zo @ rot, zc @ rot
        rp = None if zp is None else zp @ rot
        rc_new, rp_new = _additive_qdm_fast(ro, rc, rp, n_quantiles)
        zc = rc_new @ rot.T
        if zp is not None:
            zp = rp_new @ rot.T
        if n_escore:
            info["escore"].append(float(energy_distance(zo, zc, n_escore, seed)))

    # 4. QDM values in the rank order of the N-pdft result
    out_h[ok] = _reorder(qdm_c, zc)
    if p is not None:
        out_f[ok_f] = _reorder(qdm_p, zp)
    return out_h, out_f, info


def _months(time):
    t = np.asarray(time).astype("datetime64[M]").astype(int)
    return t % 12


def _mbcn_task(task):
    key, ref, hist, fut, kwargs = task
    h, f, info = mbcn(ref, hist, fut, **kwargs)
    return key, h, f, info


def mbcn_fields(ref, hist, fut=None, time=None, fut_time=None, by_month=True,
                n_jobs=1, **kwargs):
    """MBCn for every grid cell (and calendar month).

    ref, hist: (n, d, lat, lon); fut: (m, d, lat, lon) or None; time / fut_time:
    datetime64 of the rows (required with by_month). n_jobs > 1 runs the
    cells/months in parallel processes. Returns corrected arrays of the same
    shapes and the mean energy-distance curve (if requested).
    """
    ref = np.asarray(ref, dtype=np.float64)
    hist = np.asarray(hist, dtype=np.float64)
    if ref.shape != hist.shape or ref.ndim != 4:
        raise ValueError("ref/hist must be (n, d, lat, lon) of equal shape")
    n, d, ny, nx = hist.shape
    groups = _months(time) if by_month else np.zeros(n, int)
    if fut is not None:
        fut = np.asarray(fut, dtype=np.float64)
        f_groups = _months(fut_time) if by_month else np.zeros(len(fut), int)
    rot = random_rotations(kwargs.pop("n_iter", 30), d, kwargs.pop("seed", 0))
    out_h = np.full_like(hist, np.nan)
    out_f = None if fut is None else np.full_like(fut, np.nan)
    curves = []
    masks = {g: (groups == g, None if fut is None else f_groups == g)
             for g in np.unique(groups)}
    kw = dict(kwargs, rotations=rot, n_iter=len(rot))

    def tasks():
        for g, (sel, sel_f) in masks.items():
            for iy in range(ny):
                for ix in range(nx):
                    yield ((g, iy, ix), ref[sel, :, iy, ix], hist[sel, :, iy, ix],
                           None if fut is None else fut[sel_f, :, iy, ix], kw)

    def store(key, h, f, info):
        g, iy, ix = key
        sel, sel_f = masks[g]
        out_h[sel, :, iy, ix] = h
        if fut is not None:
            out_f[sel_f, :, iy, ix] = f
        if info["escore"]:
            curves.append(info["escore"])

    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            for key, h, f, info in pool.map(_mbcn_task, tasks(), chunksize=1):
                store(key, h, f, info)
    else:
        for task in tasks():
            store(*_mbcn_task(task))
    curve = np.mean(curves, axis=0).tolist() if curves else []
    return out_h, out_f, curve


# ------------------------------------------------------------ command line ---
def cmd_run(args):
    """Read reference + members, MBCn per cell/month, write corrected member files."""
    import pandas as pd
    import xarray as xr

    from . import ensemble as E

    var_map = E.parse_vars(args.vars)
    names = list(var_map)
    keys = E.parse_keys(args.keys)
    ratio_set = E.parse_ratio_vars(args.ratio_vars, names)
    ratio = [v in ratio_set or v in ("tp", "pr", "precip", "prate") for v in names]
    hist_years = E.parse_years(args.period)
    fut_years = E.parse_years(args.fut_period) if args.fut_mod else None
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- calibration: reference + members on common time steps, all variables
    refs, members = {}, {}
    for v in names:
        key = keys.get(v)
        refs[v] = E.open_var(E.expand(args.ref, var_map[v], key), var_map[v],
                             hist_years, args.time_floor)
        members[v] = E.open_members(args.mod, v, args.member_regex, hist_years,
                                    args.time_floor, key)
    mem_names = sorted(set.intersection(*[set(m) for m in members.values()]))
    if not mem_names:
        raise RuntimeError("no member has all variables")
    common = E.to_datetime_index(refs[names[0]])
    for v in names:
        common = common.intersection(E.to_datetime_index(refs[v]))
        for m in mem_names:
            common = common.intersection(E.to_datetime_index(members[v][m]))
    if len(common) == 0:
        raise RuntimeError("no common time steps (try --time-floor D)")
    print("calibration: {} members x {} common steps ({} .. {}), variables {}".format(
        len(mem_names), len(common), common[0].date(), common[-1].date(), names))
    grid = refs[names[0]].shape[1:]
    ref_a = np.stack([refs[v].sel(time=common).values for v in names], 1)
    hist_a = np.concatenate([
        np.stack([members[v][m].sel(time=common).values for v in names], 1)
        for m in mem_names])
    ref_a = np.tile(ref_a, (len(mem_names), 1, 1, 1))
    time_a = np.tile(pd.DatetimeIndex(common).values, len(mem_names))
    if ref_a.shape[2:] != grid or hist_a.shape[2:] != grid:
        raise ValueError("all variables/members must be on the reference grid {}"
                         .format(grid))
    kw = dict(by_month=args.group_by_month, ratio=ratio, trace=args.precip_trace,
              n_iter=args.n_iter, n_quantiles=args.n_quantiles, seed=args.seed,
              n_escore=args.n_escore, n_jobs=args.jobs)

    nt = len(common)
    results = {m: [] for m in mem_names}   # list of (time, (t, d, y, x))
    if not args.fut_mod:
        h, _, curve = mbcn_fields(ref_a, hist_a, time=time_a, **kw)
        for i, m in enumerate(mem_names):
            results[m].append((common.values, h[i * nt:(i + 1) * nt]))
        curves = {"calibration": curve}
    else:
        fut_members = {v: E.open_members(args.fut_mod, v, args.member_regex, fut_years,
                                         args.time_floor, keys.get(v)) for v in names}
        windows = E.make_windows(fut_years[0], fut_years[1], args.window, args.step)
        runs = E.assign_years(windows, fut_years[0], fut_years[1])
        curves = {}
        for wi, (a, b) in enumerate(windows):
            take = [r for j, r in runs if j == wi]
            if not take:
                continue
            per_mem = []
            for m in mem_names:
                das = [fut_members[v][m].sel(time=slice(*E.year_slice((a, b))))
                       for v in names]
                t_common = E.to_datetime_index(das[0])
                for da in das[1:]:
                    t_common = t_common.intersection(E.to_datetime_index(da))
                per_mem.append((t_common, np.stack(
                    [da.sel(time=t_common).values for da in das], 1)))
            fut_a = np.concatenate([x for _, x in per_mem])
            fut_t = np.concatenate([t.values for t, _ in per_mem])
            _, f, curve = mbcn_fields(ref_a, hist_a, fut_a, time=time_a,
                                      fut_time=fut_t, **kw)
            curves["{}-{}".format(a, b)] = curve
            i0 = 0
            for m, (t, x) in zip(mem_names, per_mem):
                part = f[i0:i0 + len(t)]
                i0 += len(t)
                years = np.asarray(t.year)
                keep = np.zeros(len(t), bool)
                for ra, rb in take:
                    keep |= (years >= ra) & (years <= rb)
                results[m].append((t.values[keep], part[keep]))
            print("  window {}-{} done".format(a, b))

    # ---- write one file per member and variable
    lat = refs[names[0]]["lat"] if "lat" in refs[names[0]].coords else None
    lon = refs[names[0]]["lon"] if "lon" in refs[names[0]].coords else None
    for m in mem_names:
        t = np.concatenate([x for x, _ in results[m]])
        data = np.concatenate([y for _, y in results[m]])
        order = np.argsort(t)
        t, data = t[order], data[order]
        span = "{}-{}".format(pd.Timestamp(t[0]).year, pd.Timestamp(t[-1]).year)
        for j, v in enumerate(names):
            key = keys.get(v)
            src = members[v][m]
            dims = src.dims
            coords = {"time": t}
            if lat is not None:
                coords[dims[1]] = lat.values
                coords[dims[2]] = lon.values
            da = xr.DataArray(data[:, j].astype(np.float32), dims=dims, coords=coords,
                              name=v, attrs=dict(src.attrs))
            ds = da.to_dataset()
            ds.attrs["history"] = ("MBCn (Cannon 2018) on QDM marginals (Cannon et al. "
                                   "2015); variables {}; calibration {}-{}; {}"
                                   .format(",".join(names), *hist_years,
                                           "windows {}/{}".format(args.window, args.step)
                                           if args.fut_mod else "calibration climate"))
            out_dir = os.path.join(args.out_dir, key)
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, "{}_mbcn_{}_{}.nc".format(key, m, span))
            ds.to_netcdf(out + ".tmp")
            os.replace(out + ".tmp", out)
        print("  {} -> {}/*/*_mbcn_{}_{}.nc".format(m, args.out_dir, m, span))
    with open(os.path.join(args.out_dir, "mbcn_energy_distance.json"), "w") as fh:
        json.dump(dict(curves=curves, variables=names, members=mem_names,
                       method=MBCN_REFERENCE, marginals=QDM_REFERENCE), fh, indent=2)


def main(argv=None):
    from .ensemble import DEFAULT_MEMBER_REGEX

    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.quantile_mapping.mbcn",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="MBCn for all members (calibration or scenario windows)")
    r.add_argument("--ref", required=True, help="reference glob ({var}/{key})")
    r.add_argument("--mod", required=True,
                   help="member files of the calibration period (globs, comma separated)")
    r.add_argument("--vars", required=True,
                   help="variables corrected TOGETHER, e.g. 2t,dewpoint,2r,msl,u,v,tp")
    r.add_argument("--keys", default="auto")
    r.add_argument("--ratio-vars", default="auto")
    r.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX)
    r.add_argument("--period", required=True, help="calibration period YYYY-YYYY")
    r.add_argument("--fut-mod", default=None, help="scenario member files (globs)")
    r.add_argument("--fut-period", default=None)
    r.add_argument("--window", type=int, default=30)
    r.add_argument("--step", type=int, default=10)
    r.add_argument("--group-by-month", action="store_true")
    r.add_argument("--precip-trace", type=float, default=None)
    r.add_argument("--time-floor", default=None)
    r.add_argument("--n-iter", type=int, default=30, help="rotations (default 30)")
    r.add_argument("--n-quantiles", type=int, default=201)
    r.add_argument("--n-escore", type=int, default=0,
                   help="rows for the energy-distance convergence check (0 = off)")
    r.add_argument("--seed", type=int, default=0, help="same rotations for every cell")
    r.add_argument("--jobs", type=int, default=1,
                   help="parallel processes over grid cells and months")
    r.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    if args.fut_mod and not args.fut_period:
        raise SystemExit("--fut-mod requires --fut-period")
    {"run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
