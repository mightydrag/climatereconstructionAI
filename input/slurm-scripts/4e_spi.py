#!/usr/bin/env python3
"""Drought index SPI (Standardized Precipitation Index) of a downscaled run.

Daily rain is added up to 1-, 3-, 6- and 12-month totals (--scales). For each grid
cell and calendar month a distribution is fitted to the totals of a CALIBRATION
period, and every total is expressed as a standard normal value: SPI 0 = usual,
<= -1 drought, <= -1.5 severe, <= -2 extreme. In the calibration data itself
about 16 % of the months are <= -1.

  # step 4: ERA5-driven run, test period, compared with CERRA month by month
  python 4e_spi.py input/levante/eval-cnn-cerra-tp-....txt --years 2020-2025

  # step 7: MPI-GE historical against CERRA (statistics only, no months compared)
  python 4e_spi.py EVAL_CONFIG --mpi historical --members 1-9

  # step 7: change in the scenario against the historical MPI-GE run
  python 4e_spi.py EVAL_CONFIG --mpi ssp370 --years 2071-2100 --members 1-9

Which data the distribution is fitted to (--calib-years, default 1985-2014):

  no --mpi, --mpi historical   CERRA, used for CERRA and the network. A network
                               that is too dry therefore shows up as too much drought.
  --mpi <scenario>             the historical MPI-GE run, all members together, used
                               for both periods. The difference is the climate change
                               signal; a constant bias of the model largely cancels.

--dist gamma,exponweib: the usual gamma, and the exponentiated Weibull recommended by
Pieper et al. (2020, doi:10.5194/hess-24-4541-2020). Both are maximum likelihood fits.
The second has one parameter more; the fit table shows if that pays off (AICc).

Totals of zero get the probability (n0 + 1) / (2 (n + 1)), n0 zeros in n calibration
values (Stagge et al. 2015, doi:10.1002/joc.4267). SPI is limited to +-3 (--limit):
30 calibration years say nothing about rarer events.

The network output used is `sample` (--nn-suffix), one random draw per day. With a
hurdle threshold of 1 mm, rain below 1 mm is 0 in the network but not in CERRA: the
totals are slightly too low, which looks like a little too much drought. --min-rain 1
sets days below 1 mm to 0 in ALL data sets and shows if that is the reason.

Outputs (--out-dir, default <run>/analysis_spi or <run>/mpi-<exp>/analysis_spi_<years>):
  <tag>_spi.txt         tables: fit, drought statistics, skill
  <tag>_spi.csv         the same numbers, one per row
  <tag>_spi_maps.nc     maps: share of drought months, correlation
  <tag>_spi_series.csv  area mean SPI and share of the area in drought, per month
  <tag>_spi.png
"""
import argparse
import importlib.util
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

DRY_MM = 0.01           # monthly totals below this count as zero
CLASSES = (("drought", -np.inf, -1.0), ("moderate", -1.5, -1.0),
           ("severe", -2.0, -1.5), ("extreme", -np.inf, -2.0))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- distributions: x (n, N), positive values, NaN = no value -----------------
def fit_gamma(x):
    """Maximum likelihood (shape, scale) per column."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nanmean(x, axis=0)
        s = np.log(mean) - np.nanmean(np.log(x), axis=0)
        k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        for _ in range(8):      # Newton steps on log k - digamma(k) = s
            k = 1 / (1 / k + (np.log(k) - special.digamma(k) - s)
                     / (k ** 2 * (1 / k - special.polygamma(1, k))))
    k = np.where((s > 1e-9) & (k > 0), k, np.nan)       # all values equal: no fit
    return k, mean / k


def cdf_gamma(x, par):
    return special.gammainc(par[0], x / par[1])


def ll_gamma(x, par):
    k, th = par
    return np.nansum((k - 1) * np.log(x) - x / th - special.gammaln(k) - k * np.log(th), axis=0)


def _log1mexp(u):
    """log(1 - exp(-u)) for u > 0."""
    return np.where(u > 0.7, np.log1p(-np.exp(-u)), np.log(-np.expm1(-u)))


def _golden(f, lo, hi, n):
    """Maximum of f on [lo, hi], elementwise."""
    g = (np.sqrt(5) - 1) / 2
    a, b = lo.copy(), hi.copy()
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(n):
        left = fc > fd
        a, b = np.where(left, a, c), np.where(left, d, b)
        c, d, fc, fd = (np.where(left, b - g * (b - a), d), np.where(left, c, a + g * (b - a)),
                        np.where(left, np.nan, fd), np.where(left, fc, np.nan))
        new = f(np.where(left, c, d))
        fc, fd = np.where(left, new, fc), np.where(left, fd, new)
    return np.where(fc > fd, c, d), np.maximum(fc, fd)


def fit_exponweib(x):
    """Maximum likelihood (a, c, scale) per column of F(x) = (1 - exp(-(x/scale)^c))^a.

    For given c and scale the best a has a closed form, for given c the best scale is
    found by golden section, and c is searched on a grid and then refined. c is kept in
    0.15 .. 6: for some samples of 30 values the likelihood still grows for a -> 0 and
    c -> infinity, a distribution that ends at the largest value (scipy returns it)."""
    n = np.isfinite(x).sum(0)
    med = np.nanmedian(x, axis=0)
    lx = np.log(x / med)

    def profile(lc, w):         # w = log of ((median / scale) ^ c)
        u = np.exp(np.clip(np.exp(lc) * lx + w, -700, 6))
        l1 = np.nansum(np.where(np.isfinite(lx), _log1mexp(np.maximum(u, 1e-300)), np.nan), axis=0)
        a = np.clip(-n / l1, 1e-3, 1e4)
        return (n * (np.log(a) + lc + w) + np.nansum(np.exp(lc) * lx - u, axis=0)
                - np.nansum(lx, axis=0) + (a - 1) * l1), a

    lo, hi = np.full(x.shape[1], -7.0), np.full(x.shape[1], 5.0)

    def best_w(lc, k=22):
        return _golden(lambda w: profile(lc, w)[0], lo, hi, k)

    with np.errstate(all="ignore"):
        grid = np.log(np.geomspace(0.15, 6, 12))
        val = np.stack([best_w(np.full(x.shape[1], g), 14)[1] for g in grid])
        i = np.argmax(np.where(np.isfinite(val), val, -np.inf), axis=0)
        lc, _ = _golden(lambda v: best_w(v, 18)[1], grid[np.maximum(i - 1, 0)],
                        grid[np.minimum(i + 1, len(grid) - 1)], 14)
        w, _ = best_w(lc)
        a = profile(lc, w)[1]
    c = np.exp(lc)
    scale = med * np.exp(-w / c)
    bad = ~np.isfinite(a * c * scale) | (np.nanmax(lx, axis=0) - np.nanmin(lx, axis=0) < 1e-6)
    return tuple(np.where(bad, np.nan, v) for v in (a, c, scale))


def cdf_exponweib(x, par):
    a, c, s = par
    with np.errstate(over="ignore", divide="ignore"):
        return np.exp(a * np.log(-np.expm1(-(x / s) ** c)))


def ll_exponweib(x, par):
    a, c, s = par
    with np.errstate(all="ignore"):
        u = (x / s) ** c
        return np.nansum(np.log(a * c / s) + (c - 1) * np.log(x / s) - u
                         + (a - 1) * _log1mexp(u), axis=0)


DISTS = {"gamma": (fit_gamma, cdf_gamma, ll_gamma, 2),
         "exponweib": (fit_exponweib, cdf_exponweib, ll_exponweib, 3)}
LABELS = {"gamma": "gamma", "exponweib": "exponentiated Weibull"}
SHORT = {"gamma": "gamma:", "exponweib": "exp. Weibull:"}


# ---- SPI ------------------------------------------------------------------------
def accumulate(m, scale):
    """Totals of `scale` consecutive months along axis -2 of (..., months, cells);
    the first scale - 1 months and totals with a missing month are NaN."""
    c = np.cumsum(np.insert(np.nan_to_num(m.astype("float64")), 0, 0, axis=-2), axis=-2)
    miss = np.cumsum(np.insert(np.isnan(m).astype(int), 0, 0, axis=-2), axis=-2)
    out = np.full(m.shape, np.nan)
    if m.shape[-2] >= scale:
        s = c[..., scale:, :] - c[..., :-scale, :]
        k = miss[..., scale:, :] - miss[..., :-scale, :]
        out[..., scale - 1:, :] = np.where(k == 0, np.maximum(s, 0), np.nan)
    return out


def in_blocks(fit, x, size=500):
    """fit(x) in blocks of cells on all CPU cores of the job (numpy works in parallel
    in threads); the result does not depend on the blocks."""
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    parts = [x[:, i:i + size] for i in range(0, x.shape[1], size)]
    with ThreadPoolExecutor(n_cpu) as ex:
        return np.concatenate([np.asarray(p) for p in ex.map(fit, parts)], axis=1)


class Spi:
    """Distribution per calendar month and cell, fitted to totals (..., months, cells)
    that start in January; leading axes (members) are pooled."""

    def __init__(self, tot, dist, min_values=20):
        fit, self.cdf, ll, n_par = DISTS[dist]
        N = tot.shape[-1]
        self.par, self.p0, self.pz = [], np.full((12, N), np.nan), np.full((12, N), np.nan)
        self.aicc = np.full((12, N), np.nan)
        for mo in range(12):
            x = tot[..., mo::12, :].reshape(-1, N)
            n = np.isfinite(x).sum(0)
            n0 = (x < DRY_MM).sum(0)
            pos = np.where(x >= DRY_MM, x, np.nan)
            use = (n - n0 >= min_values)
            full = np.full((n_par, N), np.nan)
            if use.any():
                full[:, use] = in_blocks(fit, pos[:, use])
                k = n[use] - n0[use]
                self.aicc[mo, use] = 2 * n_par - 2 * ll(pos[:, use], full[:, use]) \
                    + 2 * n_par * (n_par + 1) / (k - n_par - 1)
            self.par.append(full)
            ok = np.isfinite(full).all(0)
            self.p0[mo] = np.where(ok, n0 / (n + 1), np.nan)
            self.pz[mo] = np.where(ok, (n0 + 1) / (2 * (n + 1)), np.nan)

    def __call__(self, tot, limit=3.0):
        out = np.full(tot.shape, np.nan, dtype="float32")
        for mo in range(12):
            x = tot[..., mo::12, :]
            with np.errstate(invalid="ignore"):
                p = np.where(x < DRY_MM, self.pz[mo],
                             self.p0[mo] + (1 - self.p0[mo]) * self.cdf(x, self.par[mo]))
                out[..., mo::12, :] = np.where(np.isfinite(x),
                                               np.clip(special.ndtri(p), -limit, limit), np.nan)
        return out


def share(spi, lo, hi, axis=None):
    """Share of the valid months with lo < SPI <= hi [%]."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * ((spi > lo) & (spi <= hi)).sum(axis) / np.isfinite(spi).sum(axis)


def drought_stats(spi):
    """dict of drought statistics of (months, cells), averaged over the cells."""
    from climatereconstructionai.utils.paper_metrics import drought_event_stats
    out = {f"share_{name}": float(np.nanmean(share(spi, lo, hi, 0))) for name, lo, hi in CLASSES}
    ok = np.isfinite(spi).any(0)
    ev = np.array([drought_event_stats(s) for s in spi[:, ok].T], dtype=float).reshape(-1, 3)
    years = np.isfinite(spi[:, ok]).sum(0) / 12
    out["events_per_decade"] = float(np.mean(10 * ev[:, 0] / years))
    out["mean_duration"] = float(np.nansum(ev[:, 2] * ev[:, 0]) / max(ev[:, 0].sum(), 1))
    out["longest"] = float(ev[:, 1].mean())
    out["mean_spi"] = float(np.nanmean(spi))
    return out


def skill(nn, ref):
    """Month-by-month scores of (months, cells); map of the correlation."""
    ok = np.isfinite(nn) & np.isfinite(ref)
    a, b = np.where(ok, nn, np.nan), np.where(ok, ref, np.nan)
    da, db = a - np.nanmean(a, 0), b - np.nanmean(b, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nansum(da * db, 0) / np.sqrt(np.nansum(da ** 2, 0) * np.nansum(db ** 2, 0))
    f, o = nn[ok] <= -1, ref[ok] <= -1
    hits, n_o, n_f = (f & o).sum(), o.sum(), f.sum()
    div = lambda x, y: float(x / y) if y else float("nan")      # noqa: E731
    return dict(correlation=float(np.nanmean(r)), rmse=float(np.sqrt(np.nanmean((a - b) ** 2))),
                hit_rate=div(hits, n_o), false_alarm_ratio=div(n_f - hits, n_f),
                csi=div(hits, n_o + n_f - hits)), r


NAMES = {"share_drought": "months in drought (SPI <= -1) [%]", "share_moderate": "  moderate [%]",
         "share_severe": "  severe [%]", "share_extreme": "  extreme [%]",
         "events_per_decade": "drought events per 10 years",
         "mean_duration": "mean length of an event [months]",
         "longest": "longest event [months]", "mean_spi": "mean SPI",
         "correlation": "correlation", "rmse": "RMSE of the SPI", "hit_rate": "hit rate (drought)",
         "false_alarm_ratio": "false alarm ratio", "csi": "CSI"}


# ---- data -----------------------------------------------------------------------
def monthly_totals(m4b, pattern, years, var, member=None, grid=None, mask=None, label="",
                   min_rain=0.0):
    """(12 * years, cells) monthly totals [mm]. Missing days (at most 10 % of a month)
    get the mean of the others."""
    out, lat_lon = [], None
    for y in years:
        x, dates, ll = m4b.open_series(pattern, [y], var, member=member, grid=grid, mask=mask,
                                       label=label)
        lat_lon = lat_lon or ll
        if min_rain > 0:
            x = np.where(x < min_rain, np.float32(0), x)        # NaN stays NaN
        for mo in range(1, 13):
            v = x[dates.month == mo]
            if len(v) < 28:
                raise SystemExit(f"{label} {y}-{mo:02d}: only {len(v)} days")
            n = np.isfinite(v).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                s = np.nansum(v, axis=0, dtype="float64") / n * len(v)
            out.append(np.where(n >= 0.9 * len(v), s, np.nan))
    return np.stack(out), lat_lon


def run_info(config, var, nn_suffix):
    """Paths of the trained run, resolved as in 7_evaluate_mpi.sh."""
    emi = _load("emi", REPO / "notebooks" / "experiment_mpi_inputs.py")
    try:
        r = emi.read_eval_config(config)
    except ValueError as err:
        raise SystemExit(f"ERROR: {err}")
    var = var or r["targets"][0]
    if var not in ("tp", "tp_startday"):
        raise SystemExit(f"ERROR: SPI needs precipitation (tp, tp_startday), not {var}")
    short = emi._load_table().short_of(var)

    def fill(flag):
        return emi.get_flag(r["text"], flag).replace("{var}", short).replace("{reg}", r["region"])

    run = REPO / "evaluations" / r["config_name"] / r["run_name"]
    name = f"cerra_dm_{var}_{r['region']}_{{year}}_crai_{nn_suffix}.nc"
    return dict(var=var, short=short, ref=fill("target-file-template"),
                mask=re.sub(r"\{var\}", var, emi.get_flag(r["text"], "steady-mask-file"))
                .replace("{reg}", r["region"]),
                run=run, nn=str(run / "data" / name),
                mpi=str(run / "mpi-{exp}" / "{{member}}" / "data" / name.replace("{year}", "{{year}}")),
                tag=r["run_name"].replace("cerra-", "", 1))


def find_mask(rel, year):
    rel = rel.replace("{year}", str(year))
    work = Path("/work/uo1075/u244085/cerra_data/mask")
    for c in (Path(rel), REPO / rel, REPO / "data" / "masks" / rel, work / rel):
        if c.is_file():
            return str(c)
    raise SystemExit(f"ERROR: mask file not found: {rel} (pass --mask-file)")


def check_files(files):
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit("ERROR: {} of {} files are missing:\n  {}{}".format(
            len(missing), len(files), "\n  ".join(missing[:10]),
            "\n  ..." if len(missing) > 10 else ""))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="eval config of the trained run (input/levante/eval-cnn-cerra-*.txt)")
    p.add_argument("--mpi", default=None, metavar="EXP",
                   help="MPI-GE-driven run: historical or a scenario (ssp370)")
    p.add_argument("--years", default=None,
                   help="default: 2020-2025, --mpi historical: --calib-years, scenario: 2071-2100")
    p.add_argument("--calib-years", default="1985-2014")
    p.add_argument("--members", default="1-9", help="with --mpi, e.g. 1-9 or 1,3")
    p.add_argument("--member-format", default="r{}i1p1f1")
    p.add_argument("--scales", default="1,3,6,12", help="months added up")
    p.add_argument("--dist", default="gamma,exponweib", help="gamma, exponweib or both")
    p.add_argument("--limit", type=float, default=3.0, help="SPI is cut at +-limit")
    p.add_argument("--min-rain", type=float, default=0.0,
                   help="daily rain below this counts as 0 in all data sets [mm]")
    p.add_argument("--nn-suffix", default="sample", help="sample (default) or output")
    p.add_argument("--var", default=None, help="default: first target of the run")
    p.add_argument("--nn", default=None, help="other NN file pattern ({year}, {member}, {exp})")
    p.add_argument("--ref", default=None, help="other CERRA file pattern ({year})")
    p.add_argument("--mask-file", default=None, help="1 = evaluate (default: the run's steady mask)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)
    a.dist = [d.strip() for d in a.dist.split(",") if d.strip()]
    if not a.dist or set(a.dist) - set(DISTS):
        p.error(f"--dist must be one or more of {', '.join(DISTS)}")
    a.scales = sorted({int(s) for s in a.scales.split(",")})
    if a.scales[0] < 1:
        p.error("--scales must be >= 1")
    return a


def main(argv=None):
    a = parse_args(argv)
    m4b = _load("m4b", HERE / "4b_climate_evaluation.py")
    m4b.ARGS = argparse.Namespace(temperature_k=False)
    r = run_info(a.config, a.var, a.nn_suffix)
    scenario = a.mpi not in (None, "historical")
    calib = m4b.parse_years(a.calib_years)
    years = m4b.parse_years(a.years or ("2071-2100" if scenario else
                                        a.calib_years if a.mpi else "2020-2025"))
    for name, ys in (("--years", years), ("--calib-years", calib)):
        if ys != list(range(ys[0], ys[-1] + 1)):
            raise SystemExit(f"ERROR: {name} must be one period without gaps")
    if len(calib) < 20:
        raise SystemExit("ERROR: --calib-years needs at least 20 years (30 recommended)")
    span = f"{years[0]}-{years[-1]}"
    members = [a.member_format.format(m) for m in m4b.parse_years(a.members)] if a.mpi else [None]
    ref_pat = a.ref or r["ref"]
    nn_pat = a.nn or (r["mpi"] if a.mpi else r["nn"])

    def nn_file(exp):       # leaves {member} and {year} for open_series
        if a.nn:
            return nn_pat.replace("{exp}", exp or "")
        return nn_pat.format(exp=exp) if a.mpi else nn_pat

    # what is compared: name -> (pattern, years, members)
    if scenario:
        base, new = f"MPI-GE historical {calib[0]}-{calib[-1]}", f"MPI-GE {a.mpi} {span}"
        sets = {base: (nn_file("historical"), calib, members), new: (nn_file(a.mpi), years, members)}
        calib_name, calib_set = base + ", all members together", sets[base]
    else:
        base, new = "CERRA", "network" if a.mpi is None else "MPI-GE + network"
        sets = {base: (ref_pat, years, [None]), new: (nn_file(a.mpi), years, members)}
        calib_name, calib_set = f"CERRA {calib[0]}-{calib[-1]}", (ref_pat, calib, [None])
    todo = list(sets.values()) + [calib_set]
    check_files(sorted({pat.format(year=y, member=m or "") for pat, ys, ms in todo
                        for y in ys for m in ms}))

    import xarray as xr
    with xr.open_dataset(ref_pat.format(year=years[0]) if not scenario
                         else calib_set[0].format(year=calib[0], member=members[0])) as ds:
        lat, lon = (ds[next(d for d in ds.dims if d.lower() in n)].values
                    for n in (("lat", "latitude", "rlat", "y"), ("lon", "longitude", "rlon", "x")))
    shape = (len(lat), len(lon))
    mask = m4b.load_mask(a.mask_file or find_mask(r["mask"], calib[0]), None, shape)
    print(f"{r['tag']}: {base} | {new}; fitted to {calib_name}; {int(mask.sum())} cells", flush=True)

    cache = {}

    def monthly(spec):
        key = (spec[0], tuple(spec[1]), tuple(spec[2]))
        if key not in cache:
            print(f"  reading {spec[0]} {spec[1][0]}-{spec[1][-1]}", flush=True)
            var = None if spec[0] != ref_pat else r["short"]
            cache[key] = np.stack([monthly_totals(m4b, spec[0], spec[1], var, member=m,
                                                  grid=(lat, lon), mask=mask, label=m or "",
                                                  min_rain=a.min_rain)[0]
                                   for m in spec[2]])
        return cache[key]

    months = pd.period_range(f"{years[0]}-01", f"{years[-1]}-12", freq="M")
    rows, lines, maps, series = [], [], {}, []
    lines += [f"SPI of {r['tag']} ({a.nn_suffix})", f"  {base} | {new}",
              f"  fitted to: {calib_name}", f"  {int(mask.sum())} cells, SPI limited to "
              f"+-{a.limit:g}" + (f", days below {a.min_rain:g} mm set to 0" if a.min_rain else ""), ""]

    def add(dist, scale, what, field, value, member=""):
        rows.append(dict(dist=dist, scale=scale, measure=what, field=field, member=member,
                         value=value))

    def grid_map(v):
        m = np.full(mask.size, np.nan, dtype="float32")
        m[mask] = v
        return m.reshape(shape)

    fits = {}
    fit_lines = ["FIT IN THE CALIBRATION PERIOD (ideal: 15.9 % <= -1 and 2.3 % <= -2; lower AICc = "
                 "better)", f"{'':<30s}" + "".join(f"{'SPI-' + str(s):>10s}" for s in a.scales)]
    table = {d: {"below1": [], "below2": [], "aicc": []} for d in a.dist}
    for s in a.scales:
        tot = accumulate(monthly(calib_set), s)
        for d in a.dist:
            f = fits[(d, s)] = Spi(tot, d)
            spi = f(tot, a.limit)
            for key, v in (("below1", share(spi, -np.inf, -1)), ("below2", share(spi, -np.inf, -2)),
                           ("aicc", np.nanmean(f.aicc))):
                table[d][key].append(float(v))
                add(d, s, "fit_" + key, "calibration", float(v))
        print(f"  SPI-{s} fitted", flush=True)
        if len(a.dist) == 2:
            u, v = (fits[(d, s)].aicc for d in a.dist)
            w = 100 * float(np.mean((v < u)[np.isfinite(u + v)]))
            table.setdefault("better", []).append(w)
            add(a.dist[1], s, "fit_better_aicc_share", "calibration", w)
    for d in a.dist:
        for key, name, prec in (("below1", "SPI <= -1 [%]", 1), ("below2", "SPI <= -2 [%]", 1),
                                ("aicc", "mean AICc", 1)):
            fit_lines.append(f"{SHORT[d] + ' ' + name:<30s}"
                             + "".join(f"{v:>10.{prec}f}" for v in table[d][key]))
    if "better" in table:
        fit_lines.append(f"{'exp. Weibull better [% cells]' if a.dist[1] == 'exponweib' else 'gamma better [% cells]':<30s}"
                         + "".join(f"{v:>10.0f}" for v in table["better"]))
    lines += fit_lines + [""]

    for d in a.dist:
        lines.append(f"DISTRIBUTION: {LABELS[d]}")
        for s in a.scales:
            res, spis = {}, {}
            for name, spec in sets.items():
                x = monthly(spec)
                # the first totals are complete if the period follows directly on the
                # calibration years of the same data
                before = monthly(calib_set) if (spec[0], spec[2]) == (calib_set[0], calib_set[2]) \
                    and spec[1][0] == calib[-1] + 1 else None
                if before is not None:
                    x = np.concatenate([before[:, -12 * max(1, -(-s // 12)):], x], axis=1)
                tot = accumulate(x, s)[:, -12 * len(spec[1]):]
                spis[name] = fits[(d, s)](tot, a.limit)
            if not a.mpi:       # same months for both
                both = np.isfinite(spis[base]) & np.isfinite(spis[new])
                spis = {n: np.where(both, v, np.nan) for n, v in spis.items()}
            if not np.isfinite(spis[new]).any():
                lines.append(f"  SPI-{s}: the period is too short")
                continue
            for name, v in spis.items():
                each = [drought_stats(q) for q in v]
                res[name] = {k: (float(np.mean([e[k] for e in each])), np.array([e[k] for e in each]))
                             for k in each[0]}
                for k, (mean, vals) in res[name].items():
                    add(d, s, k, name, mean)
                    if len(vals) > 1:
                        for m, q in zip(sets[name][2], vals):
                            add(d, s, k, name, float(q), m)
                maps[(d, s, name)] = grid_map(np.nanmean([share(q, -np.inf, -1, 0) for q in v],
                                                         axis=0))
                t = months if sets[name][1] == years else \
                    pd.period_range(f"{calib[0]}-01", f"{calib[-1]}-12", freq="M")
                for m, q in zip(sets[name][2], v):
                    with np.errstate(invalid="ignore"):
                        ok = np.isfinite(q).any(1)
                        series.append(pd.DataFrame(dict(
                            dist=d, scale=s, field=name, member=m or "", month=t[ok].astype(str),
                            mean_spi=np.nanmean(q[ok], 1), area_in_drought=share(q[ok], -np.inf, -1, 1))))
            two = len(members) > 1
            lines.append(f"  {'SPI-' + str(s):<40s}{base[:28]:>30s}{new[:28]:>30s}"
                         + (f"{'members (min .. max)':>24s}" if two else ""))
            for k in res[base]:
                v, vals = res[new][k]
                lines.append(f"  {NAMES[k]:<40s}{res[base][k][0]:>30.2f}{v:>30.2f}"
                             + (f"{f'{vals.min():.2f} .. {vals.max():.2f}':>24s}" if two else ""))
            if not a.mpi:
                sk, corr = skill(spis[new][0], spis[base][0])
                maps[(d, s, "correlation")] = grid_map(corr)
                for k, v in sk.items():
                    add(d, s, k, new, v)
                    lines.append(f"  {NAMES[k]:<40s}{'':>30s}{v:>30.2f}")
            lines.append("")

    out = Path(a.out_dir) if a.out_dir else \
        (r["run"] / f"mpi-{a.mpi}" / f"analysis_spi_{span}" if a.mpi else r["run"] / "analysis_spi")
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{r['var']}_" + (f"mpi_{a.mpi}_" if a.mpi else "") + span \
        + ("" if a.nn_suffix == "sample" else f"_{a.nn_suffix}")
    text = "\n".join(lines)
    print("\n" + text)
    (out / f"{tag}_spi.txt").write_text(text + "\n")
    pd.DataFrame(rows).to_csv(out / f"{tag}_spi.csv", index=False)
    series = pd.concat(series)
    series.to_csv(out / f"{tag}_spi_series.csv", index=False)
    ds = xr.Dataset(coords=dict(lat=lat, lon=lon))
    for (d, s, name), m in maps.items():
        what = "correlation" if name == "correlation" else \
            "drought_share_" + ("base" if name == base else "new")
        ds[f"{what}_spi{s}_{d}"] = (("lat", "lon"), m, dict(
            long_name=f"SPI-{s} ({LABELS[d]}): " + ("correlation" if name == "correlation"
                                                    else f"months <= -1, {name}"),
            units="1" if name == "correlation" else "%"))
    ds.to_netcdf(out / f"{tag}_spi_maps.nc")
    figure(out / f"{tag}_spi.png", a, series, pd.DataFrame(rows), base, new)
    print(f"written to {out}/{tag}_spi*")


RC = {"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9,
      "ytick.labelsize": 9, "figure.titlesize": 12, "legend.fontsize": 9}


def figure(path, *args):
    import matplotlib
    matplotlib.use("Agg")
    with matplotlib.rc_context(RC):
        _figure(path, *args)


def _figure(path, a, series, rows, base, new):
    """Without --mpi: share of the area in drought per month. With --mpi: share of
    drought months per scale, range of the members."""
    import matplotlib.pyplot as plt
    d, col = a.dist[0], {base: "#2a78d6", new: "#eb6834"}
    ink = "#52514e"
    if a.mpi is None:
        scales = [s for s in a.scales if ((series.scale == s) & (series.dist == d)).any()]
        fig, ax = plt.subplots(len(scales), 1, figsize=(9, 2.1 * len(scales) + 0.8), sharex=True,
                               squeeze=False, constrained_layout=True)
        for x, s in zip(ax[:, 0], scales):
            for f in (base, new):
                q = series[(series.scale == s) & (series.dist == d) & (series.field == f)]
                x.plot(pd.PeriodIndex(q.month, freq="M").to_timestamp(), q.area_in_drought, lw=2,
                       color=col[f], label=f)
            x.set_title(f"SPI-{s}", loc="left")
            x.set_ylabel("area [%]")
            x.set_ylim(0, 100)
        fig.suptitle(f"Share of the area in drought (SPI <= -1), {LABELS[d]}")
        h = ax[0, 0].get_legend_handles_labels()
    else:
        fig, x = plt.subplots(figsize=(7, 4.4), constrained_layout=True)
        q = rows[(rows.dist == d) & (rows.measure == "share_drought")]
        q = q.assign(member=q.member.astype(str))
        for i, f in enumerate((base, new)):
            for j, s in enumerate(a.scales):
                v = q[(q.field == f) & (q.scale == s)]
                if v.empty:
                    continue
                m, e = v[v.member == ""].value.iloc[0], v[v.member != ""].value
                x.bar(j + (i - 0.5) * 0.36, m, 0.33, color=col[f], label=f if j == 0 else None)
                if len(e):
                    x.plot([j + (i - 0.5) * 0.36] * 2, [e.min(), e.max()], color=ink, lw=1.5)
        x.set_xticks(range(len(a.scales)), [f"SPI-{s}" for s in a.scales])
        x.set_ylabel("months in drought (SPI <= -1) [%]")
        x.set_title(f"Drought months, {LABELS[d]} (line: range of the members)")
        ax, h = np.array([[x]]), x.get_legend_handles_labels()
    for x in ax.flat:
        x.grid(axis="y", color="#e1e0d9", lw=0.6)
        x.set_axisbelow(True)
        x.spines[["top", "right"]].set_visible(False)
    fig.legend(*h, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
