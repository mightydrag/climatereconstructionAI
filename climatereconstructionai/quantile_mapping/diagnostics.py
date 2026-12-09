"""Does the bias-corrected driving data keep the reference's joint behaviour?

Compares the reference (e.g. CERRA on the 2deg input grid) with one or more
driving datasets (raw MPI-GE, QDM-corrected, MBCn-corrected) over a common
period, per grid cell and calendar month, and averages the scores:

  marginal   mean bias and std ratio per variable
  dependence mean |Spearman rho - rho_ref| over all variable pairs, plus rho
             of a few physically meaningful pairs (2t/dewpoint, msl/tp, u/v)
  joint      energy distance of the standardised joint distribution
             (0 = identical; Szekely & Rizzo), the multivariate score MBCn
             optimises
  physics    share of days with dew point > temperature, quantiles of the dew
             point depression, share of relative humidity outside 0-100 %

Usage
-----
  python -m climatereconstructionai.quantile_mapping.diagnostics \\
      --ref "/work/.../cerra_data/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc" \\
      --set raw="/work/.../mpige_2deg/{key}/{key}_day_*_historical_*i1p1f1_*.nc" \\
      --set qdm="/work/.../mpige_2deg_qdm/{key}/{key}_day_*_historical_*i1p1f1_*_qdm.nc" \\
      --set mbcn="/work/.../mpige_2deg_mbcn/{key}/{key}_mbcn_*.nc" \\
      --vars 2t,dewpoint,2r,msl,u,v,tp --period 1996-2014 --time-floor D \\
      --out diagnostics_1996-2014.csv

Each --set may hold several comma-separated globs (e.g. historical + SSP).
"""

import argparse
import csv
import itertools

import numpy as np

from .mbcn import energy_distance

PAIRS = [("2t", "dewpoint"), ("2tmax", "dewpoint"), ("msl", "tp"), ("u", "v"),
         ("2t", "2r")]


def _rank(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


def spearman_matrix(x):
    """Spearman rank correlation matrix of the columns of x (n, d)."""
    r = np.apply_along_axis(_rank, 0, x)
    c = np.corrcoef(r, rowvar=False)
    return np.atleast_2d(c)


def scores(ref, sim, names, n_escore=800, seed=0):
    """Scores of sim (m, d) against ref (n, d) for one cell/month; dict."""
    ok_r = np.isfinite(ref).all(1)
    ok_s = np.isfinite(sim).all(1)
    ref, sim = ref[ok_r], sim[ok_s]
    if len(ref) < 20 or len(sim) < 20:
        return None
    out = {}
    mu, sd = ref.mean(0), ref.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    for j, v in enumerate(names):
        out["bias_" + v] = float(sim[:, j].mean() - mu[j])
        out["sdratio_" + v] = float(sim[:, j].std() / sd[j])
    d = len(names)
    if d > 1:
        cr, cs = spearman_matrix(ref), spearman_matrix(sim)
        iu = np.triu_indices(d, 1)
        out["rho_mae"] = float(np.nanmean(np.abs(cs[iu] - cr[iu])))
        for a, b in PAIRS:
            if a in names and b in names:
                i, j = names.index(a), names.index(b)
                out["rho_{}_{}".format(a, b)] = float(cs[i, j])
        out["energy_distance"] = float(energy_distance((sim - mu) / sd, (ref - mu) / sd,
                                                       n_escore, seed))
    if "dewpoint" in names:
        t = "2t" if "2t" in names else ("2tmax" if "2tmax" in names else None)
        if t:
            dep = sim[:, names.index(t)] - sim[:, names.index("dewpoint")]
            out["share_dewpoint_gt_T"] = float(np.mean(dep < 0))
            for q in (10, 50, 90):
                out["depression_q{}".format(q)] = float(np.percentile(dep, q))
    if "2r" in names:
        rh = sim[:, names.index("2r")]
        out["share_rh_outside_0_100"] = float(np.mean((rh < 0) | (rh > 100)))
    return out


def compare(ref, sims, names, ref_time, sim_times, by_month=True, n_escore=800):
    """Average scores over cells (and months).

    ref: (n, d, lat, lon); sims: {name: (m, d, lat, lon)}; times: datetime64.
    Returns {name: {score: value}} including the reference itself as "ref".
    """
    def months(t):
        return (np.asarray(t).astype("datetime64[M]").astype(int) % 12
                if by_month else np.zeros(len(t), int))

    g_ref = months(ref_time)
    result = {}
    for name, (sim, g_sim) in itertools.chain(
            [("ref", (ref, g_ref))],
            ((k, (v, months(sim_times[k]))) for k, v in sims.items())):
        acc = {}
        for g in np.unique(g_ref):
            for iy in range(ref.shape[2]):
                for ix in range(ref.shape[3]):
                    s = scores(ref[g_ref == g, :, iy, ix], sim[g_sim == g, :, iy, ix],
                               names, n_escore)
                    if s is None:
                        continue
                    for k, val in s.items():
                        acc.setdefault(k, []).append(val)
        result[name] = {k: float(np.nanmean(v)) for k, v in acc.items()}
    return result


def _print_table(result):
    keys = sorted({k for r in result.values() for k in r},
                  key=lambda k: (not k.startswith(("energy", "rho_mae", "share")), k))
    names = list(result)
    print("{:<26s}".format("score") + "".join("{:>12s}".format(n) for n in names))
    for k in keys:
        print("{:<26s}".format(k) + "".join(
            "{:>12.4g}".format(result[n][k]) if k in result[n] else "{:>12s}".format("-")
            for n in names))
    return keys


def cmd_compare(args):
    from . import ensemble as E

    var_map = E.parse_vars(args.vars)
    names = list(var_map)
    keys = E.parse_keys(args.keys)
    years = E.parse_years(args.period)

    def load_set(pattern):
        das = {}
        for v in names:
            members = E.open_members(pattern, v, args.member_regex, years,
                                     args.time_floor, keys.get(v))
            das[v] = members
        mems = sorted(set.intersection(*[set(m) for m in das.values()]))
        arrays, times = [], []
        for m in mems:
            t = E.to_datetime_index(das[names[0]][m])
            for v in names[1:]:
                t = t.intersection(E.to_datetime_index(das[v][m]))
            arrays.append(np.stack([das[v][m].sel(time=t).values for v in names], 1))
            times.append(t.values)
        print("  {}: {} members, {} steps".format(pattern[:60], len(mems),
                                                  sum(len(t) for t in times)))
        return np.concatenate(arrays), np.concatenate(times)

    refs = [E.open_var(E.expand(args.ref, var_map[v], keys.get(v)), var_map[v], years,
                       args.time_floor) for v in names]
    t = E.to_datetime_index(refs[0])
    for da in refs[1:]:
        t = t.intersection(E.to_datetime_index(da))
    ref = np.stack([da.sel(time=t).values for da in refs], 1)
    sims, times = {}, {}
    for item in args.set:
        name, _, pattern = item.partition("=")
        sims[name], times[name] = load_set(pattern)
        if sims[name].shape[2:] != ref.shape[2:]:
            raise ValueError("{} grid {} != reference grid {}".format(
                name, sims[name].shape[2:], ref.shape[2:]))
    result = compare(ref, sims, names, t.values, times, by_month=not args.annual,
                     n_escore=args.n_escore)
    keys_out = _print_table(result)
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["score"] + list(result))
            for k in keys_out:
                w.writerow([k] + [result[n].get(k, "") for n in result])
        print("saved {}".format(args.out))


def main(argv=None):
    from .ensemble import DEFAULT_MEMBER_REGEX

    p = argparse.ArgumentParser(
        prog="python -m climatereconstructionai.quantile_mapping.diagnostics",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="compare datasets with the reference")
    c.add_argument("--ref", required=True)
    c.add_argument("--set", action="append", required=True, metavar="NAME=GLOBS",
                   help="driving dataset to score (repeat for several)")
    c.add_argument("--vars", required=True)
    c.add_argument("--keys", default="auto")
    c.add_argument("--member-regex", default=DEFAULT_MEMBER_REGEX)
    c.add_argument("--period", required=True)
    c.add_argument("--time-floor", default=None)
    c.add_argument("--annual", action="store_true", help="no monthly split")
    c.add_argument("--n-escore", type=int, default=800)
    c.add_argument("--out", default=None, help="CSV file")
    args = p.parse_args(argv)
    {"compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    main()
