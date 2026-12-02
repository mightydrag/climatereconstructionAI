"""Per-grid-point linear detrending of input files, separately per data split.

Preprocessing step of the stationarity-aware setup of Wang et al. (2026,
JAMES, "Mitigating non-stationarity in machine learning based downscaling of
climate projections"): the inputs are detrended, the target is predicted as a
residual (--residual-data-types / --hurdle-residual). Only inputs are changed
here, so targets, constraints and evaluation stay in physical units.

For every split a linear trend a + b * t is fitted at each grid point using
only that split's years (the input is available at inference, so this is no
leakage) and removed; the per-grid-point mean of the reference split
(training) is added back, so all splits keep the spatial pattern and level of
the training climate:

    x_dt(t) = x(t) - (a_split + b_split * t) + mean_ref

With --extrapolate the trend of the reference split is used for the other
splits as well (no refit; the paper's "shared trend" variant, for records too
short to fit, e.g. single MPI-GE years).

Files are read year by year (two passes, sums only), so memory does not grow
with the length of the record.

Example (CERRA, Central Europe, the splits of cerra_experiment_config.py):

    CERRA=/work/.../cerra_data
    python -m climatereconstructionai.utils.detrend \\
        --template "$CERRA/{var}/cerra_dm_{var}_{year}_ceu_lowres_values_2deg_filled_highres_grid_01deg.nc" \\
        --var t2max --out-var t2max_dt \\
        --split train=1985-2005 --split val=2006-2015 --split test=2016-2025 \\
        --mask-template "$CERRA/mask/cerra_dm_{var}_{year}_ceu_filled_mask_01deg.nc" \\
        --coeffs-out $CERRA/t2max_dt/trend_coeffs_train.npz

MPI-GE (per member and scenario; level of the CERRA training split):

    python -m climatereconstructionai.utils.detrend \\
        --template "/work/.../mpige/{var}/..._{year}_..._01deg.nc" \\
        --var t2max --out-var t2max_dt --split ssp585=2015-2100 \\
        --reference $CERRA/t2max_dt/trend_coeffs_train.npz

Precipitation: add --log1p (trend fitted and removed in log1p space).
"""

import argparse
import os

import numpy as np

T_REF_YEAR = 2000.0  # time origin; keeps the normal equations well conditioned


# --------------------------------------------------------------------------- #
# numpy core (no I/O)
# --------------------------------------------------------------------------- #
class TrendAccumulator:
    """Running sums for a per-grid-point least-squares line, NaN-aware.

    The line is fitted to ANNUAL MEANS (one point per year at its mean time),
    not to the daily values: within each year the seasonal cycle correlates
    with t (a sawtooth), which would bias a line fitted to daily data by about
    -A / (2 pi var(t)) per year for a seasonal amplitude A, i.e. -0.15 K/yr
    for A = 8 K over a 10-year split. Annual means cancel the cycle.
    A year enters a grid point only with >= min_frac of its days valid.
    """

    def __init__(self, shape, min_frac=0.8):
        self.min_frac = min_frac
        self.n = np.zeros(shape)
        self.st = np.zeros(shape)
        self.stt = np.zeros(shape)
        self.sx = np.zeros(shape)
        self.stx = np.zeros(shape)

    def add(self, t, x):
        # t: (T,) decimal years; x: (T, ...) values, whole years per call
        t = np.asarray(t, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        years = np.floor(t + 1e-9)
        for y in np.unique(years):
            sel = years == y
            xs = x[sel]
            valid = np.isfinite(xs)
            n_valid = valid.sum(0)
            ok = n_valid >= self.min_frac * sel.sum()
            mean = np.where(ok, np.where(valid, xs, 0.0).sum(0) / np.maximum(n_valid, 1), 0.0)
            tm = t[sel].mean() - T_REF_YEAR
            w = ok.astype(np.float64)
            self.n += w
            self.st += w * tm
            self.stt += w * tm * tm
            self.sx += w * mean
            self.stx += w * tm * mean

    def coefficients(self):
        """Intercept a (at T_REF_YEAR), slope b per year and mean per grid point."""
        n = np.where(self.n > 0, self.n, np.nan)
        tbar, xbar = self.st / n, self.sx / n
        var_t = self.stt / n - tbar**2
        cov = self.stx / n - tbar * xbar
        b = np.where(var_t > 1e-12, cov / np.where(var_t > 1e-12, var_t, 1.0), 0.0)
        a = xbar - b * tbar
        return {"a": a, "b": b, "mean": xbar}


def detrend_values(t, x, coeffs, mean_ref):
    t = (np.asarray(t, dtype=np.float64) - T_REF_YEAR).reshape((-1,) + (1,) * (x.ndim - 1))
    return x - (coeffs["a"] + coeffs["b"] * t) + mean_ref


def decimal_years(time):
    """Decimal years from an xarray time coordinate (numpy or cftime, 365-day years)."""
    return np.asarray(time.dt.year, dtype=np.float64) + (
        np.asarray(time.dt.dayofyear, dtype=np.float64) - 1.0
    ) / 365.0


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def _data_var(ds, name=None):
    if name is not None:
        return name
    cands = [v for v in ds.data_vars if "time" in ds[v].dims and ds[v].ndim >= 3]
    if len(cands) != 1:
        raise ValueError("cannot pick the data variable among {}; use --var-name".format(cands))
    return cands[0]


def _forward(x, log1p):
    return np.log1p(np.clip(x, 0.0, None)) if log1p else x


def _inverse(x, log1p):
    return np.clip(np.expm1(x), 0.0, None) if log1p else x


def fit_files(files, var_name, log1p):
    import xarray as xr

    acc = None
    for f in files:
        with xr.open_dataset(f) as ds:
            name = _data_var(ds, var_name)
            x = _forward(ds[name].values.astype(np.float64), log1p)
            if acc is None:
                acc = TrendAccumulator(x.shape[1:])
            acc.add(decimal_years(ds["time"]), x)
    return acc.coefficients()


def write_files(pairs, var_name, coeffs, mean_ref, log1p, overwrite):
    import xarray as xr

    for src, dst in pairs:
        if os.path.exists(dst) and not overwrite:
            print("  exists, skipped: {}".format(dst))
            continue
        with xr.open_dataset(src) as ds:
            ds = ds.load()
        name = _data_var(ds, var_name)
        x = _forward(ds[name].values.astype(np.float64), log1p)
        y = _inverse(detrend_values(decimal_years(ds["time"]), x, coeffs, mean_ref), log1p)
        y = np.where(np.isfinite(ds[name].values), y, np.nan)
        ds[name].values = y.astype(ds[name].dtype)
        ds[name].attrs["detrended"] = (
            "per-grid-point linear trend of the split removed, reference-split mean "
            "added back{} (climatereconstructionai.utils.detrend)".format(
                " (log1p space)" if log1p else ""
            )
        )
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        enc = {name: {"zlib": True, "complevel": 4}}
        ds.to_netcdf(dst + ".tmp", encoding=enc)
        os.replace(dst + ".tmp", dst)
        print("  wrote {}".format(dst))


def link_masks(mask_template, var, out_var, years):
    for y in years:
        src = mask_template.format(var=var, year=y)
        dst = mask_template.format(var=out_var, year=y)
        if os.path.lexists(dst):
            continue
        if not os.path.isfile(src):
            print("  WARNING: mask missing: {}".format(src))
            continue
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        os.symlink(os.path.abspath(src), dst)
    print("  masks linked for {} ({} years)".format(out_var, len(years)))


def parse_split(text):
    name, rng = text.split("=")
    y0, y1 = (int(v) for v in rng.split("-"))
    return name, list(range(y0, y1 + 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--template", required=True, help="file path with {var} and {year}")
    p.add_argument("--var", required=True, help="{var} of the input files, e.g. t2max")
    p.add_argument("--out-var", required=True, help="{var} of the output files, e.g. t2max_dt")
    p.add_argument("--split", action="append", required=True, type=parse_split,
                   help="name=first-last, e.g. train=1985-2005; repeat per split")
    p.add_argument("--reference-split", default=None,
                   help="split whose mean is added back (default: the first --split)")
    p.add_argument("--reference", default=None,
                   help=".npz from --coeffs-out of an earlier run (e.g. the CERRA "
                   "training split); replaces --reference-split")
    p.add_argument("--coeffs-out", default=None, help="save the reference coefficients (.npz)")
    p.add_argument("--extrapolate", action="store_true",
                   help="use the reference trend for all splits instead of refitting")
    p.add_argument("--log1p", action="store_true", help="detrend in log1p space (precipitation)")
    p.add_argument("--var-name", default=None, help="NetCDF variable (default: the only 3-d one)")
    p.add_argument("--mask-template", default=None,
                   help="mask path with {var}/{year}: links the masks of --var for --out-var")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    assert args.var != args.out_var, "--out-var must differ from --var"
    splits = dict(args.split)

    if args.reference is not None:
        with np.load(args.reference) as z:
            ref = {k: z[k] for k in ("a", "b", "mean")}
            ref_log1p = bool(z["log1p"]) if "log1p" in z else False
        assert ref_log1p == args.log1p, (
            "--reference was fitted with log1p={}, this run uses log1p={}".format(ref_log1p, args.log1p)
        )
        print("reference coefficients from {}".format(args.reference))
    else:
        ref_name = args.reference_split or args.split[0][0]
        assert ref_name in splits, "--reference-split {} not among the splits".format(ref_name)
        files = [args.template.format(var=args.var, year=y) for y in splits[ref_name]]
        print("fitting reference split '{}' ({} files)".format(ref_name, len(files)))
        ref = fit_files(files, args.var_name, args.log1p)
    if args.coeffs_out:
        np.savez(args.coeffs_out, a=ref["a"], b=ref["b"], mean=ref["mean"],
                 log1p=np.array(args.log1p))
        print("saved {}".format(args.coeffs_out))

    for name, years in splits.items():
        src = [args.template.format(var=args.var, year=y) for y in years]
        dst = [args.template.format(var=args.out_var, year=y) for y in years]
        if args.extrapolate:
            coeffs = ref
        else:
            print("fitting split '{}' ({} files)".format(name, len(src)))
            coeffs = fit_files(src, args.var_name, args.log1p)
        print("writing split '{}'".format(name))
        write_files(zip(src, dst), args.var_name, coeffs, ref["mean"], args.log1p, args.overwrite)
        if args.mask_template:
            link_masks(args.mask_template, args.var, args.out_var, years)


if __name__ == "__main__":
    main()
