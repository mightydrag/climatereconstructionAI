"""Correlation of the standardised errors of jointly downscaled Gaussian targets.

For a Gaussian-head run (--gauss-data-types, e.g. 2tmax, 2tmin, dewpoint) the
evaluation writes per target the mean (<name>_output.nc) and the predictive
standard deviation (<name>_gauss_params.nc, variable `sigma`). Random draws
(--write-sample) add noise per target; by default independently, which ignores
that the real errors of Tmax, Tmin and Td are correlated and inflates the
spread of anything derived from them (VPD). This script measures that
correlation on an evaluation period with reference data (use the validation
years, not the test years):

    z_v = (reference_v - mean_v) / sigma_v          per target v
    corr(z_v, z_w)                                    pooled over cells and days

and suggests the value for --gauss-sample-corr (the mean of the off-diagonal
correlations; the sampler uses one shared noise field, i.e. one common
correlation for all pairs). It also reports the standard deviation of each
z_v: close to 1 means sigma is calibrated, > 1 overconfident, < 1 too wide.

Example (file names as written by the evaluation; {var} and {year} are filled in):

    python notebooks/estimate_gauss_corr.py --vars 2tmax,2tmin,dewpoint \\
        --years 2006,2007,2008 \\
        --output "eval/<run>/data/cerra_dm_{var}_ger_{year}_crai_output.nc" \\
        --sigma  "eval/<run>/data/cerra_dm_{var}_ger_{year}_crai_gauss_params.nc" \\
        --ref    "/work/.../cerra_data/{var}/cerra_dm_{var}_{year}_ger_01deg.nc"

--data-var maps a target to its variable name in the output/reference files
if it differs from the target name (e.g. --data-var 2tmax=t2max).
"""
import argparse

import numpy as np
import xarray as xr


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vars", required=True, help="Gaussian targets, comma separated")
    p.add_argument("--years", required=True, help="Years, comma separated")
    p.add_argument("--output", required=True, help="Mean file pattern ({var}, {year})")
    p.add_argument("--sigma", required=True, help="Sigma file pattern ({var}, {year})")
    p.add_argument("--ref", required=True, help="Reference file pattern ({var}, {year})")
    p.add_argument("--data-var", default="",
                   help="target=name pairs for the variable name inside the files")
    p.add_argument("--max-points", type=int, default=2_000_000,
                   help="Random sub-sample of space-time points per year")
    args = p.parse_args()

    names = [v.strip() for v in args.vars.split(",") if v.strip()]
    rename = dict(kv.split("=", 1) for kv in args.data_var.split(",") if "=" in kv)
    rng = np.random.default_rng(0)
    zs = {v: [] for v in names}
    for year in [y.strip() for y in args.years.split(",") if y.strip()]:
        fields = {}
        for v in names:
            name = rename.get(v, v)
            fill = dict(var=v, year=year)
            with xr.open_dataset(args.output.format(**fill)) as ds:
                mean = ds[name].load()
            with xr.open_dataset(args.sigma.format(**fill)) as ds:
                sigma = ds["sigma"].load()
            with xr.open_dataset(args.ref.format(**fill)) as ds:
                ref = ds[name].load()
            # common days (the evaluation may drop the first/last days of a
            # temporal window), common grid assumed
            t = np.intersect1d(np.intersect1d(mean["time"].values, sigma["time"].values),
                               ref["time"].values)
            m = mean.sel(time=t).values
            s = sigma.sel(time=t).values
            r = ref.sel(time=t).values
            fields[v] = ((r - m) / s).reshape(len(t), -1)
        n_t = min(f.shape[0] for f in fields.values())
        stack = np.stack([fields[v][:n_t].ravel() for v in names])
        ok = np.isfinite(stack).all(axis=0)
        idx = np.flatnonzero(ok)
        if idx.size > args.max_points:
            idx = rng.choice(idx, args.max_points, replace=False)
        for i, v in enumerate(names):
            zs[v].append(stack[i, idx])
        print(f"{year}: {idx.size} points")

    z = np.stack([np.concatenate(zs[v]) for v in names])
    c = np.corrcoef(z)
    print("\nstd of the standardised errors (1 = calibrated sigma):")
    for i, v in enumerate(names):
        print(f"  {v:12s} {z[i].std():.3f}")
    print("\ncorrelation of the standardised errors:")
    print(" " * 14 + "".join(f"{v:>12s}" for v in names))
    for i, v in enumerate(names):
        print(f"  {v:12s}" + "".join(f"{c[i, j]:12.3f}" for j in range(len(names))))
    off = c[~np.eye(len(names), dtype=bool)]
    print(f"\nsuggested --gauss-sample-corr {max(0.0, float(off.mean())):.2f} "
          f"(off-diagonal range {off.min():.2f} .. {off.max():.2f}; the sampler "
          "uses one value for all pairs)")


if __name__ == "__main__":
    main()
