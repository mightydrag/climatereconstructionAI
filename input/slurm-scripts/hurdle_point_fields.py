#!/usr/bin/env python3
"""Exact mean and median of the hurdle-gamma forecast, from *_hurdle_params.nc.

With --n-ensemble-members 10 the <name>_output.nc field is the mean of 10 random
draws, so it still contains sampling noise. This script writes, next to it:

    <name>_mean.nc      p * (threshold + mu)      minimises RMSE
    <name>_median.nc    50 % quantile             minimises MAE

(threshold only with --hurdle-shift; both are read from the file attributes).
No GPU, no new inference. Evaluate with 4a_analysis_script.py --nn-suffix mean
(or median); existing files are skipped unless --overwrite is given.

    python3 input/slurm-scripts/hurdle_point_fields.py evaluations/tp_startday/<run-name>/data
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import special

PARAMS = "_hurdle_params"


def point_fields(p, k, mu, thr, shift):
    """p = P(wet), k = gamma shape, mu = gamma mean (excess over thr if shift)."""
    s = thr if shift else 0.0
    mean = p * (s + mu)
    # F(x) = 1 - p + p * G(x - s) = 0.5; dry (0) where p <= 0.5
    q = np.clip((p - 0.5) / np.maximum(p, 1e-9), 0.0, 1.0)
    median = np.where(p > 0.5, s + mu / k * special.gammaincinv(k, q), 0.0)
    return mean, np.where(np.isfinite(p), median, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--threshold", type=float, help="only if the file has no attribute")
    ap.add_argument("--shift", type=int, choices=(0, 1), help="only if the file has no attribute")
    args = ap.parse_args()

    files = sorted(args.data_dir.glob(f"*{PARAMS}*.nc"))
    if not files:
        raise SystemExit(f"no *{PARAMS}*.nc in {args.data_dir}")
    for f in files:
        out_file = f.with_name(f.name.replace(PARAMS, "_output"))
        if not out_file.exists():
            print(f"skip {f.name}: {out_file.name} not found")
            continue
        targets = {n: f.with_name(f.name.replace(PARAMS, f"_{n}")) for n in ("mean", "median")}
        if not args.overwrite and all(t.exists() for t in targets.values()):
            print(f"skip {f.name}: outputs exist")
            continue
        with xr.open_dataset(f) as prm, xr.open_dataset(out_file) as ref:
            thr = prm.attrs.get("hurdle_threshold", args.threshold)
            shift = prm.attrs.get("hurdle_shift", args.shift)
            if thr is None or shift is None:
                raise SystemExit(f"{f.name}: no hurdle_threshold/hurdle_shift attribute, "
                                 "pass --threshold and --shift")
            names = [v for v in ref.data_vars if set(ref[v].dims) == set(prm["p_wet"].dims)]
            if len(names) != 1:
                raise SystemExit(f"{out_file.name}: expected one field, found {names}")
            var = names[0]
            p, k, mu = (prm[v].values.astype("float64")
                        for v in ("p_wet", "gamma_shape", "wet_mean"))
            fields = dict(zip(("mean", "median"), point_fields(p, k, mu, float(thr), int(shift))))
            for name, path in targets.items():
                if path.exists() and not args.overwrite:
                    continue
                da = prm["p_wet"].copy(data=fields[name].astype("float32")).rename(var)
                da.attrs = {**ref[var].attrs, "description": f"exact {name} of the hurdle-gamma distribution"}
                da.to_dataset().to_netcdf(path)
                print(f"wrote {path.name}")
            diff = prm["p_wet"].copy(data=fields["mean"]) - ref[var]   # aligned by coordinates
            rms = float(np.sqrt((diff ** 2).mean()))
            print(f"  RMS difference exact mean vs current output: {rms:.3f}")


if __name__ == "__main__":
    main()
