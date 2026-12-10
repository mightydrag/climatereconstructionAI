#!/usr/bin/env python3
"""Add the coarse input back to a residual-target model output.

A model trained on a residual target (e.g. t2max_res = HR t2max minus its
blocky 2 deg value, written by 2a_grid_change_cerra_ger.py with RESIDUAL_VARS)
predicts only the sub-grid correction. This script adds the coarse field the
model got as input back, day by day, and writes an absolute field that can be
evaluated like any other output (4a_analysis_script.py, manual mode):

    python3 notebooks/add_coarse_back.py \\
        --residual evaluations/t2max_res/<run>/data/<name>_output.nc \\
        --coarse-template "/work/uo1075/u244085/cerra_data/t2max_res/cerra_dm_t2max_res_{year}_remapcon_land_thr0.5_ger_01deg_coarsebase.nc" \\
        --var-coarse 2tmax \\
        --out evaluations/t2max_res/<run>/data/<name>_output_abs.nc

Use the *_coarsebase.nc files written by the --residual step: they hold exactly
the field that was subtracted (nearest-filled 2 deg value on the 0.1 deg grid),
so residual + base reproduces the 0.1 deg field. The blocky input files of
2a_grid_change_cerra_ger.py differ from it in all-sea 2 deg cells (0 there).

For MPI-GE output, build the base from the (QDM-corrected) MPI-GE 2 deg inputs
the model saw, with the same operators:
    cdo ifthen <0.1deg target> -remapnn,<0.1deg target> -setmisstonn <mpi 2deg file> base.nc
If the QDM was applied only inside the loader (--qdm-input-file), first
pre-apply it to the files (python -m climatereconstructionai.quantile_mapping
apply) so the same corrected values are added back here.
"""
import argparse
import glob

import numpy as np
import xarray as xr


def single_var(ds, name, what):
    if name:
        return ds[name]
    data_vars = [v for v in ds.data_vars if ds[v].ndim >= 3]
    if len(data_vars) != 1:
        raise ValueError(f"{what}: pass the variable name, candidates: {data_vars}")
    return ds[data_vars[0]]


def check_grid(a, b):
    for d in a.dims[-2:]:
        if d not in b.dims or a.sizes[d] != b.sizes[d] or not np.allclose(
                a[d].values, b[d].values, atol=1e-4):
            raise ValueError(f"grid mismatch on '{d}' between residual and coarse input")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--residual", required=True, nargs="+",
                   help="NN output file(s) of the residual run (glob ok)")
    p.add_argument("--var-res", default=None, help="variable in the residual file(s)")
    p.add_argument("--coarse-template", required=True,
                   help="coarse input file per year, with {year}")
    p.add_argument("--var-coarse", required=True,
                   help="variable in the coarse files, also the output name")
    p.add_argument("--out", required=True, help="output file (absolute field)")
    args = p.parse_args()

    files = sorted(f for pat in args.residual for f in glob.glob(pat))
    if not files:
        raise SystemExit(f"no residual files match {args.residual}")
    res = single_var(xr.open_mfdataset(files, combine="by_coords"), args.var_res,
                     "residual file")

    parts = []
    for year in np.unique(res["time"].dt.year.values):
        r = res.sel(time=res["time"].dt.year == year)
        with xr.open_dataset(args.coarse_template.format(year=int(year))) as ds:
            c = ds[args.var_coarse].load()
        check_grid(r, c)
        # same daily time stamps (both come from the same CERRA pipeline);
        # fall back to day-of-year matching if the encodings differ
        r, c_al = xr.align(r, c, join="inner")
        if r.sizes["time"] == 0:
            doy_c = c["time"].dt.dayofyear.values
            r = res.sel(time=res["time"].dt.year == year)
            idx = [int(np.where(doy_c == d)[0][0]) for d in r["time"].dt.dayofyear.values]
            c_al = c.isel(time=idx).assign_coords(time=r["time"])
        if c_al.sizes["time"] != r.sizes["time"]:
            raise ValueError(f"{year}: {r.sizes['time']} residual vs "
                             f"{c_al.sizes['time']} coarse time steps")
        coords = {d: r[d] for d in r.dims[-2:]}
        c_al = c_al.assign_coords(coords)
        parts.append((r + c_al).rename(args.var_coarse))
        print(f"{year}: {r.sizes['time']} days")

    out = xr.concat(parts, dim="time")
    out.attrs = dict(c.attrs)
    out.attrs["history"] = ("residual model output + coarse input "
                            f"({args.coarse_template})")
    out.to_dataset().to_netcdf(args.out)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
