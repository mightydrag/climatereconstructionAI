"""Saturation vapour pressure and vapour pressure deficit after FAO-56.

Reference
---------
Allen, R. G., Pereira, L. S., Raes, D. and Smith, M. (1998): Crop
evapotranspiration - Guidelines for computing crop water requirements.
FAO Irrigation and Drainage Paper 56. FAO, Rome. ISBN 92-5-104219-5.

    Eq. 11: e0(T) = 0.6108 * exp(17.27 * T / (T + 237.3))   [kPa, T in degC]
    Eq. 12: es    = (e0(Tmax) + e0(Tmin)) / 2
    Eq. 14: ea    = e0(Tdew)
    VPD           = es - ea                                 (Chapter 3)

The functions accept numpy arrays and torch tensors (temperatures in degC)
and return kPa. The FAO-56 formula is the Tetens/Magnus form over liquid
water; below 0 degC it differs slightly from saturation over ice.

Command line (post-processing of evaluated output files):

    # single file pair:
    python -m climatereconstructionai.utils.humidity \
        --temperature tmax_output.nc:tmax --temperature tmin_output.nc:tmin \
        --dewpoint dewpoint_output.nc:dewpoint --out vpd.nc --temperature-unit K

    # whole folder (per-year files like cerra_dm_t2max_ger_2016_crai_output.nc):
    python -m climatereconstructionai.utils.humidity --in-dir <output_dir> \
        --tokens t2max,t2min,dewpoint --var-map t2max:2tmax,t2min:2tmin,dewpoint:dewpoint
    # -> writes cerra_dm_vpd_ger_2016_crai_output.nc etc. next to the inputs

Relative humidity from temperature and dewpoint (RH = 100 * e0(Td) / e0(T),
clipped to [0, 100] %; with two temperatures es follows FAO-56 Eq. 12).
Same modes, with --quantity rh and the variable written as '2r' (%):

    python -m climatereconstructionai.utils.humidity --in-dir <nn_output_dir> \
        --tokens t2m,dewpoint --var-map t2m:2t,dewpoint:dewpoint \
        --quantity rh --out-token relative_humidity
    # -> cerra_dm_relative_humidity_ger_2016_crai_output.nc, evaluable with 4a
"""

import argparse

import numpy as np

try:
    import torch
except ImportError:  # numpy-only use (e.g. post-processing without torch)
    torch = None

FAO56_REFERENCE = (
    "Allen, R. G., Pereira, L. S., Raes, D. and Smith, M. (1998): Crop "
    "evapotranspiration - Guidelines for computing crop water requirements. "
    "FAO Irrigation and Drainage Paper 56, FAO, Rome."
)

KELVIN_OFFSET = 273.15


def _is_tensor(x):
    return torch is not None and torch.is_tensor(x)


def _exp(x):
    return torch.exp(x) if _is_tensor(x) else np.exp(x)


def _clip_min(x, lo):
    return x.clamp_min(lo) if _is_tensor(x) else np.maximum(x, lo)


def _clip_max(x, hi):
    return x.clamp_max(hi) if _is_tensor(x) else np.minimum(x, hi)


def saturation_vapour_pressure(t_c):
    """FAO-56 Eq. 11: saturation vapour pressure e0(T) in kPa, T in degC."""
    return 0.6108 * _exp(17.27 * t_c / (t_c + 237.3))


def mean_saturation_vapour_pressure(tmax_c, tmin_c):
    """FAO-56 Eq. 12: mean saturation vapour pressure from Tmax and Tmin."""
    return 0.5 * (saturation_vapour_pressure(tmax_c) + saturation_vapour_pressure(tmin_c))


def actual_vapour_pressure_from_dewpoint(tdew_c):
    """FAO-56 Eq. 14: actual vapour pressure ea = e0(Tdew) in kPa."""
    return saturation_vapour_pressure(tdew_c)


def vapour_pressure_deficit(temperatures_c, tdew_c, clip=True):
    """Vapour pressure deficit es - ea in kPa.

    temperatures_c: [T] (es = e0(T)) or [Tmax, Tmin] (es after FAO-56 Eq. 12),
    all in degC; tdew_c: dewpoint in degC. clip=False keeps negative values
    (used inside the loss so the gradient is not cut off).
    """
    temperatures_c = list(temperatures_c)
    if len(temperatures_c) == 1:
        es = saturation_vapour_pressure(temperatures_c[0])
    elif len(temperatures_c) == 2:
        es = mean_saturation_vapour_pressure(temperatures_c[0], temperatures_c[1])
    else:
        raise ValueError(
            "temperatures_c must be [T] or [Tmax, Tmin], got {} entries".format(
                len(temperatures_c)
            )
        )
    vpd = es - actual_vapour_pressure_from_dewpoint(tdew_c)
    return _clip_min(vpd, 0.0) if clip else vpd


def relative_humidity(temperatures_c, tdew_c, clip=True):
    """Relative humidity in % from temperature(s) and dewpoint, all in degC.

    One temperature: RH = 100 * e0(Td) / e0(T); two temperatures [Tmax, Tmin]:
    es after FAO-56 Eq. 12. clip=True clamps the result to [0, 100] %.
    """
    temperatures_c = list(temperatures_c)
    if len(temperatures_c) == 1:
        es = saturation_vapour_pressure(temperatures_c[0])
    elif len(temperatures_c) == 2:
        es = mean_saturation_vapour_pressure(temperatures_c[0], temperatures_c[1])
    else:
        raise ValueError(
            "temperatures_c must be [T] or [Tmax, Tmin], got {} entries".format(
                len(temperatures_c)
            )
        )
    rh = 100.0 * actual_vapour_pressure_from_dewpoint(tdew_c) / es
    if clip:
        rh = _clip_max(_clip_min(rh, 0.0), 100.0)
    return rh


def _split_spec(spec):
    path, sep, var = spec.rpartition(":")
    if not sep or not path or not var:
        raise ValueError("expected FILE:VARIABLE, got '{}'".format(spec))
    return path, var


def _write_derived(temps, tdew, out_path, quantity="vpd"):
    """Align inputs, compute VPD or RH and write it as a one-variable dataset."""
    import xarray as xr

    *temps, tdew = xr.align(*temps, tdew, join="exact")
    if quantity == "rh":
        out = relative_humidity(temps, tdew)
        name, units = "2r", "%"
        long_name = "relative humidity"
        method = "RH = 100 * e0(Td) / e0(T), FAO-56 Eq. 11"
    else:
        out = vapour_pressure_deficit(temps, tdew)
        name, units = "vpd", "kPa"
        long_name = "vapour pressure deficit"
        method = "FAO-56 Eq. 11/14" if len(temps) == 1 else "FAO-56 Eq. 11/12/14"
    out.name = name
    out.attrs = {
        "units": units,
        "long_name": long_name,
        "method": method,
        "references": FAO56_REFERENCE,
    }
    out.to_dataset().to_netcdf(out_path)


def _run_folder(args):
    """Batch mode: compute VPD for every group of files in --in-dir.

    Files are grouped by replacing the first --tokens entry in the file name;
    a complete group has one file per token (last token = dewpoint). The
    output file name replaces the first token with --out-token ('vpd').
    """
    import glob
    import os

    import xarray as xr

    tokens = [t.strip() for t in args.tokens.split(",") if t.strip()]
    if not tokens:
        raise ValueError("--tokens must list at least one variable token")
    var_map = {}
    for kv in (args.var_map or "").split(","):
        if kv.strip():
            tok, _, var = kv.partition(":")
            var_map[tok.strip()] = var.strip() or tok.strip()

    in_dir = args.in_dir
    out_dir = args.out_dir or in_dir
    os.makedirs(out_dir, exist_ok=True)

    done, skipped = 0, 0
    for path in sorted(glob.glob(os.path.join(in_dir, "*" + tokens[0] + "*"))):
        name = os.path.basename(path)
        partners = {tokens[0]: path}
        ok = True
        for tok in tokens[1:]:
            p = os.path.join(in_dir, name.replace(tokens[0], tok))
            if not os.path.isfile(p):
                ok = False
                break
            partners[tok] = p
        if not ok:
            print(f"SKIP (missing partner files): {name}")
            skipped += 1
            continue
        out_path = os.path.join(out_dir, name.replace(tokens[0], args.out_token))
        if os.path.isfile(out_path) and not args.force:
            print(f"SKIP (exists, --force to overwrite): {out_path}")
            skipped += 1
            continue
        temps = []
        for tok in tokens[:-1]:
            with xr.open_dataset(partners[tok]) as ds:
                temps.append(ds[var_map.get(tok, tok)]
                             - (KELVIN_OFFSET if args.temperature_unit == "K" else 0.0))
        dew_tok = tokens[-1]
        dew_unit = args.dewpoint_unit or args.temperature_unit
        with xr.open_dataset(partners[dew_tok]) as ds:
            tdew = ds[var_map.get(dew_tok, dew_tok)] - (
                KELVIN_OFFSET if dew_unit == "K" else 0.0)
        _write_derived(temps, tdew, out_path, args.quantity)
        print(f"WROTE {out_path}")
        done += 1
    print(f"folder mode: {done} {args.quantity.upper()} files written, {skipped} skipped "
          f"(in {in_dir} -> {out_dir})")
    return 0 if done or skipped else 1


def main(argv=None):
    import xarray as xr

    parser = argparse.ArgumentParser(
        prog="humidity",
        description="Vapour pressure deficit or relative humidity after FAO-56 "
        "(Allen et al. 1998) from temperature and dewpoint netCDF files",
    )
    parser.add_argument(
        "--quantity",
        choices=("vpd", "rh"),
        default="vpd",
        help="What to derive: 'vpd' (default) writes variable 'vpd' in kPa; "
        "'rh' writes variable '2r' in %% (RH = 100 * e0(Td) / e0(T), clipped "
        "to [0, 100]); use --out-token relative_humidity for the file name",
    )
    parser.add_argument(
        "--temperature",
        action="append",
        default=None,
        help="FILE:VARIABLE; give once (T) or twice (Tmax, then Tmin). "
        "Not used with --in-dir",
    )
    parser.add_argument("--dewpoint", default=None, help="FILE:VARIABLE")
    parser.add_argument("--out", default=None, help="Output netCDF file (single-file mode)")
    parser.add_argument(
        "--in-dir",
        default=None,
        help="Folder mode: compute VPD for every complete group of files in "
        "this directory (see --tokens); implies batch processing",
    )
    parser.add_argument("--out-dir", default=None, help="Output folder (default: --in-dir)")
    parser.add_argument(
        "--tokens",
        default="t2max,t2min,dewpoint",
        help="Comma-separated variable tokens in the file names; the LAST one "
        "is the dewpoint, the others the temperature(s). Default: "
        "t2max,t2min,dewpoint (CERRA-style per-year output files)",
    )
    parser.add_argument(
        "--out-token",
        default="vpd",
        help="Token the output file name gets instead of the first --tokens "
        "entry (default 'vpd', so *_t2max_* -> *_vpd_*)",
    )
    parser.add_argument(
        "--var-map",
        default="",
        help="Optional FILE token -> netCDF variable name map, e.g. "
        "'t2max:2tmax,t2min:2tmin,dewpoint:dewpoint'",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--temperature-unit", choices=("K", "C"), default="K")
    parser.add_argument(
        "--dewpoint-unit",
        choices=("K", "C"),
        default=None,
        help="Unit of the dewpoint file; default: same as --temperature-unit",
    )
    args = parser.parse_args(argv)

    if args.in_dir:
        return _run_folder(args)

    if not args.temperature or not args.dewpoint or not args.out:
        parser.error("single-file mode needs --temperature, --dewpoint and --out "
                     "(or use --in-dir for folder mode)")

    offset = KELVIN_OFFSET if args.temperature_unit == "K" else 0.0
    temps = []
    for spec in args.temperature:
        path, var = _split_spec(spec)
        temps.append(xr.open_dataset(path)[var] - offset)
    path, var = _split_spec(args.dewpoint)
    dew_unit = args.dewpoint_unit or args.temperature_unit
    tdew = xr.open_dataset(path)[var] - (KELVIN_OFFSET if dew_unit == "K" else 0.0)

    _write_derived(temps, tdew, args.out, args.quantity)


if __name__ == "__main__":
    main()
