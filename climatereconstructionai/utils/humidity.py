"""Saturation vapour pressure and vapour pressure deficit after FAO-56.

Reference
---------
Allen, R. G., Pereira, L. S., Raes, D. and Smith, M. (1998): Crop
evapotranspiration - Guidelines for computing crop water requirements.
FAO Irrigation and Drainage Paper 56. FAO, Rome. ISBN 92-5-104219-5.

    Eq. 11: e0(T) = 0.6108 * exp(17.27 * T / (T + 237.3))   [kPa, T in degC]
    Eq. 12: es    = (e0(Tmax) + e0(Tmin)) / 2
    Eq. 14: ea    = e0(Tdew)
    Eq. 19: ea    = RHmean / 100 * es                     (daily-mean RH)
    VPD           = es - ea                                 (Chapter 3)

The functions accept numpy arrays and torch tensors (temperatures in degC)
and return kPa. The FAO-56 formula is the Tetens/Magnus form over liquid
water; below 0 degC it differs slightly from saturation over ice.

Command line (post-processing of evaluated output files):

    python -m climatereconstructionai.utils.humidity \
        --temperature tmax_output.nc:tmax --temperature tmin_output.nc:tmin \
        --dewpoint dewpoint_output.nc:dewpoint --out vpd.nc --temperature-unit K

    # or from daily-mean relative humidity in % (FAO-56 Eq. 19)
    python -m climatereconstructionai.utils.humidity \
        --temperature tmax_output.nc:tmax --temperature tmin_output.nc:tmin \
        --relative-humidity rh_output.nc:2r --out vpd.nc --temperature-unit K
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


def saturation_vapour_pressure(t_c):
    """FAO-56 Eq. 11: saturation vapour pressure e0(T) in kPa, T in degC."""
    return 0.6108 * _exp(17.27 * t_c / (t_c + 237.3))


def mean_saturation_vapour_pressure(tmax_c, tmin_c):
    """FAO-56 Eq. 12: mean saturation vapour pressure from Tmax and Tmin."""
    return 0.5 * (saturation_vapour_pressure(tmax_c) + saturation_vapour_pressure(tmin_c))


def actual_vapour_pressure_from_dewpoint(tdew_c):
    """FAO-56 Eq. 14: actual vapour pressure ea = e0(Tdew) in kPa."""
    return saturation_vapour_pressure(tdew_c)


def actual_vapour_pressure_from_rh(rh_pct, es):
    """FAO-56 Eq. 19: actual vapour pressure ea = RHmean / 100 * es in kPa,
    RH in percent, es the (mean) saturation vapour pressure."""
    return rh_pct / 100.0 * es


def _saturation_from_temperatures(temperatures_c):
    temperatures_c = list(temperatures_c)
    if len(temperatures_c) == 1:
        return saturation_vapour_pressure(temperatures_c[0])
    if len(temperatures_c) == 2:
        return mean_saturation_vapour_pressure(temperatures_c[0], temperatures_c[1])
    raise ValueError(
        "temperatures_c must be [T] or [Tmax, Tmin], got {} entries".format(
            len(temperatures_c)
        )
    )


def vapour_pressure_deficit_from_rh(temperatures_c, rh_pct, clip=True):
    """Vapour pressure deficit es * (1 - RH / 100) in kPa (FAO-56 Eq. 19).

    temperatures_c: [T] or [Tmax, Tmin] in degC (as in vapour_pressure_deficit);
    rh_pct: daily-mean relative humidity in percent. For 0 <= RH <= 100 the
    result lies in [0, es]. clip=True clips to [0, es] (RH outside 0..100).
    """
    es = _saturation_from_temperatures(temperatures_c)
    vpd = es - actual_vapour_pressure_from_rh(rh_pct, es)
    if not clip:
        return vpd
    vpd = _clip_min(vpd, 0.0)
    return torch.minimum(vpd, es) if _is_tensor(vpd) else np.minimum(vpd, es)


def vapour_pressure_deficit(temperatures_c, tdew_c, clip=True):
    """Vapour pressure deficit es - ea in kPa.

    temperatures_c: [T] (es = e0(T)) or [Tmax, Tmin] (es after FAO-56 Eq. 12),
    all in degC; tdew_c: dewpoint in degC. clip=False keeps negative values
    (used inside the loss so the gradient is not cut off).
    """
    es = _saturation_from_temperatures(temperatures_c)
    vpd = es - actual_vapour_pressure_from_dewpoint(tdew_c)
    return _clip_min(vpd, 0.0) if clip else vpd


def _split_spec(spec):
    path, sep, var = spec.rpartition(":")
    if not sep or not path or not var:
        raise ValueError("expected FILE:VARIABLE, got '{}'".format(spec))
    return path, var


def main(argv=None):
    import xarray as xr

    parser = argparse.ArgumentParser(
        prog="humidity",
        description="Vapour pressure deficit after FAO-56 (Allen et al. 1998) "
        "from temperature and dewpoint or relative humidity netCDF files",
    )
    parser.add_argument(
        "--temperature",
        action="append",
        required=True,
        help="FILE:VARIABLE; give once (T) or twice (Tmax, then Tmin)",
    )
    humidity = parser.add_mutually_exclusive_group(required=True)
    humidity.add_argument("--dewpoint", help="FILE:VARIABLE (FAO-56 Eq. 14)")
    humidity.add_argument(
        "--relative-humidity",
        help="FILE:VARIABLE, daily-mean relative humidity in %% (FAO-56 Eq. 19)",
    )
    parser.add_argument("--out", required=True, help="Output netCDF file")
    parser.add_argument("--temperature-unit", choices=("K", "C"), default="K")
    args = parser.parse_args(argv)

    offset = KELVIN_OFFSET if args.temperature_unit == "K" else 0.0
    temps = []
    for spec in args.temperature:
        path, var = _split_spec(spec)
        temps.append(xr.open_dataset(path)[var] - offset)
    if args.dewpoint is not None:
        path, var = _split_spec(args.dewpoint)
        hum = xr.open_dataset(path)[var] - offset
        *temps, hum = xr.align(*temps, hum, join="exact")
        vpd = vapour_pressure_deficit(temps, hum)
        eq_ea = "14"
    else:
        path, var = _split_spec(args.relative_humidity)
        hum = xr.open_dataset(path)[var]
        *temps, hum = xr.align(*temps, hum, join="exact")
        vpd = vapour_pressure_deficit_from_rh(temps, hum)
        eq_ea = "19"
    vpd.name = "vpd"
    eqs = "11/" + eq_ea if len(temps) == 1 else "11/12/" + eq_ea
    vpd.attrs = {
        "units": "kPa",
        "long_name": "vapour pressure deficit",
        "method": "FAO-56 Eq. " + eqs,
        "references": FAO56_REFERENCE,
    }
    vpd.to_dataset().to_netcdf(args.out)


if __name__ == "__main__":
    main()
