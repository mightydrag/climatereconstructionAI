#!/usr/bin/env python3
"""Static terrain fields on the target grid for downscaling (--asymmetric or
any run): sub-grid elevation anomaly, slope, aspect, terrain position index,
distance to coast. They are derived once from the 0.1 deg orography (and
land-sea mask) and written as static input files that follow the static
template of cerra_experiment_config.py, so each key can simply be added to
`static=[...]` of an experiment:

    python3 notebooks/terrain_features.py \\
        --orog   /work/uo1075/u244085/cerra_data/orography/cerra_dm_orography_2005_remapcon_land_thr0.5_ger_01deg.nc \\
        --coarse /work/uo1075/u244085/cerra_data/orography/cerra_dm_orography_2005_remapcon_land_thr0.5_ger_2deg.nc \\
        --lsm    /work/uo1075/u244085/cerra_data/land_sea_mask/cerra_dm_land_sea_mask_2005_remapcon_ger_01deg.nc \\
        --mask   /work/uo1075/u244085/cerra_data/mask/cerra_dm_orography_2005_ger_filled_mask_01deg.nc \\
        --base   /work/uo1075/u244085/cerra_data --reg ger --year 2005 --sfx remapcon_land_thr0.5

Writes, for KEY in dz slope aspect_sin aspect_cos tpi coast_dist:
    {base}/{KEY}/cerra_dm_{KEY}_{year}_{sfx}_{reg}_01deg.nc      field KEY
    {base}/mask/cerra_dm_{KEY}_{year}_{reg}_filled_mask_01deg.nc  (copy of --mask, renamed)

Fields: NaN over the sea -- where the land-sea fraction (--lsm) is below
--lsm-threshold (0.5, LAND_THRESHOLD of variables.py), or, without --lsm, where
the orography is NaN (land-only product). With the orography valid everywhere
(tag remapcon, the ger16 / ger32 statics) --lsm is what puts NaN over the sea;
the 2a masks are then 0 there and the model ignores those cells. The
orography itself is not changed.
    dz          orography minus the coarse (e.g. 2 deg) orography of the cell the
                point lies in, nearest-filled where the coarse field is missing
                [m]; the quantity lapse-rate corrections act on
    slope       slope angle [deg]
    aspect_sin, aspect_cos
                sin/cos of the downslope azimuth (clockwise from north)
    tpi         terrain position index: orography minus its mean within
                --tpi-radius-km (ridge > 0, valley < 0) [m]
    coast_dist  distance to the nearest sea cell (lsm < 0.5, or missing
                orography when no --lsm is given) [km], capped at --coast-cap-km

All fields are broadcast over the time axis of the orography file (the loader
repeats the static file for every year), so a 365-step file stays 365 steps.
"""
import argparse
import os

import numpy as np
import xarray as xr
from scipy import ndimage

R_EARTH_KM = 6371.0


def spatial_names(da):
    lat = next(d for d in da.dims if d.lower().startswith("lat"))
    lon = next(d for d in da.dims if d.lower().startswith("lon"))
    return lat, lon


def nearest_fill(values):
    """fill NaN with the nearest finite value (index-space distance)"""
    nan = ~np.isfinite(values)
    if not nan.any():
        return values
    idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
    return values[tuple(idx)]


def coarse_on_fine(coarse, lat_f, lon_f):
    """value of the coarse cell each fine point lies in (nearest centre),
    missing coarse cells filled from the nearest valid coarse cell"""
    lat_n, lon_n = spatial_names(coarse)
    c = coarse.squeeze()
    if "time" in c.dims:
        c = c.isel(time=0, drop=True)
    vals = nearest_fill(c.transpose(lat_n, lon_n).values.astype("f8"))
    clat, clon = c[lat_n].values, c[lon_n].values
    iy = np.abs(clat[:, None] - lat_f[None, :]).argmin(axis=0)
    # longitude difference wrapped to [-180, 180): correct across the dateline
    dlon = (clon[:, None] - np.asarray(lon_f)[None, :] + 180.0) % 360.0 - 180.0
    ix = np.abs(dlon).argmin(axis=0)
    return vals[iy[:, None], ix[None, :]]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orog", required=True, help="0.1 deg orography file (target grid)")
    ap.add_argument("--orog-var", default="orog")
    ap.add_argument("--coarse", required=True, help="coarse (e.g. 2 deg) orography file for dz")
    ap.add_argument("--coarse-var", default=None, help="default: --orog-var")
    ap.add_argument("--lsm", default=None,
                    help="0.1 deg land-sea fraction: sea cells (< --lsm-threshold) are NaN in "
                         "every field; also the sea of coast_dist")
    ap.add_argument("--lsm-var", default="lsm")
    ap.add_argument("--lsm-threshold", type=float, default=0.5,
                    help="land: land-sea fraction >= this (default 0.5, as LAND_THRESHOLD "
                         "of climatereconstructionai/variables.py)")
    ap.add_argument("--mask", default=None,
                    help="filled mask file of the orography (copied for every new key, set to "
                         "0 where the field is NaN, e.g. over the sea); 2a writes these "
                         "masks itself, so this is optional")
    ap.add_argument("--base", required=True, help="data root ({base}/{key}/...)")
    ap.add_argument("--reg", default="ger")
    ap.add_argument("--year", default="2005", help="static year in the file names")
    ap.add_argument("--sfx", default="remapcon_land_thr0.5", help="processing suffix in the file names")
    ap.add_argument("--res", default="01deg")
    ap.add_argument("--tpi-radius-km", type=float, default=50.0)
    ap.add_argument("--coast-cap-km", type=float, default=500.0)
    ap.add_argument("--keys", default="dz,slope,aspect_sin,aspect_cos,tpi,coast_dist")
    ap.add_argument("--name-suffix", default="",
                    help="appended to every field, folder and file name, e.g. _full -> "
                         "{base}/dz_full/cerra_dm_dz_full_..., field dz_full (the keys of the "
                         "unmasked statics of the ger16/ger32 experiments)")
    a = ap.parse_args()

    with xr.open_dataset(a.orog) as ds:
        orog = ds[a.orog_var].load()
    lat_n, lon_n = spatial_names(orog)
    o2d = orog.isel(time=0, drop=True) if "time" in orog.dims else orog
    o2d = o2d.squeeze().transpose(lat_n, lon_n)
    lat, lon = o2d[lat_n].values, o2d[lon_n].values
    z = o2d.values.astype("f8")
    land = np.isfinite(z)
    if a.lsm:
        with xr.open_dataset(a.lsm) as lds:
            lsm = lds[a.lsm_var].load()
        lsm = (lsm.isel(time=0, drop=True) if "time" in lsm.dims else lsm).squeeze()
        lsm = lsm.transpose(lat_n, lon_n).values.astype("f8")
        if lsm.shape != z.shape:
            raise SystemExit(f"--lsm grid {lsm.shape} differs from the orography grid {z.shape}")
        sea = ~(np.nan_to_num(lsm, nan=0.0) >= a.lsm_threshold)
        land &= ~sea                           # every field is NaN over the sea
    else:
        sea = ~land
    zf = nearest_fill(z)                       # gradients need values on both sides of the coast

    # grid spacing in km (lat spacing constant, lon spacing shrinks with latitude)
    dlat = float(abs(lat[1] - lat[0]))
    dlon = float(abs(lon[1] - lon[0]))
    dy_km = np.deg2rad(dlat) * R_EARTH_KM
    dx_km = np.deg2rad(dlon) * R_EARTH_KM * np.cos(np.deg2rad(lat))[:, None]
    if lat[1] < lat[0]:
        dy_km = -dy_km                          # descending latitude axis

    feats = {}
    gy, gx = np.gradient(zf)                   # per index
    gy = gy / dy_km / 1000.0                   # m per m -> dimensionless
    gx = gx / dx_km / 1000.0
    feats["slope"] = np.degrees(np.arctan(np.hypot(gx, gy)))
    azimuth = np.arctan2(-gx, -gy)             # downslope direction, clockwise from north
    feats["aspect_sin"] = np.sin(azimuth)
    feats["aspect_cos"] = np.cos(azimuth)

    with xr.open_dataset(a.coarse) as cds:
        coarse = cds[a.coarse_var or a.orog_var].load()
    feats["dz"] = z - coarse_on_fine(coarse, lat, lon)

    # TPI window ~ (2 R) x (2 R) km: radius in cells per axis, from the absolute
    # spacings (dy_km is negative for a descending latitude axis); east-west from
    # the domain-mean spacing
    dx_mean = float(np.mean(dx_km))
    ry = max(1, int(round(a.tpi_radius_km / abs(dy_km))))
    rx = max(1, int(round(a.tpi_radius_km / dx_mean)))
    win = (2 * ry + 1, 2 * rx + 1)
    num = ndimage.uniform_filter(np.where(land, z, 0.0), win, mode="nearest")
    den = ndimage.uniform_filter(land.astype("f8"), win, mode="nearest")
    feats["tpi"] = z - num / np.maximum(den, 1e-6)

    if sea.any():
        # distance of every non-sea cell (non-zero input) to the nearest sea cell
        # (zero); the east-west spacing is the domain mean (edt takes one spacing
        # per axis), a few % off at the box edges in latitude
        dist = ndimage.distance_transform_edt(~sea, sampling=(abs(dy_km), dx_mean))
        feats["coast_dist"] = np.minimum(dist, a.coast_cap_km)
    else:
        feats["coast_dist"] = np.full_like(z, a.coast_cap_km)

    units = {"dz": "m", "slope": "degree", "aspect_sin": "1", "aspect_cos": "1",
             "tpi": "m", "coast_dist": "km"}
    for feat in a.keys.split(","):
        key = feat + a.name_suffix
        f = np.where(land, feats[feat], np.nan).astype("f4")
        da2d = xr.DataArray(f, dims=(lat_n, lon_n), coords={lat_n: o2d[lat_n], lon_n: o2d[lon_n]})
        da = da2d.broadcast_like(orog).transpose(*orog.dims).rename(key)
        da.attrs = {"long_name": key, "units": units[feat],
                    "source": f"terrain_features.py from {os.path.basename(a.orog)}"}
        out_dir = os.path.join(a.base, key)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"cerra_dm_{key}_{a.year}_{a.sfx}_{a.reg}_{a.res}.nc")
        da.to_dataset().to_netcdf(out)
        print(f"written: {out}  (land mean {np.nanmean(f):.3g} {units[feat]})")
        if a.mask:
            with xr.open_dataset(a.mask) as mf:
                mds = mf.load()
            mvar = [v for v in mds.data_vars][0]
            # 0 where the field is NaN (sea), as the masks 2a writes
            mds[mvar] = mds[mvar] * xr.DataArray(
                np.isfinite(f).astype(mds[mvar].dtype), dims=(lat_n, lon_n),
                coords={lat_n: mds[lat_n], lon_n: mds[lon_n]})
            mout = os.path.join(a.base, "mask", f"cerra_dm_{key}_{a.year}_{a.reg}_filled_mask_{a.res}.nc")
            os.makedirs(os.path.dirname(mout), exist_ok=True)
            mds.rename({mvar: key}).to_netcdf(mout)
            print(f"written: {mout}")


if __name__ == "__main__":
    main()
