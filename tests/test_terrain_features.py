"""terrain_features.py: with --lsm, every terrain field is NaN over the sea
(land-sea fraction < 0.5), even when the orography is valid everywhere; the
orography file itself is not touched."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("dz", "slope", "aspect_sin", "aspect_cos", "tpi", "coast_dist")


def _da(name, vals, lat, lon, n=3):
    t = pd.date_range("2005-01-01", periods=n)
    return xr.Dataset({name: (("time", "lat", "lon"), np.repeat(vals[None], n, axis=0))},
                      coords={"time": t, "lat": lat, "lon": lon})


def test_sea_is_nan_with_lsm(tmp_path):
    lat = np.round(np.arange(50.05, 52.0, 0.1), 2)          # 20 x 20 cells
    lon = np.round(np.arange(5.05, 7.0, 0.1), 2)
    yy, xx = np.meshgrid(np.arange(lat.size), np.arange(lon.size), indexing="ij")
    orog = (50.0 + 10.0 * yy + 5.0 * xx).astype("f4")       # valid everywhere
    lsm = np.ones_like(orog)
    lsm[:, :6] = 0.0                                         # western strip: sea
    lsm[:, 6] = 0.4                                          # mostly sea -> sea
    sea = lsm < 0.5
    _da("orog", orog, lat, lon).to_netcdf(tmp_path / "orog.nc")
    _da("lsm", lsm, lat, lon).to_netcdf(tmp_path / "lsm.nc")
    _da("orog", np.full((2, 2), 100.0, "f4"), [50.5, 51.5], [5.5, 6.5]).to_netcdf(
        tmp_path / "coarse.nc")
    _da("orog", np.ones_like(orog), lat, lon).to_netcdf(tmp_path / "mask.nc")
    subprocess.run([sys.executable, os.path.join(ROOT, "notebooks", "terrain_features.py"),
                    "--orog", str(tmp_path / "orog.nc"), "--coarse", str(tmp_path / "coarse.nc"),
                    "--lsm", str(tmp_path / "lsm.nc"), "--mask", str(tmp_path / "mask.nc"),
                    "--base", str(tmp_path), "--reg", "ger16", "--year", "2005",
                    "--sfx", "remapcon_d01", "--tpi-radius-km", "20"],
                   check=True, capture_output=True)
    for k in KEYS:
        with xr.open_dataset(tmp_path / k / f"cerra_dm_{k}_2005_remapcon_d01_ger16_01deg.nc") as ds:
            v = ds[k].values
        assert np.isnan(v[:, sea]).all(), k
        assert np.isfinite(v[:, ~sea]).all(), k
        with xr.open_dataset(tmp_path / "mask" / f"cerra_dm_{k}_2005_ger16_filled_mask_01deg.nc") as m:
            mv = m[k].values
        assert (mv[:, sea] == 0).all() and (mv[:, ~sea] == 1).all(), k
    with xr.open_dataset(tmp_path / "orog.nc") as ds:                  # unchanged
        assert np.isfinite(ds["orog"].values).all()


def test_without_lsm_sea_follows_the_orography(tmp_path):
    lat = np.round(np.arange(50.05, 51.0, 0.1), 2)
    lon = np.round(np.arange(5.05, 6.0, 0.1), 2)
    orog = np.full((lat.size, lon.size), 100.0, "f4")
    orog[:, :3] = np.nan                                     # land-only product
    _da("orog", orog, lat, lon).to_netcdf(tmp_path / "orog.nc")
    _da("orog", np.full((2, 2), 100.0, "f4"), [50.25, 50.75], [5.25, 5.75]).to_netcdf(
        tmp_path / "coarse.nc")
    subprocess.run([sys.executable, os.path.join(ROOT, "notebooks", "terrain_features.py"),
                    "--orog", str(tmp_path / "orog.nc"), "--coarse", str(tmp_path / "coarse.nc"),
                    "--base", str(tmp_path), "--reg", "ger", "--keys", "dz,slope"],
                   check=True, capture_output=True)
    with xr.open_dataset(tmp_path / "dz" / "cerra_dm_dz_2005_remapcon_land_thr0.5_ger_01deg.nc") as ds:
        v = ds["dz"].values
    assert np.isnan(v[:, :, :3]).all() and np.isfinite(v[:, :, 3:]).all()
