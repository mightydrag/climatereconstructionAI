"""Files read directly (e.g. the 2 deg ERA5 products of native runs) may store
their field under its own name (rzwc) instead of the channel name (vsw_era5):
the loader then takes the file's only gridded field."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climatereconstructionai import config as cfg


def _write(path, var, n=4, nan_cell=False):
    data = np.arange(n * 6, dtype="float32").reshape(n, 2, 3)
    if nan_cell:
        data[:, 0, 0] = np.nan                    # e.g. an all-sea 2 deg cell
    xr.Dataset({var: (("time", "lat", "lon"), data)},
               coords={"time": pd.date_range("2000-01-01", periods=n),
                       "lat": [50.0, 52.0], "lon": [4.0, 6.0, 8.0]}).to_netcdf(path)


def test_only_field_is_taken_under_the_channel_name(tmp_path, monkeypatch):
    from climatereconstructionai.utils.netcdfloader import nc_loadchecker
    monkeypatch.setattr(cfg, "dataset_name", None, raising=False)
    monkeypatch.setattr(cfg, "lazy_load", False, raising=False)
    monkeypatch.setattr(cfg, "input_months", None, raising=False)
    f = tmp_path / "era5_dm_rzwc_2000_remapcon_land_ger16_2deg.nc"
    _write(f, "rzwc", nan_cell=True)
    _, data, n, shape, _, _ = nc_loadchecker(str(f), "vsw_era5")
    assert n == 4 and tuple(shape) == (2, 3)
    assert np.isnan(data[:, 0, 0]).all()          # gaps stay NaN (mask 0 in 2a)
    assert np.isfinite(data[:, 1, :]).all()


def test_named_field_wins_and_ambiguous_files_still_fail(tmp_path, monkeypatch):
    from climatereconstructionai.utils.netcdfloader import nc_loadchecker
    monkeypatch.setattr(cfg, "dataset_name", None, raising=False)
    monkeypatch.setattr(cfg, "lazy_load", False, raising=False)
    monkeypatch.setattr(cfg, "input_months", None, raising=False)
    f = tmp_path / "two.nc"
    _write(f, "a")
    with xr.open_dataset(f) as ds:
        ds2 = ds.load()
    ds2["b"] = ds2["a"] + 1
    g = tmp_path / "two_fields.nc"
    ds2.to_netcdf(g)
    _, data, _, _, _, _ = nc_loadchecker(str(g), "b")
    assert float(data[0, 0, 0]) == 1.0
    with pytest.raises(Exception):
        nc_loadchecker(str(g), "c")               # two fields: no guessing
