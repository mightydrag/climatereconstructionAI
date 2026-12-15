"""Reference files for get_xr_dss may store their field under its own name
(rzwc) instead of the channel name (vsw): like nc_loadchecker, the file's
only gridded field is then taken under the channel name."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climatereconstructionai import config as cfg


def _write(path, var, n=4):
    data = np.arange(n * 6, dtype="float32").reshape(n, 2, 3)
    xr.Dataset({var: (("time", "lat", "lon"), data)},
               coords={"time": pd.date_range("2000-01-01", periods=n),
                       "lat": [50.0, 52.0], "lon": [4.0, 6.0, 8.0]}).to_netcdf(path)


def _setup_cfg(monkeypatch):
    monkeypatch.setattr(cfg, "depth", None, raising=False)
    monkeypatch.setattr(cfg, "out_channels", 1, raising=False)
    monkeypatch.setattr(cfg, "input_months", None, raising=False)


def test_only_field_is_taken_under_the_channel_name(tmp_path, monkeypatch):
    from climatereconstructionai.utils.evaluation import get_xr_dss
    _setup_cfg(monkeypatch)
    f = tmp_path / "cerra_dm_rzwc_2020_ger16_filled_mask_01deg.nc"
    _write(f, "rzwc")
    xr_dss = get_xr_dss([str(f)], ["vsw"])
    ds, ds1, dims, coords = xr_dss[0]
    assert "vsw" in ds.data_vars
    assert dims == ("time", "lat", "lon")
    assert np.isfinite(ds["vsw"].values).all()
    assert set(ds1.coords) == {"lat", "lon"}


def test_named_field_wins_and_ambiguous_files_still_fail(tmp_path, monkeypatch):
    from climatereconstructionai.utils.evaluation import get_xr_dss
    _setup_cfg(monkeypatch)
    f = tmp_path / "named.nc"
    _write(f, "vsw")
    xr_dss = get_xr_dss([str(f)], ["vsw"])
    assert "vsw" in xr_dss[0][0].data_vars

    g = tmp_path / "two_fields.nc"
    _write(g, "a")
    with xr.open_dataset(g) as ds:
        ds2 = ds.load()
    ds2["b"] = ds2["a"] + 1
    ds2.to_netcdf(g)
    with pytest.raises(KeyError):
        get_xr_dss([str(g)], ["vsw"])          # two fields: no guessing
