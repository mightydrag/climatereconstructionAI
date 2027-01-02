"""--fgc-baseline of 4a_analysis_script.py: finding and loading the files."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"
YEARS = (2020, 2021)


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("analysis4a", ROOT / "4a_analysis_script.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def _files(root, var="dewpoint", reg="ger16"):
    ref = root / "cerra_data" / var
    return {y: (root / "nn.nc", ref / f"cerra_dm_{var}_{y}_remapcon_d01_{reg}_01deg.nc")
            for y in YEARS}


def _era5(root, sub="2d", stem="era5_dm_2d", reg="ger16", years=YEARS):
    return {y: _touch(root / "era5_data" / sub / f"{stem}_{y}_remapcon_{reg}_2deg.nc")
            for y in years}


def _cerra(root, var="dewpoint", reg="ger16"):
    return {y: _touch(root / "cerra_data" / var / f"cerra_dm_{var}_{y}_remapcon_d01_{reg}_2deg.nc")
            for y in YEARS}


def test_era5_is_found_next_to_cerra(m, tmp_path):
    want = _era5(tmp_path)
    _cerra(tmp_path)
    assert m.find_fgc_baseline("era5", "dewpoint", _files(tmp_path), "ger16") == ("ERA5", want)


@pytest.mark.parametrize("var, sub, stem", [
    ("t2max", "t2max", "era5_day_t2max"),
    ("tp", "tp", "era5_day_tp"),
    ("tp_startday", "tp", "era5_day_tp"),       # relabelled CERRA tp
    ("tp_startday", "pr", "era5_dm_pr"),        # raw source name
])
def test_era5_names_per_variable(m, tmp_path, var, sub, stem):
    want = _era5(tmp_path, sub, stem)
    assert m.find_fgc_baseline("era5", var, _files(tmp_path, var), "ger16") == ("ERA5", want)


def test_fallback_is_labelled_by_what_is_used(m, tmp_path):
    files = _files(tmp_path)
    assert m.find_fgc_baseline("era5", "dewpoint", files, "ger16") == ("climatology", {})
    want = _cerra(tmp_path)
    label, got = m.find_fgc_baseline("era5", "dewpoint", files, "ger16")
    assert got == want and "CERRA" in label
    # one ERA5 year missing: no mix of baselines over the years
    _era5(tmp_path, years=YEARS[:1])
    label, got = m.find_fgc_baseline("era5", "dewpoint", files, "ger16")
    assert got == want and "CERRA" in label


def test_coarse_and_climatology_ignore_era5(m, tmp_path):
    _era5(tmp_path)
    want = _cerra(tmp_path)
    files = _files(tmp_path)
    assert m.find_fgc_baseline("coarse", "dewpoint", files, "ger16")[1] == want
    assert m.find_fgc_baseline("climatology", "dewpoint", files, "ger16") == ("climatology", {})
    # the run's own input template comes first
    own = {y: _touch(tmp_path / "own" / f"dewpoint_{y}.nc") for y in YEARS}
    assert m.find_fgc_baseline("coarse", "dewpoint", files, "ger16",
                               run_template=str(tmp_path / "own/{var}_{year}.nc"))[1] == own


def test_explicit_template(m, tmp_path):
    files = _files(tmp_path)
    own = {y: _touch(tmp_path / "x" / f"dewpoint_{y}_ger16.nc") for y in YEARS}
    tpl = str(tmp_path / "x" / "{var}_{year}_{reg}.nc")
    assert m.find_fgc_baseline(tpl, "dewpoint", files, "ger16")[1] == own
    assert m.find_fgc_baseline("x/{var}_{year}_*.nc", "dewpoint", files, "ger16",
                               base=tmp_path)[1] == own
    with pytest.raises(FileNotFoundError):
        m.find_fgc_baseline(str(tmp_path / "no_{year}.nc"), "dewpoint", files, "ger16")
    with pytest.raises(ValueError):
        m.find_fgc_baseline("era-5", "dewpoint", files, "ger16")
    with pytest.raises(ValueError):
        m.find_fgc_baseline(str(own[2020]), "dewpoint", files, "ger16")


def test_region_from_name(m):
    assert m.region_from_name("cerra_dm_t2m_2020_remapcon_ger16_01deg.nc") == "ger16"
    assert m.region_from_name("cerra_dm_t2m_2020_remapcon_land_thr0.5_ger_01deg.nc") == "ger"
    assert m.region_from_name("vpd.nc") == "ger"


def test_coarse_interp_defaults_to_nearest(m, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["4a_analysis_script.py"])
    assert m.parse_args().coarse_interp == "nearest"


def test_load_coarse_interpolates_and_finds_the_variable(m, tmp_path):
    t = np.arange("2020-01-01", "2020-01-04", dtype="datetime64[D]")
    lat, lon = 47.05 + 0.1 * np.arange(60), 5.05 + 0.1 * np.arange(60)
    plane = lon[None, :] + 2 * lat[:, None]
    ref = xr.DataArray(np.repeat(plane[None], 3, 0), dims=("time", "lat", "lon"),
                       coords={"time": t, "lat": lat, "lon": lon})
    ref[:, 0, 0] = np.nan
    clat, clon = np.arange(46.0, 56, 2), np.arange(4.0, 14, 2)
    c = np.repeat((clon[None, :] + 2 * clat[:, None])[None], 3, 0)
    path = tmp_path / "era5.nc"
    xr.Dataset({"d2m": (("time", "latitude", "longitude"), c),
                "time_bnds": (("time", "bnds"), np.zeros((3, 2)))},
               coords={"time": t + np.timedelta64(12, "h"), "latitude": clat,
                       "longitude": clon}).to_netcdf(path)
    linear = m.load_coarse(str(path), ref, {"time": 1}, "dewpoint", interp="linear")
    np.testing.assert_allclose(linear.values, ref.values, atol=1e-9)   # linear is exact here
    assert np.isnan(linear.values[:, 0, 0]).all()
    near = m.load_coarse(str(path), ref, {"time": 1}, "dewpoint", interp="nearest")
    assert np.nanmax(np.abs(near.values - ref.values)) > 1
    default = m.load_coarse(str(path), ref, {"time": 1}, "dewpoint")
    np.testing.assert_allclose(default.values, near.values)
