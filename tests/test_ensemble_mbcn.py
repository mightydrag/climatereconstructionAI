import numpy as np
import pytest

from climatereconstructionai.quantile_mapping import ensemble_mbcn
from climatereconstructionai.quantile_mapping.ensemble import parse_vars


def test_pair_refs_single_glob():
    refs = ensemble_mbcn._pair_refs(["era5_dm_{key}_*.nc"], dict(parse_vars("2t,tp")))
    assert set(refs) == {"2t", "tp"}
    assert all(v == "era5_dm_{key}_*.nc" for v in refs.values())


def test_pair_refs_one_per_var():
    var_map = dict(parse_vars("q850:q,q700:q"))
    refs = ensemble_mbcn._pair_refs(["pat_q850.nc", "pat_q700.nc"], var_map)
    assert refs == {"q850": "pat_q850.nc", "q700": "pat_q700.nc"}


def test_pair_refs_mismatch():
    with pytest.raises(ValueError):
        ensemble_mbcn._pair_refs(["a", "b", "c"], dict(parse_vars("2t,tp")))


def test_stem():
    assert ensemble_mbcn._stem("/x/mbcn.nc") == "/x/mbcn"
    assert ensemble_mbcn._stem("/x/mbcn") == "/x/mbcn"


def _write_field(path, var, rng, n=730, lat=3, lon=4, offset=0.0, scale=1.0):
    import xarray as xr

    time = np.arange("1985-01-01", "1987-01-01", dtype="datetime64[D]")[:n]
    data = offset + scale * rng.gamma(2.0, 1.0, size=(n, lat, lon))
    da = xr.DataArray(data.astype("float32"), dims=("time", "lat", "lon"),
                      coords={"time": time, "lat": np.arange(lat),
                              "lon": np.arange(lon)}, name=var,
                      attrs={"units": "K" if var == "tas" else "mm d-1"})
    da.to_netcdf(path)


def test_fit_apply_roundtrip(tmp_path):
    pytest.importorskip("xsdba")
    xr = pytest.importorskip("xarray")  # noqa: F841

    rng = np.random.default_rng(42)
    ref_dir, mod_dir = tmp_path / "ref", tmp_path / "mod"
    ref_dir.mkdir(); mod_dir.mkdir()
    _write_field(ref_dir / "tas_ref.nc", "tas", rng)
    _write_field(ref_dir / "pr_ref.nc", "pr", rng)
    for m, off in (("r1i1p1f1", 3.0), ("r2i1p1f1", -2.0)):
        _write_field(mod_dir / "2t_day_model_{}_1985-1986.nc".format(m), "2t", rng,
                     offset=off)
        _write_field(mod_dir / "tp_day_model_{}_1985-1986.nc".format(m), "tp", rng,
                     offset=off, scale=2.0)

    stem = str(tmp_path / "mbcn" / "mbcn.nc")
    ensemble_mbcn.main([
        "fit", "--ref", str(ref_dir / "{var}_ref.nc"),
        "--mod", str(mod_dir / "{var}_day_model_*.nc"),
        "--vars", "2t:tas,tp:pr", "--period", "1985-1986", "--group", "none",
        "--n-quantiles", "20", "--time-floor", "D", "--out", stem])
    import json, os
    assert os.path.exists(stem)
    with open(stem[:-3] + ".json") as fh:
        meta = json.load(fh)
    assert meta["variables"] == ["2t", "tp"]
    assert set(meta["members"]) == {"r1i1p1f1", "r2i1p1f1"}

    out = tmp_path / "out"
    ensemble_mbcn.main([
        "apply", "--qdm", stem, "--mod", str(mod_dir / "{var}_day_model_*.nc"),
        "--vars", "2t,tp", "--window", "0", "--time-floor", "D",
        "--out-dir", str(out)])
    t2m_files = list((out / "t2m").glob("*_mbcn.nc"))
    tp_files = list((out / "tp").glob("*_mbcn.nc"))
    assert len(t2m_files) == 2 and len(tp_files) == 2
    import xarray as xr
    for f in tp_files:
        assert (xr.open_dataset(f)["tp"] >= 0).all()
