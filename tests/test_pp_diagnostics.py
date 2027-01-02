"""Tests of climatereconstructionai/pp_diagnostics.py (PP assumption checks)."""
import csv
import os

import numpy as np
import pytest

from climatereconstructionai.pp_diagnostics import (
    category_summary,
    diagnose_pair,
    diagnose_variable,
    ks_2samp,
    main,
    mean_bias,
    range_coverage,
    range_coverage_per_cell,
    relative_mean_bias,
    variance_ratio,
)
from climatereconstructionai import variables as vartab
from climatereconstructionai.quantile_mapping import QuantileDeltaMapping


# --------------------------------------------------- variable categorization ---
def test_variable_category_surface():
    assert vartab.variable_category("t2m") == ("surface", None)
    assert vartab.variable_category("tp") == ("surface", None)
    assert vartab.variable_category("mslp") == ("surface", None)
    assert vartab.variable_category("u") == ("surface", None)


def test_variable_category_upper_air():
    assert vartab.variable_category("t850") == ("upper_air", 850)
    assert vartab.variable_category("rh700") == ("upper_air", 700)
    assert vartab.variable_category("u500") == ("upper_air", 500)
    assert vartab.variable_category("q850") == ("upper_air", 850)
    assert vartab.variable_category("z500") == ("upper_air", 500)


def test_variable_category_derived_inherits_base():
    assert vartab.variable_category("t2m_10dmean") == ("surface", None)
    assert vartab.variable_category("rh850_lead1") == ("upper_air", 850)
    assert vartab.variable_category("u850_lead1") == ("upper_air", 850)


def test_variable_category_static_and_unknown():
    assert vartab.variable_category("orography") == ("other", None)
    assert vartab.variable_category("nonexistent_var") == ("other", None)


# --------------------------------------------------- category summary ---
def _rows_for_category_test():
    rows = []
    for var, rel_bias, var_ratio, ks_p in (
        ("t2m", 0.30, 1.5, 0.001),
        ("tp", 0.50, 2.0, 0.0001),
        ("t850", 0.05, 1.05, 0.5),
        ("rh700", 0.08, 1.10, 0.3),
        ("u500", 0.02, 0.98, 0.8),
    ):
        rows.append(dict(var=var, member="r1", dataset="raw", n=100,
                         bias=0.1, rel_bias=rel_bias, var_ratio=var_ratio,
                         ks_d=0.2, ks_p=ks_p, coverage=0.9))
    return rows


def test_category_summary_groups_surface_and_upper_air():
    summary = category_summary(_rows_for_category_test())
    assert "surface" in summary
    assert "upper_air_850hPa" in summary
    assert "upper_air_700hPa" in summary
    assert "upper_air_500hPa" in summary
    assert summary["surface"]["raw"]["n_vars"] == 2
    assert summary["upper_air_850hPa"]["raw"]["n_vars"] == 1


def test_category_summary_upper_air_closer_to_ideal():
    """Upper-air rows with smaller biases must score closer to ideal."""
    summary = category_summary(_rows_for_category_test())
    s = summary["surface"]["raw"]
    u850 = summary["upper_air_850hPa"]["raw"]
    assert abs(u850["rel_bias"]) < abs(s["rel_bias"])
    assert abs(u850["var_ratio"] - 1.0) < abs(s["var_ratio"] - 1.0)
    assert u850["ks_p"] > s["ks_p"]


def test_category_summary_empty_rows():
    assert category_summary([]) == {}


def _synthetic(n_time=3000, n_lat=3, n_lon=4, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n_time, n_lat, n_lon)
    ref = rng.gamma(2.0, 2.0, shape)          # positive, skewed (like precipitation)
    raw = ref * 1.3 + 0.4                      # biased and inflated raw model field
    return ref, raw


def test_identical_fields_are_ideal():
    ref, _ = _synthetic()
    stats = diagnose_pair(ref, ref.copy())
    assert stats["bias"] == pytest.approx(0.0, abs=1e-12)
    assert stats["rel_bias"] == pytest.approx(0.0, abs=1e-12)
    assert stats["var_ratio"] == pytest.approx(1.0)
    assert stats["ks_p"] > 0.05
    assert stats["coverage"] == pytest.approx(1.0)


def test_biased_field_is_detected():
    ref, raw = _synthetic()
    stats = diagnose_pair(ref, raw)
    assert stats["bias"] > 0.5
    assert stats["rel_bias"] > 0.2
    assert stats["var_ratio"] > 1.2          # var(1.3x + 0.4) / var(x) = 1.69
    assert stats["ks_p"] < 1e-10              # clearly different distributions
    assert stats["coverage"] < 1.0            # shifted values fall outside [min, max]


def test_scaled_field_variance_ratio():
    ref, _ = _synthetic()
    x = ref * 2.0
    assert variance_ratio(ref, x) == pytest.approx(4.0)
    assert mean_bias(ref, x) == pytest.approx(np.mean(ref))


def test_relative_mean_bias_undefined_for_zero_mean():
    rng = np.random.default_rng(1)
    a = rng.normal(0.0, 1.0, (500, 2, 2))
    ref = a - a.mean()                         # u/v wind: exactly zero mean
    assert np.isnan(relative_mean_bias(ref, ref + 0.5))
    assert mean_bias(ref, ref + 0.5) == pytest.approx(0.5, abs=1e-12)


def test_ks_subsampling_is_reproducible_and_bounded():
    ref, raw = _synthetic(n_time=2000)
    d1, p1 = ks_2samp(ref, raw, max_points=1000, seed=42)
    d2, p2 = ks_2samp(ref, raw, max_points=1000, seed=42)
    assert (d1, p1) == (d2, p2)
    assert 0.0 <= d1 <= 1.0 and 0.0 <= p1 <= 1.0
    assert p1 < 1e-6                          # biased field still detected


def test_nan_handling():
    ref, raw = _synthetic()
    raw = raw.copy()
    raw[::11, 0, 0] = np.nan
    ref_nan = ref.copy()
    ref_nan[::7, 1, 1] = np.nan
    stats = diagnose_pair(ref_nan, raw)
    expected_n = int(np.isfinite(ref_nan).sum() - (np.isfinite(ref_nan) & ~np.isfinite(raw)).sum())
    assert stats["n"] == expected_n
    assert np.isfinite(stats["bias"])
    assert 0.0 <= stats["coverage"] <= 1.0


def test_range_coverage():
    ref, raw = _synthetic()
    assert range_coverage(ref, ref) == 1.0
    outside = np.full_like(ref, np.nanmax(ref) * 2.0)
    assert range_coverage(ref, outside) == 0.0
    half = ref.copy()
    half[::2] = np.nanmax(ref) * 2.0
    assert range_coverage(ref, half) == pytest.approx(0.5)


def test_range_coverage_per_cell():
    ref, raw = _synthetic(n_lat=2, n_lon=2)
    cov = range_coverage_per_cell(ref, raw)
    assert cov.shape == (2, 2)
    assert np.all((cov >= 0.0) & (cov <= 1.0))
    # a cell where every value is outside the reference range
    out = ref.copy()
    out[:, 0, 0] = np.nanmax(ref) * 3.0
    cov2 = range_coverage_per_cell(ref, out)
    assert cov2[0, 0] == 0.0
    assert np.all(cov2[1:, :] > 0.0)


def test_qdm_correction_improves_the_metrics():
    """The point of the diagnostic: corrected fields score closer to ideal."""
    ref, raw = _synthetic()
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, raw)                  # EQM
    corrected = qdm.apply("pr", raw)
    s_raw = diagnose_pair(ref, raw)
    s_cor = diagnose_pair(ref, corrected)
    assert abs(s_cor["bias"]) < abs(s_raw["bias"])
    assert abs(s_cor["var_ratio"] - 1.0) < abs(s_raw["var_ratio"] - 1.0)
    assert s_cor["ks_p"] > s_raw["ks_p"]
    assert s_cor["coverage"] >= s_raw["coverage"]


def test_diagnose_variable_rows():
    ref, raw = _synthetic()
    rows = diagnose_variable(
        "tp", ref,
        {"r1i1p1f1": raw, "r2i1p1f1": raw * 1.01},
        {"r1i1p1f1": ref, "r2i1p1f1": ref},   # perfectly corrected
    )
    assert len(rows) == 4
    assert {(r["member"], r["dataset"]) for r in rows} == {
        ("r1i1p1f1", "raw"), ("r1i1p1f1", "qdm"),
        ("r2i1p1f1", "raw"), ("r2i1p1f1", "qdm"),
    }
    qdm_rows = [r for r in rows if r["dataset"] == "qdm"]
    assert all(r["coverage"] == pytest.approx(1.0) for r in qdm_rows)


# ------------------------------------------------------------- CLI (NetCDF) ---
def _write_daily_nc(path, var, values, start="2000-01-01"):
    import xarray as xr

    time = np.arange(np.datetime64(start),
                     np.datetime64(start) + np.timedelta64(values.shape[0], "D"))
    da = xr.DataArray(values, dims=("time", "lat", "lon"),
                      coords={"time": time,
                              "lat": np.arange(values.shape[1]) * 2.0,
                              "lon": np.arange(values.shape[2]) * 2.0},
                      name=var)
    da.to_netcdf(path)


def test_cli_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    n_time, shape = 800, (800, 2, 3)
    ref = rng.gamma(2.0, 2.0, shape)
    raw1 = ref * 1.2 + 0.3
    raw2 = ref * 1.1 + 0.2
    root = tmp_path / "data"
    ref_dir = root / "ref" / "tp"
    mod_dir = root / "mod" / "tp"
    qdm_dir = root / "qdm" / "tp"
    for d in (ref_dir, mod_dir, qdm_dir):
        os.makedirs(d)
    _write_daily_nc(str(ref_dir / "era5_dm_pr_2000-2001_ger_2deg.nc"), "pr", ref)
    _write_daily_nc(str(mod_dir / "tp_day_MPI_historical_r1i1p1f1_2000-2001.nc"), "pr", raw1)
    _write_daily_nc(str(mod_dir / "tp_day_MPI_historical_r2i1p1f1_2000-2001.nc"), "pr", raw2)
    _write_daily_nc(str(qdm_dir / "tp_day_MPI_historical_r1i1p1f1_2000-2001_qdm.nc"), "pr", ref)
    _write_daily_nc(str(qdm_dir / "tp_day_MPI_historical_r2i1p1f1_2000-2001_qdm.nc"), "pr", ref)

    out_csv = tmp_path / "diag.csv"
    maps_nc = tmp_path / "maps.nc"
    rc = main([
        "--ref", str(root / "ref" / "{key}" / "era5_dm_pr_*.nc"),
        "--mod", str(root / "mod" / "{key}" / "tp_day_MPI_historical_*.nc"),
        "--qdm-mod", str(root / "qdm" / "{key}" / "tp_day_MPI_historical_*_qdm.nc"),
        "--vars", "pr:pr", "--keys", "pr=tp",
        "--period", "2000-2001",
        "--ks-max-points", "5000",
        "--out", str(out_csv), "--maps-out", str(maps_nc),
    ])
    assert rc == 0
    with open(out_csv) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4                      # 2 members x raw/qdm
    assert {r["member"] for r in rows} == {"r1i1p1f1", "r2i1p1f1"}
    for r in rows:
        if r["dataset"] == "qdm":
            assert float(r["coverage"]) == pytest.approx(1.0)
            assert float(r["rel_bias"]) == pytest.approx(0.0, abs=1e-9)
        else:
            assert float(r["rel_bias"]) > 0.1
            assert float(r["ks_p"]) < 0.05

    import xarray as xr
    ds = xr.open_dataset(maps_nc)
    assert set(ds.data_vars) == {"cov_pr_raw", "cov_pr_qdm"}
    assert ds["cov_pr_qdm"].shape == (2, 2, 3)   # member, lat, lon
    assert float(ds["cov_pr_qdm"].min()) == pytest.approx(1.0)


# -------------------------------------------- auto path resolution (wrapper) ---
def test_resolve_variable_surface_cerra_trained():
    from climatereconstructionai.pp_diagnostics_auto import resolve_variable
    r = resolve_variable("t2m", "/era5", "/mpi", "/qdm", "ger", "MPI-ESM1-2-LR")
    assert r is not None
    assert r["ref_var"] == "2t"
    assert r["mod_var"] == "2t"
    assert "/era5/2t/era5_dm_2t_" in r["ref_pat"]
    assert "/mpi/t2m/t2m_day_MPI-ESM1-2-LR_historical_*.nc" in r["mod_pat"]
    assert "/qdm/t2m/t2m_day_MPI-ESM1-2-LR_historical_*_qdm.nc" in r["qdm_pat"]


def test_resolve_variable_upper_air_cerra_trained():
    from climatereconstructionai.pp_diagnostics_auto import resolve_variable
    r = resolve_variable("t850", "/era5", "/mpi", "/qdm", "ger", "MPI-ESM1-2-LR")
    assert r is not None
    assert r["ref_var"] == "t"           # ERA5 name, not CERRA short name
    assert r["mod_var"] == "t850"        # CERRA short name in MPI files
    assert "/era5/t/era5_dm_t_lev85000_" in r["ref_pat"]
    assert "/mpi/t850/t850_day_" in r["mod_pat"]


def test_resolve_variable_era5_trained():
    from climatereconstructionai.pp_diagnostics_auto import resolve_variable
    r = resolve_variable("q850", "/era5", "/mpi", "/qdm", "ger", "MPI-ESM1-2-LR")
    assert r is not None
    assert r["ref_var"] == "q"
    assert r["mod_var"] == "q850"
    assert "/era5/q/era5_dm_q_lev85000_" in r["ref_pat"]


def test_resolve_variable_unknown_key():
    from climatereconstructionai.pp_diagnostics_auto import resolve_variable
    assert resolve_variable("nonexistent", "/e", "/m", "/q", "ger", "M") is None


def test_resolve_variable_no_mpi_source():
    from climatereconstructionai.pp_diagnostics_auto import resolve_variable
    # orography is static, no MPI source
    assert resolve_variable("orography", "/e", "/m", "/q", "ger", "M") is None


def test_resolve_all_filters_unresolvable():
    from climatereconstructionai.pp_diagnostics_auto import resolve_all
    result = resolve_all(["t2m", "nonexistent", "orography", "t850"],
                         "/e", "/m", "/q", "ger", "M")
    assert set(result) == {"t2m", "t850"}
