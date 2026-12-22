"""Per-year (and per-year-and-season) pooled statistics of 4a_analysis_script.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"


def _load():
    spec = importlib.util.spec_from_file_location("analysis4a", ROOT / "4a_analysis_script.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stats(nn, ref, season):
    """The pass-1 sums of one year: pooled se/sse/cnt and the seasonal sums."""
    err = nn - ref
    s = xr.DataArray(season, dims="time", name="season")

    def seas(da):
        return da.groupby(s).sum().sum(["lat", "lon"])

    return xr.Dataset({
        "se": err.sum(), "sse": (err ** 2).sum(), "cnt": err.count(),
        "seas_se": seas(err), "seas_sse": seas(err ** 2), "seas_sae": seas(np.abs(err)),
        "seas_sr": seas(ref), "seas_ssr": seas(ref ** 2), "seas_sn": seas(nn),
        "seas_ssn": seas(nn ** 2), "seas_cnr": seas(nn * ref),
        "seas_cnt": seas(err.notnull()),
    })


@pytest.fixture
def year_data():
    rng = np.random.default_rng(0)
    t = np.arange("2021-01-01", "2022-01-01", dtype="datetime64[D]")
    month = t.astype("datetime64[M]").astype(int) % 12 + 1
    season = np.select([(month == 12) | (month <= 2), month <= 5, month <= 8], [0, 1, 2], 3)
    ref = xr.DataArray(rng.standard_normal((t.size, 4, 5)), dims=("time", "lat", "lon"))
    nn = ref + 0.3 * rng.standard_normal(ref.shape)
    nn[season == 1] += 1.5                           # a spring-only bias
    return nn, ref, season


def test_yearly_rows_match_direct_statistics(year_data):
    m = _load()
    nn, ref, season = year_data
    rows = m.yearly_rows(2021, _stats(nn, ref, season), True)
    assert [r["season"] for r in rows] == ["all", "DJF", "MAM", "JJA", "SON"]
    err = (nn - ref).values
    allrow = rows[0]
    assert allrow["n"] == err.size
    assert allrow["bias"] == pytest.approx(err.mean())
    assert allrow["rmse"] == pytest.approx(np.sqrt((err ** 2).mean()))
    assert allrow["ubrmse"] == pytest.approx(err.std())
    mam = next(r for r in rows if r["season"] == "MAM")
    e = err[season == 1]
    assert mam["bias"] == pytest.approx(e.mean()) and mam["bias"] > 1.4
    assert mam["rmse"] == pytest.approx(np.sqrt((e ** 2).mean()))
    assert abs(next(r for r in rows if r["season"] == "SON")["bias"]) < 0.1


def test_yearly_rows_without_seasonal_sums(year_data):
    m = _load()
    nn, ref, season = year_data
    rows = m.yearly_rows(2021, _stats(nn, ref, season), False)
    assert len(rows) == 1 and rows[0]["season"] == "all"
    err = (nn - ref).values
    assert rows[0]["rmse"] == pytest.approx(np.sqrt((err ** 2).mean()))
    assert "mae" not in rows[0]


def test_yearly_table_lines(year_data):
    m = _load()
    nn, ref, season = year_data
    st = _stats(nn, ref, season)
    rows = m.yearly_rows(2021, st, True) + m.yearly_rows(2022, st, True)
    lines = m.yearly_table_lines(rows)
    assert "ubRMSE" in lines[0] and "var_r" in lines[0]
    assert len(lines) == 1 + len(rows)
    # year rows first, then grouped by season
    assert [ln.split()[:2] for ln in lines[1:5]] == [
        ["2021", "all"], ["2022", "all"], ["2021", "DJF"], ["2022", "DJF"]]
    short = m.yearly_table_lines(m.yearly_rows(2021, st, False))
    assert "MAE" not in short[0] and "RMSE" in short[0]
