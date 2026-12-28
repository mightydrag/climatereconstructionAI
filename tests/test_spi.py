"""4e_spi.py: distributions against scipy, monthly totals, and the three uses."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
stats = pytest.importorskip("scipy.stats")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("spi4e", ROOT / "input/slurm-scripts/4e_spi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gamma_fit_as_scipy(m):
    x = np.random.default_rng(0).gamma(3, 60, (30, 12))
    k, th = m.fit_gamma(x)
    for i in range(12):
        a, _, s = stats.gamma.fit(x[:, i], floc=0)
        assert np.allclose((k[i], th[i]), (a, s), rtol=1e-3)
    assert np.allclose(m.ll_gamma(x, (k, th)), stats.gamma.logpdf(x, k, scale=th).sum(0))


def test_exponweib_fit(m):
    x = stats.exponweib.rvs(2.5, 1.2, scale=80, size=(4000, 3), random_state=1)
    par = m.fit_exponweib(x)
    ll = m.ll_exponweib(x, par)
    assert np.allclose(ll, stats.exponweib.logpdf(x, par[0], par[1], scale=par[2]).sum(0))
    assert np.allclose(m.cdf_exponweib(x, par), stats.exponweib.cdf(x, par[0], par[1], scale=par[2]))
    # at least as good as the true parameters, and the same curve
    assert (ll >= stats.exponweib.logpdf(x, 2.5, 1.2, scale=80).sum(0) - 1e-6).all()
    q = np.array([[20.0], [80.0], [200.0]])
    assert np.abs(m.cdf_exponweib(q, par) - stats.exponweib.cdf(q, 2.5, 1.2, scale=80)).max() < 0.02


def test_accumulate(m):
    x = np.arange(1.0, 13)[:, None] * np.ones((1, 2))
    x[5, 1] = np.nan
    a = m.accumulate(x, 3)
    assert np.isnan(a[:2]).all() and a[2, 0] == 6 and a[11, 0] == 33
    assert np.isnan(a[5:8, 1]).all() and np.isfinite(a[8:, 1]).all()


@pytest.mark.parametrize("dist", ["gamma", "exponweib"])
def test_spi_is_standard_normal_and_handles_zeros(m, dist):
    rng = np.random.default_rng(2)
    tot = rng.gamma(2, 30, (30 * 12, 200)) * (rng.random((360, 200)) > 0.1)
    f = m.Spi(tot, dist, min_values=15)
    spi = f(tot)
    assert abs(m.share(spi, -np.inf, -1) - 15.9) < 1.5
    wet, dry = tot >= m.DRY_MM, tot < m.DRY_MM
    assert np.isfinite(spi).all() and (np.where(dry, spi, -9).max(0) < 0).all()
    assert (np.where(wet, spi, 9).min(0) > np.where(dry, spi, -9).min(0)).all()
    assert np.isfinite(f(np.full((12, 200), 1e5))).all()       # far outside: cut, not inf


def _daily(path, year, rain, lat, lon, name="tp_startday"):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    t = t[~((t.month == 2) & (t.day == 29))]
    xr.Dataset({name: (("time", "lat", "lon"), rain.astype("float32"), {"units": "mm"})},
               coords=dict(time=t, lat=lat, lon=lon)).to_netcdf(path)


@pytest.fixture
def run(m, tmp_path, monkeypatch):
    H, W = 4, 5
    lat, lon = 50 + 0.1 * np.arange(H), 8 + 0.1 * np.arange(W)
    monkeypatch.setattr(m, "REPO", tmp_path)
    for d in ("notebooks", "climatereconstructionai"):
        (tmp_path / d).symlink_to(ROOT / d)
    base = tmp_path / "evaluations/tp_startday/cerra-x"
    f = "cerra_dm_tp_startday_ger32_{}_crai_sample.nc"

    def rain(seed, year, factor=1.0):
        r = np.random.default_rng([seed, year])
        month = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        wet = r.gamma(3, 1 / 3, 12)[month][:, None, None]
        return factor * wet * r.gamma(0.4, 5, (365, H, W))
    for y in range(1985, 2026):
        _daily(tmp_path / f"ref/r_{y}.nc", y, rain(1, y), lat, lon)
    for y in range(2020, 2026):
        _daily(base / "data" / f.format(y), y, rain(1, y, 0.7), lat, lon)     # CERRA, 30 % too dry
    for k in (1, 2):
        for y in range(1985, 2015):
            _daily(base / f"mpi-historical/r{k}i1p1f1/data" / f.format(y), y,
                   rain(10 + k, y, 0.5), lat, lon)
        for y in range(2071, 2101):
            _daily(base / f"mpi-ssp370/r{k}i1p1f1/data" / f.format(y), y,
                   rain(20 + k, y, 0.4), lat, lon)
    mask = np.ones((H, W))
    mask[0, 0] = 0
    xr.Dataset({"m": (("lat", "lon"), mask)}, coords=dict(lat=lat, lon=lon)).to_netcdf(tmp_path / "mask.nc")
    conf = tmp_path / "eval-cnn-cerra-x.txt"
    conf.write_text("--run-name cerra-x\n--config-name tp_startday\n"
                    "--data-types q850_era5,tp_startday\n--n-target-data 1\n--region ger32\n"
                    f"--n-highres-inputs 0\n--target-file-template {tmp_path}/ref/r_{{year}}.nc\n"
                    f"--steady-mask-file {tmp_path}/mask.nc\n")

    def go(sub, *args):
        m.main([str(conf), "--scales", "1,3", *args])
        out = next(base.glob(sub))
        t = pd.read_csv(next(out.glob("*_spi.csv")), keep_default_na=False)
        assert len(list(out.glob("*_spi*"))) == 5
        return out, lambda what, field, s=3, d="gamma": float(t[
            (t.measure == what) & t.field.str.contains(field, regex=False) & (t.scale == s)
            & (t.dist == d) & (t.member == "")].value.iloc[0])
    return go


def test_era5_run(run):
    out, v = run("analysis_spi")
    for d in ("gamma", "exponweib"):
        assert v("correlation", "network", d=d) > 0.95      # same weather, only drier
        assert v("mean_spi", "network", d=d) < v("mean_spi", "CERRA", d=d) - 0.3
        assert v("hit_rate", "network", d=d) > 0.95
    with xr.open_dataset(next(out.glob("*_maps.nc"))) as ds:
        x = ds["correlation_spi3_gamma"].values
    assert np.isnan(x[0, 0]) and np.isfinite(x).sum() == 19


def test_mpi_historical_and_scenario(run):
    _, v = run("mpi-historical/analysis_spi*", "--mpi", "historical", "--members", "1-2")
    assert abs(v("share_drought", "CERRA") - 15.9) < 3
    assert v("share_drought", "MPI-GE") > 40                # half the rain
    _, v = run("mpi-ssp370/analysis_spi*", "--mpi", "ssp370", "--members", "1-2")
    # fitted to the historical members: their bias does not count, the change does
    assert abs(v("share_drought", "historical") - 15.9) < 3
    assert v("mean_spi", "ssp370") < -0.2


def test_min_rain(run):
    out, _ = run("analysis_spi", "--min-rain", "1", "--dist", "gamma")
    assert "days below 1 mm set to 0" in next(out.glob("*_spi.txt")).read_text()


def test_missing_files_are_named(run):
    with pytest.raises(SystemExit, match="files are missing"):
        run("analysis_spi", "--mpi", "ssp370", "--members", "1-3")
