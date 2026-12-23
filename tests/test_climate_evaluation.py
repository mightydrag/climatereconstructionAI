import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"


def _load():
    spec = importlib.util.spec_from_file_location("climate_eval", ROOT / "4b_climate_evaluation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ks_from_quantiles_matches_scipy():
    from scipy.stats import ks_2samp
    m = _load()
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (4000, 3))
    b = np.stack([rng.normal(0, 1, 4000), rng.normal(0.5, 1, 4000), rng.normal(0, 2, 4000)], 1)
    qa = np.quantile(a, m.KS_LEVELS, axis=0)
    qb = np.quantile(b, m.KS_LEVELS, axis=0)
    ks = m.ks_from_quantiles(qa, qb)
    ref = [ks_2samp(a[:, i], b[:, i]).statistic for i in range(3)]
    assert np.allclose(ks, ref, atol=0.02)
    # many ties (dry days): identical zero-inflated samples give 0
    z = np.where(rng.random((4000, 1)) < 0.6, 0.0, rng.gamma(0.8, 4, (4000, 1)))
    qz = np.quantile(z, m.KS_LEVELS, axis=0)
    assert m.ks_from_quantiles(qz, qz)[0] == pytest.approx(0.0)


def _write(path, values, year, lat, lon, name, leap_ok=True):
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    if not leap_ok:
        t = t[~((t.month == 2) & (t.day == 29))]
    xr.Dataset({name: (("time", "lat", "lon"), values[:len(t)].astype("float32"))},
               coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(path)
    return len(t)


def test_fast_nanquantile_equals_numpy():
    m = _load()
    x = np.random.default_rng(1).gamma(0.5, 5, (200, 30)).astype("float32")
    x[x < 1] = 0
    x[3:9, 4] = np.nan          # some missing days
    x[:, 7] = np.nan            # no data
    for q in (0.1, [0.02, 0.5, 0.98]):
        np.testing.assert_allclose(m.fast_nanquantile(x, q, chunk=8),
                                   np.nanquantile(x, q, axis=0), rtol=1e-6)


@pytest.mark.parametrize("var", ["tp", "tp_startday", "t2max"])
def test_climate_evaluation_writes_value_pdf(tmp_path, var):
    m = _load()
    rng = np.random.default_rng(0)
    lat = 50 + 0.1 * np.arange(12)
    lon = 8 + 0.1 * np.arange(14)
    clat, clon = np.array([49.0, 51.0, 53.0]), np.array([7.0, 9.0, 11.0])
    years = [2001, 2002, 2003, 2004]

    def field(n, shape, shift=0.0):
        doy = np.arange(n)[:, None, None]
        if var.startswith("tp"):
            wet = rng.random((n, *shape)) < 0.45
            return np.where(wet, rng.gamma(0.8, 5 * (1 + shift), (n, *shape)), 0.0)
        return 283 + 10 * np.sin(2 * np.pi * (doy - 110) / 365) + shift + rng.normal(0, 3, (n, *shape))

    for y in years:
        n = 366 if y == 2004 else 365
        _write(tmp_path / f"ref_{y}.nc", field(n, (12, 14)), y, lat, lon, var)
        for mem in (1, 2):
            # NN without a usable time axis: 365 days, 29 Feb dropped
            _write(tmp_path / f"nn_r{mem}_{y}.nc", field(365, (12, 14), 0.1 * mem), y, lat, lon,
                   var, leap_ok=False)
            _write(tmp_path / f"c_r{mem}_{y}.nc", field(365, (3, 3), 0.5), y, clat, clon, var,
                   leap_ok=False)
    out = tmp_path / "out"
    m.main(["--var", var, "--nn", str(tmp_path / "nn_r{member}_{year}.nc"), "--members", "1-2",
            "--ref", str(tmp_path / "ref_{year}.nc"),
            "--coarse", str(tmp_path / "c_r{member}_{year}.nc"),
            "--years", "2001-2004", "--out-dir", str(out), "--tag", var, "--spell-days", "3"])
    pdf = out / f"{var}_value_metrics.pdf"
    assert pdf.exists() and pdf.stat().st_size > 10_000
    df = pd.read_csv(out / f"{var}_climate_members.csv")
    got = set(df.metric)
    for k in ("mean", "std", "q98", "q2", "kss", "ac1", "skewness", "interannual_std",
              "ac_amplitude", "ac_phase", "quantile_distance"):
        assert k in got, k
    if var.startswith("tp"):
        for k in ("wet_day_freq", "wet_day_intensity", "dry_annual_longest_spell_median",
                  "wet_annual_longest_spell_median", "ac_rel_amplitude"):
            assert k in got, k
        assert "freq_fa20" not in got
    else:
        for k in ("freq_fb0", "freq_fa20", "freq_fa25", "cold_annual_longest_spell_median",
                  "warm_annual_longest_spell_median"):
            assert k in got, k
        # the shifted members are close to the reference, the coarse input further away
        ann = df[(df.metric == "kss") & (df.season == "ANN")]
        assert ann[ann.source == "nn"].value.max() < ann[ann.source == "coarse"].value.min()
    for name in ("climate_pdfs", "climate_doy", "climate_maps", "climate_summary"):
        assert (out / f"{var}_{name}.png").exists()
