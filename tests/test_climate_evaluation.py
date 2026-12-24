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


def _extras():
    spec = importlib.util.spec_from_file_location("climate_extras", ROOT / "climate_extras.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_point_cells_nearest_and_radius():
    e = _extras()
    lat, lon = 53 + 0.1 * np.arange(11), 9.5 + 0.1 * np.arange(11)
    mask = np.ones(121, bool)
    c, where = e.point_cells(lat, lon, mask, 53.5511, 9.9937, 0)
    assert len(c) == 1 and where == pytest.approx((53.6, 10.0), abs=0.06)
    assert len(e.point_cells(lat, lon, mask, 53.5511, 9.9937, 25)[0]) > 10
    assert len(e.point_cells(lat, lon, mask, 48.1, 11.6, 0)[0]) == 0      # outside


def test_block_means():
    e = _extras()
    mask = np.ones(24, bool)
    mask[0] = False
    w = e.block_matrix((4, 6), mask, 2)
    x = np.arange(24.0)[mask][None]
    got = np.asarray(w.T @ x.T).T[0]
    full = np.arange(24.0).reshape(4, 6)
    assert got.size == 6
    assert got[0] == pytest.approx(np.mean([1, 6, 7]))
    assert got[1] == pytest.approx(full[:2, 2:4].mean())
    assert np.asarray(e.block_matrix((4, 6), mask, None).sum(0))[0, 0] == pytest.approx(1)


def test_hamburg_spatial_and_single_coarse_file(tmp_path):
    """Hamburg, spatial structure and gap closed with one coarse file per member."""
    m = _load()
    rng = np.random.default_rng(0)
    lat, lon = 53.0 + 0.1 * np.arange(12), 9.4 + 0.1 * np.arange(12)
    clat, clon = np.array([51.0, 53.0, 55.0]), np.array([8.0, 10.0, 12.0])

    def rain(n, shape, wet, mu):
        return np.where(rng.random((n, *shape)) < wet, rng.exponential(mu, (n, *shape)), 0)

    for y in (2015, 2016):
        _write(tmp_path / f"ref_{y}.nc", rain(366, (12, 12), 0.5, 6), y, lat, lon, "tp_startday")
        _write(tmp_path / f"nn_{y}.nc", rain(366, (12, 12), 0.5, 6), y, lat, lon, "tp_startday")
    t = pd.date_range("2014-01-01", "2016-12-31")
    xr.Dataset({"tp": (("time", "lat", "lon"), rain(len(t), (3, 3), 0.9, 2).astype("float32"))},
               coords={"time": t, "lat": clat, "lon": clon}).to_netcdf(
        tmp_path / "tp_day_X_ssp370_r1_2014-2016.nc")
    out = tmp_path / "out"
    m.main(["--var", "tp_startday", "--nn", str(tmp_path / "nn_{year}.nc"),
            "--ref", str(tmp_path / "ref_{year}.nc"), "--years", "2015-2016",
            "--coarse", str(tmp_path / "tp_day_X_ssp370_r1_*.nc"), "--var-file-coarse", "tp",
            "--out-dir", str(out), "--tag", "t", "--spatial-block-sizes", "3,6"])
    text = (out / "t_climate_stats.txt").read_text()
    assert "=== Hamburg, grid cell 53.60 N 10.00 E" in text or "=== Hamburg, grid cell 53.50" in text
    row = [r for r in text.split("=== Hamburg")[1].splitlines()
           if r.startswith("wet_day_freq") and " ANN" in r][0].split()
    assert float(row[2]) == pytest.approx(0.5 * np.exp(-1 / 6), abs=0.08)
    assert float(row[-1]) > 0.5         # closer to the reference than the coarse input
    assert "whole area: p99" in text
    for name in ("point_hamburg", "climate_qq", "climate_bias_boxes", "climate_spatial",
                 "climate_gap_closed"):
        assert (out / f"t_{name}.png").exists(), name


def test_lhd_and_ralsd():
    e = _extras()
    ref = np.array([1000.0, 100, 50, 5])
    assert e.lhd(ref, ref) == 0
    # same total, one bin has 10x the frequency: 10 dB in 1 of 2 usable bins
    assert e.lhd(np.array([900.0, 100]), np.array([990.0, 10.5]), 10) == pytest.approx(
        np.sqrt(np.mean([(10 * np.log10(0.9 / (990 / 1000.5))) ** 2,
                         (10 * np.log10(0.1 / (10.5 / 1000.5))) ** 2])))
    # a wave of 8 cells (80 km) lands in its wavenumber bin; 2 x amplitude = 6.02 dB
    y, x = np.mgrid[:64, :64]
    f = np.cos(2 * np.pi * x / 8)[None]
    bins, w, k = e.radial_bins(64, 64, 10.0, 10.0)
    psd = e.radial_psd_sum(f, bins, w, k.size)
    assert 1 / k[psd.argmax()] == pytest.approx(80)
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, 64, 64))
    p = e.radial_psd_sum(z, bins, w, k.size)
    assert p / 5 == pytest.approx(1, abs=0.5)         # white noise: flat, variance 1
    assert e.ralsd(e.radial_psd_sum(2 * z, bins, w, k.size), p) == pytest.approx(6.0206, abs=1e-3)


def test_bias_percent_and_map_rmse(tmp_path):
    """Twice the rain: +100 % mean bias; biases of opposite sign cancel in the
    area mean but not in the map RMSE; LHD and RALSD are in the outputs."""
    m = _load()
    rng = np.random.default_rng(0)
    lat, lon = 50 + 0.1 * np.arange(16), 8 + 0.1 * np.arange(16)
    r = np.where(rng.random((365, 16, 16)) < 0.5, rng.exponential(6, (365, 16, 16)), 0)
    half = np.where(np.arange(16) < 8, 1.5, 0.5)
    for name, field in (("ref", r), ("dbl", 2 * r), ("half", r * half)):
        _write(tmp_path / f"{name}_2015.nc", field, 2015, lat, lon, "tp_startday")

    def run(name):
        out = tmp_path / name
        m.main(["--var", "tp_startday", "--nn", str(tmp_path / (name + "_{year}.nc")), "--ref",
                str(tmp_path / "ref_{year}.nc"), "--years", "2015", "--out-dir", str(out),
                "--tag", "t", "--no-point-stats", "--spatial-block-sizes", "4"])
        assert (out / "t_climate_lhd_ralsd.png").exists()
        b = pd.read_csv(out / "t_climate_bias.csv").set_index(["metric", "season"])
        c = pd.read_csv(out / "t_climate_members.csv")
        c = c[(c.source == "nn") & (c.season == "ANN")].set_index("metric").value
        return b, c
    b, c = run("dbl")
    for k in ("mean", "q99", "rx1day"):
        assert b.loc[(k, "ANN"), "nn_bias_percent"] == pytest.approx(100, abs=0.1)
    assert np.isnan(b.loc[("q2", "ANN"), "nn_bias_percent"])      # reference 0 mm
    assert c["ralsd"] == pytest.approx(6.0206, abs=0.01) and c["lhd"] > 1
    b, c = run("half")
    assert abs(b.loc[("mean", "ANN"), "nn_bias_percent"]) < 3
    assert b.loc[("mean", "ANN"), "nn_map_rmse"] == pytest.approx(0.5 * r.mean(), rel=0.05)
    b, c = run("ref")
    assert c["ralsd"] == 0 and c["lhd"] == 0 and b.nn_map_rmse.max() == 0
