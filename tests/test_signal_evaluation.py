"""4b_signal_evaluation.py: the scenario-minus-historical signal of the
downscaled run against the GCM's own signal (Gonzalez-Abad & Gutierrez 2025,
Figs. 7-10), incl. the member spread of the signal."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_signal_scores():
    m = _load("signal_eval", "4b_signal_evaluation.py")
    rng = np.random.default_rng(0)
    dgcm = rng.normal(2, 0.5, (10, 12))
    sc = m.signal_scores(dgcm.copy(), dgcm)
    assert sc["signal_rmse"] == pytest.approx(0.0)
    assert sc["pattern_corr"] == pytest.approx(1.0)
    assert sc["magnitude_ratio"] == pytest.approx(1.0)
    dnn = dgcm + 1.0
    sc = m.signal_scores(dnn, dgcm)
    assert sc["signal_rmse"] == pytest.approx(1.0)
    assert sc["magnitude_diff"] == pytest.approx(1.0)
    # twice the GCM's magnitude: ratio 2; zero GCM signal: ratio NaN
    sc = m.signal_scores(2 * dgcm, dgcm)
    assert sc["magnitude_ratio"] == pytest.approx(2.0)
    assert np.isnan(m.signal_scores(dgcm, np.zeros_like(dgcm))["magnitude_ratio"])
    # constant maps: no pattern correlation, but RMSE and ratio still defined
    sc = m.signal_scores(np.full((4, 4), 3.0), np.full((4, 4), 2.0))
    assert np.isnan(sc["pattern_corr"]) and sc["magnitude_ratio"] == pytest.approx(1.5)


def test_member_signal_matches_members():
    m = _load("signal_eval", "4b_signal_evaluation.py")
    h = pd.DataFrame(dict(metric=["mean"] * 2, season=["ANN"] * 2, source=["nn"] * 2,
                          member=["r1i1p1f1", "r2i1p1f1"], value=[10.0, 11.0]))
    s = pd.DataFrame(dict(metric=["mean"] * 2, season=["ANN"] * 2, source=["nn"] * 2,
                          member=["r1i1p1f1", "r2i1p1f1"], value=[13.0, 16.0]))
    out = m.member_signal(h, s, "mean", "ANN")
    assert list(out["nn"].index) == ["r1i1p1f1", "r2i1p1f1"]
    assert list(out["nn"].values) == [3.0, 5.0]


def _write(path, values, year, lat, lon, name):
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    xr.Dataset({name: (("time", "lat", "lon"), values[:len(t)].astype("float32"))},
               coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(path)


def test_end_to_end_temperature_signal(tmp_path):
    """Two 4b runs (historical, scenario) with a known uniform warming signal;
    the signal script must recover it and score it against the GCM signal."""
    m4b = _load("climate_eval", "4b_climate_evaluation.py")
    msig = _load("signal_eval", "4b_signal_evaluation.py")
    lat = 50 + 0.1 * np.arange(10)
    lon = 8 + 0.1 * np.arange(10)
    clat, clon = np.array([49.5, 51.0]), np.array([7.5, 10.0])
    hist_years, scen_years = [2001, 2002], [2071, 2072 + 1]
    nn_shift = {"r1i1p1f1": 0.0, "r2i1p1f1": 0.5}
    nn_signal = {"r1i1p1f1": 2.0, "r2i1p1f1": 3.0}
    gcm_signal = 2.0

    def temp_field(n, shape, shift):
        doy = np.arange(n)[:, None, None]
        return np.broadcast_to(283 + 8 * np.sin(2 * np.pi * (doy - 110) / 365) + shift,
                               (n, *shape)).copy()

    for y in hist_years + scen_years + [2001, 2002]:
        _write(tmp_path / f"ref_{y}.nc", temp_field(365, (10, 10), 0.0), y, lat, lon, "t2m")
    for y in hist_years:
        for mem, sh in nn_shift.items():
            _write(tmp_path / f"nn_{mem}_{y}.nc", temp_field(365, (10, 10), sh), y, lat, lon, "t2m")
            _write(tmp_path / f"c_{mem}_{y}.nc", temp_field(365, (2, 2), 1.0), y, clat, clon, "t2m")
    for y in scen_years:
        for mem, sh in nn_shift.items():
            _write(tmp_path / f"nn_{mem}_{y}.nc",
                   temp_field(365, (10, 10), sh + nn_signal[mem]), y, lat, lon, "t2m")
            _write(tmp_path / f"c_{mem}_{y}.nc",
                   temp_field(365, (2, 2), 1.0 + gcm_signal), y, clat, clon, "t2m")

    def run4b(years, out, tag):
        m4b.main(["--var", "t2m", "--nn", str(tmp_path / "nn_{member}_{year}.nc"),
                  "--members", "1-2", "--member-format", "r{}i1p1f1",
                  "--ref", str(tmp_path / "ref_{year}.nc"), "--var-file-ref", "t2m",
                  "--ref-years", "2001-2002",
                  "--coarse", str(tmp_path / "c_{member}_{year}.nc"), "--var-file-coarse", "t2m",
                  "--years", ",".join(map(str, years)), "--out-dir", str(out), "--tag", tag,
                  "--no-point-stats", "--spell-days", "3"])

    hist_dir, scen_dir = tmp_path / "hist", tmp_path / "scen"
    run4b(hist_years, hist_dir, "t2m_mpi_historical")
    run4b(scen_years, scen_dir, "t2m_mpi_ssp370")
    out = tmp_path / "signal"
    msig.main(["--hist-dir", str(hist_dir), "--scen-dir", str(scen_dir), "--var", "t2m",
               "--metrics", "mean,std,q98", "--out-dir", str(out), "--tag", "t2m_sig"])

    for name in ("t2m_sig_signal_stats.txt", "t2m_sig_signal.csv", "t2m_sig_signal_maps.nc",
                 "t2m_sig_signal_maps.png"):
        assert (out / name).exists(), name
    df = pd.read_csv(out / "t2m_sig_signal.csv")
    mean = df[(df.metric == "mean") & (df.season == "ANN")].iloc[0]
    assert mean.delta_nn_mean == pytest.approx(2.5, abs=0.05)
    assert mean.delta_gcm_mean == pytest.approx(gcm_signal, abs=0.05)
    assert mean.signal_rmse == pytest.approx(0.5, abs=0.05)
    assert mean.magnitude_ratio == pytest.approx(2.5 / gcm_signal, abs=0.05)
    assert mean.member_spread_std == pytest.approx(np.std([2.0, 3.0], ddof=1), abs=0.05)
    # the extremes / tail indices of the paper are available for precipitation;
    # here the temperature set: q98 signal is present and positive
    q98 = df[(df.metric == "q98") & (df.season == "ANN")].iloc[0]
    assert q98.delta_nn_mean == pytest.approx(2.5, abs=0.05)
    per_member = df[(df.metric == "mean") & df.member.notna() & (df.source == "nn")]
    assert sorted(per_member.member_signal_area) == pytest.approx([2.0, 3.0], abs=0.05)
    import xarray as xr
    with xr.open_dataset(out / "t2m_sig_signal_maps.nc") as ds:
        assert "delta_NN_mean_ANN" in ds and "delta_GCM_mean_ANN" in ds
        assert float(ds["delta_NN_mean_ANN"].mean()) == pytest.approx(2.5, abs=0.05)


def test_precip_signal_includes_extremes(tmp_path):
    """Precipitation: the paper's indices (mean, R01, SDII, Rx1day, P99) are in
    the default metric set and the scenario signal of Rx1day is reported."""
    msig = _load("signal_eval", "4b_signal_evaluation.py")
    rng = np.random.default_rng(1)
    lat = 50 + 0.1 * np.arange(8)
    lon = 8 + 0.1 * np.arange(8)
    shape = (8, 8)

    def rain(n, wet, mu):
        return np.where(rng.random((n, *shape)) < wet, rng.exponential(mu, (n, *shape)), 0.0)

    def write_dir(d, years, wet, mu):
        d.mkdir(parents=True)
        nn_maps, c_maps = {}, {}
        rows = []
        for i, y in enumerate(years):
            f_nn = rain(365, wet, mu)
            f_c = np.full((365, *shape), 2.0)
            _write(d / f"nn_{y}.nc", f_nn, y, lat, lon, "tp_startday")
            _write(d / f"c_{y}.nc", f_c, y, lat, lon, "tp")
            _write(d / f"ref_{y}.nc", rain(365, wet, mu), y, lat, lon, "tp")
        for metric in ("mean", "wet_day_freq", "wet_day_intensity", "rx1day", "q99"):
            nn_maps[f"nn_{metric}_ANN"] = np.full(shape, mu if metric == "mean" else 1.0)
            c_maps[f"coarse_{metric}_ANN"] = np.full(shape, 2.0 if metric == "mean" else 1.0)
        maps = {**nn_maps, **c_maps}
        xr.Dataset({k: (("lat", "lon"), v) for k, v in maps.items()},
                   coords={"lat": lat, "lon": lon}).to_netcdf(d / "tp_mpi_x_climate_maps.nc")
        for y in years:
            for src, base in (("nn", 1.0), ("coarse", 2.0)):
                for metric in ("mean", "rx1day", "q99"):
                    rows.append(dict(metric=metric, season="ANN", source=src,
                                     member="r1i1p1f1", value=base))
        pd.DataFrame(rows).to_csv(d / "tp_mpi_x_climate_members.csv", index=False)

    hist, scen = tmp_path / "h", tmp_path / "s"
    write_dir(hist, [2001], wet=0.5, mu=6.0)
    write_dir(scen, [2071], wet=0.4, mu=8.0)      # wetter, more extremes in the scenario
    out = tmp_path / "sig"
    msig.main(["--hist-dir", str(hist), "--scen-dir", str(scen), "--var", "tp_startday",
               "--out-dir", str(out), "--tag", "tp_sig"])
    text = (out / "tp_sig_signal_stats.txt").read_text()
    for metric in ("mean", "wet_day_freq", "wet_day_intensity", "rx1day", "q99"):
        assert any(line.startswith(metric) for line in text.splitlines()), metric
    df = pd.read_csv(out / "tp_sig_signal.csv")
    mean = df[(df.metric == "mean") & (df.season == "ANN")].iloc[0]
    assert mean.delta_nn_mean == pytest.approx(2.0, abs=1e-9)   # 8 - 6 mm/day signal
    assert mean.delta_gcm_mean == pytest.approx(0.0, abs=1e-9)   # coarse map constant
    assert np.isnan(mean.magnitude_ratio)                         # GCM signal 0 -> NaN
