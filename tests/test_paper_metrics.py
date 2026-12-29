import numpy as np
import pytest

from climatereconstructionai.utils import paper_metrics as pm


rng = np.random.default_rng(42)


def test_kge_perfect():
    obs = rng.normal(10, 2, 1000)
    assert pm.kge(obs, obs) == pytest.approx(1.0)


def test_kge_bias_and_scale():
    obs = rng.normal(10, 2, 5000)
    sim = obs + 5.0
    kge_bias = pm.kge(sim, obs)
    sim_scaled = obs * 2.0
    kge_scale = pm.kge(sim_scaled, obs)
    assert kge_bias < 1.0
    assert kge_scale < 1.0


def test_ks_statistic_identical_and_shifted():
    a = rng.normal(0, 1, 500)
    assert pm.ks_statistic(a, a.copy()) == pytest.approx(0.0)
    b = rng.normal(3, 1, 500)
    assert pm.ks_statistic(a, b) > 0.5
    assert pm.ks_statistic(a, b) > pm.ks_statistic(a, a + 0.1)


def test_spearman_monotonic():
    a = np.arange(100.0)
    b = np.exp(a / 50.0)
    assert pm.spearman_corr(a, b) == pytest.approx(1.0)
    assert pm.spearman_corr(a, -b) == pytest.approx(-1.0)


def test_spearman_ties():
    a = np.array([1.0, 1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    # average ranks of a are [1.5, 1.5, 3, 4]; correlation with b is < 1
    assert pm.spearman_corr(a, b) == pytest.approx(0.9486832980505138)
    assert pm.spearman_corr(a, a) == pytest.approx(1.0)


def test_percentile_binned_skill_perfect():
    obs = rng.gamma(2.0, 2.0, size=(200, 4, 5))
    res = pm.percentile_binned_skill(obs, obs.copy(), percentiles=(1, 33, 66, 99))
    assert set(res) == {"<=p1", "p1-p33", "p33-p66", "p66-p99", ">p99"}
    for metrics in res.values():
        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["kge"] == pytest.approx(1.0)
        assert metrics["kss"] == pytest.approx(0.0)
    assert sum(m["n"] for m in res.values()) == obs.size


def test_percentile_binned_skill_extremes_worse():
    obs = rng.gamma(2.0, 2.0, size=(500, 3, 3))
    sim = obs.copy()
    sim[obs > np.percentile(obs, 99)] *= 2.0  # corrupt only the top bin
    res = pm.percentile_binned_skill(sim, obs, percentiles=(1, 33, 66, 99))
    assert res[">p99"]["rmse"] > res["p33-p66"]["rmse"]
    assert res["p33-p66"]["rmse"] == pytest.approx(0.0)


def test_map_correlation():
    field = rng.normal(size=(10, 20))
    assert pm.map_correlation(field, field.copy()) == pytest.approx(1.0)
    assert pm.map_correlation(field, -field) == pytest.approx(-1.0)


def test_dayofyear_climatology():
    time = np.tile(np.arange(1, 366), 3)
    values = np.zeros((len(time), 2, 2))
    values[:, 0, 0] = time  # clim[doy-1] == doy at cell (0, 0)
    clim = pm.dayofyear_climatology(values, time)
    assert clim.shape == (366, 2, 2)
    assert clim[0, 0, 0] == pytest.approx(1.0)
    assert clim[364, 0, 0] == pytest.approx(365.0)


def test_intervariable_spearman_fields():
    t = np.arange(200.0)
    a = np.stack([np.sin(t / 10 + k) for k in range(3)], axis=-1)[..., None]
    a = np.repeat(a, 4, axis=-1)  # (time, 3, 4)
    b = np.stack([np.cos(t / 10 + k) for k in range(3)], axis=-1)[..., None]
    b = np.repeat(b, 4, axis=-1)
    fields = pm.intervariable_spearman_fields({"a": a, "b": b})
    assert list(fields) == ["a|b"]
    assert fields["a|b"].shape == (3, 4)
    assert np.all(np.isfinite(fields["a|b"]))


def test_drought_intensity():
    spei = np.array([[0.0, -1.0], [-2.0, -3.0], [0.5, -1.5]])  # (time, lon)
    intensity = pm.drought_intensity(spei, threshold=-1.0)
    assert intensity[0] == pytest.approx(-2.0)
    assert intensity[1] == pytest.approx((-1.0 - 3.0 - 1.5) / 3.0)


def test_drought_intensity_no_events():
    spei = np.ones((10, 3))
    intensity = pm.drought_intensity(spei)
    assert np.all(np.isnan(intensity))


def test_drought_category_frequency():
    spei = np.array([[-1.2, -1.7, -2.5], [-0.5, -1.55, -3.0]])
    freq = pm.drought_category_frequency(spei)
    assert freq["moderate"][0] == pytest.approx(0.5)
    assert freq["severe"][1] == pytest.approx(1.0)
    assert freq["extreme"][2] == pytest.approx(1.0)
    assert freq["moderate"][2] == pytest.approx(0.0)


def test_rmse_and_nan_handling():
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 5.0])
    assert pm.rmse(sim, obs) == pytest.approx(np.sqrt(2.0))
    assert np.isnan(pm.rmse(np.array([np.nan]), np.array([1.0])))


def test_retention_curves():
    assert pm.SOIL_CLASSES == ("sand", "ffl", "loess")
    assert pm.SOIL_RETENTION_PF[0] == pytest.approx(-1.0)
    assert pm.SOIL_RETENTION_PF[-1] == pytest.approx(5.0)
    for name in pm.SOIL_CLASSES:
        theta = pm.SOIL_RETENTION_THETA[name]
        assert len(theta) == len(pm.SOIL_RETENTION_PF)
        assert np.all(np.diff(theta) <= 1e-12)  # retention: d theta / d pF <= 0
    i2 = int(round((2.0 - pm.SOIL_RETENTION_PF[0]) / 0.05))   # pF 2.00 (100 hPa)
    i42 = int(round((4.2 - pm.SOIL_RETENTION_PF[0]) / 0.05))  # pF 4.20
    assert pm.SOIL_RETENTION_THETA["sand"][i2] == pytest.approx(0.055)
    assert pm.SOIL_RETENTION_THETA["ffl"][i2] == pytest.approx(0.144)
    assert pm.SOIL_RETENTION_THETA["loess"][i2] == pytest.approx(0.292)
    assert pm.SOIL_RETENTION_THETA["sand"][i42] == pytest.approx(0.023)
    assert pm.SOIL_RETENTION_THETA["loess"][i42] == pytest.approx(0.112)


def test_swp_edges_to_theta_per_soil():
    soil = np.array([[0, 1], [2, 0]])
    thr = pm.swp_edges_to_theta((-1200.0, -500.0, -155.0), soil)
    assert thr.shape == (3, 2, 2)
    # ascending SWP edge -> increasing theta threshold
    assert np.all(np.diff(thr, axis=0) > 0)
    # at the same suction, loess holds more water than sand
    assert thr[0, 1, 0] > thr[0, 0, 0]
    # -155 hPa ~ pF 2.19: sand theta ~ 0.035 (between pF 2.15 and 2.20)
    assert thr[2, 0, 0] == pytest.approx(0.0365, abs=0.002)
    # invalid soil class -> NaN thresholds
    bad = pm.swp_edges_to_theta((-1200.0, -500.0, -155.0), np.array([[7]]))
    assert np.all(np.isnan(bad))


def test_swp_binned_skill_perfect():
    obs = rng.uniform(0.02, 0.39, size=(300, 3, 4))
    soil = rng.integers(0, 3, size=(3, 4))
    res = pm.swp_binned_skill(obs, obs.copy(), soil)
    assert set(res) == {"<-1200", "-1200 to -500", "-500 to -155", ">-155"}
    for metrics in res.values():
        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["kge"] == pytest.approx(1.0)
        assert metrics["kss"] == pytest.approx(0.0)
    assert sum(m["n"] for m in res.values()) == obs.size


def test_swp_binned_skill_dry_class_worse():
    obs = rng.uniform(0.02, 0.39, size=(4000, 2, 2))
    soil = np.zeros((2, 2), dtype=int)  # all sand: theta(1200 hPa) ~ 0.023
    sim = obs.copy()
    sim[obs <= 0.023] += 0.05  # corrupt only the driest SWP class
    res = pm.swp_binned_skill(sim, obs, soil)
    assert res["<-1200"]["rmse"] > res[">-155"]["rmse"]
    assert res[">-155"]["rmse"] == pytest.approx(0.0)
