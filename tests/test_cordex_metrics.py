import numpy as np

from climatereconstructionai.metrics.cordex_metrics import (
    climate_signal_error,
    clim_rmse,
    compute_cordex_metrics,
    iav_rmse,
    log_histogram_distance,
    perkins_skill_score,
    ralsd,
    rmse,
    rx1day_rmse,
    sdii_rmse,
    txx_rmse,
)


def _daily_time(n_days, start="1981-01-01"):
    return np.arange(
        np.datetime64(start), np.datetime64(start) + np.timedelta64(n_days, "D")
    )


def _fields(n_days=730, n_y=6, n_x=5, seed=0):
    rng = np.random.default_rng(seed)
    pr = rng.gamma(2.0, 2.0, (n_days, n_y, n_x))
    tasmax = rng.normal(15.0, 8.0, (n_days, n_y, n_x))
    return pr, tasmax


def test_rmse_and_clim_identical_fields_are_zero():
    pr, _ = _fields()
    assert rmse(pr, pr) == 0.0
    assert clim_rmse(pr, pr) == 0.0


def test_rmse_constant_offset():
    _, tasmax = _fields()
    assert np.isclose(rmse(tasmax + 2.0, tasmax), 2.0)


def test_sdii_wet_day_intensity():
    pr, _ = _fields()
    # all days wet with value 2 -> SDII map is 2 everywhere -> zero RMSE
    assert sdii_rmse(np.full_like(pr, 2.0), np.full_like(pr, 2.0)) == 0.0
    # reference has only dry days -> SDII is NaN-free only if wet days exist;
    # use a wet reference and a shifted prediction instead
    assert sdii_rmse(pr + 1.0, pr) > 0.0


def test_extremes_and_iav_identical_are_zero():
    pr, tasmax = _fields()
    time = _daily_time(pr.shape[0])
    years = np.asarray(
        [np.datetime64(t, "Y").astype(int) + 1970 for t in time]
    )
    assert rx1day_rmse(pr, pr, years) == 0.0
    assert txx_rmse(tasmax, tasmax, years) == 0.0
    assert iav_rmse(tasmax, tasmax, years) == 0.0


def test_spectral_and_distribution_metrics_identical():
    pr, tasmax = _fields()
    assert np.isclose(ralsd(pr, pr), 0.0, atol=1e-6)
    assert np.isclose(perkins_skill_score(tasmax, tasmax), 1.0)
    assert np.isclose(log_histogram_distance(pr, pr), 0.0, atol=1e-6)


def test_perkins_skill_score_bounds():
    rng = np.random.default_rng(1)
    a = rng.normal(0.0, 1.0, (200, 4, 4))
    b = rng.normal(10.0, 1.0, (200, 4, 4))
    pss = perkins_skill_score(a, b)
    assert 0.0 <= pss < 0.2


def test_climate_signal_error():
    n_days = 365 * 80
    time = _daily_time(n_days, start="1981-01-01")
    years = np.asarray([np.datetime64(t, "Y").astype(int) + 1970 for t in time])
    rng = np.random.default_rng(2)
    tas = rng.normal(10.0, 5.0, (n_days, 4, 4))
    # prediction reproduces the same +2K future change -> zero absolute error
    tas_pred = tas.copy()
    tas_pred[years >= 2041] += 2.0
    tas_ref = tas.copy()
    tas_ref[years >= 2041] += 2.0
    err = climate_signal_error(
        tas_pred, tas_ref, years, (1981, 2000), (2041, 2060), relative=False
    )
    assert np.isclose(err, 0.0, atol=1e-8)
    # prediction misses the change entirely -> error equals the signal (2K)
    err = climate_signal_error(
        tas, tas_ref, years, (1981, 2000), (2041, 2060), relative=False
    )
    assert np.isclose(err, 2.0, atol=1e-8)


def test_compute_cordex_metrics_dispatch():
    n_days = 365 * 80
    time = _daily_time(n_days, start="1981-01-01")
    rng = np.random.default_rng(3)
    pr = rng.gamma(2.0, 2.0, (n_days, 5, 4))
    tasmax = rng.normal(15.0, 8.0, (n_days, 5, 4))
    m_pr = compute_cordex_metrics(pr, pr, "pr", time=time)
    m_tas = compute_cordex_metrics(tasmax, tasmax, "tasmax", time=time)
    for key in ("RMSE", "Clim", "RALSD", "SDII", "LHD", "Rx1day"):
        assert key in m_pr
        assert np.isclose(m_pr[key], 0.0, atol=1e-6)
    for key in ("RMSE", "Clim", "RALSD", "PSS", "TXx", "IAV"):
        assert key in m_tas
    assert np.isclose(m_tas["PSS"], 1.0)
