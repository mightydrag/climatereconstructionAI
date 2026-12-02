import numpy as np
import pytest

from climatereconstructionai.quantile_mapping import QuantileDeltaMapping, load_qdm


def _synthetic(n_time=4000, n_lat=4, n_lon=3, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(
        np.datetime64("2000-01-01"),
        np.datetime64("2000-01-01") + np.timedelta64(n_time, "D"),
    )
    shape = (n_time, n_lat, n_lon)
    ref_pr = rng.gamma(2.0, 2.0, shape)
    mod_pr_hist = ref_pr * 1.3 + 0.4
    mod_pr_fut = mod_pr_hist * 1.2
    ref_tas = rng.normal(10.0, 5.0, shape)
    mod_tas_hist = ref_tas + 2.0
    mod_tas_fut = mod_tas_hist + 3.0
    return time, ref_pr, mod_pr_hist, mod_pr_fut, ref_tas, mod_tas_hist, mod_tas_fut


def _median_per_cell(x):
    return np.quantile(x, 0.5, axis=0)


def test_eqm_recovers_reference_distribution():
    _, ref, mod_hist, _, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, mod_hist)  # mod_fut=None -> EQM
    corrected = qdm.apply("pr", mod_hist)
    assert corrected.shape == mod_hist.shape
    np.testing.assert_allclose(
        _median_per_cell(corrected), _median_per_cell(ref), rtol=0.05
    )
    q90_corr = np.quantile(corrected, 0.9, axis=0)
    q90_ref = np.quantile(ref, 0.9, axis=0)
    np.testing.assert_allclose(q90_corr, q90_ref, rtol=0.15)


def test_qdm_preserves_multiplicative_delta():
    _, ref, mod_hist, mod_fut, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, mod_hist, mod_fut=mod_fut)
    # Feed the projection-period quantiles as values: tau is recovered exactly
    # (values are located in their own period's distribution), so the
    # correction must equal q_ref(tau) * x / q_mod(tau). With
    # mod_fut = 1.2 * mod_hist, x = q_fut(tau) = 1.2 * q_mod(tau) exactly.
    n_lat, n_lon = ref.shape[1], ref.shape[2]
    x = qdm.q_fut["pr"][0].T.reshape(-1, n_lat, n_lon)
    corrected = qdm.apply("pr", x)
    expected = 1.2 * qdm.q_ref["pr"][0].T.reshape(-1, n_lat, n_lon)
    np.testing.assert_allclose(corrected, expected, rtol=1e-6, atol=1e-8)


def test_qdm_additive_variable():
    _, _, _, _, ref_tas, mod_tas_hist, mod_tas_fut = _synthetic()
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False})
    qdm.fit("tas", ref_tas, mod_tas_hist, mod_fut=mod_tas_fut)
    # With mod_fut = mod_hist + 3, a projection value x = q_fut(tau) must be
    # corrected to q_ref(tau) + 3.
    n_lat, n_lon = ref_tas.shape[1], ref_tas.shape[2]
    x = qdm.q_fut["tas"][0].T.reshape(-1, n_lat, n_lon)
    corrected = qdm.apply("tas", x)
    expected = qdm.q_ref["tas"][0].T.reshape(-1, n_lat, n_lon) + 3.0
    np.testing.assert_allclose(corrected, expected, rtol=1e-6, atol=1e-8)


def test_nan_and_shape_preserved():
    _, ref, mod_hist, _, _, _, _ = _synthetic()
    mod_hist = mod_hist.copy()
    mod_hist[::7, 0, 0] = np.nan
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, mod_hist)
    corrected = qdm.apply("pr", mod_hist)
    assert corrected.shape == mod_hist.shape
    assert np.all(np.isnan(corrected[::7, 0, 0]))
    assert np.all(~np.isnan(corrected[1::7, 0, 0]))


def test_monthly_grouping():
    time, ref, mod_hist, _, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"], group_by_month=True)
    qdm.fit("pr", ref, mod_hist, time=time)
    corrected = qdm.apply("pr", mod_hist, time=time)
    assert corrected.shape == mod_hist.shape
    np.testing.assert_allclose(
        _median_per_cell(corrected), _median_per_cell(ref), rtol=0.1
    )


def test_save_load_roundtrip(tmp_path):
    _, ref, mod_hist, mod_fut, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, mod_hist, mod_fut=mod_fut)
    path = str(tmp_path / "qdm.npz")
    qdm.save(path)
    qdm2 = load_qdm(path)
    np.testing.assert_allclose(
        qdm.apply("pr", mod_fut), qdm2.apply("pr", mod_fut), rtol=1e-12
    )


def test_grid_mismatch_raises():
    _, ref, mod_hist, _, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, mod_hist)
    with pytest.raises(ValueError):
        qdm.apply("pr", mod_hist[:, :2, :])


def test_change_signal_is_not_counted_twice():
    # model 2 K too cold, +4 K in the projection period: the corrected
    # projection must sit 4 K above the reference, not ~8 K
    rng = np.random.default_rng(0)
    n = 20000
    ref = rng.normal(10.0, 3.0, (n, 1, 1))
    hist = rng.normal(8.0, 3.0, (n, 1, 1))
    fut = rng.normal(12.0, 3.0, (n, 1, 1))
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False})
    qdm.fit("tas", ref, hist, mod_fut=fut)
    out = qdm.apply("tas", fut)
    assert abs(out.mean() - 14.0) < 0.1
    assert abs(out.std() - 3.0) < 0.1


def test_pooled_members_need_no_equal_length():
    # three members against one reference series: calibration on the pooled
    # members corrects the common bias and keeps each member's own offset
    rng = np.random.default_rng(1)
    n = 6000
    ref = rng.normal(10.0, 3.0, (n, 2, 2))
    offsets = [-0.5, 0.0, 0.5]  # internal variability between members
    members = [rng.normal(8.0 + o, 3.0, (n, 2, 2)) for o in offsets]
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False})
    qdm.fit("tas", ref, np.concatenate(members, axis=0))
    means = [qdm.apply("tas", m).mean() for m in members]
    np.testing.assert_allclose(means, [10.0 + o for o in offsets], atol=0.15)


def test_moving_window_follows_a_transient_signal():
    # model with a 2 K bias and a 0.04 K/yr trend; the window-based QDM must
    # remove the bias and keep the trend
    rng = np.random.default_rng(2)
    years = np.arange(1950, 2101)
    days = 100
    time = np.repeat(years, days).astype("datetime64[Y]")
    trend = np.repeat(0.04 * (years - 1950), days)[:, None, None]
    hist_sel = np.repeat(years <= 1980, days)
    ref = rng.normal(10.0, 2.0, (int(hist_sel.sum()), 1, 1)) + trend[hist_sel]
    mod = rng.normal(8.0, 2.0, (time.size, 1, 1)) + trend
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False})
    qdm.fit("tas", ref, mod[hist_sel])
    out = qdm.apply("tas", mod, time=time, window_years=31)
    bias = (out - mod).reshape(len(years), days).mean(axis=1)
    # constant +2 K correction everywhere, i.e. the model trend is kept
    assert np.all(np.abs(bias[15:-15] - 2.0) < 0.35)
    late = out[np.repeat(years >= 2070, days)].mean() - out[hist_sel].mean()
    model_late = mod[np.repeat(years >= 2070, days)].mean() - mod[hist_sel].mean()
    assert abs(late - model_late) < 0.2
