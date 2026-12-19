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
    # Feed the scenario's own quantiles as values: tau = F_fut(x) is recovered
    # exactly, so the correction must equal q_ref(tau) * x / q_mod(tau).
    # With mod_fut = 1.2 * mod_hist, x = q_fut(tau) = 1.2 * q_mod(tau) exactly.
    n_lat, n_lon = ref.shape[1], ref.shape[2]
    x = qdm.q_fut["pr"][0].T.reshape(-1, n_lat, n_lon)
    corrected = qdm.apply("pr", x)
    expected = 1.2 * qdm.q_ref["pr"][0].T.reshape(-1, n_lat, n_lon)
    np.testing.assert_allclose(corrected, expected, rtol=1e-6, atol=1e-8)


def test_qdm_additive_variable():
    _, _, _, _, ref_tas, mod_tas_hist, mod_tas_fut = _synthetic()
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False})
    qdm.fit("tas", ref_tas, mod_tas_hist, mod_fut=mod_tas_fut)
    # With mod_fut = mod_hist + 3, the correction of the scenario's own
    # quantiles must be q_ref(tau) + 3.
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


def _normal_case(shift, n_time=20000, seed=1):
    rng = np.random.default_rng(seed)
    shape = (n_time, 2, 2)
    ref = rng.normal(0.0, 1.0, shape)
    hist = rng.normal(0.0, 1.0, shape)
    fut = rng.normal(shift, 1.0, shape)
    return ref, hist, fut


def test_qdm_does_not_double_count_change():
    # No bias (ref ~ hist ~ N(0,1)), scenario N(2,1): a typical scenario day
    # (x = 2) must stay at ~2. Ranking x in the historical distribution and
    # adding the delta on top would give ~4.
    ref, hist, fut = _normal_case(2.0)
    qdm = QuantileDeltaMapping(["tas"])
    qdm.fit("tas", ref, hist, mod_fut=fut)
    x = np.full((1, 2, 2), 2.0)
    np.testing.assert_allclose(qdm.apply("tas", x), 2.0, atol=0.1)


def test_qdm_preserves_change_in_mean_and_quantiles():
    # biased model (hist = ref + 1.5, wider) warming by +2: corrected scenario
    # must be ~ ref + 2 at every quantile
    rng = np.random.default_rng(2)
    shape = (20000, 2, 2)
    ref = rng.normal(10.0, 2.0, shape)
    hist = rng.normal(11.5, 3.0, shape)
    fut = rng.normal(13.5, 3.0, shape)
    qdm = QuantileDeltaMapping(["tas"])
    qdm.fit("tas", ref, hist, mod_fut=fut)
    corrected = qdm.apply("tas", fut)
    for q in (0.1, 0.5, 0.9):
        np.testing.assert_allclose(
            np.quantile(corrected, q, axis=0),
            np.quantile(ref, q, axis=0) + 2.0,
            atol=0.15,
        )


def test_values_beyond_calibration_range_keep_their_excess():
    ref, hist, fut = _normal_case(0.0)
    qdm = QuantileDeltaMapping(["tas"])
    qdm.fit("tas", ref, hist)  # EQM
    top = qdm.q_mod["tas"][0][:, -1].reshape(1, 2, 2)
    corrected_top = qdm.apply("tas", top)
    corrected_hot = qdm.apply("tas", top + 5.0)
    np.testing.assert_allclose(corrected_hot - corrected_top, 5.0, atol=1e-8)


def test_eqm_has_no_delta_on_calibration_data():
    ref, hist, _ = _normal_case(0.0)
    qdm = QuantileDeltaMapping(["tas"])
    qdm.fit("tas", ref, hist)
    np.testing.assert_array_equal(qdm.q_fut["tas"], qdm.q_mod["tas"])


def _dry_case(dry_ref, dry_hist, dry_fut, scale_fut=1.0, n=20000, seed=3):
    rng = np.random.default_rng(seed)
    shape = (n, 2, 2)
    ref = rng.gamma(0.8, 3.0, shape) * (rng.random(shape) > dry_ref)
    hist = rng.gamma(0.8, 4.0, shape) * (rng.random(shape) > dry_hist)
    fut = scale_fut * rng.gamma(0.8, 4.0, shape) * (rng.random(shape) > dry_fut)
    return ref, hist, fut


def test_precip_trace_corrects_dry_day_frequency():
    # model drizzles: 20 % dry days vs 40 % in the reference
    ref, hist, _ = _dry_case(0.4, 0.2, 0.2)
    qdm = QuantileDeltaMapping(["pr"], trace=0.05)
    qdm.fit("pr", ref, hist)  # EQM
    corrected = qdm.apply("pr", hist)
    assert np.all(np.isfinite(corrected)) and np.all(corrected >= 0)
    assert abs(np.mean(corrected == 0) - np.mean(ref < 0.05)) < 0.02


@pytest.mark.parametrize("dry_fut", [0.1, 0.35])
def test_precip_trace_keeps_direction_of_dry_day_change(dry_fut):
    ref, hist, fut = _dry_case(0.4, 0.2, dry_fut)
    qdm = QuantileDeltaMapping(["pr"], trace=0.05)
    qdm.fit("pr", ref, hist)
    base = np.mean(qdm.apply("pr", hist) == 0)
    qdm.fit("pr", ref, hist, mod_fut=fut)
    scen = np.mean(qdm.apply("pr", fut) == 0)
    assert np.sign(scen - base) == np.sign(dry_fut - 0.2)
    assert abs(scen - base) > 0.03


def test_precip_trace_keeps_wet_amount_change():
    ref, hist, fut = _dry_case(0.4, 0.2, 0.2, scale_fut=1.3)
    qdm = QuantileDeltaMapping(["pr"], trace=0.05)
    qdm.fit("pr", ref, hist, mod_fut=fut)
    corrected = qdm.apply("pr", fut)
    np.testing.assert_allclose(
        np.quantile(corrected, 0.9, axis=0),
        np.quantile(ref, 0.9, axis=0) * 1.3,
        rtol=0.08,
    )


def test_trace_roundtrip(tmp_path):
    rng = np.random.default_rng(4)
    ref = rng.gamma(1.0, 2.0, (3000, 2, 2)) * (rng.random((3000, 2, 2)) > 0.3)
    qdm = QuantileDeltaMapping(["pr"], trace=0.1)
    qdm.fit("pr", ref, ref * 1.1)
    path = str(tmp_path / "qdm.npz")
    qdm.save(path)
    qdm2 = load_qdm(path)
    assert qdm2.trace == 0.1
    np.testing.assert_allclose(qdm.apply("pr", ref), qdm2.apply("pr", ref))


def test_mod_fut_grid_mismatch_raises():
    ref, hist, fut = _normal_case(1.0, n_time=200)
    qdm = QuantileDeltaMapping(["tas"])
    with pytest.raises(ValueError):
        qdm.fit("tas", ref, hist, mod_fut=fut[:, :1, :])


def test_fit_hist_from_reuses_calibration_and_matches_full_fit():
    """Scenario windows share ref/mod: reusing the first window's calibration
    quantiles must give exactly the same transfer functions as a full fit,
    also for ratio variables (jitter random stream)."""
    import numpy as np
    import pandas as pd
    from climatereconstructionai.quantile_mapping.quantile_mapping import (
        QuantileDeltaMapping)
    rng = np.random.default_rng(1)
    t = pd.date_range("1985-01-01", periods=730, freq="D").values
    tf = pd.date_range("2015-01-01", periods=730, freq="D").values
    ref = rng.gamma(0.5, 2.0, (730, 3, 4))
    mod = rng.gamma(0.5, 2.5, (730, 3, 4))
    futs = [rng.gamma(0.5, 3.0, (730, 3, 4)) for _ in range(2)]

    def new():
        return QuantileDeltaMapping(["tp"], group_by_month=True, trace=0.1,
                                    ratio={"tp": True})
    first = new().fit("tp", ref, mod, time=t, mod_fut=futs[0], fut_time=tf)
    full = new().fit("tp", ref, mod, time=t, mod_fut=futs[1], fut_time=tf)
    reuse = new().fit("tp", ref, mod, time=t, mod_fut=futs[1], fut_time=tf,
                      hist_from=first)
    for q in ("q_ref", "q_mod", "q_fut"):
        np.testing.assert_array_equal(getattr(full, q)["tp"], getattr(reuse, q)["tp"])
