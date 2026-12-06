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
    # Feed the model's own historical quantiles as values: tau is recovered
    # exactly, so the correction must equal q_ref(tau) * q_fut(tau)/q_mod(tau).
    # With mod_fut = 1.2 * mod_hist, q_fut(tau) = 1.2 * q_mod(tau) exactly.
    n_lat, n_lon = ref.shape[1], ref.shape[2]
    x = qdm.q_mod["pr"][0].T.reshape(-1, n_lat, n_lon)
    corrected = qdm.apply("pr", x)
    expected = 1.2 * qdm.q_ref["pr"][0].T.reshape(-1, n_lat, n_lon)
    np.testing.assert_allclose(corrected, expected, rtol=1e-6, atol=1e-8)


def test_qdm_additive_variable():
    _, _, _, _, ref_tas, mod_tas_hist, mod_tas_fut = _synthetic()
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False})
    qdm.fit("tas", ref_tas, mod_tas_hist, mod_fut=mod_tas_fut)
    # With mod_fut = mod_hist + 3, the correction must be q_ref(tau) + 3.
    n_lat, n_lon = ref_tas.shape[1], ref_tas.shape[2]
    x = qdm.q_mod["tas"][0].T.reshape(-1, n_lat, n_lon)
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


def _intermittent(wet_frac, n_time=6000, n_lat=3, n_lon=2, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n_time, n_lat, n_lon)
    x = rng.gamma(0.8, 4.0, shape)
    x[rng.random(shape) > wet_frac] = 0.0
    return x


@pytest.mark.parametrize("ref_wet,mod_wet", [(0.6, 0.8), (0.8, 0.6)])
def test_trace_adapts_wet_day_frequency(ref_wet, mod_wet):
    # Both directions: a driving model with too many and with too few wet
    # days must end up with the reference wet-day frequency. Without the
    # trace jitter the second case turned every dry day into drizzle.
    ref = _intermittent(ref_wet, seed=1)
    mod = _intermittent(mod_wet, seed=2)
    qdm = QuantileDeltaMapping(["pr"], seed=0)
    qdm.fit("pr", ref, mod)
    corrected = qdm.apply("pr", mod)
    wet_corr = (corrected > 0).mean(axis=0)
    wet_ref = (ref >= qdm.trace["pr"]).mean(axis=0)
    np.testing.assert_allclose(wet_corr, wet_ref, atol=0.03)
    assert np.all(corrected >= 0)
    # no constant drizzle value on the model's dry days
    assert np.unique(corrected[mod == 0]).size > 1 or np.all(corrected[mod == 0] == 0)


def test_trace_jitter_spatially_coherent():
    # identical series in every cell -> identical transfer functions; with
    # one jitter value per day shared by all cells, a model-dry day must
    # become wet (or stay dry) in all cells together, not as a speckle
    ref1 = _intermittent(0.8, n_lat=1, n_lon=1, seed=1)
    mod1 = _intermittent(0.6, n_lat=1, n_lon=1, seed=2)
    ref = np.repeat(np.repeat(ref1, 3, axis=1), 4, axis=2)
    mod = np.repeat(np.repeat(mod1, 3, axis=1), 4, axis=2)
    qdm = QuantileDeltaMapping(["pr"], seed=0)
    qdm.fit("pr", ref, mod)
    corrected = qdm.apply("pr", mod)
    dry_days = mod[:, 0, 0] == 0
    wet = corrected[dry_days] > 0
    assert wet.any() and not wet.all()  # some dry days became wet
    assert np.all(wet.all(axis=(1, 2)) | ~wet.any(axis=(1, 2)))


def test_trace_zero_keeps_previous_behavior():
    # trace=0: exact zeros are not jittered; with a reference wetter than the
    # model, all model-dry days map to one value (the old, documented issue)
    ref = _intermittent(0.8, seed=1)
    mod = _intermittent(0.6, seed=2)
    qdm = QuantileDeltaMapping(["pr"], trace=0.0)
    qdm.fit("pr", ref, mod)
    corrected = qdm.apply("pr", mod)
    vals = np.unique(corrected[:, 0, 0][mod[:, 0, 0] == 0])
    assert vals.size == 1 and vals[0] > 0


def test_trace_ignored_for_additive_variables():
    qdm = QuantileDeltaMapping(["tas"], ratio={"tas": False}, trace=0.05)
    assert qdm.trace["tas"] == 0.0


def test_trace_seed_reproducible_and_saved(tmp_path):
    ref = _intermittent(0.7, seed=1)
    mod = _intermittent(0.5, seed=2)
    qdm = QuantileDeltaMapping(["pr"], trace=0.1, seed=42)
    qdm.fit("pr", ref, mod)
    path = str(tmp_path / "qdm.npz")
    qdm.save(path)
    a = load_qdm(path).apply("pr", mod)
    b = load_qdm(path).apply("pr", mod)
    np.testing.assert_array_equal(a, b)
    assert load_qdm(path).trace["pr"] == 0.1


def test_legacy_file_without_trace_loads_without_jitter(tmp_path):
    import json

    _, ref, mod_hist, _, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"], trace=0.0)
    qdm.fit("pr", ref, mod_hist)
    path = str(tmp_path / "qdm.npz")
    qdm.save(path)
    # strip the new keys to mimic a file written before the trace handling
    with np.load(path) as npz:
        arrays = {k: npz[k] for k in npz.files}
    meta = json.loads(str(arrays["meta"]))
    meta.pop("trace")
    meta.pop("seed")
    arrays["meta"] = np.array(json.dumps(meta))
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)
    assert load_qdm(path).trace["pr"] == 0.0


def test_trace_units_warning():
    # precipitation in kg m-2 s-1 (values ~1e-5) with a mm/day trace
    ref = _intermittent(0.7, seed=1) * 1e-5
    mod = _intermittent(0.6, seed=2) * 1e-5
    qdm = QuantileDeltaMapping(["pr"])
    with pytest.warns(RuntimeWarning, match="trace"):
        qdm.fit("pr", ref, mod)


def test_grid_mismatch_raises():
    _, ref, mod_hist, _, _, _, _ = _synthetic()
    qdm = QuantileDeltaMapping(["pr"])
    qdm.fit("pr", ref, mod_hist)
    with pytest.raises(ValueError):
        qdm.apply("pr", mod_hist[:, :2, :])
