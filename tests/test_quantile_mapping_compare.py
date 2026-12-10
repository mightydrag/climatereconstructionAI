import numpy as np

from climatereconstructionai.quantile_mapping.compare import (
    area_weights,
    compare_stats,
    field_stats,
    monthly_mean,
    parse_mods,
    reference_scores,
    wmean,
)

QS = (0.05, 0.5, 0.95)


def _calendar(first, last):
    d = np.arange("{}-01-01".format(first), "{}-01-01".format(last + 1),
                  dtype="datetime64[D]")
    return (d.astype("datetime64[M]").astype(int) % 12 + 1,
            d.astype("datetime64[Y]").astype(int) + 1970)


def _members(n, shift=0.0, scale=1.0, seed=0, grid=(3, 4)):
    months, years = _calendar(2015, 2020)
    rng = np.random.default_rng(seed)
    season = 5.0 * np.sin(2 * np.pi * (months - 4) / 12.0)[:, None, None]
    vals = [280.0 + season + shift + scale * rng.normal(0, 2, (len(months),) + grid)
            for _ in range(n)]
    return vals, [months] * n, [years] * n


def test_weights_and_weighted_mean():
    w = area_weights(np.array([0.0, 60.0]), (2, 3))
    assert np.allclose(w[:, 0], [1.0, 0.5])
    f = np.array([[1.0, 1.0, np.nan], [4.0, 4.0, 4.0]])
    # NaN cell ignored; latitude 60 counts half
    assert np.isclose(wmean(f, w), (2 * 1.0 + 3 * 0.5 * 4.0) / (2 + 1.5))
    assert np.isnan(wmean(np.full((2, 3), np.nan), w))
    assert area_weights(None, (2, 3)).shape == (2, 3)


def test_monthly_mean_with_missing_month():
    months = np.array([1, 1, 3])
    x = np.arange(3.0)[:, None, None] * np.ones((3, 2, 2))
    mm = monthly_mean(x, months)
    assert mm.shape == (12, 2, 2)
    assert mm[0, 0, 0] == 0.5 and mm[2, 0, 0] == 2.0 and np.isnan(mm[1, 0, 0])


def test_shifted_ensemble_shows_bias_and_unbiased_does_not():
    w = area_weights(None, (3, 4))
    ref = field_stats(*_members(1, seed=1), QS)
    good = field_stats(*_members(10, seed=2), QS)
    warm = field_stats(*_members(10, shift=1.5, scale=1.3, seed=3), QS)
    _, s_good = compare_stats(ref, good, QS, w)
    maps, s_warm = compare_stats(ref, warm, QS, w)
    assert abs(s_good["mean_bias"]) < 0.15 and abs(s_good["std_ratio"] - 1) < 0.05
    assert abs(s_warm["mean_bias"] - 1.5) < 0.15
    # std over the whole series (incl. seasonal cycle): sqrt(12.5+2.6**2)/sqrt(12.5+4) ~ 1.08
    assert 1.04 < s_warm["std_ratio"] < 1.12 and s_warm["q95_bias"] > s_warm["q5_bias"]
    assert s_warm["monthly_mae"] > s_good["monthly_mae"]
    assert s_good["ref_in_ens_range"] > s_warm["ref_in_ens_range"]
    assert maps["quantile_bias"].shape == (3, 3, 4)
    assert maps["monthly_bias"].shape == (12, 3, 4)


def test_masked_cells_stay_nan():
    vals, mo, yr = _members(2, seed=4)
    for v in vals:
        v[:, 0, 0] = np.nan
    ref = field_stats([vals[0]], [mo[0]], [yr[0]], QS)
    ds = field_stats(vals, mo, yr, QS)
    maps, sc = compare_stats(ref, ds, QS, area_weights(None, (3, 4)))
    assert np.isnan(maps["mean_bias"][0, 0]) and np.isnan(maps["ref_in_ens_range"][0, 0])
    assert all(np.isfinite(v) for v in sc.values())


def test_precipitation_wet_days_and_relative_bias():
    months, years = _calendar(2015, 2017)
    rng = np.random.default_rng(5)

    def rain(p_wet, scale, seed):
        r = np.random.default_rng(seed)
        wet = r.random((len(months), 2, 2)) < p_wet
        return np.where(wet, r.gamma(0.8, scale, wet.shape), 0.0)

    ref = field_stats([rain(0.4, 5.0, 6)], [months], [years], QS, trace=0.1)
    drizzle = field_stats([rain(0.7, 2.5, s) for s in (7, 8)], [months] * 2,
                          [years] * 2, QS, trace=0.1)
    _, sc = compare_stats(ref, drizzle, QS, area_weights(None, (2, 2)),
                          multiplicative=True)
    assert sc["wet_freq_diff_pp"] > 20            # too many wet days
    assert sc["wet_intensity_ratio"] < 0.7        # too weak when wet
    assert np.isfinite(sc["mean_bias_rel_pct"])
    assert "wet_freq_pct" in reference_scores(ref, QS, area_weights(None, (2, 2)))
    del rng


def test_parse_mods():
    m = parse_mods(["raw=/a/{key}/x_*.nc", "/b/{key}/y_*.nc", "qdm=/c/a=b/*.nc"])
    assert list(m) == ["raw", "mod2", "qdm"]
    assert m["mod2"] == "/b/{key}/y_*.nc" and m["qdm"] == "/c/a=b/*.nc"
