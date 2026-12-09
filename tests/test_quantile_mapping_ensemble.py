import numpy as np
import pytest

from climatereconstructionai.quantile_mapping import QuantileDeltaMapping
from climatereconstructionai.quantile_mapping.ensemble import (
    assign_years,
    expand,
    group_by_member,
    make_windows,
    parse_keys,
    parse_ratio_vars,
    parse_vars,
    parse_years,
    pool_members,
)


def test_parse_helpers():
    assert dict(parse_vars("tas:t2m,pr")) == {"tas": "t2m", "pr": "pr"}
    # folder keys of the variable table are read as the names in the files
    assert dict(parse_vars("t2m,relative_humidity,2t,tp")) == {
        "2t": "2t", "2r": "2r", "tp": "tp"}
    assert dict(parse_vars("t2m:t2m")) == {"2t": "t2m"}  # explicit REF_NAME kept
    assert parse_keys("auto").get(next(iter(parse_vars("relative_humidity")))) \
        == "relative_humidity"
    assert parse_years("1985-2005") == (1985, 2005)
    assert parse_years("1990") == (1990, 1990)


def test_group_by_member():
    files = [
        "/d/tas_day_MPI-ESM_historical_r002i1850p3_19850101-19851231.nc",
        "/d/tas_day_MPI-ESM_historical_r001i1850p3_19860101-19861231.nc",
        "/d/tas_day_MPI-ESM_historical_r001i1850p3_19850101-19851231.nc",
        "/d/tas_fx.nc",
    ]
    groups, unmatched = group_by_member(sorted(files))
    assert list(groups) == ["r001i1850p3", "r002i1850p3"]
    assert len(groups["r001i1850p3"]) == 2
    assert unmatched == ["/d/tas_fx.nc"]


def test_group_by_member_cmip6_labels():
    files = [
        "/o/t2m/t2m_day_MPI-ESM1-2-LR_historical_r10i1p1f1_1985-2014.nc",
        "/o/t2m/t2m_day_MPI-ESM1-2-LR_historical_r1i1p1f1_1985-2014.nc",
        "/o/t2m/t2m_day_MPI-ESM1-2-LR_historical_r1i1p1f2_1985-2014.nc",
    ]
    groups, unmatched = group_by_member(files)
    assert set(groups) == {"r10i1p1f1", "r1i1p1f1", "r1i1p1f2"}
    assert not unmatched


def test_parse_keys():
    assert parse_keys("2t=t2m,z=geopot500") == {"2t": "t2m", "z": "geopot500"}
    assert parse_keys(None) == {}


def test_make_windows():
    assert make_windows(2006, 2100, 30, 10)[0] == (2006, 2035)
    assert make_windows(2006, 2100, 30, 10)[-1] == (2071, 2100)
    assert make_windows(2071, 2100, 30, 10) == [(2071, 2100)]
    assert make_windows(2000, 2010, 30, 10) == [(2000, 2010)]


def test_assign_years_covers_each_year_once():
    windows = make_windows(2006, 2100, 30, 10)
    runs = assign_years(windows, 2006, 2100)
    years = [y for _, (a, b) in runs for y in range(a, b + 1)]
    assert years == list(range(2006, 2101))
    # every year is inside its window and as central as possible
    for i, (a, b) in runs:
        wa, wb = windows[i]
        assert wa <= a and b <= wb
    assert runs[0] == (0, (2006, 2025))  # start of the period: first window
    assert runs[-1][1][1] == 2100


def test_pool_members_keeps_reference_quantiles():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(500, 2, 3))
    members = [rng.normal(1.0, size=(500, 2, 3)) for _ in range(4)]
    ref_p, mod_p = pool_members(ref, members)
    assert ref_p.shape == mod_p.shape == (2000, 2, 3)
    np.testing.assert_allclose(
        np.quantile(ref_p, [0.1, 0.5, 0.9], axis=0),
        np.quantile(ref, [0.1, 0.5, 0.9], axis=0),
        atol=1e-2,
    )
    with pytest.raises(ValueError):
        pool_members(ref, [members[0][:10]])


def test_pooled_fit_keeps_member_spread():
    # members with different (internal-variability) offsets: one pooled EQM
    # moves them together and keeps their differences, a per-member fit would
    # map every member onto the reference and remove the spread
    rng = np.random.default_rng(1)
    ref = rng.normal(0.0, 1.0, (5000, 1, 1))
    offsets = [-0.3, 0.0, 0.3]
    members = [rng.normal(2.0 + o, 1.0, (5000, 1, 1)) for o in offsets]
    ref_p, mod_p = pool_members(ref, members)
    qdm = QuantileDeltaMapping(["tas"])
    qdm.fit("tas", ref_p, mod_p)
    means = [qdm.apply("tas", m).mean() for m in members]
    np.testing.assert_allclose(np.diff(means), 0.3, atol=0.08)
    assert abs(np.mean(means)) < 0.1


def test_expand_multiple_patterns(tmp_path):
    d = tmp_path / "t2m"
    d.mkdir()
    for exp, years in (("historical", "1985-2014"), ("ssp585", "2015-2025")):
        for m in ("r1i1p1f1", "r2i1p1f1"):
            (d / "t2m_day_M_{}_{}_{}.nc".format(exp, m, years)).touch()
    pat = (str(tmp_path) + "/{key}/{key}_day_M_historical_*.nc,"
           + str(tmp_path) + "/{key}/{key}_day_M_ssp585_*.nc")
    files = expand(pat, "2t", "t2m")
    assert len(files) == 4
    groups, _ = group_by_member(files)
    assert [len(v) for v in groups.values()] == [2, 2]  # hist + ssp per member
    with pytest.raises(FileNotFoundError):
        expand(pat.replace("ssp585", "ssp126"), "2t", "t2m")


def test_expand_prefers_d01_variant(tmp_path):
    for sub, variant, years in (("t2m", "remapcon_d01", range(1989, 1993)),
                                ("other", "remapcon_land_thr0.5", range(1989, 1992))):
        (tmp_path / sub).mkdir()
        for y in years:
            (tmp_path / sub / "cerra_dm_t2m_{}_{}_ger_2deg.nc".format(y, variant)).touch()
    pat = str(tmp_path) + "/*/cerra_dm_{key}_[12][0-9][0-9][0-9]_*_ger_2deg.nc"
    files = expand(pat, "2t", "t2m")
    assert [f.rsplit("/", 1)[1] for f in files] == [
        "cerra_dm_t2m_{}_remapcon_d01_ger_2deg.nc".format(y) for y in range(1989, 1993)]
    # without a d01 file for a year, all variants of that year are kept
    assert len(expand(pat, "2t", "t2m", prefer=None)) == 7
    assert len(expand(pat, "2t", "t2m", prefer="d02")) == 7


def test_ratio_vars_make_rolling_sums_multiplicative():
    import argparse

    from climatereconstructionai.quantile_mapping.ensemble import _new_qdm

    args = argparse.Namespace(n_quantiles=11, group_by_month=False,
                              precip_trace=0.1, ratio_vars="tp_10dsum,tp_30dsum")
    var_map = parse_vars("2t,tp,tp_10dsum,tp_30dsum")
    qdm = _new_qdm(args, var_map)
    assert qdm.ratio == {"2t": False, "tp": True, "tp_10dsum": True,
                         "tp_30dsum": True}
    assert parse_ratio_vars(None) == {}
    args.ratio_vars = "tp_60dsum"
    with pytest.raises(SystemExit):
        _new_qdm(args, var_map)


def test_keys_and_ratio_auto_from_variable_table():
    import argparse

    from climatereconstructionai.quantile_mapping.ensemble import _new_qdm

    keys = parse_keys("auto")
    assert keys.get("2t") == "t2m" and keys.get("msl") == "mslp"
    assert keys.get("u") == "u" and keys.get("not_in_table") == "not_in_table"
    names = ["2t", "tp", "tp_10dsum", "tp_30dsum", "2t_10dmean"]
    assert parse_ratio_vars("auto", names) == {"tp": True, "tp_10dsum": True,
                                               "tp_30dsum": True}
    assert parse_ratio_vars("none", names) == {}
    args = argparse.Namespace(n_quantiles=11, group_by_month=False, precip_trace=0.1,
                              ratio_vars="auto")
    qdm = _new_qdm(args, parse_vars(",".join(names)))
    assert [k for k, v in qdm.ratio.items() if v] == ["tp", "tp_10dsum", "tp_30dsum"]


def test_cli_defaults_are_auto(monkeypatch):
    from climatereconstructionai.quantile_mapping import ensemble

    seen = {}
    monkeypatch.setattr(ensemble, "cmd_fit", lambda a: seen.setdefault("fit", a))
    ensemble.main(["fit", "--ref", "r", "--mod", "m", "--vars", "2t,tp_30dsum",
                   "--period", "1996-2025", "--out", "x.npz"])
    assert seen["fit"].keys == "auto" and seen["fit"].ratio_vars == "auto"
