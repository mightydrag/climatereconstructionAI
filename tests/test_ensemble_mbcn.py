import json

import numpy as np
import pytest

from climatereconstructionai.quantile_mapping import ensemble_mbcn
from climatereconstructionai.quantile_mapping.ensemble import parse_vars


def test_pair_refs_single_glob():
    refs = ensemble_mbcn._pair_refs(["era5_dm_{key}_*.nc"], dict(parse_vars("2t,tp")))
    assert set(refs) == {"2t", "tp"}
    assert all(v == "era5_dm_{key}_*.nc" for v in refs.values())


def test_pair_refs_one_per_var():
    var_map = dict(parse_vars("q850:q,q700:q"))
    refs = ensemble_mbcn._pair_refs(["pat_q850.nc", "pat_q700.nc"], var_map)
    assert refs == {"q850": "pat_q850.nc", "q700": "pat_q700.nc"}


def test_pair_refs_mismatch():
    with pytest.raises(ValueError):
        ensemble_mbcn._pair_refs(["a", "b", "c"], dict(parse_vars("2t,tp")))


def test_stem():
    assert ensemble_mbcn._stem("/x/mbcn.nc") == "/x/mbcn"
    assert ensemble_mbcn._stem("/x/mbcn") == "/x/mbcn"
    assert ensemble_mbcn._stem("/x/qdm_0.1/mbcn") == "/x/qdm_0.1/mbcn"


def test_kinds_and_dry_days():
    # humidity is multiplicative but must not get the dry-day threshold (kg/kg)
    names = ["q850_era5", "t850_era5", "tp_era5", "tp"]
    assert ensemble_mbcn.var_kinds(names, "auto") == {
        "q850_era5": "*", "t850_era5": "+", "tp_era5": "*", "tp": "*"}
    assert [ensemble_mbcn.is_precip(v) for v in names] == [False, False, True, True]


def test_common_members(capsys):
    assert ensemble_mbcn.common_members(
        {"a": ["r1", "r2", "r3"], "b": ["r3", "r1"]}) == ["r1", "r3"]
    assert "r2 skipped, no data for b" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        ensemble_mbcn.common_members({"a": ["r1"], "b": ["r2"]})


def test_plan_periods_keeps_every_step_once():
    years = np.repeat(np.arange(2015, 2101), 3)
    count = np.zeros(len(years), dtype=int)
    for idx, keep in ensemble_mbcn.plan_periods(years, 30, 10):
        assert len(np.unique(years[idx])) == 30
        count[idx[keep]] += 1
    assert (count == 1).all()
    assert len(ensemble_mbcn.plan_periods(years, 0, 10)) == 1


# ---- fit / apply on synthetic fields: temperature, specific humidity
# and precipitation. Reference: T and q strongly correlated; model: independent,
# 3 K too warm, q 50 % too high. -------------------------------------------------
NAMES = ("2t", "q850", "tp")
NLAT, NLON = 2, 3


def _fields(rng, time, model, warming=0.0):
    n = len(time)
    a, b, c = (rng.standard_normal((n, NLAT, NLON)) for _ in range(3))
    if not model:
        b = 0.9 * a + np.sqrt(1 - 0.9 ** 2) * b
    season = 8 * np.sin(2 * np.pi * (np.asarray(time.dayofyear) - 110) / 365.25)
    t = 283 + season[:, None, None] + 3 * a + (3 if model else 0) + warming
    q = 0.005 * np.exp(0.3 * b) * (1.5 if model else 1) * (1 + 0.07 * warming)
    p = np.where(c > 0.3, 5 * (c - 0.3) * (1.5 if model else 1), 0.0)
    return {"2t": (t, "K"), "q850": (q, "kg kg-1"), "tp": (p, "mm")}


def _write(folder, pattern, fields, time, skip=()):
    import xarray as xr

    folder.mkdir(exist_ok=True)
    for v, (x, units) in fields.items():
        if v in skip:
            continue
        x = x.astype("float32")
        if v == "q850":
            x[:, 0, 0] = np.nan  # missing in a whole cell
        xr.DataArray(x, dims=("time", "lat", "lon"), name=v, attrs={"units": units},
                     coords={"time": time, "lat": [50.0, 52.0], "lon": [7.0, 9.0, 11.0]}
                     ).to_netcdf(folder / pattern.format(v))


@pytest.fixture(scope="module")
def mbcn_run(tmp_path_factory):
    pytest.importorskip("xarray")
    import pandas as pd

    root = tmp_path_factory.mktemp("mbcn")
    rng = np.random.default_rng(42)
    hist = pd.date_range("1985-01-01", "1994-12-31")
    fut = pd.date_range("2015-01-01", "2034-12-31")
    _write(root / "ref", "{}_ref.nc", _fields(rng, hist, False), hist)
    for m in ("r1i1p1f1", "r2i1p1f1", "r10i1p1f1"):
        # r10 has no q850, as some MPI-GE members lack a pressure level
        skip = ("q850",) if m.startswith("r10") else ()
        _write(root / "mod", "{}_day_hist_" + m + ".nc", _fields(rng, hist, True), hist, skip)
        _write(root / "mod", "{}_day_ssp_" + m + ".nc", _fields(rng, fut, True, 2.0), fut, skip)
    common = ["--vars", ",".join(NAMES), "--keys", "", "--time-floor", "D"]
    mod = str(root / "mod" / "{var}_day_")
    stem = str(root / "fit" / "mbcn")
    ensemble_mbcn.main(["fit", "--ref", str(root / "ref" / "{var}_ref.nc"),
                        "--mod", mod + "hist_*.nc", "--period", "1985-1994",
                        "--n-quantiles", "50", "--precip-trace", "0.1",
                        "--jobs", "2", "--out", stem] + common)
    for exp, window in (("hist", "0"), ("ssp", "15")):
        ensemble_mbcn.main(["apply", "--qdm", stem, "--mod", mod + exp + "_*.nc",
                            "--window", window, "--step", "5", "--jobs", "2",
                            "--out-dir", str(root / "out")] + common)
    return root


def _read(root, exp, var, member="r1i1p1f1"):
    import xarray as xr

    path = root / "out" / var / "{}_day_{}_{}_mbcn.nc".format(var, exp, member)
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def _ref(root, var):
    import xarray as xr

    with xr.open_dataset(root / "ref" / "{}_ref.nc".format(var)) as ds:
        return ds[var].load()


def _raw(root, exp, var, member="r1i1p1f1"):
    import xarray as xr

    with xr.open_dataset(root / "mod" / "{}_day_{}_{}.nc".format(var, exp, member)) as ds:
        return ds[var].load()


def _tq_corr(t, q, month):
    t, q = t[t.time.dt.month == month], q[q.time.dt.month == month]
    return np.corrcoef(t[:, 1, 1], q[:, 1, 1])[0, 1]


def test_same_as_xsdba_for_equally_long_data():
    xsdba = pytest.importorskip("xsdba")
    if tuple(int(x) for x in xsdba.__version__.split(".")[:2]) >= (0, 8):
        pytest.skip("MBCn of xsdba >= 0.8 does not correct the dependence")
    import pandas as pd
    import xarray as xr

    rng = np.random.default_rng(3)
    names, n = ["t", "q", "p"], 800
    kinds = {"t": "+", "q": "*", "p": "*"}

    def fields(rho, shift):
        a, b, c = rng.standard_normal((3, 2, n))
        return np.stack([280 + shift + a, np.exp(0.3 * (rho * a + np.sqrt(1 - rho ** 2) * b)),
                         np.exp(0.5 * c + 0.1 * shift)])

    ref, hist, sim = fields(0.9, 0), fields(0.0, 3), fields(0.0, 5)

    def da(x):
        return xr.DataArray(x, dims=("multivar", "cell", "time"), coords={
            "multivar": names, "time": pd.date_range("1990-01-01", periods=n)})

    np.random.seed(0)
    model = xsdba.MBCn.train(
        da(ref), da(hist), base_kws={"nquantiles": 50, "group": "time"},
        adj_kws={"interp": "linear", "extrapolation": "constant"}, skip_input_checks=True)
    theirs = model.adjust(
        da(sim), da(ref), da(hist), skip_input_checks=True,
        base_kws_vars={v: {"kind": kinds[v], "nquantiles": 50} for v in names},
        adj_kws={"interp": "linear", "extrapolation": "constant"}
    ).transpose("multivar", "cell", "time").values

    rots = model.ds.rot_matrices.transpose(
        "iterations", "multivar_prime", "multivar").values.astype(float)
    nodes = ensemble_mbcn.quantile_nodes(50)
    np.testing.assert_allclose(nodes, model.ds.quantiles.values, atol=1e-6)
    table = ensemble_mbcn.train_block((ref, hist[:, :, None], rots, nodes))
    ours = ensemble_mbcn.adjust_block(
        (table, rots, nodes, ref, hist[:, :, None], sim[:, :, None], names, kinds))[:, :, 0]
    for i in range(3):
        for c in range(2):
            assert np.corrcoef(ours[i, c], theirs[i, c])[0, 1] > 0.995
            np.testing.assert_allclose(np.sort(ours[i, c]), np.sort(theirs[i, c]), rtol=2e-3)


def test_rotations_are_orthogonal():
    r = ensemble_mbcn.rotations(5, 4, np.random.default_rng(0))
    np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.tile(np.eye(4), (5, 1, 1)), atol=1e-12)


def test_only_complete_members(mbcn_run):
    with open(mbcn_run / "fit" / "mbcn.json") as fh:
        meta = json.load(fh)
    assert set(meta["members"]) == {"r1i1p1f1", "r2i1p1f1"}
    assert meta["kinds"] == {"2t": "+", "q850": "*", "tp": "*"}
    for v in NAMES:
        assert len(list((mbcn_run / "out" / v).glob("*_mbcn.nc"))) == 4


def test_members_are_adjusted_separately(mbcn_run):
    a, b = (_read(mbcn_run, "hist", "2t", m) for m in ("r1i1p1f1", "r2i1p1f1"))
    assert a.sizes == _raw(mbcn_run, "hist", "2t").sizes
    assert abs(float(np.corrcoef((a - a.mean("time")).values.ravel(),
                                 (b - b.mean("time")).values.ravel())[0, 1])) < 0.95
    assert not np.allclose(a, b)


def test_historical_marginals_and_dependence(mbcn_run):
    t, q, p = (_read(mbcn_run, "hist", v) for v in NAMES)
    rt, rq, rp = (_ref(mbcn_run, v) for v in NAMES)
    assert abs(float(t.mean() - rt.mean())) < 0.2
    assert float(q.mean()) == pytest.approx(float(rq.mean()), rel=0.03)
    assert float(p.mean()) == pytest.approx(float(rp.mean()), rel=0.06)
    assert float((p > 0).mean()) == pytest.approx(float((rp > 0.1).mean()), abs=0.03)
    raw = np.mean([_tq_corr(_raw(mbcn_run, "hist", "2t"), _raw(mbcn_run, "hist", "q850"), m)
                   for m in range(1, 13)])
    new = np.mean([_tq_corr(t, q, m) for m in range(1, 13)])
    assert abs(raw) < 0.15 and new > 0.75          # reference: about 0.9


def test_scenario_keeps_the_change(mbcn_run):
    for v, additive in (("2t", True), ("q850", False)):
        h, s = _read(mbcn_run, "hist", v), _read(mbcn_run, "ssp", v)
        h0, s0 = _raw(mbcn_run, "hist", v), _raw(mbcn_run, "ssp", v)
        if additive:
            assert float(s.mean() - h.mean()) == pytest.approx(
                float(s0.mean() - h0.mean()), abs=0.2)
        else:
            assert float(s.mean() / h.mean()) == pytest.approx(
                float(s0.mean() / h0.mean()), rel=0.04)
        assert s.sizes == s0.sizes


def test_missing_cells_and_valid_range(mbcn_run):
    for exp in ("hist", "ssp"):
        q = _read(mbcn_run, exp, "q850")
        assert bool(q[:, 0, 0].isnull().all())
        assert int(q.isnull().sum()) == q.sizes["time"] and float(q.min()) > 0
        for v in ("2t", "tp"):
            assert not bool(_read(mbcn_run, exp, v).isnull().any())
        p = _read(mbcn_run, exp, "tp").values
        assert ((p == 0) | (p >= np.float32(0.1))).all()


def test_result_does_not_depend_on_jobs(mbcn_run):
    import xarray as xr

    stem, out = str(mbcn_run / "fit1" / "mbcn"), mbcn_run / "out1"
    common = ["--vars", ",".join(NAMES), "--keys", "", "--time-floor", "D",
              "--mod", str(mbcn_run / "mod" / "{var}_day_hist_*.nc")]
    ensemble_mbcn.main(["fit", "--ref", str(mbcn_run / "ref" / "{var}_ref.nc"),
                        "--period", "1985-1994", "--n-quantiles", "50",
                        "--precip-trace", "0.1", "--out", stem] + common)
    ensemble_mbcn.main(["apply", "--qdm", stem, "--window", "0",
                        "--out-dir", str(out)] + common)
    with xr.open_dataset(out / "2t" / "2t_day_hist_r1i1p1f1_mbcn.nc") as ds:
        np.testing.assert_allclose(ds["2t"], _read(mbcn_run, "hist", "2t"), atol=1e-3)
