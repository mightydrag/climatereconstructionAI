import numpy as np
import pytest

from climatereconstructionai.quantile_mapping import diagnostics as D
from climatereconstructionai.quantile_mapping import mbcn as M


def _spearman(a, b):
    return D.spearman_matrix(np.c_[a, b])[0, 1]


def _case(n=3000, seed=0):
    """Reference with Td <= T and a pressure-rain link; biased model without them."""
    rng = np.random.default_rng(seed)
    T = rng.normal(285, 6, n)
    Td = T - rng.gamma(2.0, 2.0, n)
    P = rng.normal(101500, 900, n)
    rain = np.where(rng.random(n) < 1 / (1 + np.exp((P - 101000) / 400)),
                    rng.gamma(0.8, 6, n), 0.0)
    ref = np.c_[T, Td, P, rain]
    Tm = rng.normal(287, 7, n)
    Tdm = 0.5 * Tm + 0.5 * rng.normal(283, 7, n) - 2
    Pm = rng.normal(101200, 1100, n)
    rainm = np.where(rng.random(n) < 0.45, rng.gamma(0.8, 5, n), 0.0)
    hist = np.c_[Tm, Tdm, Pm, rainm]
    fut = hist + np.array([3.0, 2.5, 0.0, 0.0])
    fut[:, 3] *= 1.15
    return ref, hist, fut


RATIO = [False, False, False, True]


def test_rotations_orthogonal():
    rots = M.random_rotations(5, 4, seed=1)
    for r in rots:
        np.testing.assert_allclose(r @ r.T, np.eye(4), atol=1e-12)
    np.testing.assert_array_equal(rots, M.random_rotations(5, 4, seed=1))


def test_energy_distance():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(500, 3)), rng.normal(size=(500, 3))
    assert abs(M.energy_distance(a, b, 500)) < 0.05
    assert M.energy_distance(a, b + 1.0, 500) > 0.5


def test_mbcn_restores_dependence_and_keeps_qdm_marginals():
    ref, hist, fut = _case()
    h, f, info = M.mbcn(ref, hist, fut, ratio=RATIO, trace=0.1, n_iter=20,
                        n_escore=400)
    qdm = np.c_[tuple(M._qdm_columns(ref[:, [j]], hist[:, [j]], None, 201,
                                     ratio=RATIO[j], trace=0.1)[0] for j in range(4))]
    # every variable has exactly its QDM distribution
    for j in range(4):
        np.testing.assert_allclose(np.sort(h[:, j]), np.sort(qdm[:, j]))
    # dependence moves to the reference
    rho_ref, rho_qdm, rho_mbcn = (_spearman(x[:, 0], x[:, 1]) for x in (ref, qdm, h))
    assert abs(rho_mbcn - rho_ref) < 0.05 < abs(rho_qdm - rho_ref)
    assert _spearman(h[:, 2], h[:, 3]) < -0.3 < _spearman(qdm[:, 2], qdm[:, 3])
    assert np.mean(h[:, 1] > h[:, 0]) < 0.5 * np.mean(qdm[:, 1] > qdm[:, 0])
    # convergence of the joint distribution
    assert info["escore"][-1] < 0.5 * info["escore"][0]
    # projected changes of the QDM marginals are kept
    assert abs((f[:, 0].mean() - h[:, 0].mean()) - 3.0) < 0.1
    assert abs(f[:, 3].mean() / h[:, 3].mean() - 1.15) < 0.03
    assert (h[:, 3] >= 0).all() and (f[:, 3] >= 0).all()


def test_mbcn_nan_rows_single_variable_and_errors():
    ref, hist, fut = _case(800)
    hist = hist.copy()
    hist[::50, 2] = np.nan
    h, f, _ = M.mbcn(ref, hist, fut, ratio=RATIO, trace=0.1, n_iter=5)
    assert np.isnan(h[::50]).all() and np.isfinite(np.delete(h, np.s_[::50], 0)).all()
    one, _, _ = M.mbcn(ref[:, :1], hist[:, :1], n_iter=5)
    qdm, _ = M._qdm_columns(ref[:, :1], hist[:, :1], None, 201)
    np.testing.assert_allclose(one, qdm)
    with pytest.raises(ValueError):
        M.mbcn(ref, hist[:10])
    with pytest.raises(ValueError):
        M.mbcn(ref, hist, fut[:, :2])


def test_mbcn_fields_cells_months_deterministic():
    ref, hist, fut = _case(1460)
    t = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-01") + np.timedelta64(1460, "D"))
    def grid(x):  # (n, d) -> (n, d, 1, 2), second cell all NaN (ocean)
        g = np.stack([x, np.full_like(x, np.nan)], -1)[:, :, None, :]
        return g
    kw = dict(by_month=True, ratio=RATIO, trace=0.1, n_iter=5)
    h1, f1, _ = M.mbcn_fields(grid(ref), grid(hist), grid(fut), time=t, fut_time=t, **kw)
    h2, f2, _ = M.mbcn_fields(grid(ref), grid(hist), grid(fut), time=t, fut_time=t, **kw)
    assert h1.shape == (1460, 4, 1, 2) and f1.shape == (1460, 4, 1, 2)
    assert np.isnan(h1[..., 1]).all() and np.isfinite(h1[..., 0]).all()
    np.testing.assert_array_equal(np.nan_to_num(h1), np.nan_to_num(h2))
    np.testing.assert_array_equal(np.nan_to_num(f1), np.nan_to_num(f2))


def test_diagnostics_scores_and_compare():
    ref, hist, _ = _case(2000)
    qdm = np.c_[tuple(M._qdm_columns(ref[:, [j]], hist[:, [j]], None, 201,
                                     ratio=RATIO[j], trace=0.1)[0] for j in range(4))]
    mb, _, _ = M.mbcn(ref, hist, ratio=RATIO, trace=0.1, n_iter=20)
    names = ["2t", "dewpoint", "msl", "tp"]
    s_ref = D.scores(ref, ref, names, 400)
    s_raw, s_qdm, s_mb = (D.scores(ref, x, names, 400) for x in (hist, qdm, mb))
    assert s_ref["share_dewpoint_gt_T"] == 0.0 and s_ref["rho_mae"] == 0.0
    assert abs(s_qdm["bias_2t"]) < 0.1 < abs(s_raw["bias_2t"])
    assert s_mb["rho_mae"] < s_qdm["rho_mae"]
    assert s_mb["energy_distance"] < s_qdm["energy_distance"] < s_raw["energy_distance"]
    t = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-01") + np.timedelta64(2000, "D"))
    res = D.compare(ref[:, :, None, None], {"qdm": qdm[:, :, None, None],
                                            "mbcn": mb[:, :, None, None]},
                    names, t, {"qdm": t, "mbcn": t}, by_month=False, n_escore=300)
    assert set(res) == {"ref", "qdm", "mbcn"}
    assert res["mbcn"]["rho_mae"] < res["qdm"]["rho_mae"]


def test_command_line_parsing(monkeypatch):
    seen = {}
    monkeypatch.setattr(M, "cmd_run", lambda a: seen.setdefault("run", a))
    M.main(["run", "--ref", "r", "--mod", "m", "--vars", "2t,dewpoint,tp",
            "--period", "1996-2025", "--out-dir", "o"])
    a = seen["run"]
    assert a.keys == "auto" and a.ratio_vars == "auto" and a.n_iter == 30
    with pytest.raises(SystemExit):
        M.main(["run", "--ref", "r", "--mod", "m", "--vars", "2t", "--period",
                "1996-2025", "--out-dir", "o", "--fut-mod", "f"])


def test_fast_rotation_step_equals_class_qdm():
    rng = np.random.default_rng(3)
    r, h, f = (rng.normal(size=(3000, 3)), rng.gamma(2, 1, (3000, 3)),
               rng.gamma(2, 1.3, (2500, 3)))
    a = M._qdm_columns(r, h, f, 101)
    b = M._additive_qdm_fast(r, h, f, 101)
    np.testing.assert_allclose(a[0], b[0], atol=1e-10)
    np.testing.assert_allclose(a[1], b[1], atol=1e-10)


def test_parallel_equals_serial():
    ref, hist, fut = _case(730)
    t = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-01")
                  + np.timedelta64(730, "D"))
    g = lambda x: np.repeat(x[:, :, None, None], 2, axis=3)  # noqa: E731
    kw = dict(by_month=True, ratio=RATIO, trace=0.1, n_iter=5)
    s = M.mbcn_fields(g(ref), g(hist), g(fut), time=t, fut_time=t, n_jobs=1, **kw)
    p = M.mbcn_fields(g(ref), g(hist), g(fut), time=t, fut_time=t, n_jobs=2, **kw)
    np.testing.assert_array_equal(s[0], p[0])
    np.testing.assert_array_equal(s[1], p[1])
