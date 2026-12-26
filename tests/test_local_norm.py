import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from climatereconstructionai import config as cfg

H, W = 2, 3


def setup_cfg(**overrides):
    cfg.loop_random_seed = 3
    cfg.shuffle_masks = False
    cfg.n_target_data = 1
    cfg.out_channels = 1
    cfg.target_aggregation = "none"
    cfg.target_time_offset = 0
    cfg.time_pooling = "none"
    cfg.precip_log_transform = False
    cfg.precip_transform = None
    cfg.normalize_data = False
    cfg.lazy_load = False
    cfg.dataset_name = None
    cfg.min_bounds = [-np.inf]
    cfg.max_bounds = [np.inf]
    cfg.channel_steps = None
    cfg.input_months = None
    cfg.time_encoding = False
    cfg.time_encoding_harmonics = 1
    cfg.n_highres_inputs = 1
    cfg.qdm_input_file = None
    cfg.local_norm = "none"
    cfg.local_norm_types = None
    for key, value in overrides.items():
        setattr(cfg, key, value)


def write_nc(path, var, data, start="2001-01-01"):
    time = pd.date_range(start, periods=data.shape[0], freq="D")
    ds = xr.Dataset(
        {var: (("time", "lat", "lon"), data.astype("float32"))},
        coords={"time": time, "lat": np.arange(H), "lon": np.arange(W)},
    )
    ds.to_netcdf(path)


def fields(n, start="2001-01-01", shift=0.0, seed=0):
    """Predictor with a per-cell offset/scale and a seasonal cycle, a static
    field and a target."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq="D")
    month = np.asarray(t.month)
    offset = np.arange(H * W, dtype=float).reshape(H, W) * 10.0
    scale = 1.0 + np.arange(H * W, dtype=float).reshape(H, W)
    season = 5.0 * np.sin(2 * np.pi * (month - 1) / 12.0)
    pred = offset + season[:, None, None] + scale * rng.normal(size=(n, H, W)) + shift
    static = np.broadcast_to(offset + 100.0, (n, H, W)).copy()
    target = rng.normal(size=(n, H, W)) + 280.0
    return pred, static, target


def make_loader(tmp_path, split="train", n=730, start="2001-01-01", shift=0.0,
                local_stats=None, seed=0, **overrides):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    sub = "train" if split == "train" else "val"
    data_dir = tmp_path / sub
    data_dir.mkdir(exist_ok=True)
    pred, static, target = fields(n, start, shift, seed)
    write_nc(data_dir / "static.nc", "orog", static, start)
    write_nc(data_dir / "pred.nc", "t850", pred, start)
    write_nc(data_dir / "target.nc", "tas", target, start)
    setup_cfg(**overrides)
    cfg.data_types = ["orog", "t850", "tas"]
    loader = NetCDFLoader(
        str(tmp_path), ["static.nc", "pred.nc", "target.nc"], str(tmp_path), None,
        split, cfg.data_types, [0, 0], local_stats=local_stats,
    )
    return loader, (pred, static, target)


def test_default_leaves_data_unchanged(tmp_path):
    loader, (pred, static, target) = make_loader(tmp_path)
    assert loader.local_stats is None
    np.testing.assert_allclose(loader.img_data[1][0], pred, rtol=1e-6)


def test_gridpoint_standardises_each_cell(tmp_path):
    loader, (pred, static, target) = make_loader(tmp_path, local_norm="gridpoint")
    out = np.asarray(loader.img_data[1][0])
    np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(out.std(axis=0), 1.0, atol=1e-4)
    stats = loader.local_stats["entries"][1]
    assert stats["mean"].shape == (1, H, W)
    np.testing.assert_allclose(stats["mean"][0], pred.mean(axis=0), rtol=1e-5)
    # static input and target untouched
    assert loader.local_stats["entries"][0] is None
    np.testing.assert_allclose(loader.img_data[0][0], static)
    np.testing.assert_allclose(loader.img_data[2][0], target, rtol=1e-6)


def test_monthly_removes_the_seasonal_cycle(tmp_path):
    loader, (pred, _, _) = make_loader(tmp_path, local_norm="monthly")
    out = np.asarray(loader.img_data[1][0])
    months = np.asarray(pd.date_range("2001-01-01", periods=len(pred), freq="D").month)
    assert loader.local_stats["entries"][1]["mean"].shape == (12, H, W)
    for m in range(1, 13):
        sel = out[months == m]
        np.testing.assert_allclose(sel.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(sel.std(axis=0), 1.0, atol=1e-4)


def test_validation_uses_the_training_climatology(tmp_path):
    train, _ = make_loader(tmp_path, local_norm="monthly")
    # a "warmer" validation period: the shift must survive as an anomaly
    val, (pred, _, _) = make_loader(
        tmp_path, split="val", start="2003-01-01", shift=3.0, seed=1,
        local_stats=train.local_stats, local_norm="monthly",
    )
    months = np.asarray(pd.date_range("2003-01-01", periods=len(pred), freq="D").month)
    stats = train.local_stats["entries"][1]
    expected = (pred - stats["mean"][months - 1]) / stats["std"][months - 1]
    np.testing.assert_allclose(val.img_data[1][0], expected, rtol=1e-5, atol=1e-5)
    assert np.asarray(val.img_data[1][0]).mean() > 1.0


def test_validation_without_training_stats_raises(tmp_path):
    with pytest.raises(ValueError, match="climatology of the training data"):
        make_loader(tmp_path, split="val", local_norm="gridpoint")


def test_mode_mismatch_raises(tmp_path):
    train, _ = make_loader(tmp_path, local_norm="gridpoint")
    with pytest.raises(ValueError, match="differs from the mode"):
        make_loader(tmp_path, split="val", local_stats=train.local_stats, local_norm="monthly")


def test_local_norm_types_restricts_entries(tmp_path):
    loader, (pred, _, _) = make_loader(tmp_path, local_norm="gridpoint", local_norm_types=["orog"])
    assert list(loader.local_stats["entries"]) == [0]
    np.testing.assert_allclose(loader.img_data[1][0], pred, rtol=1e-6)


def test_global_zscore_on_top_is_near_identity(tmp_path):
    loader, _ = make_loader(tmp_path, local_norm="gridpoint", normalize_data=True)
    assert abs(loader.img_mean[1]) < 1e-5
    assert abs(loader.img_std[1] - 1.0) < 1e-4
    image, mask = loader.load_data(1, np.array([5]), 0, np.array([5]), 0)
    assert torch.isfinite(image).all()


def test_nan_cells_stay_masked(tmp_path):
    from climatereconstructionai.utils.local_norm import compute_entry_stats, apply_entry_stats

    setup_cfg()
    a = np.random.default_rng(0).normal(size=(40, H, W))
    a[:, 0, 0] = np.nan          # sea cell
    a[:, 1, 2] = 7.0             # constant cell (always dry)
    stats = compute_entry_stats([a], None, "gridpoint", "x")
    out = apply_entry_stats(a, None, stats, "gridpoint")
    assert np.isnan(out[:, 0, 0]).all()
    np.testing.assert_allclose(out[:, 1, 2], 0.0)
    assert np.isfinite(out[:, 1, :2]).all()


def test_requires_targets(tmp_path):
    from climatereconstructionai.utils.local_norm import local_norm_entries

    setup_cfg(local_norm="gridpoint")
    with pytest.raises(ValueError, match="n-target-data"):
        local_norm_entries(["a", "b"], 0)


@pytest.mark.parametrize("mode", ["gridpoint", "monthly"])
def test_static_field_repeated_over_many_years_stays_unchanged(mode):
    # 30 years x 365 equal days: rounding in the running sums must not make the
    # terrain look time-varying (it was standardised to 0 everywhere)
    from climatereconstructionai.utils.local_norm import compute_entry_stats
    field = np.random.default_rng(0).gamma(1.0, 400.0, (12, 12)).astype("float32")
    field[0, 0] = np.nan
    months = [np.arange(365) * 12 // 365 + 1] * 30
    for f in (field, field / 1e4, field - 300):
        year = np.broadcast_to(f, (365, 12, 12))
        assert compute_entry_stats([year] * 30, months, mode, "orog") is None
    # a small real variation is still found
    q = 0.005 + 1e-4 * np.random.default_rng(1).normal(size=(365, 12, 12))
    assert compute_entry_stats([q] * 30, months, mode, "q850") is not None
