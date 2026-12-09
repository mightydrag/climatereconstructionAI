import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from climatereconstructionai import config as cfg


def setup_cfg(**overrides):
    cfg.loop_random_seed = 3
    cfg.shuffle_masks = False
    cfg.n_target_data = 0
    cfg.out_channels = 1
    cfg.target_aggregation = "none"
    cfg.target_time_offset = 0
    cfg.time_pooling = "none"
    cfg.time_pooling_channel_modes = None
    cfg.precip_log_transform = False
    cfg.normalize_data = False
    cfg.lazy_load = False
    cfg.dataset_name = None
    cfg.min_bounds = [-np.inf]
    cfg.max_bounds = [np.inf]
    cfg.data_types = ["tas"]
    cfg.channel_steps = None
    cfg.lstm_steps = None
    cfg.gru_steps = None
    cfg.gamma_data_types = None
    cfg.input_months = None
    cfg.time_encoding = False
    cfg.time_encoding_harmonics = 1
    cfg.n_static_data = 0
    cfg.depth = None
    cfg.device = torch.device("cpu")
    cfg.weights = None
    cfg.global_padding = False
    cfg.attention = False
    cfg.skip_layers = 1
    cfg.recurrent_steps = 0
    cfg.n_recurrent_steps = 1
    cfg.n_channel_steps = 1
    cfg.n_filters = None
    cfg.conv_factor = 8
    cfg.gnn_layers = 0
    cfg.gnn_neighbors = 8
    cfg.masked_bn = False
    cfg.disable_first_bn = False
    cfg.decoder_upsample = "bilinear"
    for key, value in overrides.items():
        setattr(cfg, key, value)
    if "n_time_channels" not in overrides:
        cfg.n_time_channels = (
            2 * cfg.time_encoding_harmonics if cfg.time_encoding else 0
        )


def write_daily_nc(path, var, values, start="2000-01-01", calendar=None, height=2, width=3):
    n = len(values)
    if calendar is None:
        time = pd.date_range(start, periods=n, freq="D")
    else:
        time = xr.cftime_range(start, periods=n, freq="D", calendar=calendar)
    data = np.stack(
        [np.full((height, width), v, dtype="float32") for v in values]
    )
    ds = xr.Dataset(
        {var: (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": np.arange(height), "lon": np.arange(width)},
    )
    ds.to_netcdf(path)


def write_numeric_nc(path, var, n):
    data = np.stack([np.full((2, 3), float(t), dtype="float32") for t in range(n)])
    ds = xr.Dataset(
        {var: (("time", "lat", "lon"), data)},
        coords={"time": np.arange(n), "lat": np.arange(2), "lon": np.arange(3)},
    )
    ds.to_netcdf(path)


def make_loader(tmp_path, time_steps=(0, 0), n=366, calendar=None, **overrides):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    write_daily_nc(train_dir / "tas.nc", "tas", np.arange(n), calendar=calendar)
    write_daily_nc(mask_dir / "tas_mask.nc", "tas", np.ones(n), calendar=calendar)

    setup_cfg(**overrides)
    loader = NetCDFLoader(
        str(tmp_path),
        ["tas.nc"],
        str(mask_dir),
        ["tas_mask.nc"],
        "train",
        ["tas"],
        list(time_steps),
    )
    return loader


def expected_angle(doy, days_in_year, harmonic=1):
    return harmonic * 2.0 * np.pi * (doy - 1.0) / days_in_year


def test_time_encoding_adds_sin_cos_channels(tmp_path):
    loader = make_loader(tmp_path, time_encoding=True)
    masked, masks, images, index = loader[0]
    # the time channels are model inputs only, never ground truth
    assert images.shape == (1, 1, 2, 3)
    assert masked.shape == (1, 3, 2, 3)
    assert masks.shape == (1, 3, 2, 3)
    # 2000 is a leap year; 2000-01-01 has day-of-year 1 -> angle 0
    assert masked[0, 0, 0, 0].item() == 0.0
    assert np.isclose(masked[0, 1, 0, 0].item(), np.sin(0.0))
    assert np.isclose(masked[0, 2, 0, 0].item(), np.cos(0.0))
    # time channels are always valid in the mask
    assert torch.all(masks[0, 1:] == 1)


def test_time_encoding_channel_values_follow_calendar(tmp_path):
    loader = make_loader(tmp_path, time_encoding=True)
    # index 100 -> 2000-04-10, day-of-year 101 in a 366-day year
    masked, _, images, _ = loader[100]
    angle = expected_angle(101, 366)
    assert np.isclose(masked[0, 1, 0, 0].item(), np.sin(angle), atol=1e-6)
    assert np.isclose(masked[0, 2, 0, 0].item(), np.cos(angle), atol=1e-6)
    assert masked[0, 0, 0, 0].item() == 100.0
    assert images[0, 0, 0, 0].item() == 100.0


def test_time_encoding_harmonics(tmp_path):
    loader = make_loader(tmp_path, time_encoding=True, time_encoding_harmonics=2)
    masked, _, _, _ = loader[100]
    assert masked.shape == (1, 5, 2, 3)
    a1 = expected_angle(101, 366, harmonic=1)
    a2 = expected_angle(101, 366, harmonic=2)
    expected = [np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2)]
    for c, e in enumerate(expected, start=1):
        assert np.isclose(masked[0, c, 0, 0].item(), e, atol=1e-6)


def test_time_encoding_window_per_time_step(tmp_path):
    loader = make_loader(tmp_path, time_steps=(1, 1), time_encoding=True)
    masked, _, images, index = loader[5]
    assert masked.shape == (3, 3, 2, 3)
    assert images.shape == (3, 1, 2, 3)
    # window steps are days 4, 5, 6 -> day-of-year 5, 6, 7
    for t, doy in enumerate((5, 6, 7)):
        angle = expected_angle(doy, 366)
        assert np.isclose(masked[t, 1, 0, 0].item(), np.sin(angle), atol=1e-6)
        assert np.isclose(masked[t, 2, 0, 0].item(), np.cos(angle), atol=1e-6)
    assert index == 5


def test_time_encoding_window_clamped_at_start(tmp_path):
    loader = make_loader(tmp_path, time_steps=(1, 1), time_encoding=True)
    masked, _, _, _ = loader[0]
    # window indices [-1, 0, 1] clamp to [0, 0, 1] -> day-of-year 1, 1, 2
    for t, doy in enumerate((1, 1, 2)):
        angle = expected_angle(doy, 366)
        assert np.isclose(masked[t, 1, 0, 0].item(), np.sin(angle), atol=1e-6)
        assert np.isclose(masked[t, 2, 0, 0].item(), np.cos(angle), atol=1e-6)


def test_time_encoding_noleap_calendar(tmp_path):
    loader = make_loader(tmp_path, n=365, calendar="noleap", time_encoding=True)
    masked, _, _, _ = loader[364]
    # noleap 2000-12-31: day-of-year 365 of 365 days
    angle = expected_angle(365, 365)
    assert np.isclose(masked[0, 1, 0, 0].item(), np.sin(angle), atol=1e-6)
    assert np.isclose(masked[0, 2, 0, 0].item(), np.cos(angle), atol=1e-6)


def test_time_encoding_disabled_by_default(tmp_path):
    loader = make_loader(tmp_path)
    masked, _, images, _ = loader[10]
    assert images.shape == (1, 1, 2, 3)
    assert masked.shape == (1, 1, 2, 3)


def test_time_encoding_requires_time_dim(tmp_path):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir()
    mask_dir.mkdir()
    write_numeric_nc(train_dir / "tas.nc", "tas", 24)
    write_numeric_nc(mask_dir / "tas_mask.nc", "tas", 24)

    setup_cfg(time_encoding=True)
    with pytest.raises(ValueError, match="--time-encoding"):
        NetCDFLoader(
            str(tmp_path),
            ["tas.nc"],
            str(mask_dir),
            ["tas_mask.nc"],
            "train",
            ["tas"],
            [0, 0],
        )


def test_time_encoding_undecodable_time_raises(tmp_path):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir()
    mask_dir.mkdir()
    write_numeric_nc(train_dir / "tas.nc", "tas", 24)
    write_numeric_nc(mask_dir / "tas_mask.nc", "tas", 24)

    setup_cfg(time_encoding=True)
    with pytest.raises(ValueError, match="--time-encoding"):
        NetCDFLoader(
            str(tmp_path),
            ["tas.nc"],
            str(mask_dir),
            ["tas_mask.nc"],
            "train",
            ["tas"],
            [0, 0],
        )


def test_time_encoding_not_added_to_targets(tmp_path):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    write_daily_nc(train_dir / "tas.nc", "tas", np.arange(10))
    write_daily_nc(train_dir / "pr.nc", "pr", 100 + np.arange(10))
    write_daily_nc(mask_dir / "tas_mask.nc", "tas", np.ones(10))
    write_daily_nc(mask_dir / "pr_mask.nc", "pr", np.ones(10))

    setup_cfg(
        time_encoding=True,
        n_target_data=1,
        out_channels=1,
        data_types=["tas", "pr"],
    )
    loader = NetCDFLoader(
        str(tmp_path),
        ["tas.nc", "pr.nc"],
        str(mask_dir),
        ["tas_mask.nc", "pr_mask.nc"],
        "train",
        ["tas", "pr"],
        [0, 0],
    )
    masked, masks, gt, _ = loader[3]
    # input entry gets 1 variable + 2 time channels; the target does not
    assert masked.shape == (1, 3, 2, 3)
    assert masks.shape == (1, 3, 2, 3)
    assert gt.shape == (1, 1, 2, 3)
    assert gt[0, 0, 0, 0].item() == 103.0


def test_time_encoding_appended_once_after_all_inputs(tmp_path):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    names = ["tas_in", "td_in", "tas", "td"]
    for k, var in enumerate(names):
        write_daily_nc(train_dir / f"{var}.nc", var, 100 * k + np.arange(10))
        write_daily_nc(mask_dir / f"{var}_mask.nc", var, np.ones(10))

    setup_cfg(
        time_encoding=True,
        n_target_data=2,
        out_channels=2,
        data_types=names,
        min_bounds=[-np.inf, -np.inf],
        max_bounds=[np.inf, np.inf],
    )
    loader = NetCDFLoader(
        str(tmp_path),
        [f"{v}.nc" for v in names],
        str(mask_dir),
        [f"{v}_mask.nc" for v in names],
        "train",
        names,
        [0, 0],
    )
    masked, masks, gt, _ = loader[3]
    # [tas_in, td_in, sin, cos]: input channel c still belongs to target c,
    # the time channels come once at the end and the targets get none
    assert masked.shape == (1, 4, 2, 3)
    assert masks.shape == (1, 4, 2, 3)
    assert gt.shape == (1, 2, 2, 3)
    assert masked[0, 0, 0, 0].item() == 3.0
    assert masked[0, 1, 0, 0].item() == 103.0
    angle = expected_angle(4, 366)
    assert np.isclose(masked[0, 2, 0, 0].item(), np.sin(angle), atol=1e-6)
    assert np.isclose(masked[0, 3, 0, 0].item(), np.cos(angle), atol=1e-6)
    assert torch.all(masks[0, 2:] == 1)
    assert gt[0, 0, 0, 0].item() == 203.0
    assert gt[0, 1, 0, 0].item() == 303.0


def test_time_encoding_model_forward(tmp_path):
    from climatereconstructionai.model.net import CRAINet
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    write_daily_nc(train_dir / "tas.nc", "tas", np.arange(40), height=16, width=16)
    write_daily_nc(mask_dir / "tas_mask.nc", "tas", np.ones(40), height=16, width=16)

    setup_cfg(time_encoding=True)
    loader = NetCDFLoader(
        str(tmp_path),
        ["tas.nc"],
        str(mask_dir),
        ["tas_mask.nc"],
        "train",
        ["tas"],
        [0, 0],
    )
    masked, masks, _, _ = loader[0]
    assert masked.shape == (1, 3, 16, 16)
    image = torch.stack([loader[0][0], loader[1][0]], dim=0)
    mask = torch.stack([loader[0][1], loader[1][1]], dim=0)
    model = CRAINet(
        img_size=(16, 16),
        enc_dec_layers=2,
        pool_layers=1,
        in_channels=cfg.n_channel_steps + cfg.n_time_channels,
        out_channels=1,
        bounds=np.array([[-np.inf, np.inf]]),
    )
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 16, 16)
    assert torch.isfinite(out).all()


def test_time_encoding_model_forward_with_fusion(tmp_path):
    from climatereconstructionai.model.net import CRAINet
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    names = ["tas_in", "ua_in", "tas"]
    for var in names:
        write_daily_nc(train_dir / f"{var}.nc", var, np.arange(40), height=16, width=16)
        write_daily_nc(mask_dir / f"{var}_mask.nc", var, np.ones(40), height=16, width=16)

    setup_cfg(time_encoding=True, n_target_data=1, data_types=names)
    loader = NetCDFLoader(
        str(tmp_path),
        [f"{v}.nc" for v in names],
        str(mask_dir),
        [f"{v}_mask.nc" for v in names],
        "train",
        names,
        [0, 0],
    )
    image = torch.stack([loader[0][0], loader[1][0]], dim=0)
    mask = torch.stack([loader[0][1], loader[1][1]], dim=0)
    assert image.shape == (2, 1, 4, 16, 16)
    # as in train.py: the second input and the time channels form the fusion stream
    model = CRAINet(
        img_size=(16, 16),
        enc_dec_layers=2,
        pool_layers=1,
        in_channels=cfg.n_channel_steps,
        out_channels=1,
        fusion_img_size=(16, 16),
        fusion_enc_layers=2,
        fusion_pool_layers=1,
        fusion_in_channels=1 * cfg.n_channel_steps + cfg.n_time_channels,
        bounds=np.array([[-np.inf, np.inf]]),
    )
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 16, 16)
    assert torch.isfinite(out).all()


def test_time_encoding_only_first_input_needs_calendar(tmp_path):
    # masks, steady masks and static fields may lack a decodable calendar;
    # only the first input entry defines the time-of-year channels
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir()
    mask_dir.mkdir()
    write_daily_nc(train_dir / "tas.nc", "tas", np.arange(24))
    write_numeric_nc(train_dir / "orog.nc", "orog", 24)
    write_numeric_nc(mask_dir / "tas_mask.nc", "tas", 24)
    write_numeric_nc(mask_dir / "orog_mask.nc", "orog", 24)

    setup_cfg(time_encoding=True, data_types=["tas", "orog"])
    loader = NetCDFLoader(
        str(tmp_path),
        ["tas.nc", "orog.nc"],
        str(mask_dir),
        ["tas_mask.nc", "orog_mask.nc"],
        "train",
        ["tas", "orog"],
        [0, 0],
    )
    masked, masks, _, _ = loader[10]
    # tas, orog, then sin/cos of 2000-01-11 (day-of-year 11)
    assert masked.shape == (1, 4, 2, 3)
    angle = expected_angle(11, 366)
    assert np.isclose(masked[0, 2, 0, 0].item(), np.sin(angle), atol=1e-6)
    assert np.isclose(masked[0, 3, 0, 0].item(), np.cos(angle), atol=1e-6)


def test_static_entries_first_use_next_entry_as_reference(tmp_path):
    """--n-static-data: a leading static field (non-decodable time axis of a
    different length) must neither define the sample length nor the
    time-of-year channels."""
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    n = 366
    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir()
    mask_dir.mkdir()
    write_numeric_nc(train_dir / "orog.nc", "orog", 2 * n)
    write_numeric_nc(mask_dir / "orog_mask.nc", "orog", 2 * n)
    write_daily_nc(train_dir / "tas.nc", "tas", np.arange(n))
    write_daily_nc(mask_dir / "tas_mask.nc", "tas", np.ones(n))

    setup_cfg(time_encoding=True, n_static_data=1)
    try:
        loader = NetCDFLoader(
            str(tmp_path),
            ["orog.nc", "tas.nc"],
            str(mask_dir),
            ["orog_mask.nc", "tas_mask.nc"],
            "train",
            ["orog", "tas"],
            [0, 0],
        )
        assert len(loader) == n
        masked, masks, images, _ = loader[100]
        # orog, tas, sin, cos
        assert masked.shape == (1, 4, 2, 3)
        assert masked[0, 1, 0, 0].item() == 100.0
        angle = expected_angle(101, 366)
        assert np.isclose(masked[0, 2, 0, 0].item(), np.sin(angle), atol=1e-6)
        assert np.isclose(masked[0, 3, 0, 0].item(), np.cos(angle), atol=1e-6)
    finally:
        cfg.n_static_data = 0
