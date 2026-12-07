"""Fusion inputs on their native, coarser grid (multi-resolution inputs).

The first --data-types entry (primary input) and the targets live on the
high-resolution grid; all further inputs (the fusion stream) may live on one
coarser grid. The loader zero-pads them to the primary grid so every input
shares one tensor, CRAINet crops them back and concatenates them at the
encoder level whose grid matches.
"""
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from climatereconstructionai import config as cfg


@pytest.fixture(autouse=True)
def fusion_cfg(monkeypatch):
    # cfg is module-global state shared by all tests: restore the fusion
    # options afterwards so other tests keep the default (level 0) fusion
    monkeypatch.setattr(cfg, "fusion_level", None, raising=False)
    monkeypatch.setattr(cfg, "fusion_resize", "nearest", raising=False)
    monkeypatch.setattr(cfg, "n_highres_inputs", 1, raising=False)
    yield


def setup_cfg(**overrides):
    cfg.loop_random_seed = 3
    cfg.shuffle_masks = False
    cfg.n_target_data = 1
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
    cfg.data_types = ["orog", "tas", "tas_hr"]
    cfg.channel_steps = None
    cfg.lstm_steps = None
    cfg.gru_steps = None
    cfg.gamma_data_types = None
    cfg.hurdle_data_types = None
    cfg.input_months = None
    cfg.time_encoding = False
    cfg.time_encoding_harmonics = 1
    cfg.n_time_channels = 0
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


def write_nc(path, var, values, height, width):
    time = pd.date_range("2000-01-01", periods=len(values), freq="D")
    data = np.stack([np.full((height, width), v, dtype="float32") for v in values])
    ds = xr.Dataset(
        {var: (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": np.arange(height), "lon": np.arange(width)},
    )
    ds.to_netcdf(path)


def make_loader(tmp_path, sizes, n=6, **overrides):
    """sizes: {data type: (H, W)} in --data-types order (last = target)."""
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    train_dir = tmp_path / "train"
    mask_dir = tmp_path / "masks"
    train_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    names = list(sizes)
    for k, (var, (h, w)) in enumerate(sizes.items()):
        write_nc(train_dir / f"{var}.nc", var, 10 * (k + 1) + np.arange(n), h, w)
        write_nc(mask_dir / f"{var}_mask.nc", var, np.ones(n), h, w)
    setup_cfg(data_types=names, **overrides)
    return NetCDFLoader(
        str(tmp_path),
        [f"{v}.nc" for v in names],
        str(mask_dir),
        [f"{v}_mask.nc" for v in names],
        "train",
        names,
        [0, 0],
    )


# --------------------------------------------------------------------------
# fusion level selection
# --------------------------------------------------------------------------

def test_resolve_fusion_level_same_grid_is_level_zero():
    from climatereconstructionai.model.net import resolve_fusion_level

    assert resolve_fusion_level((16, 16), (16, 16), 3) == (0, None, (16, 16))


def test_resolve_fusion_level_exact_power_of_two():
    from climatereconstructionai.model.net import resolve_fusion_level

    # 0.1 deg primary, 0.8 deg fusion -> level 3 (160 / 8 = 20)
    level, crop, size = resolve_fusion_level((160, 160), (20, 20), 5)
    assert (level, crop, size) == (3, (20, 20), (20, 20))


def test_resolve_fusion_level_non_power_of_two_never_downsamples():
    from climatereconstructionai.model.net import resolve_fusion_level

    # 0.1 deg primary, 2 deg fusion (factor 20): deepest level >= 8 cells is
    # level 4 (10 cells); level 5 (5 cells) would lose information
    level, crop, size = resolve_fusion_level((160, 160), (8, 8), 5)
    assert (level, crop, size) == (4, (8, 8), (10, 10))
    # non-square grids and odd sizes (ceil division like the encoder)
    # levels: 161x120, 81x60, 41x30, 21x15, 11x8
    level, crop, size = resolve_fusion_level((161, 120), (11, 8), 5)
    assert (level, size) == (4, (11, 8))
    level, crop, size = resolve_fusion_level((161, 120), (12, 8), 5)
    assert (level, size) == (3, (21, 15))


def test_resolve_fusion_level_requested_and_errors():
    from climatereconstructionai.model.net import resolve_fusion_level

    assert resolve_fusion_level((160, 160), (8, 8), 5, requested=2)[0] == 2
    with pytest.raises(ValueError):
        resolve_fusion_level((160, 160), (8, 8), 5, requested=5)
    with pytest.raises(ValueError):
        resolve_fusion_level((16, 16), (16, 16), 3, requested=1)
    with pytest.raises(ValueError):
        resolve_fusion_level((16, 16), (32, 8), 3)


# --------------------------------------------------------------------------
# loader
# --------------------------------------------------------------------------

def test_loader_pads_coarse_fusion_inputs(tmp_path):
    loader = make_loader(
        tmp_path, {"orog": (16, 16), "tas": (4, 4), "tas_hr": (16, 16)}
    )
    assert loader.fusion_size == (4, 4)
    masked, masks, gt, _ = loader[2]
    assert masked.shape == (1, 2, 16, 16)
    assert masks.shape == (1, 2, 16, 16)
    assert gt.shape == (1, 1, 16, 16)
    # primary input untouched
    assert torch.all(masked[0, 0] == 12)
    # coarse values top-left, zero padding elsewhere, padded mask valid
    assert torch.all(masked[0, 1, :4, :4] == 22)
    assert torch.all(masked[0, 1, 4:, :] == 0)
    assert torch.all(masked[0, 1, :, 4:] == 0)
    assert torch.all(masks[0, 1] == 1)
    assert torch.all(gt[0, 0] == 32)


def test_loader_same_grid_unchanged(tmp_path):
    loader = make_loader(
        tmp_path, {"orog": (8, 8), "tas": (8, 8), "tas_hr": (8, 8)}
    )
    assert loader.fusion_size is None
    masked, _, _, _ = loader[0]
    assert masked.shape == (1, 2, 8, 8)


def test_loader_rejects_mixed_fusion_grids(tmp_path):
    with pytest.raises(ValueError, match="share one grid"):
        make_loader(
            tmp_path,
            {"orog": (16, 16), "tas": (4, 4), "pr": (8, 8), "tas_hr": (16, 16)},
        )


def test_loader_rejects_coarse_primary(tmp_path):
    with pytest.raises(ValueError, match="list the high-resolution input first"):
        make_loader(tmp_path, {"tas": (4, 4), "orog": (16, 16), "tas_hr": (4, 4)})


def test_loader_rejects_target_off_primary_grid(tmp_path):
    with pytest.raises(ValueError, match="targets must be on the primary grid"):
        make_loader(tmp_path, {"orog": (16, 16), "tas": (4, 4), "tas_hr": (8, 8)})


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

def build_model(img_size, fusion_size, enc=2, pool=1, fusion_channels=1, highres_channels=1):
    from climatereconstructionai.model.net import CRAINet

    return CRAINet(
        img_size=img_size,
        enc_dec_layers=enc,
        pool_layers=pool,
        in_channels=highres_channels,
        out_channels=1,
        fusion_img_size=fusion_size,
        fusion_enc_layers=enc,
        fusion_pool_layers=pool,
        fusion_in_channels=fusion_channels,
        bounds=np.array([[-np.inf, np.inf]]),
    )


def padded_batch(img_size, fusion_size, batch=2, fusion_channels=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    image = torch.zeros(batch, 1, 1 + fusion_channels, *img_size)
    image[:, :, :1] = torch.randn(batch, 1, 1, *img_size, generator=g)
    image[:, :, 1:, : fusion_size[0], : fusion_size[1]] = torch.randn(
        batch, 1, fusion_channels, *fusion_size, generator=g
    )
    mask = torch.ones_like(image)
    return image, mask


def test_crainet_coarse_fusion_exact_level():
    setup_cfg()
    # 16x16 primary, 4x4 fusion, depth 3 -> fusion joins encoder level 2
    model = build_model((16, 16), (4, 4))
    assert model.fusion_level == 2
    assert model.channel_fusion_depth == 1
    image, mask = padded_batch((16, 16), (4, 4))
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 16, 16)
    assert torch.isfinite(out).all()
    out.sum().backward()


def test_crainet_coarse_fusion_ignores_padding():
    setup_cfg()
    model = build_model((16, 16), (4, 4)).eval()
    image, mask = padded_batch((16, 16), (4, 4))
    with torch.no_grad():
        ref = model(image, mask)
        image[:, :, 1:, 4:, :] = 123.0
        image[:, :, 1:, :, 4:] = -7.0
        out = model(image, mask)
    assert torch.allclose(ref, out)


def test_crainet_coarse_fusion_uses_fusion_values():
    setup_cfg()
    model = build_model((16, 16), (4, 4)).eval()
    image, mask = padded_batch((16, 16), (4, 4))
    with torch.no_grad():
        ref = model(image, mask)
        image[:, :, 1:, :4, :4] += 1.0
        out = model(image, mask)
    assert not torch.allclose(ref, out)


@pytest.mark.parametrize("resize", ["nearest", "bilinear"])
def test_crainet_coarse_fusion_resized_to_level(resize):
    # 20x20 primary, 3x3 fusion: level sizes 20, 10, 5 -> level 2, 3 -> 5
    setup_cfg(fusion_resize=resize)
    model = build_model((20, 20), (3, 3), fusion_channels=2)
    assert model.fusion_level == 2
    image, mask = padded_batch((20, 20), (3, 3), fusion_channels=2)
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 20, 20)
    assert torch.isfinite(out).all()


def test_crainet_fusion_level_override():
    setup_cfg(fusion_level=1)
    model = build_model((16, 16), (4, 4))
    assert model.fusion_level == 1
    image, mask = padded_batch((16, 16), (4, 4))
    assert model(image, mask).shape == (2, 1, 1, 16, 16)


def test_crainet_coarse_fusion_with_time_pooling():
    setup_cfg(target_aggregation="sum", time_pooling="mean")
    cfg.lstm_steps = [1, 1]
    cfg.recurrent_steps = 1
    cfg.n_recurrent_steps = 3
    model = build_model((16, 16), (4, 4))
    g = torch.Generator().manual_seed(0)
    image = torch.randn(2, 3, 2, 16, 16, generator=g)
    mask = torch.ones_like(image)
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 16, 16)
    assert torch.isfinite(out).all()


def test_crainet_coarse_fusion_rejects_attention():
    setup_cfg(attention=True)
    try:
        with pytest.raises(ValueError, match="attention"):
            build_model((16, 16), (4, 4))
    finally:
        cfg.attention = False


def test_loader_to_model_end_to_end(tmp_path):
    loader = make_loader(
        tmp_path, {"orog": (16, 16), "tas": (4, 4), "tas_hr": (16, 16)}
    )
    image = torch.stack([loader[0][0], loader[1][0]])
    mask = torch.stack([loader[0][1], loader[1][1]])
    # as in train.py / evaluate.py: fusion_img_size = image_sizes[1]
    model = build_model(loader.img_sizes[0], loader.img_sizes[1])
    assert model.fusion_level == 2
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 16, 16)
    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------
# several high-resolution inputs (--n-highres-inputs)
# --------------------------------------------------------------------------

def test_loader_several_highres_inputs(tmp_path):
    loader = make_loader(
        tmp_path,
        {"orog": (16, 16), "lsm": (16, 16), "tas": (4, 4), "tas_hr": (16, 16)},
        n_highres_inputs=2,
    )
    assert loader.fusion_size == (4, 4)
    masked, masks, _, _ = loader[1]
    assert masked.shape == (1, 3, 16, 16)
    # both high-resolution inputs untouched, only the coarse input padded
    assert torch.all(masked[0, 0] == 11)
    assert torch.all(masked[0, 1] == 21)
    assert torch.all(masked[0, 2, :4, :4] == 31)
    assert torch.all(masked[0, 2, 4:] == 0)
    assert torch.all(masks[0, 2] == 1)


def test_loader_highres_inputs_must_share_grid(tmp_path):
    with pytest.raises(ValueError, match="must share the high-resolution grid"):
        make_loader(
            tmp_path,
            {"orog": (16, 16), "tas": (4, 4), "pr": (4, 4), "tas_hr": (16, 16)},
            n_highres_inputs=2,
        )


def test_loader_rejects_too_many_highres_inputs(tmp_path):
    with pytest.raises(ValueError, match="exceeds the number of input entries"):
        make_loader(
            tmp_path,
            {"orog": (16, 16), "tas": (16, 16), "tas_hr": (16, 16)},
            n_highres_inputs=3,
        )


def test_crainet_several_highres_inputs():
    setup_cfg(n_highres_inputs=2)
    model = build_model((16, 16), (4, 4), highres_channels=2).eval()
    assert model.fusion_level == 2
    g = torch.Generator().manual_seed(0)
    image = torch.zeros(2, 1, 3, 16, 16)
    image[:, :, :2] = torch.randn(2, 1, 2, 16, 16, generator=g)
    image[:, :, 2:, :4, :4] = torch.randn(2, 1, 1, 4, 4, generator=g)
    mask = torch.ones_like(image)
    with torch.no_grad():
        ref = model(image, mask)
        assert ref.shape == (2, 1, 1, 16, 16)
        # padding of the coarse channel is ignored ...
        image[:, :, 2:, 4:, :] = 50.0
        assert torch.allclose(ref, model(image, mask))
        # ... while the second high-resolution channel is used at full size
        image[:, :, 1, 10:, 10:] += 1.0
        assert not torch.allclose(ref, model(image, mask))


def test_crainet_all_inputs_highres_without_fusion():
    from climatereconstructionai.model.net import CRAINet

    setup_cfg(n_highres_inputs=2)
    # as in train.py when every input is high-resolution: no fusion stream
    model = CRAINet(
        img_size=(16, 16), enc_dec_layers=2, pool_layers=1,
        in_channels=2, out_channels=1, bounds=np.array([[-np.inf, np.inf]]),
    )
    image = torch.randn(2, 1, 2, 16, 16)
    out = model(image, torch.ones_like(image))
    assert out.shape == (2, 1, 1, 16, 16)


def test_loader_to_model_several_highres_inputs(tmp_path):
    loader = make_loader(
        tmp_path,
        {"orog": (16, 16), "lsm": (16, 16), "tas": (4, 4), "pr": (4, 4), "tas_hr": (16, 16)},
        n_highres_inputs=2,
    )
    image = torch.stack([loader[0][0], loader[1][0]])
    mask = torch.stack([loader[0][1], loader[1][1]])
    # as in train.py / evaluate.py
    n_highres = 2
    model = build_model(
        loader.img_sizes[0], loader.img_sizes[n_highres],
        highres_channels=n_highres, fusion_channels=2,
    )
    out = model(image, mask)
    assert out.shape == (2, 1, 1, 16, 16)
    assert torch.isfinite(out).all()
