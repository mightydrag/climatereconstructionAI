import numpy as np
import pytest
import torch
import xarray as xr

from climatereconstructionai import config as cfg


FINE = (40, 60)  # target grid, e.g. 4 x 6 deg at 0.1 deg
FACTOR = 20  # 2 deg -> 0.1 deg, coarse grid 2 x 3


@pytest.fixture(autouse=True)
def reset_coarse_to_fine():
    # the config is module-global: do not leak --coarse-to-fine into other tests
    yield
    cfg.coarse_to_fine = False


def setup_cfg(**overrides):
    cfg.device = torch.device("cpu")
    cfg.lstm_steps = None
    cfg.gru_steps = None
    cfg.channel_steps = None
    cfg.recurrent_steps = 0
    cfg.n_recurrent_steps = 1
    cfg.n_channel_steps = 1
    cfg.target_aggregation = "none"
    cfg.time_pooling = "none"
    cfg.n_target_data = 1
    cfg.out_channels = 1
    cfg.data_types = ["2t", "msl", "u", "orog", "lsm", "2tmax"]
    cfg.hurdle_data_types = None
    cfg.temperature_range = None
    cfg.dewpoint_depression = None
    cfg.coarse_to_fine = True
    cfg.coarse_factor = FACTOR
    cfg.n_static_data = 2
    cfg.c2f_width = 8
    cfg.c2f_depth = 1
    cfg.c2f_upsample_factors = None
    for key, value in overrides.items():
        setattr(cfg, key, value)


def make_model(n_input_streams=5, n_targets=1, **kwargs):
    from climatereconstructionai.model.coarse_to_fine import CoarseToFineNet

    bounds = np.array([[-np.inf, np.inf]] * n_targets)
    return CoarseToFineNet(
        fine_size=FINE, n_input_streams=n_input_streams, out_channels=n_targets,
        bounds=bounds, **kwargs
    )


def coarse_block_input(b, t, c, generator):
    # inputs that are constant over each 20 x 20 block, like 2 deg values on
    # the 0.1 deg grid
    from climatereconstructionai.utils.netcdfloader import block_upsample

    coarse = torch.randn(b, t, c, FINE[0] // FACTOR, FINE[1] // FACTOR, generator=generator)
    return block_upsample(coarse, FINE)


def test_prime_factors():
    from climatereconstructionai.model.coarse_to_fine import prime_factors

    assert prime_factors(20) == [2, 2, 5]
    assert prime_factors(16) == [2, 2, 2, 2]
    assert prime_factors(40) == [2, 2, 2, 5]
    assert prime_factors(7) == [7]
    assert prime_factors(1) == [1]


def test_max_coarse_depth():
    from climatereconstructionai.model.coarse_to_fine import max_coarse_depth

    assert max_coarse_depth((8, 12)) == 3  # 42-58N, 0-24E at 2 deg
    assert max_coarse_depth((5, 6)) == 3  # 46-56N, 4-16E at 2 deg
    assert max_coarse_depth((2, 3)) == 1
    assert max_coarse_depth((1, 4)) == 0


def test_block_upsample_and_masked_pool_round_trip():
    from climatereconstructionai.model.coarse_to_fine import masked_area_pool
    from climatereconstructionai.utils.netcdfloader import block_upsample

    g = torch.Generator().manual_seed(0)
    coarse = torch.randn(2, 3, 2, 3, generator=g)
    fine = block_upsample(coarse, FINE)
    assert fine.shape == (2, 3) + FINE
    assert torch.equal(fine[:, :, :20, :20], coarse[:, :, :1, :1].expand(-1, -1, 20, 20))

    # invalid cells (mask 0) with garbage values do not change the block mean
    mask = torch.ones_like(fine)
    mask[:, :, 3:7, 5:9] = 0.0
    fine_dirty = fine.clone()
    fine_dirty[:, :, 3:7, 5:9] = 1e4
    assert torch.allclose(masked_area_pool(fine_dirty, mask, FACTOR), coarse, atol=1e-5)


def test_block_upsample_rejects_misaligned_grid():
    from climatereconstructionai.utils.netcdfloader import block_upsample

    with pytest.raises(ValueError):
        block_upsample(torch.zeros(1, 3, 4), (40, 60))


def test_forward_shape_with_lstm_window():
    setup_cfg(lstm_steps=[1, 1], recurrent_steps=1, n_recurrent_steps=3)
    model = make_model()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 3, 5, *FINE, generator=g)
    out = model(x, torch.ones_like(x))
    # one prediction, repeated over the window so output[:, recurrent_steps]
    # is the prediction for the center step
    assert out.shape == (2, 3, 1) + FINE
    assert torch.equal(out[:, 0], out[:, 1])
    assert torch.isfinite(out).all()


def test_forward_shape_with_target_aggregation():
    setup_cfg(lstm_steps=[0, 7], recurrent_steps=0, n_recurrent_steps=8, target_aggregation="sum")
    model = make_model()
    x = torch.randn(2, 8, 5, *FINE)
    out = model(x, torch.ones_like(x))
    # a single (aggregated) field: summing over the time axis is the identity
    assert out.shape == (2, 1, 1) + FINE


def test_forward_shape_with_channel_steps():
    # --channel-steps 1,1: (B, 1, n_streams * 3, H, W), streams contiguous
    setup_cfg(channel_steps=[1, 1], n_channel_steps=3)
    model = make_model()
    x = torch.randn(2, 1, 5 * 3, *FINE)
    out = model(x, torch.ones_like(x))
    assert out.shape == (2, 1, 1) + FINE


def test_dynamic_inputs_only_enter_on_the_coarse_grid():
    # changing a dynamic input inside a 2 deg block without changing the block
    # mean must not change the output
    setup_cfg()
    model = make_model().eval()
    g = torch.Generator().manual_seed(2)
    x = coarse_block_input(1, 1, 5, g)
    mask = torch.ones_like(x)
    x2 = x.clone()
    x2[0, 0, 0, 3, 4] += 1.0
    x2[0, 0, 0, 10, 12] -= 1.0  # same block, mean unchanged
    with torch.no_grad():
        assert torch.allclose(model(x, mask), model(x2, mask), atol=1e-5)


def test_static_fields_reach_the_fine_grid():
    # a single-pixel change of a static field (e.g. orography) changes the
    # output at that pixel: it is injected at full resolution
    setup_cfg()
    model = make_model().eval()
    g = torch.Generator().manual_seed(3)
    x = coarse_block_input(1, 1, 5, g)
    x[:, :, 3:] = torch.randn(1, 1, 2, *FINE, generator=g)  # static streams vary at fine scale
    mask = torch.ones_like(x)
    x2 = x.clone()
    x2[0, 0, 3, 25, 31] += 5.0
    with torch.no_grad():
        out, out2 = model(x, mask), model(x2, mask)
    assert not torch.allclose(out[0, 0, 0, 25, 31], out2[0, 0, 0, 25, 31])


def test_without_static_fields():
    setup_cfg(n_static_data=0, data_types=["2t", "msl", "2tmax"])
    model = make_model(n_input_streams=2)
    x = torch.randn(2, 1, 2, *FINE)
    assert model(x, torch.ones_like(x)).shape == (2, 1, 1) + FINE


def test_hurdle_head_output():
    setup_cfg(data_types=["2t", "msl", "u", "orog", "lsm", "tp"], hurdle_data_types=["tp"])
    model = make_model()
    x = torch.randn(2, 1, 5, *FINE)
    out = model(x, torch.ones_like(x))
    # occurrence logit, gamma shape, conditional mean
    assert out.shape == (2, 1, 3) + FINE
    assert (out[:, :, 1] > 0).all() and (out[:, :, 2] > 0).all()


def test_custom_upsample_factors_and_validation():
    setup_cfg()
    model = make_model(upsample_factors=[4, 5])
    assert model.stage_sizes() == [(8, 12), FINE]
    with pytest.raises(AssertionError):
        make_model(upsample_factors=[2, 5])  # product 10 != 20
    with pytest.raises(AssertionError):
        make_model(depth=2)  # 2 x 3 coarse grid allows a single pooling
    with pytest.raises(AssertionError):
        make_model(n_static=5)  # no dynamic input left


def test_training_reduces_loss():
    torch.manual_seed(0)
    setup_cfg()
    model = make_model()
    g = torch.Generator().manual_seed(4)
    x = coarse_block_input(4, 1, 5, g)
    x[:, :, 3:] = torch.randn(4, 1, 2, *FINE, generator=g)
    # target: coarse driver plus a fine-scale term from the first static field
    target = x[:, :, :1] + 0.5 * x[:, :, 3:4]
    mask = torch.ones_like(x)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        loss = torch.nn.functional.l1_loss(model(x, mask), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < losses[0]


def test_build_model_selection_and_fusion_depth():
    from climatereconstructionai.model.build import build_model, fusion_layer_count
    from climatereconstructionai.model.coarse_to_fine import CoarseToFineNet

    assert fusion_layer_count([5]) == 5
    assert fusion_layer_count([5, 3]) == 3

    setup_cfg()
    bounds = np.array([[-np.inf, np.inf]])
    # native sizes: three 2 deg inputs, two 0.1 deg static fields, 0.1 deg target
    image_sizes = [(2, 3)] * 3 + [FINE] * 3
    model = build_model(image_sizes, bounds)
    assert isinstance(model, CoarseToFineNet)
    assert model.fine_size == FINE and model.coarse_size == (2, 3)


def write_nc(path, var, data):
    ds = xr.Dataset(
        {var: (("time", "lat", "lon"), data)},
        coords={
            "time": np.arange(data.shape[0]),
            "lat": np.arange(data.shape[1]),
            "lon": np.arange(data.shape[2]),
        },
    )
    ds.to_netcdf(path)


def test_loader_block_replicates_coarse_inputs(tmp_path):
    from climatereconstructionai.utils.netcdfloader import NetCDFLoader

    rng = np.random.default_rng(0)
    n_days, factor = 4, 2
    tas = rng.random((n_days, 2, 3)).astype("float32")  # coarse input
    orog = rng.random((n_days, 4, 6)).astype("float32")  # static, target grid
    pr = rng.random((n_days, 4, 6)).astype("float32")  # target
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    write_nc(train_dir / "tas.nc", "tas", tas)
    write_nc(train_dir / "orog.nc", "orog", orog)
    write_nc(train_dir / "pr.nc", "pr", pr)

    setup_cfg(
        data_types=["tas", "orog", "pr"], coarse_factor=factor, n_static_data=1,
        loop_random_seed=0, shuffle_masks=False, normalize_data=False,
        precip_log_transform=False, lazy_load=False, dataset_name=None,
        input_months=None, qdm_input_file=None, min_bounds=[-np.inf], max_bounds=[np.inf],
    )
    loader = NetCDFLoader(
        str(tmp_path), ["tas.nc", "orog.nc", "pr.nc"], str(tmp_path), None,
        "train", ["tas", "orog", "pr"], [0, 0],
    )
    image, mask, gt, _ = loader[2]
    assert image.shape == (1, 2, 4, 6) and mask.shape == (1, 2, 4, 6)
    assert np.allclose(image[0, 0].numpy(), np.kron(tas[2], np.ones((factor, factor))))
    assert np.allclose(image[0, 1].numpy(), orog[2])
    assert np.allclose(gt[0, 0].numpy(), pr[2])
