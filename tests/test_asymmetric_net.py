"""AsymmetricNet (--asymmetric): masked static pooling, grid geometry and a
forward/backward smoke test over the supported options.

Layout as in training with input_grid="native": the first --n-highres-inputs
entries are the statics on the target grid, the remaining inputs the coarse
predictors, zero-padded at the bottom/right to the target grid (mask 1 in the
padding, see utils/netcdfloader.pad_to_grid).
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from climatereconstructionai import config as cfg
from climatereconstructionai.model.asymmetric_net import AsymmetricNet, _pool

N_STATIC = 2
N_COARSE = 3
STATIC_TYPES = ["orog", "lsm"]
COARSE_TYPES = ["t850", "u850", "z500"]

BASE_CFG = dict(
    device=torch.device("cpu"),
    weights=None,
    global_padding=False,
    attention=False,
    skip_layers=1,
    lstm_steps=None,
    gru_steps=None,
    recurrent_steps=0,
    n_recurrent_steps=1,
    n_channel_steps=1,
    n_filters=None,
    conv_factor=16,
    gnn_layers=0,
    gnn_neighbors=8,
    time_pooling=None,
    target_aggregation="none",
    masked_bn=False,
    disable_first_bn=False,
    decoder_upsample="bilinear",
    multi_gpus=False,
    data_types=STATIC_TYPES + COARSE_TYPES + ["tas"],
    n_target_data=1,
    out_channels=1,
    n_highres_inputs=N_STATIC,
    n_time_channels=0,
    hurdle_data_types=None,
    hurdle_head=None,
    hurdle_threshold=0.1,
    gauss_data_types=None,
    temperature_range=None,
    dewpoint_depression=None,
    precip_log_transform=False,
    normalize_data=False,
    asym_encoder_layers=2,
    asym_up_layers=2,
    asym_bottleneck_blocks=1,
    asym_coarse_factor=None,
    asym_min_channels=8,
    asym_double_conv=False,
    asym_pad_pow2=False,
    asym_static_features=0,
    asym_head_features=0,
    pconv_scaling="mask-sum",
)


@pytest.fixture
def set_cfg(monkeypatch):
    # cfg is module-global: monkeypatch restores every option after the test
    def _set(**overrides):
        for key, value in {**BASE_CFG, **overrides}.items():
            monkeypatch.setattr(cfg, key, value, raising=False)
    return _set


@pytest.fixture(autouse=True)
def _base(set_cfg):
    set_cfg()


def make_model(target=(40, 40), coarse=(4, 4)):
    bounds = np.array([[-np.inf, np.inf]])
    return AsymmetricNet(
        img_size=target,
        coarse_img_size=coarse,
        in_channels_static=N_STATIC * cfg.n_channel_steps,
        in_channels_coarse=N_COARSE * cfg.n_channel_steps,
        out_channels=cfg.out_channels,
        bounds=bounds,
    )


def make_input(target=(40, 40), coarse=(4, 4), batch=2, steps=1, seed=0, sea_cols=0):
    """Statics on the target grid (the last `sea_cols` columns invalid, i.e.
    "sea"), coarse predictors padded bottom/right to the target grid."""
    g = torch.Generator().manual_seed(seed)
    h, w = target
    hc, wc = coarse
    static = torch.randn(batch, steps, N_STATIC, h, w, generator=g)
    static_mask = torch.ones_like(static)
    if sea_cols:
        static_mask[..., -sea_cols:] = 0.0
        static = static * static_mask
    coarse_x = torch.zeros(batch, steps, N_COARSE, h, w)
    coarse_x[..., :hc, :wc] = torch.randn(batch, steps, N_COARSE, hc, wc, generator=g)
    coarse_mask = torch.ones_like(coarse_x)     # loader: padding marked valid
    return torch.cat([static, coarse_x], 2), torch.cat([static_mask, coarse_mask], 2)


# ---------------------------------------------------------------- _pool --

def test_pool_without_holes_is_average_pooling():
    x = torch.randn(2, 1, 3, 20, 20)
    y, m = _pool(x, torch.ones_like(x), (4, 4))
    ref = F.adaptive_avg_pool2d(x.reshape(2, 3, 20, 20), (4, 4)).reshape(2, 1, 3, 4, 4)
    assert torch.allclose(y, ref, atol=1e-6)
    assert (m == 1).all()


def test_pool_is_mean_over_valid_cells_only():
    # a 10x10 coarse cell with 30 % "land" at 500 m: the pooled value must be
    # 500 (the mean over land), not 150 (land and zeroed sea averaged)
    x = torch.full((1, 1, 1, 10, 10), 500.0)
    mask = torch.zeros_like(x)
    mask[..., :3] = 1.0
    y, m = _pool(x * mask, mask, (1, 1))
    assert torch.allclose(y, torch.tensor(500.0))
    assert m.item() == 1.0


def test_pool_fully_invalid_cell_is_zero_and_masked():
    x = torch.randn(1, 1, 1, 8, 8)
    mask = torch.ones_like(x)
    mask[..., :4, :4] = 0.0                     # one 4x4 block entirely invalid
    y, m = _pool(x, mask, (2, 2))
    assert y[..., 0, 0].item() == 0.0 and m[..., 0, 0].item() == 0.0
    assert (m[..., 0, 1] == 1).all() and (m[..., 1, :] == 1).all()


def test_pool_ignores_values_under_the_mask():
    x = torch.randn(1, 1, 2, 12, 12)
    mask = (torch.rand(1, 1, 2, 12, 12) > 0.4).float()
    y_a, _ = _pool(x, mask, (3, 3))
    y_b, _ = _pool(torch.where(mask > 0, x, torch.full_like(x, 1e4)), mask, (3, 3))
    assert torch.allclose(y_a, y_b, atol=1e-4)


# ------------------------------------------------------------- geometry --

def test_up_sizes_and_alignment(set_cfg):
    # 2 deg -> 0.1 deg (factor 20) on the ger16 box: 3 stages are all integer
    # multiples of the coarse grid, 4 stages start with a x2.5 step
    model3 = None
    for n_up, expected in ((3, [(40, 40), (80, 80), (160, 160)]),
                           (4, [(20, 20), (40, 40), (80, 80), (160, 160)])):
        set_cfg(asym_up_layers=n_up)
        model = make_model(target=(160, 160), coarse=(8, 8))
        assert model.up_sizes == expected
        if n_up == 3:
            model3 = model
    assert all(h % 8 == 0 and w % 8 == 0 for h, w in model3.up_sizes)


def test_too_many_up_layers_raise(set_cfg):
    # 160 / 2**5 = 5 < 8: the first stage would downsample the coarse grid
    set_cfg(asym_up_layers=6)
    with pytest.raises(ValueError, match="at most 5 stages"):
        make_model(target=(160, 160), coarse=(8, 8))
    set_cfg(asym_up_layers=5)
    assert make_model(target=(160, 160), coarse=(8, 8)).up_sizes[0] == (10, 10)


def test_coarse_larger_than_target_raises():
    with pytest.raises(ValueError, match="must not be larger"):
        make_model(target=(8, 8), coarse=(10, 10))


# ---------------------------------------------------------------- smoke --

SMOKE_CASES = {
    "default": {},
    "double_conv": dict(asym_double_conv=True),
    "static_features": dict(asym_static_features=4),
    "deeper_encoder": dict(asym_encoder_layers=3, asym_bottleneck_blocks=2),
    "no_bottleneck": dict(asym_bottleneck_blocks=0),
    "gnn": dict(gnn_layers=1),
    "nearest_upsample": dict(decoder_upsample="nearest"),
    "lstm": dict(lstm_steps=2, recurrent_steps=2, n_recurrent_steps=2),
    "head_features": dict(asym_head_features=8),
    "window_scaling": dict(pconv_scaling="window", asym_double_conv=True,
                           asym_static_features=4, asym_head_features=8),
    "reference_like": dict(asym_double_conv=True, asym_pad_pow2=True,
                           asym_static_features=4, asym_encoder_layers=3, gnn_layers=1),
}


@pytest.mark.parametrize("pad_pow2", [False, True])
@pytest.mark.parametrize("case", list(SMOKE_CASES))
def test_forward_backward(set_cfg, case, pad_pow2):
    overrides = dict(SMOKE_CASES[case])
    overrides["asym_pad_pow2"] = pad_pow2 or overrides.get("asym_pad_pow2", False)
    set_cfg(**overrides)
    steps = cfg.n_recurrent_steps
    # non-power-of-two coarse grid (5 x 6 -> 50 x 60, factor 10) so that
    # --asym-pad-pow2 actually pads
    target, coarse = (50, 60), (5, 6)
    model = make_model(target, coarse)
    inp, mask = make_input(target, coarse, steps=steps, sea_cols=7)
    out = model(inp, mask)
    assert out.shape == (2, steps, 1, *target)
    assert torch.isfinite(out).all()
    out.mean().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("mode,channels", [("direct", 3), ("features", 3)])
def test_hurdle_head(set_cfg, mode, channels):
    set_cfg(data_types=STATIC_TYPES + COARSE_TYPES + ["pr"],
            hurdle_data_types=["pr"], hurdle_head=mode)
    model = make_model()
    assert model.hurdle_head is not None
    inp, mask = make_input()
    out = model(inp, mask)
    assert out.shape == (2, 1, channels, 40, 40)
    assert torch.isfinite(out).all()


# ------------------------------------------------------ input contracts --

def test_padding_region_is_ignored():
    # the loader pads the coarse predictors bottom/right; whatever is there
    # must not reach the output
    model = make_model().eval()
    inp, mask = make_input()
    garbage = inp.clone()
    garbage[:, :, N_STATIC:, 4:, :] = 1e3
    garbage[:, :, N_STATIC:, :, 4:] = -1e3
    with torch.no_grad():
        assert torch.allclose(model(inp, mask), model(garbage, mask), atol=1e-5)


def test_static_values_under_the_mask_are_ignored():
    # coast: values of the statics at invalid (sea) cells must not change the
    # prediction (they did before the masked mean pooling)
    model = make_model().eval()
    inp, mask = make_input(sea_cols=13)
    other = inp.clone()
    sea = mask[:, :, :N_STATIC] == 0
    other[:, :, :N_STATIC][sea] = 1e3
    with torch.no_grad():
        a, b = model(inp, mask), model(other, mask)
    land = mask[:, :, :1].expand_as(a) > 0
    assert torch.allclose(a[land], b[land], atol=1e-4)


def test_channel_mismatch_raises():
    model = make_model()
    inp, mask = make_input()
    with pytest.raises(AssertionError, match="do not match the model"):
        model(inp[:, :, :-1], mask[:, :, :-1])


def test_time_pooling_default_string_none_is_off(set_cfg):
    # the argparse default of --time-pooling is the string "none" (not None):
    # it must not trip the "--asymmetric does not support --time-pooling" assert
    set_cfg(time_pooling="none")
    make_model()
    set_cfg(time_pooling="mean")
    with pytest.raises(AssertionError, match="time-pooling"):
        make_model()


# ------------------------------------------- --pconv-scaling / head features --

def _pconv(set_cfg, scaling):
    from climatereconstructionai.model.partial_conv_module import PConvBlock
    set_cfg(pconv_scaling=scaling)
    torch.manual_seed(0)
    return PConvBlock(4, 5, (3, 3), (1, 1), (1, 1), (1, 1), 1, True, None, False)


def test_window_scaling_is_plain_conv_where_valid(set_cfg):
    blk = _pconv(set_cfg, "window")
    x = torch.randn(2, 4, 9, 9)
    out, m = blk(x, torch.ones_like(x))
    ref = F.conv2d(F.pad(x, (1, 1, 1, 1)), blk.input_conv.weight, blk.input_conv.bias)
    inner = (slice(None), slice(None), slice(1, -1), slice(1, -1))
    assert torch.allclose(out[inner], ref[inner], atol=1e-5)
    assert (m == 1).all()


def test_window_scaling_is_mask_sum_times_window(set_cfg):
    x = torch.randn(2, 4, 9, 9)
    mask = (torch.rand(2, 4, 9, 9) > 0.3).float()
    a, _ = _pconv(set_cfg, "mask-sum")(x, mask)
    blk = _pconv(set_cfg, "window")
    b, _ = blk(x, mask)
    bias = blk.input_conv.bias.view(1, -1, 1, 1)
    valid = b != 0
    assert torch.allclose(((b - bias) / 36)[valid], (a - bias)[valid], atol=1e-5)


def test_window_scaling_keeps_signal_through_the_net(set_cfg):
    # mask-sum: the signal shrinks ~1/(C*9) per layer and BN (eps 1e-5) cannot
    # restore it; window: BN sees unit-scale activations everywhere
    stds = {}
    for scaling in ("mask-sum", "window"):
        set_cfg(pconv_scaling=scaling, conv_factor=64, asym_min_channels=16,
                asym_bottleneck_blocks=2, asym_double_conv=True)
        model = make_model(target=(40, 40), coarse=(4, 4)).train()
        seen = []
        hooks = [mod.register_forward_hook(lambda _m, i, o: seen.append(i[0].std().item()))
                 for mod in model.modules() if isinstance(mod, torch.nn.BatchNorm2d)]
        inp, mask = make_input()
        model(inp, mask)
        for h in hooks:
            h.remove()
        stds[scaling] = min(seen)
    assert stds["mask-sum"] < 1e-3 < 0.05 < stds["window"]


def _fine_detail_effect(model, coarse_seed):
    """Change of the output by a fine-scale static pattern that averages out
    on every 2x2 block, for the weather state drawn with coarse_seed."""
    inp, mask = make_input(seed=coarse_seed)
    g = torch.Generator().manual_seed(7)
    d = torch.randn(1, 1, N_STATIC, 20, 20, generator=g)
    d = d.repeat_interleave(2, -1).repeat_interleave(2, -2)
    d[..., 1::2] *= -1
    other = inp.clone()
    other[:, :, :N_STATIC] += d
    with torch.no_grad():
        return model(other, mask) - model(inp, mask)


@pytest.mark.parametrize("head_features", [0, 8])
def test_head_features_make_terrain_effect_weather_dependent(set_cfg, head_features):
    # window scaling: with mask-sum the weather signal is ~0 at initialisation
    set_cfg(asym_head_features=head_features, pconv_scaling="window")
    model = make_model().eval()
    e1, e2 = _fine_detail_effect(model, 1), _fine_detail_effect(model, 2)
    rel = (e1 - e2).abs().max() / e1.abs().max()
    if head_features:
        assert rel > 1e-3       # nonlinear: the terrain pattern depends on the weather
    else:
        assert rel < 1e-4       # linear last stage: the same pattern every day


def test_head_features_shape_and_gauss_head(set_cfg):
    set_cfg(asym_head_features=8, data_types=STATIC_TYPES + COARSE_TYPES + ["tas"],
            gauss_data_types=["tas"])
    model = make_model()
    assert model.head_proj.in_channels == 8 and model.head_proj.out_channels == 2
    inp, mask = make_input()
    out = model(inp, mask)
    assert out.shape == (2, 1, 2, 40, 40) and torch.isfinite(out).all()


def test_head_features_reject_hurdle_feature_head(set_cfg):
    set_cfg(asym_head_features=8, data_types=STATIC_TYPES + COARSE_TYPES + ["pr"],
            hurdle_data_types=["pr"], hurdle_head="features")
    with pytest.raises(AssertionError, match="hurdle-head features"):
        make_model()
