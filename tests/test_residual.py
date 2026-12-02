import numpy as np
import torch

from climatereconstructionai import config as cfg
from climatereconstructionai.model.heads import HurdleGammaHead, smooth_coarse
from climatereconstructionai.model.net import CRAINet
from climatereconstructionai.model.temperature_constraints import (
    apply_dewpoint_depression,
    apply_temperature_range,
)
from climatereconstructionai.utils.detrend import TrendAccumulator, detrend_values


def setup_cfg(**overrides):
    cfg.device = torch.device("cpu")
    cfg.weights = None
    cfg.global_padding = False
    cfg.attention = False
    cfg.skip_layers = 1
    cfg.lstm_steps = None
    cfg.gru_steps = None
    cfg.recurrent_steps = 0
    cfg.n_recurrent_steps = 1
    cfg.n_channel_steps = 1
    cfg.channel_steps = None
    cfg.n_filters = None
    cfg.conv_factor = 8
    cfg.gnn_layers = 0
    cfg.time_pooling = "none"
    cfg.target_aggregation = "none"
    cfg.gnn_neighbors = 8
    cfg.masked_bn = False
    cfg.disable_first_bn = False
    cfg.decoder_upsample = "bilinear"
    cfg.multi_gpus = False
    cfg.hurdle_data_types = None
    cfg.hurdle_residual = False
    cfg.temperature_range = None
    cfg.dewpoint_depression = None
    cfg.precip_log_transform = False
    cfg.precip_log_names = ["pr"]
    cfg.normalize_data = False
    cfg.min_bounds = [-np.inf]
    cfg.max_bounds = [np.inf]
    # one coarse input (tas), one target (tas)
    cfg.data_types = ["tas", "tas"]
    cfg.n_target_data = 1
    cfg.out_channels = 1
    cfg.gt_channels = [0]
    cfg.coarse_block = 4
    cfg.residual_data_types = None
    cfg.residual_input_indices = None
    cfg.hide_base_inputs = False
    for key, value in overrides.items():
        setattr(cfg, key, value)


def blocky(coarse, block):
    # coarse values filled blockwise onto the fine grid (as in the CERRA inputs)
    return coarse.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)


def make_model(bounds=None):
    if bounds is None:
        bounds = np.array([[-np.inf, np.inf]])
    return CRAINet(
        img_size=(16, 16),
        enc_dec_layers=2,
        pool_layers=1,
        in_channels=1,
        out_channels=1,
        bounds=bounds,
    )


# --------------------------------------------------------------------------- #
# base field
# --------------------------------------------------------------------------- #
def test_smooth_coarse_constant_field_is_unchanged():
    x = torch.full((2, 1, 16, 16), 3.5)
    out = smooth_coarse(x, 4)
    assert torch.allclose(out, x)


def test_smooth_coarse_recovers_block_means():
    g = torch.Generator().manual_seed(0)
    coarse = torch.randn(1, 1, 4, 4, generator=g)
    out = smooth_coarse(blocky(coarse, 4), 4)
    pooled = torch.nn.functional.avg_pool2d(out, 4)
    # bilinear interpolation keeps the block means up to smoothing at peaks;
    # the field must be smooth (no block edges) and close to the coarse values
    assert out.shape == (1, 1, 16, 16)
    assert torch.allclose(pooled, coarse, atol=0.6)
    jump_blocky = (blocky(coarse, 4)[..., :, 1:] - blocky(coarse, 4)[..., :, :-1]).abs().max()
    jump_smooth = (out[..., :, 1:] - out[..., :, :-1]).abs().max()
    assert jump_smooth < jump_blocky


def test_smooth_coarse_masked_mean_ignores_missing():
    x = torch.full((1, 1, 8, 8), 2.0)
    mask = torch.ones_like(x)
    x[..., :2, :2] = 100.0
    mask[..., :2, :2] = 0.0
    out = smooth_coarse(x, 4, mask)
    assert torch.allclose(out, torch.full_like(out, 2.0))


# --------------------------------------------------------------------------- #
# hurdle head
# --------------------------------------------------------------------------- #
def test_hurdle_head_residual_offsets():
    head = HurdleGammaHead(in_channels=3, n_hurdle=1, residual=True, offset=0.1)
    torch.nn.init.zeros_(head.conv.weight)
    torch.nn.init.zeros_(head.conv.bias)
    coarse = torch.tensor([0.0, 1.0, 10.0]).view(1, 1, 1, 3)
    logit_p, k, mu = head(torch.zeros(1, 3, 1, 3), coarse_up=coarse)
    assert torch.allclose(mu, coarse + 0.1)
    assert torch.allclose(logit_p, torch.log1p(coarse))


def test_hurdle_head_default_keeps_log1p_offset():
    head = HurdleGammaHead(in_channels=3, n_hurdle=1)
    assert head.occ_slope is None
    torch.nn.init.zeros_(head.conv.weight)
    torch.nn.init.zeros_(head.conv.bias)
    coarse = torch.tensor([0.0, 3.0]).view(1, 1, 1, 2)
    logit_p, _, mu = head(torch.zeros(1, 3, 1, 2), coarse_up=coarse)
    assert torch.allclose(mu, coarse + 1.0)
    assert torch.allclose(logit_p, torch.zeros_like(logit_p))


# --------------------------------------------------------------------------- #
# constraints with a coarse base
# --------------------------------------------------------------------------- #
def test_temperature_range_zero_output_reproduces_base():
    h = torch.zeros(1, 1, 2, 3, 3)
    bmax = torch.full((1, 1, 3, 3), 295.0)
    bmin = torch.full((1, 1, 3, 3), 283.0)
    out = apply_temperature_range(h, 0, 1, [0.0, 0.0], [1.0, 1.0], 5.0, base=(bmax, bmin))
    assert torch.allclose(out[:, :, 0], bmax, atol=1e-3)
    assert torch.allclose(out[:, :, 1], bmin, atol=1e-3)


def test_dewpoint_depression_zero_output_reproduces_base():
    t = torch.full((1, 1, 3, 3), 290.0)
    h = torch.stack([t, torch.zeros_like(t)], dim=2)  # [T (physical), Td raw]
    base_dep = torch.full((1, 1, 3, 3), 4.0)
    out = apply_dewpoint_depression(h, 1, [0], [0.0, 0.0], [1.0, 1.0], 5.0, base_depression=base_dep)
    assert torch.allclose(out[:, :, 1], t - 4.0, atol=1e-3)


# --------------------------------------------------------------------------- #
# CRAINet with --residual-data-types
# --------------------------------------------------------------------------- #
def test_residual_model_registers_base_channel():
    setup_cfg(residual_data_types=["tas"])
    model = make_model()
    assert model.residual_targets == [0]
    assert model.res_in_idx.tolist() == [0]
    assert "residual_scale" in model.state_dict()


def test_add_residual_zero_output_reproduces_base_for_bounded_target():
    setup_cfg(residual_data_types=["tas"], min_bounds=[0.0])
    model = make_model(bounds=np.array([[0.0, np.inf]]))
    base_n = torch.full((1, 1, 1, 4, 4), 2.5)
    h = model._add_residual(torch.zeros(1, 1, 1, 4, 4), base_n)
    out = model.binder.scale(h)
    assert torch.allclose(out, base_n, atol=1e-4)
    assert (model.binder.scale(model._add_residual(torch.full((1, 1, 1, 4, 4), -9.0), base_n)) >= 0).all()


def test_hidden_base_output_moves_with_base():
    # with the base hidden, the network sees no input, so the output changes
    # exactly by the change of the (smooth) base field
    setup_cfg(residual_data_types=["tas"], hide_base_inputs=True)
    model = make_model().eval()
    g = torch.Generator().manual_seed(2)
    coarse = torch.randn(2, 1, 1, 4, 4, generator=g)
    image = blocky(coarse, 4)
    mask = torch.ones_like(image)
    shift = 3.0
    with torch.no_grad():
        out1 = model(image, mask)
        out2 = model(image + shift, mask)
    assert out1.shape == (2, 1, 1, 16, 16)
    assert torch.allclose(out2 - out1, torch.full_like(out1, shift), atol=1e-4)


def test_estimate_residual_scale():
    setup_cfg(residual_data_types=["tas"])
    model = make_model()
    g = torch.Generator().manual_seed(3)
    coarse = torch.full((4, 1, 1, 4, 4), 1.0)
    image = blocky(coarse, 4)
    mask = torch.ones_like(image)
    noise = 0.5 * torch.randn(4, 1, 1, 16, 16, generator=g)
    gt = image + noise
    scale = model.estimate_residual_scale([(image, mask, gt)])
    assert abs(float(scale[0]) - float(noise.std())) < 0.05


# --------------------------------------------------------------------------- #
# detrending
# --------------------------------------------------------------------------- #
def synthetic_years(y0, y1, slope, level, rng, amp=8.0):
    t = np.concatenate([y + np.arange(365) / 365.0 for y in range(y0, y1 + 1)])
    x = level + slope * (t - y0) + amp * np.sin(2 * np.pi * t) + rng.normal(0, 1, t.size)
    return t, x[:, None, None]


def test_trend_is_not_biased_by_the_seasonal_cycle():
    rng = np.random.default_rng(0)
    t, x = synthetic_years(2006, 2015, 0.05, 280.0, rng)
    acc = TrendAccumulator((1, 1))
    for y in range(10):
        sl = slice(365 * y, 365 * (y + 1))
        acc.add(t[sl], x[sl])
    b = acc.coefficients()["b"][0, 0]
    # a line fitted to the daily values would be off by about -0.15 K/yr here
    assert abs(b - 0.05) < 0.02


def test_detrended_split_has_no_trend_and_reference_mean():
    rng = np.random.default_rng(1)
    t_tr, x_tr = synthetic_years(1985, 2005, 0.04, 280.0, rng)
    t_te, x_te = synthetic_years(2016, 2025, 0.04, 281.5, rng)
    ref_acc, te_acc = TrendAccumulator((1, 1)), TrendAccumulator((1, 1))
    ref_acc.add(t_tr, x_tr)
    te_acc.add(t_te, x_te)
    ref, coeffs = ref_acc.coefficients(), te_acc.coefficients()
    y = detrend_values(t_te, x_te, coeffs, ref["mean"])
    check = TrendAccumulator((1, 1))
    check.add(t_te, y)
    out = check.coefficients()
    assert abs(out["b"][0, 0]) < 1e-8
    assert abs(out["mean"][0, 0] - ref["mean"][0, 0]) < 1e-6
