"""Masked batch norm statistics, the target-mask check of the losses and the
skip_layers guard of the decoder blocks."""
import pytest
import torch

from climatereconstructionai import config as cfg
from climatereconstructionai.loss import get_loss
from climatereconstructionai.utils.masked_batchnorm import masked_batch_norm


def test_masked_batch_norm_uses_valid_pixels_only():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, 6, 6, generator=g)
    mask = (torch.rand(4, 3, 6, 6, generator=g) > 0.4).float()
    x = x + 5.0 * (1 - mask)  # junk where invalid: must not enter the statistics
    rm, rv = torch.zeros(3), torch.ones(3)
    out = masked_batch_norm(x, mask, None, None, rm, rv, True, 1.0)
    for c in range(3):
        valid = x[:, c][mask[:, c] == 1]
        mean = valid.mean()
        var = ((valid - mean) ** 2).mean()
        assert torch.allclose(rm[c], mean, atol=1e-5)
        assert torch.allclose(rv[c], var, atol=1e-5)
        v_out = out[:, c][mask[:, c] == 1]
        assert abs(v_out.mean().item()) < 1e-4
        assert abs(v_out.var(unbiased=False).item() - 1.0) < 1e-3


def _setup(data_types, n_target, steps=1):
    cfg.data_types = data_types
    cfg.n_target_data = n_target
    cfg.n_channel_steps = steps
    get_loss._target_mask_note_shown = False


def test_target_mask_sources_statics_first():
    _setup(["orog", "dz", "slope", "t2m_era5", "2tmax", "2tmin", "2d"], 3)
    assert get_loss.target_mask_sources(3) == [
        ("2tmax", "orog"), ("2tmin", "dz"), ("2d", "slope")]


def test_target_mask_sources_channel_steps():
    # each input entry spans n_channel_steps mask channels
    _setup(["tas", "orog", "tas"], 1, steps=3)
    assert get_loss.target_mask_sources(1) == [("tas", "tas")]


def test_target_mask_note_printed_once(capsys):
    _setup(["orog", "dz", "t2m_era5", "2tmax", "2tmin"], 2)
    get_loss.check_target_masks(3, 2)
    get_loss.check_target_masks(3, 2)
    out = capsys.readouterr().out
    assert out.count("Note: the losses mask each target") == 1
    assert "2tmax <- orog" in out and "2tmin <- dz" in out


def test_target_mask_no_note_when_own_masks(capsys):
    _setup(["tas", "tas"], 1)
    get_loss.check_target_masks(1, 1)
    assert "Note:" not in capsys.readouterr().out


def test_target_mask_too_few_channels():
    _setup(["t2m_era5", "2tmax", "2tmin"], 2)
    with pytest.raises(ValueError, match="input-mask channels"):
        get_loss.check_target_masks(1, 2)


@pytest.mark.parametrize("skip", [2, 3])
def test_decoder_block_rejects_skip_layers_above_one(skip):
    from climatereconstructionai.model.encoder_decoder import DecoderBlock
    cfg.skip_layers = skip
    cfg.lstm_steps = 0
    cfg.gru_steps = 0
    conv_config = {"in_channels": 8, "out_channels": 4, "skip_channels": skip * 4,
                   "kernel": (3, 3), "rec_size": (4, 4), "bn": False}
    with pytest.raises(ValueError, match="skip_layers must be 0 or 1"):
        DecoderBlock(conv_config, (3, 3), (1, 1), None)
