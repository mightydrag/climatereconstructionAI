import numpy as np
import torch

from climatereconstructionai import config as cfg
from climatereconstructionai.utils.normalizer import img_normalization


def setup_cfg(**overrides):
    cfg.normalize_data = True
    cfg.data_types = ["const", "var"]
    cfg.precip_log_transform = False
    cfg.precip_transform = None
    for key, value in overrides.items():
        setattr(cfg, key, value)


def test_img_normalization_constant_entry_does_not_crash(capsys):
    setup_cfg()
    const = [np.full((4, 2, 3), 5.0, dtype="float32")]
    var = [np.linspace(0.0, 1.0, 24, dtype="float32").reshape(4, 2, 3)]
    img_mean, img_std, img_znorm = img_normalization([const, var], None)

    assert img_std[0] == 1.0
    out = img_znorm[0](torch.from_numpy(const[0][:1].copy()))
    assert torch.isfinite(out).all()
    assert out.abs().max() < 1e-5
    assert img_std[1] == np.nanstd(var[0])
    assert "const" in capsys.readouterr().out


def test_img_normalization_floors_zero_std_from_train_stats():
    setup_cfg()
    const = [np.full((4, 2, 3), 5.0, dtype="float32")]
    var = [np.linspace(0.0, 1.0, 24, dtype="float32").reshape(4, 2, 3)]
    train_stats = {"mean": [5.0, 0.5], "std": [0.0, 2.0]}
    img_mean, img_std, img_znorm = img_normalization([const, var], train_stats)

    assert img_std[0] == 1.0
    out = img_znorm[0](torch.from_numpy(const[0][:1].copy()))
    assert torch.isfinite(out).all()
    assert img_std[1] == 2.0
