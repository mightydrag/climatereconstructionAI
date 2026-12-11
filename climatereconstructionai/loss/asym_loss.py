"""ASYM loss of Doury et al. (2024) for daily precipitation.

    L = mean_i [ |y_i - yhat_i| + G_i(y_i)^2 * max(0, y_i - yhat_i) ]

G_i is the CDF of a gamma distribution fitted to the wet days of grid cell i in
the training period (notebooks/fit_asym_gamma.py -> --asym-params <npz> with
shape, loc, scale on the target grid). Underestimation of a value is weighted by
how extreme that value is at that cell; overestimation only pays the L1 term.
Computed in raw units: output and target are denormalized (and the
precipitation transform inverted) first.

Doury, A., Somot, S. & Gadat, S.: On the suitability of a convolutional neural
network based RCM-emulator for fine spatio-temporal precipitation. Clim. Dyn.
(2024), https://doi.org/10.1007/s00382-024-07350-8
"""
import numpy as np
import torch
from torch import nn

from .. import config as cfg
from ..utils.normalizer import is_precip_data_type, precip_inverse, target_data_types


class AsymLoss(nn.Module):
    def __init__(self, params_file, channels=None, train_stats=None, valid=True):
        super().__init__()
        self.valid = valid
        self.key = "asym_valid" if valid else "asym"
        self.channels = channels
        self.train_stats = train_stats
        d = np.load(params_file)
        for name in ("shape", "loc", "scale"):
            arr = np.asarray(d[name], dtype="float32")
            # cells without a fit (too few wet days): weight ~0 for any value
            arr = np.where(np.isfinite(arr), arr, {"shape": 1e-6, "loc": 0.0, "scale": 1e-6}[name])
            self.register_buffer(name, torch.from_numpy(arr))
        self.epsilon = 1e-6

    def _raw(self, x, c, target_types):
        if self.train_stats is not None:
            idx = len(cfg.data_types) - len(target_types) + c
            x = x * self.train_stats["std"][idx] + self.train_stats["mean"][idx]
            if is_precip_data_type(target_types[c]):
                x = precip_inverse(x)
        return x

    def forward(self, data_dict):
        output, gt = data_dict["output"], data_dict["gt"]
        mask, loss_mask = data_dict["mask"], data_dict["loss_mask"]
        target_types = target_data_types()
        channels = self.channels if self.channels is not None else range(output.shape[1])
        gamma = torch.distributions.Gamma(self.shape.clamp_min(self.epsilon),
                                          1.0 / self.scale.clamp_min(self.epsilon),
                                          validate_args=False)
        loss = 0.0
        for c in channels:
            m = mask[:, min(c, mask.shape[1] - 1)]
            m = m if self.valid else 1 - m
            if loss_mask is not None:
                m = m * loss_mask[:, min(c, loss_mask.shape[1] - 1)]
            y = self._raw(gt[:, c], c, target_types)
            yhat = self._raw(output[:, c], c, target_types)
            if y.shape[-2:] != self.shape.shape:
                raise ValueError("--asym-params grid {} does not match the target grid {}".format(
                    tuple(self.shape.shape), tuple(y.shape[-2:])))
            g = gamma.cdf((y - self.loc).clamp_min(0.0)).nan_to_num(0.0)
            err = y - yhat
            per_pixel = err.abs() + g ** 2 * err.clamp_min(0.0)
            loss = loss + (m * per_pixel).sum() / m.sum().clamp(min=1.0)
        return {self.key: loss}
