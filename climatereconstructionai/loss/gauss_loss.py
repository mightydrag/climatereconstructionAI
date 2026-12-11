import torch
from torch import nn

from .. import config as cfg


class GaussianNLLLoss(nn.Module):
    # Gaussian negative log-likelihood for the targets named by
    # --gauss-data-types: the model's regular output channel is the mean mu
    # (bounds-scaled and physically constrained as always), the extra sigma
    # channels (data_dict["sigma"], one per gauss target in target order, in
    # normalized units) the standard deviation. Averaged over the valid region
    # (valid=True, pure downscaling) or the hole region.
    def __init__(self, channels, valid=True):
        super().__init__()
        self.channels = channels          # target channel per sigma channel
        self.valid = valid
        self.key = "gauss_valid" if valid else "gauss"

    def forward(self, data_dict):
        output, gt, sigma = data_dict["output"], data_dict["gt"], data_dict["sigma"]
        mask, loss_mask = data_dict["mask"], data_dict["loss_mask"]
        loss = 0.0
        for k, c in enumerate(self.channels):
            m = mask[:, min(c, mask.shape[1] - 1)]
            m = m if self.valid else 1 - m
            if loss_mask is not None:
                m = m * loss_mask[:, min(c, loss_mask.shape[1] - 1)]
            s = sigma[:, k]
            z = (gt[:, c] - output[:, c]) / s
            nll = 0.5 * z * z + torch.log(s)
            loss = loss + (m * nll).sum() / m.sum().clamp(min=1.0)
        return {self.key: loss}
