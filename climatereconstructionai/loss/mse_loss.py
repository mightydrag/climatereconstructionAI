import torch
from torch import nn


class MSELossRegion(nn.Module):
    # mean squared error per target channel on the valid (observed) region
    # (valid=True, pure downscaling) or the hole region; the MSE counterpart of
    # ValidLoss / HoleLoss (which are L1)
    def __init__(self, valid=True):
        super().__init__()
        self.valid = valid
        self.key = "mse_valid" if valid else "mse"

    def forward(self, data_dict):
        output, gt = data_dict["output"], data_dict["gt"]
        mask, loss_mask = data_dict["mask"], data_dict["loss_mask"]
        loss = 0.0
        for c in range(output.shape[1]):
            m = mask[:, min(c, mask.shape[1] - 1)]
            m = m if self.valid else 1 - m
            if loss_mask is not None:
                m = m * loss_mask[:, min(c, loss_mask.shape[1] - 1)]
            se = (output[:, c] - gt[:, c]) ** 2
            loss = loss + (m * se).sum() / m.sum().clamp(min=1.0)
        return {self.key: loss}
