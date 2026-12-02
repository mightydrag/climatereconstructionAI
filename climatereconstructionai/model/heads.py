import torch
import torch.nn as nn
import torch.nn.functional as F


def hurdle_output_layout(target_types, hurdle_types):
    # output channel layout when the hurdle head is active: each hurdle
    # variable occupies 3 channels (occurrence logit, gamma shape, mean),
    # all other variables keep their single channel; returns a list of
    # (target_index, is_hurdle, out_start, n_out)
    hurdle_types = hurdle_types or []
    layout = []
    out_start = 0
    for c, data_type in enumerate(target_types):
        is_hurdle = data_type in hurdle_types
        n_out = 3 if is_hurdle else 1
        layout.append((c, is_hurdle, out_start, n_out))
        out_start += n_out
    return layout


class HurdleGammaHead(nn.Module):
    # distributional head for non-negative variables such as precipitation:
    # predicts occurrence logit, gamma shape k (softplus) and conditional
    # mean mu (exp) in raw units per variable.
    #
    # With coarse_up (the coarse field interpolated to the target grid, raw
    # units) the coarse field enters the parameters as offsets, so the network
    # only learns corrections to it (residual formulation, Wang et al. 2026):
    #   log mu    = conv + log(coarse_up + offset)     multiplicative correction
    #   logit p   = conv + occ_slope * log1p(coarse_up) (only with residual=True)
    # A wetter coarse field (e.g. a future MPI-GE climate) then raises mu and p
    # directly instead of requiring the network to extrapolate.
    # offset=1.0 and residual=False reproduce the previous log1p offset.
    def __init__(self, in_channels, n_hurdle, k_min=0.5, residual=False, offset=1.0):
        super().__init__()
        self.n_hurdle = n_hurdle
        self.k_min = k_min
        self.offset = float(offset)
        self.conv = nn.Conv2d(in_channels, 3 * n_hurdle, 1)
        # only created with residual=True so checkpoints of models trained
        # without it keep loading (strict state_dict)
        self.occ_slope = nn.Parameter(torch.ones(n_hurdle)) if residual else None

    def forward(self, h, coarse_up=None):
        # h: (B, C, H, W); coarse_up: (B, n_hurdle, H, W)
        logit_p, raw_k, log_mu = self.conv(h).chunk(3, dim=1)
        if coarse_up is not None:
            coarse_up = coarse_up.clamp_min(0.0)
            log_mu = log_mu + torch.log(coarse_up + self.offset)
            if self.occ_slope is not None:
                logit_p = logit_p + self.occ_slope.view(1, -1, 1, 1) * torch.log1p(coarse_up)
        k = F.softplus(raw_k) + self.k_min
        mu = torch.exp(log_mu.clamp(max=20.0))
        return logit_p, k, mu


def smooth_coarse(x, block, mask=None):
    # x: (N, C, H, W) coarse values filled blockwise onto the target grid
    # (the "_lowres_values_..._filled_highres_grid" inputs). Averages each
    # block x block tile (masked mean if mask is given) back to the coarse grid
    # and interpolates bilinearly to the target grid: a smooth base field
    # instead of the blocky one, as in the residual setup of Wang et al. (2026)
    h, w = x.shape[-2:]
    assert h % block == 0 and w % block == 0, (
        "grid {}x{} is not a multiple of --coarse-block {}".format(h, w, block)
    )
    if mask is None:
        pooled = F.avg_pool2d(x, block)
    else:
        pooled = F.avg_pool2d(x * mask, block) / F.avg_pool2d(mask, block).clamp_min(1e-6)
    return F.interpolate(pooled, size=(h, w), mode="bilinear", align_corners=False)


def hurdle_point_output(output, layout):
    # collapse a hurdle-head output (B, C_out, H, W) to one channel per target
    # variable (B, n_targets, H, W): the point forecast p * mu (raw units) for
    # hurdle variables, the plain channel copied for the others
    b, _, h, w = output.shape
    point = output.new_zeros(b, len(layout), h, w)
    for c, is_hurdle, start, n in layout:
        if is_hurdle:
            point[:, c] = torch.sigmoid(output[:, start]) * output[:, start + 2]
        else:
            point[:, c] = output[:, start]
    return point


def conserve_hurdle(logit_p, k, mu, coarse_pr, max_corr=10.0):
    # rescale mu multiplicatively so the pooled expected value p * mu of the
    # predictive distribution matches the coarse field (mean conservation)
    exp_pr = torch.sigmoid(logit_p) * mu
    pooled = F.adaptive_avg_pool2d(exp_pr, coarse_pr.shape[-2:])
    corr = (coarse_pr / pooled.clamp_min(1e-6)).clamp(1.0 / max_corr, max_corr)
    corr = F.interpolate(corr, size=mu.shape[-2:], mode="bilinear", align_corners=False)
    return logit_p, k, mu * corr
