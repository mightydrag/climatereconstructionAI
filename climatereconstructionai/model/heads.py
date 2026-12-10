import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config as cfg


def gauss_sigma(raw, sigma_min=1e-3):
    # Gaussian head (--gauss-data-types): standard deviation from the raw
    # sigma channel, in the normalized units of the target
    return F.softplus(raw) + sigma_min


def gauss_target_channels(target_types, gauss_types):
    # target channel indices that get a sigma channel, in target order; the
    # sigma channels are appended after the regular output layout in this order
    gauss_types = gauss_types or []
    return [c for c, t in enumerate(target_types) if t in gauss_types]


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
    # predicts the occurrence logit, gamma shape k (softplus + k_min) and the
    # conditional wet-day mean mu (exp, raw units) per variable.
    # direct=True (default via --hurdle-head direct): the input already holds
    #   the three raw parameters per variable, laid out as
    #   (logit_p, raw_k, log_mu) for variable 0, then variable 1, ... -- the
    #   decoder's last layer produces them, so p, k and mu are independent.
    # mode 'features': the decoder's last layer outputs in_channels features
    #   (with an activation) and three separate 1x1 convs map them to logit p,
    #   k and mu (the 'STO' head of the usual downscaling U-Nets).
    # mode 'conv1' (legacy): a 1x1 conv maps the decoder output (one channel
    #   per target) to the parameters, so all three are affine functions of
    #   the same single channel; kept for old checkpoints.
    def __init__(self, in_channels, n_hurdle, k_min=None, mode="direct"):
        super().__init__()
        assert mode in ("direct", "features", "conv1"), mode
        self.n_hurdle = n_hurdle
        # floor of the gamma shape: 0.5 keeps the Wilson-Hilferty sampler
        # accurate; lower values (dry sites, very skewed amounts) need
        # --hurdle-sampler exact
        self.k_min = float(getattr(cfg, "hurdle_k_min", 0.5) if k_min is None else k_min)
        self.mode = mode
        self.direct = mode == "direct"
        if mode == "conv1":
            self.conv = nn.Conv2d(in_channels, 3 * n_hurdle, 1)
        elif mode == "features":
            self.p_conv = nn.Conv2d(in_channels, n_hurdle, 1)
            self.k_conv = nn.Conv2d(in_channels, n_hurdle, 1)
            self.mu_conv = nn.Conv2d(in_channels, n_hurdle, 1)

    def forward(self, h, coarse_up=None):
        # h: (B, C, H, W); coarse_up: (B, n_hurdle, H, W) interpolated coarse
        # field in raw units, used as a log-space residual on the mean and
        # (by the caller) as an input channel for the occurrence logit
        if self.direct:
            b, c, hh, ww = h.shape
            assert c == 3 * self.n_hurdle, (
                "direct hurdle head expects 3 channels per hurdle variable, got "
                "{} for {} variable(s)".format(c, self.n_hurdle)
            )
            x = h.reshape(b, self.n_hurdle, 3, hh, ww)
            logit_p, raw_k, log_mu = x[:, :, 0], x[:, :, 1], x[:, :, 2]
        elif self.mode == "features":
            logit_p, raw_k, log_mu = self.p_conv(h), self.k_conv(h), self.mu_conv(h)
        else:
            logit_p, raw_k, log_mu = self.conv(h).chunk(3, dim=1)
        if coarse_up is not None:
            log_mu = log_mu + torch.log1p(coarse_up.clamp_min(0.0))
        k = F.softplus(raw_k) + self.k_min
        mu = torch.exp(log_mu.clamp(max=20.0))
        return logit_p, k, mu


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
