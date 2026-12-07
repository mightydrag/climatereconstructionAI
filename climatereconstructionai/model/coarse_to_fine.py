"""Coarse-to-fine downscaling network.

Unlike CRAINet, whose output grid always equals its input grid, this network
works on the coarse grid of the dynamic drivers (e.g. 2 deg) and creates the
target resolution (e.g. 0.1 deg) itself:

1. the dynamic inputs are area-averaged (masked) from the target grid to the
   coarse grid by ``--coarse-factor``. Coarse input files are block-replicated
   onto the target grid by the data loader, so this pooling recovers the
   original coarse values exactly when the grids are aligned;
2. a small U-Net processes the coarse fields (and the area-averaged static
   fields) on the coarse grid;
3. resize-convolution stages (bilinear upsampling + 3x3 conv) bring the
   features to the target grid. The static high-resolution fields
   (``--n-static-data``, e.g. orography, land-sea mask) are area-averaged to
   each stage's resolution and concatenated there, so real fine-scale
   information reaches every upsampling stage;
4. a 1x1 convolution gives one channel per target, followed by the shared
   output post-processing (bounds, hurdle-gamma head, physical constraints).

The output has the shape of the target grid and is compared with the
high-resolution target by the existing losses.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .output_head import OutputHeadMixin
from .. import config as cfg


def prime_factors(n):
    # ascending prime factors of n, e.g. 20 -> [2, 2, 5]; [1] for n == 1
    assert n >= 1, "the upsampling factor must be a positive integer"
    factors, d = [], 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors or [1]


def max_coarse_depth(coarse_size):
    # number of 2x2 poolings (ceil mode) that keep every level at least 1 pixel
    # wide while pooling only levels that are at least 2 pixels wide
    size = list(coarse_size)
    depth = 0
    while min(size) >= 2:
        size = [math.ceil(s / 2) for s in size]
        depth += 1
    return depth


def masked_area_pool(x, mask, factor):
    # area average of the valid cells of x over factor x factor blocks;
    # x, mask: (N, C, H, W) with H, W multiples of factor. Blocks without any
    # valid cell are set to 0
    num = F.avg_pool2d(x * mask, factor)
    den = F.avg_pool2d(mask, factor)
    return num / den.clamp_min(1e-6)


class ConvBlock(nn.Sequential):
    # two 3x3 convolutions with batch norm and ReLU; replicate padding avoids
    # treating the domain edge as zero on the small coarse grid
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="replicate", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, padding_mode="replicate", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class CoarseUNet(nn.Module):
    # U-Net on the coarse grid: depth 2x2 max-poolings (ceil mode, so odd
    # sizes work), the width doubles per level; returns `width` channels on
    # the coarse grid
    def __init__(self, in_channels, width, depth):
        super().__init__()
        self.inc = ConvBlock(in_channels, width)
        widths = [width * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList(
            [ConvBlock(widths[i], widths[i + 1]) for i in range(depth)]
        )
        self.up_conv = nn.ModuleList(
            [
                nn.Conv2d(widths[i + 1], widths[i], 3, padding=1, padding_mode="replicate")
                for i in reversed(range(depth))
            ]
        )
        self.up_block = nn.ModuleList(
            [ConvBlock(2 * widths[i], widths[i]) for i in reversed(range(depth))]
        )

    def forward(self, x):
        h = self.inc(x)
        skips = []
        for down in self.down:
            skips.append(h)
            h = down(F.max_pool2d(h, 2, ceil_mode=True))
        for up_conv, up_block in zip(self.up_conv, self.up_block):
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = up_block(torch.cat([up_conv(h), skip], dim=1))
        return h


class UpsampleStage(nn.Module):
    # resize-convolution to the stage size, then the static fields (area
    # averaged to that size) are concatenated before a ConvBlock
    def __init__(self, in_channels, out_channels, n_static):
        super().__init__()
        self.up_conv = nn.Conv2d(in_channels, in_channels, 3, padding=1, padding_mode="replicate")
        self.block = ConvBlock(in_channels + n_static, out_channels)

    def forward(self, h, size, static=None):
        h = F.interpolate(h, size=size, mode="bilinear", align_corners=False)
        h = self.up_conv(h)
        if static is not None:
            if tuple(static.shape[-2:]) != tuple(size):
                static = F.adaptive_avg_pool2d(static, size)
            h = torch.cat([h, static], dim=1)
        return self.block(h)


class CoarseToFineNet(OutputHeadMixin, nn.Module):
    def __init__(
        self,
        fine_size,
        n_input_streams,
        out_channels=1,
        coarse_factor=None,
        n_static=None,
        width=None,
        depth=None,
        upsample_factors=None,
        bounds=None,
        target_stats=None,
    ):
        super().__init__()

        self.fine_size = tuple(int(s) for s in fine_size)
        self.coarse_factor = int(coarse_factor if coarse_factor is not None else cfg.coarse_factor)
        self.n_static = int(n_static if n_static is not None else getattr(cfg, "n_static_data", 0))
        width = int(width if width is not None else getattr(cfg, "c2f_width", 64))
        depth = int(depth if depth is not None else getattr(cfg, "c2f_depth", 2))
        if upsample_factors is None:
            upsample_factors = getattr(cfg, "c2f_upsample_factors", None)
        if upsample_factors is None:
            upsample_factors = prime_factors(self.coarse_factor)
        self.upsample_factors = [int(f) for f in upsample_factors]

        assert self.coarse_factor >= 1, "--coarse-factor must be >= 1"
        assert math.prod(self.upsample_factors) == self.coarse_factor, (
            "the product of --c2f-upsample-factors {} must equal --coarse-factor {}".format(
                self.upsample_factors, self.coarse_factor
            )
        )
        for s in self.fine_size:
            assert s % self.coarse_factor == 0, (
                "the target grid {} is not a multiple of --coarse-factor {}: the "
                "coarse cells must tile the target domain exactly".format(
                    self.fine_size, self.coarse_factor
                )
            )
        self.coarse_size = tuple(s // self.coarse_factor for s in self.fine_size)
        assert depth <= max_coarse_depth(self.coarse_size), (
            "--c2f-depth {} is too deep for the coarse grid {} (at most {})".format(
                depth, self.coarse_size, max_coarse_depth(self.coarse_size)
            )
        )
        assert 0 <= self.n_static < n_input_streams, (
            "--n-static-data ({}) must be smaller than the number of input "
            "data-names ({}): at least one dynamic input is needed".format(
                self.n_static, n_input_streams
            )
        )

        # input layout (B, T, C, H, W): T = window of --lstm-steps/--gru-steps
        # (1 with --channel-steps), C = n_input_streams * n_channel_steps with
        # the static streams last. The window is folded into the channels:
        # this network has no recurrent layers.
        self.n_channel_steps = int(getattr(cfg, "n_channel_steps", 1))
        self.n_time_steps = int(getattr(cfg, "n_recurrent_steps", 1))
        n_dynamic = (n_input_streams - self.n_static) * self.n_channel_steps
        coarse_in = self.n_time_steps * n_dynamic + self.n_static

        self.coarse_unet = CoarseUNet(coarse_in, width, depth)

        stages = []
        channels = width
        for _ in self.upsample_factors:
            out = max(channels // 2, 16)
            stages.append(UpsampleStage(channels, out, self.n_static))
            channels = out
        self.upsample = nn.ModuleList(stages)
        self.out_conv = nn.Conv2d(channels, out_channels, 1)

        self._init_output(bounds, target_stats, out_channels)

    def stage_sizes(self):
        # spatial size after each upsampling stage; the last one is the target grid
        sizes, scale = [], 1
        for f in self.upsample_factors:
            scale *= f
            sizes.append(tuple(c * scale for c in self.coarse_size))
        return sizes

    def forward(self, input, input_mask, coarse_up=None):
        b, t, c, hh, ww = input.shape
        assert (hh, ww) == self.fine_size, (
            "input grid {} does not match the target grid {} the model was "
            "built for".format((hh, ww), self.fine_size)
        )
        assert t == self.n_time_steps, (
            "input window of {} steps does not match the {} steps the model was "
            "built for".format(t, self.n_time_steps)
        )
        n_st = self.n_static * self.n_channel_steps
        c_dyn = c - n_st

        # dynamic inputs: fold the time window into the channels and average
        # the valid cells of each coarse block
        x_dyn = input[:, :, :c_dyn].reshape(b, t * c_dyn, hh, ww)
        m_dyn = input_mask[:, :, :c_dyn].reshape(b, t * c_dyn, hh, ww).to(input.dtype)
        x = masked_area_pool(x_dyn, m_dyn, self.coarse_factor)

        static = None
        if self.n_static:
            # static fields do not vary in time: first time step, one channel
            # per static stream (with --channel-steps each stream is repeated)
            static = input[:, 0, c_dyn::self.n_channel_steps]
            static_mask = input_mask[:, 0, c_dyn::self.n_channel_steps].to(input.dtype)
            static = static * static_mask
            x = torch.cat(
                [x, masked_area_pool(static, static_mask, self.coarse_factor)], dim=1
            )

        h = self.coarse_unet(x)
        for stage, size in zip(self.upsample, self.stage_sizes()):
            h = stage(h, size, static)
        h = self.out_conv(h)

        # (B, 1, out_channels, H, W): one prediction per sample
        h = self._scale_output(h.unsqueeze(1), coarse_up=coarse_up)

        # the losses and the evaluation pick the center step
        # (output[:, recurrent_steps]) or aggregate over the time axis
        # (--target-aggregation sum/mean); repeat the prediction over the
        # window for the former, keep a single step for the latter
        if getattr(cfg, "target_aggregation", "none") == "none" and t > 1:
            h = h.expand(-1, t, -1, -1, -1)
        return h
