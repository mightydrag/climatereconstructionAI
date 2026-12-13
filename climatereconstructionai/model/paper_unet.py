"""Reference U-Net of the Spain downscaling intercomparison (--paper-unet).

A port of UnetTas / UnetPr (deep4downscaling; Baño-Medina et al.) onto this
repository's data layout, meant as a published baseline next to CRAINet and
AsymmetricNet with identical inputs, losses and evaluation:

    coarse predictors (B, C_c, h, w) [+ statics pooled to (h, w)]
      -> zero-pad to a multiple of 2**levels
      -> encoder: UnitConv(64) -pool- UnitConv(128) -pool- UnitConv(256) -pool- UnitConv(512)
      -> decoder: 3 x [UpLayer + concat encoder skip + UnitConv]   (back to h, w)
      -> crop the padding
      -> tail: n doublings of [UpLayer(64 -> 64) + UnitConv(64)] without skips,
         until the grid is >= the target grid, then a bilinear resize to the
         target grid if it is not hit exactly (2 deg -> 0.125 deg: exact)
      -> [concat full-resolution statics + UnitConv(64)]   (--paper-unet-statics)
      -> 1x1 conv to the output channels -> shared output head
         (bounds, hurdle-gamma or Gaussian head, Tmin<=Tmax / Td<=T)

UnitConv = 2 x (3x3 conv [+ BatchNorm] + ReLU); UpLayer = 2x2 transposed conv
(--paper-unet-trans-conv, default) or nearest upsampling + 3x3 conv. Plain
convolutions: the input masks are ignored (the reference model has none), NaN
inputs arrive as 0 from the loader as in the reference code's padding. The
reference model has no time window: with --lstm-steps the step
--recurrent-steps of the window is used and the output is repeated over the
window so the losses and the evaluation see the usual (B, T, C, H, W).
The reference uses no static fields; --paper-unet-statics adds the
high-resolution statics (orography, terrain fields) at the coarse grid
(pooled) and before the output layer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .net import CRAINet
from .. import config as cfg


class UnitConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, batch_norm=True):
        super().__init__()
        pad = kernel_size // 2
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, padding=pad)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(), nn.Conv2d(out_channels, out_channels, kernel_size, padding=pad)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class UpLayer(nn.Module):
    def __init__(self, in_channels, out_channels, trans_conv=True):
        super().__init__()
        if trans_conv:
            self.layer_op = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        else:
            self.layer_op = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                          nn.Conv2d(in_channels, out_channels, 3, padding=1))

    def forward(self, x):
        return self.layer_op(x)


class PaperUNet(CRAINet):
    def __init__(
        self,
        img_size,
        coarse_img_size,
        in_channels_static,
        in_channels_coarse,
        out_channels=1,
        bounds=None,
        target_stats=None,
    ):
        nn.Module.__init__(self)
        assert not cfg.attention, "--paper-unet does not support --attention"
        assert getattr(cfg, "time_pooling", "none") in (None, "none"), (
            "--paper-unet does not support --time-pooling"
        )
        assert in_channels_coarse > 0, "--paper-unet needs coarse-grid predictors"
        self.freeze_enc_bn = False
        self.has_fusion_input = True
        self.fusion_level = None
        self.target_size = tuple(int(s) for s in img_size[-2:])
        self.coarse_size = tuple(int(s) for s in coarse_img_size[-2:])
        self.fusion_crop = self.coarse_size
        self.n_static, self.n_coarse = in_channels_static, in_channels_coarse
        self.use_statics = bool(getattr(cfg, "paper_unet_statics", False)) and in_channels_static > 0

        dec_out_channels = self._resolve_head_mode(out_channels)
        base = int(getattr(cfg, "paper_unet_base", 64) or 64)
        levels = int(getattr(cfg, "paper_unet_levels", 3) or 3)
        bn = not getattr(cfg, "paper_unet_no_batch_norm", False)
        trans = not getattr(cfg, "paper_unet_upsample_conv", False)
        kernel = int(getattr(cfg, "paper_unet_kernel", 3) or 3)
        self.levels = levels

        # padding of the coarse grid to a multiple of 2**levels (right/bottom)
        mult = 2 ** levels
        self.pad_size = tuple(-(-s // mult) * mult for s in self.coarse_size)
        self.net_depth = levels + 1  # for CRAINet.train()

        in_ch = in_channels_coarse + (in_channels_static if self.use_statics else 0)
        widths = [base * 2 ** i for i in range(levels + 1)]          # 64, 128, 256, 512
        self.encoder = nn.ModuleList(
            [UnitConv(in_ch, widths[0], kernel, bn)]
            + [UnitConv(widths[i - 1], widths[i], kernel, bn) for i in range(1, levels + 1)]
        )
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([UpLayer(widths[i], widths[i - 1], trans) for i in range(levels, 0, -1)])
        self.decoder = nn.ModuleList(
            [UnitConv(2 * widths[i - 1], widths[i - 1], kernel, bn) for i in range(levels, 0, -1)]
        )

        # super-resolution tail: doublings until >= target grid
        n_tail = 0
        size = self.coarse_size
        while size[0] < self.target_size[0] or size[1] < self.target_size[1]:
            size = (2 * size[0], 2 * size[1])
            n_tail += 1
        self.n_tail = n_tail
        self.tail_exact = size == self.target_size
        self.tail_up = nn.ModuleList([UpLayer(widths[0], widths[0], trans) for _ in range(n_tail)])
        self.tail_conv = nn.ModuleList([UnitConv(widths[0], widths[0], kernel, bn) for _ in range(n_tail)])
        self.static_conv = (UnitConv(widths[0] + in_channels_static, widths[0], kernel, bn)
                            if self.use_statics else None)
        self.out = nn.Conv2d(widths[0], dec_out_channels, 1)
        self._build_output_head(dec_out_channels, bounds, target_stats)
        print("PaperUNet: coarse grid {}x{} padded to {}x{}, {} pooling level(s), tail {} doubling(s)"
              " -> {}x{}{}, statics {}".format(
                  *self.coarse_size, *self.pad_size, levels, n_tail, *size,
                  "" if self.tail_exact else f" resized to {self.target_size[0]}x{self.target_size[1]}",
                  "on" if self.use_statics else "off"))

    def forward(self, input, input_mask, coarse_up=None):
        n_highres = getattr(cfg, "n_highres_inputs", None) or 1
        h_index = n_highres * cfg.n_channel_steps
        t_sel = cfg.recurrent_steps if cfg.lstm_steps or cfg.gru_steps else 0
        b, t = input.shape[:2]
        hc, wc = self.coarse_size
        static = input[:, t_sel, :h_index]
        x = input[:, t_sel, h_index:, :hc, :wc]
        if self.use_statics:
            x = torch.cat([x, F.adaptive_avg_pool2d(static, self.coarse_size)], dim=1)
        x = F.pad(x, (0, self.pad_size[1] - wc, 0, self.pad_size[0] - hc))

        skips = []
        for i, enc in enumerate(self.encoder):
            x = enc(x)
            if i < self.levels:
                skips.append(x)
                x = self.pool(x)
        for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        x = x[..., :hc, :wc]
        for up, conv in zip(self.tail_up, self.tail_conv):
            x = conv(up(x))
        if not self.tail_exact:
            x = F.interpolate(x, size=self.target_size, mode="bilinear", align_corners=False)
        if self.use_statics:
            x = self.static_conv(torch.cat([x, static], dim=1))
        x = self.out(x)
        h = x.unsqueeze(1).expand(b, t, *x.shape[1:]).contiguous()
        return self._apply_output(h, coarse_up=coarse_up)
