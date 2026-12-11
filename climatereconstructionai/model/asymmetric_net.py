"""Asymmetric U-Net for downscaling (--asymmetric).

Encoder on the native coarse grid of the predictors (e.g. 2 deg), decoder that
only upsamples, up to the target grid (e.g. 0.1 deg). There are no
high-resolution encoder skips: the static high-resolution fields (orography,
land-sea fraction, derived terrain fields, see notebooks/terrain_features.py)
take their place as a *static pyramid* -- average-pooled to the grid of every
upsampling stage and concatenated to the decoder features there, plus at full
resolution before the last block.

    coarse inputs (B, T, C_c, h, w) + statics pooled to (h, w)
        -> encoder block 0 (stride 1, 3x3)          grid (h, w)
        -> encoder blocks 1..n_enc-1 (stride 2)     grid halves       [--asym-encoder-layers]
        -> bottleneck: --asym-bottleneck-blocks stride-1 blocks (+ --gnn-layers
           graph convolutions) on the coarsest grid, mixing features across
           the whole box before anything is upsampled
        -> coarse decoder (n_enc-1 stages, U-Net skips from the encoder)
        -> upsampling decoder, n_up stages           [--asym-up-layers]
             stage s upsamples to ceil(target / 2**(n_up-1-s)) and gets the
             statics pooled to that grid as skip; the last stage ends on the
             target grid and produces the output channels
        -> shared output head (bounds, hurdle-gamma head, Tmin<=Tmax, ...)

Data layout: the same as CRAINet with native coarse inputs (cerra_experiment_config
input_grid="native"): the first --n-highres-inputs --data-types entries are the
statics on the target grid (primary stream), the remaining inputs the predictors
on their coarse grid (fusion stream, zero-padded by the loader to the target
grid and cropped back here); --time-encoding channels belong to the coarse
stream. Supported: --lstm-steps (ConvLSTM in every block), --hurdle-head,
--temperature-range/--dewpoint-depression, --decoder-upsample, --gnn-layers (at
the coarse bottleneck), --asym-target-window (predictor area larger than the
target area: the coarse part runs on the whole predictor grid, then the target
area is cut out and upsampled). Not supported: --attention, --time-pooling.
Channels: the coarse side (encoder, bottleneck, coarse decoder) uses
--asym-coarse-factor channels at the bottleneck (default --conv-factor); it is
cheap there, so it can be larger than the fine side. The upsampling stages halve
the channels down to --asym-min-channels (default 64, the tail width of the
reference U-Net). Options modelled on the reference U-Net of the Spain
intercomparison: --asym-double-conv (a second 3x3 block per stage),
--asym-pad-pow2 (zero-pad the coarse grid to powers of two for the encoder, with
mask 0 so the partial convolutions ignore the padding) and
--asym-static-features N (a learned 3x3 conv per level on the pooled statics
instead of the raw pooled fields as skip input).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_decoder import EncoderBlock, DecoderBlock, sequence_to_batch, batch_to_sequence
from .graph_conv_module import GraphConvBlock
from .net import CRAINet, encoder_level_size
from .. import config as cfg


def parse_target_window(spec):
    """--asym-target-window 'ROW0,COL0,ROWS,COLS' -> 4 floats (None if unset)."""
    if spec in (None, "", "none"):
        return None
    vals = [float(v) for v in str(spec).split(",")]
    if len(vals) != 4 or vals[2] <= 0 or vals[3] <= 0:
        raise ValueError("--asym-target-window must be 'ROW0,COL0,ROWS,COLS' with "
                         "ROWS, COLS > 0, got {!r}".format(spec))
    return tuple(vals)


def _is_whole(window, tol=1e-6):
    return all(abs(v - round(v)) < tol for v in window)


def window_crop_size(window):
    """Grid of the cut-out: one cell per coarse cell of the target area."""
    return (max(1, int(round(window[2]))), max(1, int(round(window[3]))))


def cut_window(x, window, coarse_size, is_mask=False):
    """(B, T, C, H, W) on the coarse grid -> the target area (B, T, C, h, w).
    Whole-cell windows are sliced; fractional ones are resampled bilinearly at
    the centres of a regular grid spanning exactly the window (cell-edge
    coordinates: coarse cell j spans [j, j+1])."""
    r0, c0, nr, nc = window
    h, w = window_crop_size(window)
    if _is_whole(window):
        r0, c0 = int(round(r0)), int(round(c0))
        return x[..., r0:r0 + h, c0:c0 + w]
    b, t, c, hh, ww = x.shape
    rows = r0 + (torch.arange(h, device=x.device, dtype=x.dtype) + 0.5) * nr / h
    cols = c0 + (torch.arange(w, device=x.device, dtype=x.dtype) + 0.5) * nc / w
    # grid_sample (align_corners=False): normalised = 2 * edge_coordinate / size - 1
    gy = 2 * rows / coarse_size[0] - 1
    gx = 2 * cols / coarse_size[1] - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1)
    grid = grid.unsqueeze(0).expand(b * t, h, w, 2)
    y = F.grid_sample(x.reshape(b * t, c, hh, ww), grid, mode="bilinear",
                      padding_mode="border", align_corners=False)
    if is_mask:
        y = (y > 0.5).to(x.dtype)
    return y.reshape(b, t, c, h, w)


def _pool(x, size, is_mask=False):
    # (B, T, C, H, W) -> (B, T, C, *size) by adaptive average pooling; masks
    # stay binary (a cell is valid if any pooled cell was valid)
    b, t, c, h, w = x.shape
    y = F.adaptive_avg_pool2d(x.reshape(b * t, c, h, w), size)
    if is_mask:
        y = (y > 0).to(x.dtype)
    return y.reshape(b, t, c, *size)


class AsymmetricNet(CRAINet):
    def __init__(
        self,
        img_size,
        coarse_img_size,
        in_channels_static,
        in_channels_coarse,
        out_channels=1,
        bounds=None,
        target_stats=None,
        min_channels=None,
    ):
        nn.Module.__init__(self)
        min_channels = int(getattr(cfg, "asym_min_channels", 64) or 64) if min_channels is None else min_channels
        self.double_conv = bool(getattr(cfg, "asym_double_conv", False))
        self.pad_pow2 = bool(getattr(cfg, "asym_pad_pow2", False))
        self.static_features = int(getattr(cfg, "asym_static_features", 0) or 0)
        assert not cfg.attention, "--asymmetric does not support --attention"
        assert not getattr(cfg, "time_pooling", None), (
            "--asymmetric does not support --time-pooling"
        )
        assert in_channels_coarse > 0, (
            "--asymmetric needs coarse-grid predictors (inputs after the first "
            "--n-highres-inputs entries)"
        )
        self.freeze_enc_bn = False
        self.has_fusion_input = True
        self.fusion_level = None
        self.target_size = tuple(int(s) for s in img_size[-2:])
        self.coarse_size = tuple(int(s) for s in coarse_img_size[-2:])
        self.fusion_crop = self.coarse_size
        # optional: predictor area larger than the target area
        self.window = parse_target_window(getattr(cfg, "asym_target_window", None))
        if self.window is not None:
            r0, c0, nr, nc = self.window
            if (r0 < 0 or c0 < 0 or r0 + nr > self.coarse_size[0] + 1e-6
                    or c0 + nc > self.coarse_size[1] + 1e-6):
                raise ValueError(
                    "--asym-target-window {} lies outside the coarse grid {}".format(
                        self.window, self.coarse_size))
            self.crop_size = window_crop_size(self.window)
        else:
            self.crop_size = self.coarse_size
        if (self.coarse_size[0] > self.target_size[0]
                or self.coarse_size[1] > self.target_size[1]):
            raise ValueError(
                "--asymmetric: the coarse grid {} must not be larger than the "
                "target grid {}".format(self.coarse_size, self.target_size)
            )
        self.n_static = in_channels_static
        self.n_coarse = in_channels_coarse

        dec_out_channels = self._resolve_head_mode(out_channels)
        n_enc = max(1, int(getattr(cfg, "asym_encoder_layers", 1) or 1))
        n_up = max(1, int(getattr(cfg, "asym_up_layers", 4) or 4))
        n_mid = max(0, int(getattr(cfg, "asym_bottleneck_blocks", 1) or 0))
        conv_factor = int(getattr(cfg, "asym_coarse_factor", None) or cfg.conv_factor)
        self.n_enc, self.n_up = n_enc, n_up

        # ---- encoder on the coarse grid: block 0 stride 1, then stride 2 ----
        # with --asym-pad-pow2 the encoder works on the coarse grid zero-padded
        # to the next powers of two (mask 0 in the padding), cropped back after
        # the coarse decoder
        self.enc_size = self.coarse_size
        if self.pad_pow2:
            self.enc_size = tuple(1 << max(1, (s - 1).bit_length()) for s in self.coarse_size)
        # output size and channels per encoder block
        enc_sizes = [self.enc_size]
        for i in range(1, n_enc):
            enc_sizes.append(encoder_level_size(enc_sizes[-1], 1))
        enc_out = [max(min_channels, conv_factor // (2 ** (n_enc - 1 - i))) for i in range(n_enc)]
        enc_in = [in_channels_coarse + in_channels_static] + enc_out[:-1]
        encoder = []
        for i in range(n_enc):
            conv_config = {
                "bn": not (i == 0 and cfg.disable_first_bn),
                "in_channels": enc_in[i],
                "out_channels": enc_out[i],
                "skip_channels": 0,
                "img_size": list(enc_sizes[i - 1] if i else self.enc_size),
                "rec_size": list(enc_sizes[i]),
            }
            encoder.append(
                EncoderBlock(
                    conv_config=conv_config,
                    kernel=(3, 3),
                    stride=(1, 1) if i == 0 else (2, 2),
                    activation=nn.ReLU(),
                )
            )
        self.encoder = nn.ModuleList(encoder)
        self.net_depth = n_enc  # for CRAINet.train()
        self.enc_sizes = enc_sizes

        # ---- bottleneck: stride-1 blocks (+ GNN) on the coarsest grid ----
        bottleneck = []
        for _ in range(n_mid):
            conv_config = {"bn": True, "in_channels": enc_out[-1], "out_channels": enc_out[-1],
                           "skip_channels": 0, "img_size": list(enc_sizes[-1]),
                           "rec_size": list(enc_sizes[-1])}
            bottleneck.append(EncoderBlock(conv_config=conv_config, kernel=(3, 3),
                                           stride=(1, 1), activation=nn.ReLU()))
        self.bottleneck = nn.ModuleList(bottleneck)
        self.gnn_layers = int(getattr(cfg, "gnn_layers", 0) or 0)
        if self.gnn_layers:
            self.gnn = nn.ModuleList([
                GraphConvBlock(enc_out[-1], getattr(cfg, "gnn_neighbors", 8))
                for _ in range(self.gnn_layers)
            ])

        # ---- coarse decoder: back to the coarse grid with encoder skips ----
        decoder_coarse = []
        ch = enc_out[-1]
        for j in range(n_enc - 1):
            skip_level = n_enc - 2 - j
            conv_config = {
                "bn": True,
                "in_channels": ch,
                "out_channels": enc_out[skip_level],
                "skip_channels": cfg.skip_layers * enc_out[skip_level],
                "img_size": list(enc_sizes[skip_level]),
                "rec_size": list(enc_sizes[skip_level + 1]),  # input grid of the stage
            }
            decoder_coarse.append(
                DecoderBlock(conv_config=conv_config, kernel=(3, 3), stride=(1, 1),
                             activation=nn.LeakyReLU(), bias=False)
            )
            ch = enc_out[skip_level]
        self.decoder_coarse = nn.ModuleList(decoder_coarse)

        # second 3x3 block per coarse decoder stage (--asym-double-conv)
        self.decoder_coarse_extra = nn.ModuleList([
            EncoderBlock(conv_config={"bn": True, "in_channels": enc_out[n_enc - 2 - j],
                                      "out_channels": enc_out[n_enc - 2 - j], "skip_channels": 0,
                                      "img_size": list(enc_sizes[n_enc - 2 - j]),
                                      "rec_size": list(enc_sizes[n_enc - 2 - j])},
                         kernel=(3, 3), stride=(1, 1), activation=nn.ReLU())
            for j in range(n_enc - 1)
        ]) if self.double_conv else None

        # ---- upsampling decoder with the static pyramid as skips ----
        self.up_sizes = [encoder_level_size(self.target_size, n_up - 1 - s) for s in range(n_up)]
        skip_ch = self.static_features or in_channels_static
        # learned static features per level (--asym-static-features)
        self.static_feat = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_channels_static, skip_ch, 3, padding=1), nn.LeakyReLU())
            for _ in range(n_up)
        ]) if self.static_features else None
        decoder_up, decoder_up_extra = [], []
        in_size = self.crop_size
        for s in range(n_up):
            last = s == n_up - 1
            out_ch = dec_out_channels if last else max(min_channels, ch // 2)
            conv_config = {
                "bn": not last,
                "in_channels": ch,
                "out_channels": out_ch,
                "skip_channels": cfg.skip_layers * skip_ch,
                "img_size": list(self.up_sizes[s]),
                "rec_size": list(in_size),
            }
            if self.double_conv and not last:
                decoder_up_extra.append(EncoderBlock(
                    conv_config={"bn": True, "in_channels": out_ch, "out_channels": out_ch,
                                 "skip_channels": 0, "img_size": list(self.up_sizes[s]),
                                 "rec_size": list(self.up_sizes[s])},
                    kernel=(3, 3), stride=(1, 1), activation=nn.ReLU()))
            if last:
                activation = nn.LeakyReLU() if self.hurdle_head_mode == "features" else None
            else:
                activation = nn.LeakyReLU()
            decoder_up.append(
                DecoderBlock(conv_config=conv_config, kernel=(3, 3), stride=(1, 1),
                             activation=activation, bias=last)
            )
            ch = out_ch
            in_size = self.up_sizes[s]
        self.decoder_up = nn.ModuleList(decoder_up)
        self.decoder_up_extra = nn.ModuleList(decoder_up_extra) if self.double_conv else None

        # report the stage grids: a stage whose size is an integer multiple of
        # the coarse grid keeps the coarse cell boundaries aligned with the
        # pooled statics (e.g. 2 deg -> 0.125 deg: 12x8 -> 24x16 -> ... -> 192x128)
        print("AsymmetricNet: coarse grid {}x{}{}, encoder {} block(s) {}, bottleneck {} "
              "block(s) + {} GNN layer(s), {} channels; double conv {}, static features {}, "
              "min channels {}".format(
                  *self.coarse_size,
                  f" padded to {self.enc_size[0]}x{self.enc_size[1]}" if self.pad_pow2 else "",
                  n_enc, [f"{h}x{w}" for h, w in enc_sizes], n_mid,
                  self.gnn_layers, enc_out[-1], self.double_conv,
                  self.static_features or "raw", min_channels))
        if self.window is not None:
            print("  target window {} on the {}x{} predictor grid -> cut-out {}x{} ({})".format(
                self.window, *self.coarse_size, *self.crop_size,
                "whole cells, sliced" if _is_whole(self.window)
                else "fractional edges, resampled bilinearly"))
        for s, (h, w) in enumerate(self.up_sizes):
            aligned = (h % self.crop_size[0] == 0 and w % self.crop_size[1] == 0
                       and (self.window is None or _is_whole(self.window)))
            print("  up stage {}: {}x{} ({})".format(
                s + 1, h, w, "aligned with the coarse cells" if aligned
                else "NOT an integer multiple of the coarse grid"))

        self._build_output_head(dec_out_channels, bounds, target_stats)

    def forward(self, input, input_mask, coarse_up=None):
        n_highres = getattr(cfg, "n_highres_inputs", None) or 1
        h_index = n_highres * cfg.n_channel_steps
        static = input[:, :, :h_index]
        static_mask = input_mask[:, :, :h_index]
        hc, wc = self.coarse_size
        coarse = input[:, :, h_index:, :hc, :wc]
        coarse_mask = input_mask[:, :, h_index:, :hc, :wc]
        assert static.shape[2] == self.n_static and coarse.shape[2] == self.n_coarse, (
            "input channels {} + {} do not match the model ({} static, {} coarse)".format(
                static.shape[2], coarse.shape[2], self.n_static, self.n_coarse
            )
        )

        # encoder input: predictors + statics pooled to the coarse grid; with a
        # target window the statics exist only over the target area: pooled to
        # its cells and placed there (mask 0 elsewhere; fractional windows at
        # the nearest whole cells)
        if self.window is None:
            st = _pool(static, self.coarse_size)
            st_m = _pool(static_mask, self.coarse_size, is_mask=True)
        else:
            ch_, cw_ = self.crop_size
            r0 = min(max(int(round(self.window[0])), 0), hc - ch_)
            c0 = min(max(int(round(self.window[1])), 0), wc - cw_)
            st = static.new_zeros(*static.shape[:3], hc, wc)
            st_m = static_mask.new_zeros(*static_mask.shape[:3], hc, wc)
            st[..., r0:r0 + ch_, c0:c0 + cw_] = _pool(static, self.crop_size)
            st_m[..., r0:r0 + ch_, c0:c0 + cw_] = _pool(static_mask, self.crop_size,
                                                       is_mask=True)
        x = torch.cat([coarse, st], dim=2)
        m = torch.cat([coarse_mask, st_m], dim=2)
        if self.pad_pow2:
            ph, pw = self.enc_size[0] - hc, self.enc_size[1] - wc
            x = F.pad(x, (0, pw, 0, ph))
            m = F.pad(m, (0, pw, 0, ph))          # mask 0: the padding is ignored
        hs, hs_mask, states = [], [], []
        for enc in self.encoder:
            x, m, state = enc(x, m, None)
            hs.append(x)
            hs_mask.append(m)
            states.append(state)

        h, h_mask = hs[-1], hs_mask[-1]
        for blk in self.bottleneck:
            h, h_mask, _ = blk(h, h_mask, None)
        if self.gnn_layers:
            b = h.shape[0]
            h, h_mask = sequence_to_batch(h), sequence_to_batch(h_mask)
            for gnn_block in self.gnn:
                h = gnn_block(h, h_mask)
            h, h_mask = batch_to_sequence(h, b), batch_to_sequence(h_mask, b)
        for j, dec in enumerate(self.decoder_coarse):
            level = self.n_enc - 2 - j
            state = states[level + 1] if cfg.recurrent_steps else None
            h, h_mask, _ = dec(h, hs[level], h_mask, hs_mask[level], state)
            if self.decoder_coarse_extra is not None:
                h, h_mask, _ = self.decoder_coarse_extra[j](h, h_mask, None)
        if self.pad_pow2:
            h, h_mask = h[..., :hc, :wc], h_mask[..., :hc, :wc]
        if self.window is not None:
            # only the target area is upsampled
            h = cut_window(h, self.window, self.coarse_size)
            h_mask = cut_window(h_mask, self.window, self.coarse_size, is_mask=True)

        for s, dec in enumerate(self.decoder_up):
            skip = _pool(static, self.up_sizes[s])
            skip_mask = _pool(static_mask, self.up_sizes[s], is_mask=True)
            if self.static_feat is not None:
                b, t = skip.shape[:2]
                skip = self.static_feat[s](skip.reshape(b * t, *skip.shape[2:]))
                skip = skip.reshape(b, t, *skip.shape[1:])
                skip_mask = skip_mask.amax(dim=2, keepdim=True).expand(-1, -1, skip.shape[2], -1, -1)
            h, h_mask, _ = dec(h, skip, h_mask, skip_mask, None)
            if self.decoder_up_extra is not None and s < len(self.decoder_up_extra):
                h, h_mask, _ = self.decoder_up_extra[s](h, h_mask, None)

        return self._apply_output(h, coarse_up=coarse_up)
