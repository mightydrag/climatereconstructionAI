import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_module import AttentionEncoderBlock
from .conv_configs import (
    init_enc_conv_configs,
    init_dec_conv_configs,
    init_enc_conv_configs_orig,
    init_dec_conv_configs_orig,
)
from .encoder_decoder import EncoderBlock, DecoderBlock, sequence_to_batch, batch_to_sequence
from .bounds_scaler import bnd_pass, constrain_bounds
from .temperature_constraints import (
    apply_dewpoint_depression,
    apply_temperature_range,
    target_norm_stats,
)
from .heads import HurdleGammaHead, hurdle_output_layout, gauss_sigma, gauss_target_channels
from ..utils.normalizer import target_data_types
from .graph_conv_module import GraphConvBlock
from .time_pooling import TimePooling
from .. import config as cfg


def encoder_level_size(img_size, level):
    # spatial size of the encoder input at `level` (each encoder block halves
    # the grid with stride 2 and padding kernel // 2, i.e. ceil(size / 2))
    return tuple(-(-int(s) // (2 ** level)) for s in img_size[-2:])


def resolve_fusion_level(img_size, fusion_img_size, net_depth, requested=None):
    """Encoder level at which the channel-fusion stream joins the U-Net.

    Returns (level, crop, level_size):
      level      -- encoder level whose input the fusion channels are
                    concatenated to (0 = together with the primary input)
      crop       -- native (H, W) of the fusion grid if it is coarser than the
                    primary grid (the loader zero-pads it to the primary grid,
                    the model crops it back), else None
      level_size -- (H, W) of that encoder level; a coarse fusion grid that
                    does not match it exactly is resized to it
                    (--fusion-resize)

    Without --fusion-level the deepest level that is at least as large as the
    fusion grid in both dimensions is used, so the coarse fields are never
    downsampled (e.g. 0.1 deg primary, 0.8 deg fusion -> level 3, exact match).
    """
    primary = tuple(int(s) for s in img_size[-2:])
    fusion = tuple(int(s) for s in fusion_img_size[-2:])
    if fusion == primary:
        if requested not in (None, 0):
            raise ValueError(
                "--fusion-level {} requires fusion inputs on a coarser grid than "
                "the primary input; all inputs are on the {} grid".format(
                    requested, primary
                )
            )
        return 0, None, primary
    if fusion[0] > primary[0] or fusion[1] > primary[1]:
        raise ValueError(
            "Fusion inputs ({}) must not be larger than the primary input ({}). "
            "The first --data-types entry defines the (high-resolution) primary "
            "grid".format(fusion, primary)
        )
    if requested is None:
        level = 0
        for i in range(net_depth):
            size = encoder_level_size(primary, i)
            if size[0] >= fusion[0] and size[1] >= fusion[1]:
                level = i
    else:
        if not 0 <= requested < net_depth:
            raise ValueError(
                "--fusion-level must be in [0, {}) for a network depth of {}, "
                "got {}".format(net_depth, net_depth, requested)
            )
        level = requested
    return level, fusion, encoder_level_size(primary, level)


class CRAINet(nn.Module):
    def __init__(
        self,
        img_size=(512, 512),
        enc_dec_layers=4,
        pool_layers=4,
        in_channels=1,
        out_channels=1,
        fusion_img_size=None,
        fusion_enc_layers=None,
        fusion_pool_layers=None,
        fusion_in_channels=0,
        bounds=None,
        target_stats=None,
    ):

        super().__init__()

        self.freeze_enc_bn = False
        self.net_depth = enc_dec_layers + pool_layers
        # channel fusion (no attention): encoder level that receives the
        # fusion stream; fusion_crop is the native (coarse) fusion grid when it
        # differs from the primary grid, None otherwise
        self.fusion_level = None
        self.fusion_crop = None
        self.fusion_level_size = None
        if (
            cfg.attention
            and fusion_img_size is not None
            and tuple(fusion_img_size[-2:]) != tuple(img_size[-2:])
        ):
            raise ValueError(
                "Fusion inputs on a coarser grid ({}) than the primary input ({}) "
                "are only supported with channel fusion, not with "
                "--attention".format(tuple(fusion_img_size[-2:]), tuple(img_size[-2:]))
            )
        # without a fusion stream the time-of-year channels (appended after
        # all input variables) belong to the primary input
        self.has_fusion_input = fusion_in_channels > 0

        dec_out_channels = self._resolve_head_mode(out_channels)

        # initialize channel inputs and outputs and image size for encoder and decoder
        if cfg.n_filters is None:
            enc_conv_configs = init_enc_conv_configs(
                cfg.conv_factor, img_size, enc_dec_layers, pool_layers, in_channels
            )
            dec_conv_configs = init_dec_conv_configs(
                cfg.conv_factor,
                img_size,
                enc_dec_layers,
                pool_layers,
                in_channels,
                dec_out_channels,
            )
        else:
            enc_conv_configs = init_enc_conv_configs_orig(
                img_size, enc_dec_layers, out_channels, cfg.n_filters
            )
            dec_conv_configs = init_dec_conv_configs_orig(
                img_size, enc_dec_layers, dec_out_channels, cfg.n_filters
            )

        if cfg.attention:
            self.attention_depth = fusion_enc_layers + fusion_pool_layers
            attention_enc_conv_configs = init_enc_conv_configs(
                cfg.conv_factor,
                fusion_img_size,
                fusion_enc_layers,
                fusion_pool_layers,
                fusion_in_channels,
            )

            attention_layers = []
            for i in range(self.attention_depth):
                if i < fusion_enc_layers:
                    kernel = (5, 5)
                else:
                    kernel = (3, 3)
                attention_layers.append(
                    AttentionEncoderBlock(
                        conv_config=attention_enc_conv_configs[i],
                        kernel=kernel,
                        stride=(2, 2),
                        activation=nn.ReLU(),
                    )
                )

                # adjust skip channels for decoder
                if i != self.attention_depth - 1:
                    dec_conv_configs[i]["out_channels"] += attention_enc_conv_configs[
                        self.attention_depth - i - 1
                    ]["in_channels"]
                dec_conv_configs[i]["skip_channels"] += (
                    cfg.skip_layers
                    * attention_enc_conv_configs[self.attention_depth - i - 1][
                        "in_channels"
                    ]
                )
                dec_conv_configs[i]["in_channels"] += attention_enc_conv_configs[
                    self.attention_depth - i - 1
                ]["out_channels"]

            self.attention_module = nn.ModuleList(attention_layers)

        elif fusion_img_size is not None:
            # the fusion stream is concatenated to the encoder input of level
            # fusion_level; a coarser fusion grid joins at a deeper level (see
            # resolve_fusion_level), a fusion grid equal to the primary grid
            # joins at level 0 as before
            self.fusion_level, self.fusion_crop, self.fusion_level_size = (
                resolve_fusion_level(
                    img_size,
                    fusion_img_size,
                    self.net_depth,
                    getattr(cfg, "fusion_level", None),
                )
            )
            self.channel_fusion_depth = self.net_depth - self.fusion_level
            print(
                "in channels 1: ",
                enc_conv_configs[self.net_depth - self.channel_fusion_depth][
                    "in_channels"
                ],
            )
            enc_conv_configs[self.net_depth - self.channel_fusion_depth][
                "in_channels"
            ] += fusion_in_channels
            print(
                "in channels 2: ",
                enc_conv_configs[self.net_depth - self.channel_fusion_depth][
                    "in_channels"
                ],
            )
            dec_conv_configs[self.channel_fusion_depth - 1]["skip_channels"] += (
                cfg.skip_layers * fusion_in_channels
            )

        # define encoding layers
        encoding_layers = []
        for i in range(0, self.net_depth):
            encoding_layers.append(
                EncoderBlock(
                    conv_config=enc_conv_configs[i],
                    kernel=enc_conv_configs[i]["kernel"],
                    stride=(2, 2),
                    activation=nn.ReLU(),
                )
            )
        self.encoder = nn.ModuleList(encoding_layers)

        # define decoding layers
        decoding_layers = []
        for i in range(self.net_depth):
            if i == self.net_depth - 1:
                # linear output layer; with --hurdle-head features it is a
                # feature layer whose activations feed the 1x1 parameter convs
                activation = (nn.LeakyReLU() if self.hurdle_head_mode == "features"
                              else None)
                bias = True
            else:
                activation = nn.LeakyReLU()
                bias = False
            decoding_layers.append(
                DecoderBlock(
                    conv_config=dec_conv_configs[i],
                    kernel=dec_conv_configs[i]["kernel"],
                    stride=(1, 1),
                    activation=activation,
                    bias=bias,
                )
            )
        self.decoder = nn.ModuleList(decoding_layers)

        # optional temporal pooling: collapse the input time window to a
        # single (daily) output field directly inside the model
        self.time_pooling = getattr(cfg, "time_pooling", "none")
        if self.time_pooling != "none":
            channel_modes = getattr(cfg, "time_pooling_channel_modes", None)
            level_channels = [enc_conv_configs[0]["in_channels"]] + [
                enc_conv_configs[i]["out_channels"] for i in range(self.net_depth)
            ]
            # mirror the channel concatenations applied to the skip states in
            # forward(): with attention the fusion input is concatenated at
            # level net_depth - attention_depth and each attention map at the
            # level above it; without attention the fusion input is concatenated
            # at level net_depth - channel_fusion_depth (at level 0 this is
            # already included in enc_conv_configs[0]["in_channels"])
            if cfg.attention:
                fusion_level = self.net_depth - self.attention_depth
                level_channels[fusion_level] += fusion_in_channels
                for i in range(self.attention_depth):
                    level_channels[fusion_level + 1 + i] += attention_enc_conv_configs[i][
                        "out_channels"
                    ]
            elif fusion_img_size is not None:
                fusion_level = self.net_depth - self.channel_fusion_depth
                if fusion_level > 0:
                    level_channels[fusion_level] += fusion_in_channels
            if channel_modes is not None:
                assert len(channel_modes) == level_channels[0], (
                    "--time-pooling-channel-modes must have one entry per input "
                    f"channel ({level_channels[0]}), got {len(channel_modes)}"
                )
            self.time_pools = nn.ModuleList()
            for c in level_channels:
                modes = None
                if channel_modes is not None:
                    modes = (list(channel_modes) * (c // len(channel_modes) + 1))[:c]
                self.time_pools.append(
                    TimePooling(c, mode=self.time_pooling, channel_modes=modes)
                )

        # optional graph convolution (GNN) layers at the bottleneck
        self.gnn_layers = getattr(cfg, "gnn_layers", 0)
        if self.gnn_layers:
            gnn_channels = enc_conv_configs[self.net_depth - 1]["out_channels"]
            self.gnn = nn.ModuleList(
                [
                    GraphConvBlock(gnn_channels, getattr(cfg, "gnn_neighbors", 8))
                    for _ in range(self.gnn_layers)
                ]
            )

        self._build_output_head(
            dec_conv_configs[self.net_depth - 1]["out_channels"], bounds, target_stats
        )

    # ------------------------------------------------------------------
    # output head (shared with AsymmetricNet)
    # ------------------------------------------------------------------
    def _resolve_head_mode(self, out_channels):
        """Set self.hurdle_head_mode from --hurdle-head/--hurdle-data-types and
        return the number of channels the last decoder layer must produce."""
        # hurdle head mode (see --hurdle-head): 'direct' (default) lets the
        # last decoder layer output the three parameters (logit p, raw k,
        # log mu) of every hurdle variable itself, so they are independent
        # functions of the decoder features; 'conv1' is the original head (one
        # decoder channel per target, mapped by a 1x1 conv to the three
        # parameters, i.e. p, k and mu all depend on ONE number per cell) and is
        # only kept to load checkpoints trained with it
        if getattr(cfg, "data_types", None) is not None:
            head_target_types = target_data_types()
        else:
            head_target_types = []
        head_types = [
            t for t in (getattr(cfg, "hurdle_data_types", None) or [])
            if t in head_target_types
        ]
        self.hurdle_head_mode = (
            (getattr(cfg, "hurdle_head", None) or "direct") if head_types else None
        )
        dec_out_channels = out_channels
        if self.hurdle_head_mode == "direct":
            head_layout = hurdle_output_layout(head_target_types, head_types)
            dec_out_channels = head_layout[-1][2] + head_layout[-1][3]
        elif self.hurdle_head_mode == "features":
            # last decoder layer -> N features (with activation) -> 1x1 convs
            assert len(head_types) == len(head_target_types), (
                "--hurdle-head features needs every target to be a hurdle "
                "variable (--hurdle-data-types); use 'direct' for mixed targets"
            )
            dec_out_channels = int(getattr(cfg, "hurdle_head_features", None) or 64)
        # Gaussian head: one extra sigma channel per --gauss-data-types target,
        # appended after the regular output channels; the regular channel is
        # the mean (bounds-scaled, physically constrained as always)
        self.gauss_channels = gauss_target_channels(
            head_target_types, getattr(cfg, "gauss_data_types", None)
        )
        self.n_gauss = len(self.gauss_channels)
        if self.n_gauss:
            assert not (set(head_target_types[c] for c in self.gauss_channels) & set(head_types)), (
                "a target cannot be in both --gauss-data-types and --hurdle-data-types"
            )
            assert self.hurdle_head_mode != "features", (
                "--gauss-data-types cannot be combined with --hurdle-head features"
            )
            self.gauss_sigma_min = float(getattr(cfg, "gauss_sigma_min", 1e-3) or 1e-3)
            dec_out_channels += self.n_gauss
        return dec_out_channels

    def _build_output_head(self, head_in_channels, bounds, target_stats):
        """Bounds scaling, hurdle-gamma head and the physical-ordering
        parameterisations of the targets; head_in_channels is the channel
        count of the last decoder layer."""
        head_in_channels -= getattr(self, "n_gauss", 0)   # sigma channels are split off first
        # optional distributional head for selected target variables; when
        # disabled (default) the output is a single bounds-scaled channel per
        # variable, exactly as before
        if getattr(cfg, "data_types", None) is not None:
            target_types = target_data_types()
        else:
            target_types = []
        if len(target_types) == len(bounds):
            self.binder = constrain_bounds(bounds, target_types=target_types)
        else:
            self.binder = constrain_bounds(bounds)
        self.hurdle_types = [
            t for t in (getattr(cfg, "hurdle_data_types", None) or []) if t in target_types
        ]
        if self.hurdle_types:
            self.hurdle_layout = hurdle_output_layout(target_types, self.hurdle_types)
            self.hurdle_head = HurdleGammaHead(
                head_in_channels,
                len(self.hurdle_types),
                mode=self.hurdle_head_mode,
            )
        else:
            self.hurdle_layout = None
            self.hurdle_head = None

        # optional physical-ordering parameterizations of the targets:
        # --temperature-range: Tmin <= Tmax via midpoint and diurnal range,
        # --dewpoint-depression: Td <= T via a non-negative depression.
        # The target normalization statistics are buffers: persistent (stored
        # in the checkpoint) when a parameterization is active, non-persistent
        # for the hard Td <= T clamp so checkpoints trained without them still
        # load. Persistent marker buffers make a checkpoint trained with a
        # different parameterization fail to load instead of being silently
        # misinterpreted (the channel shapes are identical).
        self.temperature_range = None
        self.depression = None
        range_types = getattr(cfg, "temperature_range", None)
        dep_types = getattr(cfg, "dewpoint_depression", None)
        constrained = bool(range_types) or bool(dep_types)
        if constrained:
            assert self.hurdle_head is None, (
                "--temperature-range/--dewpoint-depression cannot be combined "
                "with --hurdle-data-types"
            )
            missing = [
                t for t in (range_types or []) + (dep_types or []) if t not in target_types
            ]
            assert not missing, (
                "types {} are not target data types {}".format(missing, target_types)
            )
        if self.hurdle_head is None and (constrained or self.binder.td_t_pairs):
            mean, std = target_norm_stats(target_stats, len(target_types))
            self.register_buffer(
                "target_mean", torch.tensor(mean, dtype=torch.float32), persistent=constrained
            )
            self.register_buffer(
                "target_std", torch.tensor(std, dtype=torch.float32), persistent=constrained
            )
        if range_types:
            self.temperature_range = (
                target_types.index(range_types[0]),
                target_types.index(range_types[1]),
            )
            for i in self.temperature_range:
                assert self.binder.binders[i] is bnd_pass, (
                    "--temperature-range targets must be unbounded "
                    "(no --min-bounds/--max-bounds for {})".format(target_types[i])
                )
            self.dtr_scale = float(getattr(cfg, "dtr_scale", 5.0))
            self.register_buffer("temperature_range_on", torch.ones(1))
        if dep_types:
            self.depression = (
                target_types.index(dep_types[0]),
                [target_types.index(t) for t in dep_types[1:]],
            )
            self.depression_scale = float(getattr(cfg, "depression_scale", 5.0))
            self.register_buffer("dewpoint_depression_on", torch.ones(1))
            # the soft depression replaces the hard Td <= T clamp
            self.binder.td_t_pairs = []

    def _apply_output(self, h, coarse_up=None):
        """Decoder output (B, T, C, H, W) -> model output: hurdle parameters
        or bounds-scaled, physically constrained target channels, followed by
        the sigma channels of the Gaussian head (--gauss-data-types)."""
        raw_sigma = None
        if getattr(self, "n_gauss", 0):
            raw_sigma = h[:, :, -self.n_gauss:]
            h = h[:, :, :-self.n_gauss]
        if self.hurdle_head is not None:
            h = self._apply_hurdle_head(h, coarse_up=coarse_up)
        else:
            if hasattr(self, "target_mean"):
                h = self.binder.scale(h, self.target_mean, self.target_std)
            else:
                h = self.binder.scale(h)
            # range first, so the depression references the constrained
            # temperatures (midpoint of Tmax/Tmin)
            if self.temperature_range is not None:
                tmax_idx, tmin_idx = self.temperature_range
                h = apply_temperature_range(
                    h, tmax_idx, tmin_idx, self.target_mean, self.target_std,
                    self.dtr_scale,
                )
            if self.depression is not None:
                td_idx, ref_idx = self.depression
                h = apply_dewpoint_depression(
                    h, td_idx, ref_idx, self.target_mean, self.target_std,
                    self.depression_scale,
                )
        if raw_sigma is not None:
            h = torch.cat([h, gauss_sigma(raw_sigma, self.gauss_sigma_min)], dim=2)
        return h

    def _apply_hurdle_head(self, h, coarse_up=None):
        # h: (B, T, C, H, W) decoder output; returns (B, T, C_out, H, W) where
        # each hurdle variable occupies 3 channels (occurrence logit, gamma
        # shape, conditional mean) and plain variables keep their
        # bounds-scaled channel. 'direct' mode: C == C_out, the decoder
        # channels already follow the output layout (3 raw parameters per
        # hurdle variable); 'conv1' (legacy) mode: C == out_channels, one
        # channel per target
        b, t, c, hh, ww = h.shape
        n_out_total = self.hurdle_layout[-1][2] + self.hurdle_layout[-1][3]
        direct = self.hurdle_head.direct
        out = h.new_zeros(b, t, n_out_total, hh, ww)
        plain_channels = {}
        for target_idx, is_hurdle, out_start, n_out in self.hurdle_layout:
            if not is_hurdle:
                src = out_start if direct else target_idx
                ch = h[:, :, src:src + 1]
                ch = self.binder.binders[target_idx](ch, *self.binder.params[target_idx])
                plain_channels[target_idx] = (out_start, ch)
        for td_idx, t_idx in self.binder.td_t_pairs:
            if td_idx in plain_channels and t_idx in plain_channels:
                out_start, ch = plain_channels[td_idx]
                plain_channels[td_idx] = (
                    out_start,
                    torch.minimum(ch, plain_channels[t_idx][1]),
                )
        for target_idx, (out_start, ch) in plain_channels.items():
            out[:, :, out_start:out_start + 1] = ch
        if direct:
            # raw parameters of the hurdle variables, in layout order:
            # (B, T, 3 * n_hurdle, H, W) -> (B * T, 3 * n_hurdle, H, W)
            x = torch.cat(
                [h[:, :, s:s + 3] for _, is_h, s, _ in self.hurdle_layout if is_h], dim=2
            )
            x = x.reshape(b * t, x.shape[2], hh, ww)
        else:
            x = h.reshape(b * t, c, hh, ww)
        logit_p, k, mu = self.hurdle_head(x, coarse_up=coarse_up)
        j = 0
        for target_idx, is_hurdle, out_start, n_out in self.hurdle_layout:
            if is_hurdle:
                triple = torch.cat([logit_p[:, j:j + 1], k[:, j:j + 1], mu[:, j:j + 1]], dim=1)
                out[:, :, out_start:out_start + 3] = triple.reshape(b, t, 3, hh, ww)
                j += 1
        return out

    @staticmethod
    def _resize_fusion(fusion_input, fusion_input_mask, size):
        # bring the (native, coarse) fusion stream to the grid of the encoder
        # level it joins; --fusion-resize nearest (default) keeps the coarse
        # cell values, bilinear interpolates them; masks stay binary
        batch_size = fusion_input.shape[0]
        mode = getattr(cfg, "fusion_resize", None) or "nearest"
        kwargs = {"align_corners": False} if mode == "bilinear" else {}
        fusion_input = batch_to_sequence(
            F.interpolate(sequence_to_batch(fusion_input), size=size, mode=mode, **kwargs),
            batch_size,
        )
        fusion_input_mask = batch_to_sequence(
            F.interpolate(sequence_to_batch(fusion_input_mask), size=size, mode="nearest"),
            batch_size,
        )
        return fusion_input, fusion_input_mask

    def forward(self, input, input_mask, coarse_up=None):
        # create lists for skip connections
        # We split the inputs in case we use the attention module with different image dimension
        # primary stream: the first --n-highres-inputs variables
        n_highres = getattr(cfg, "n_highres_inputs", None) or 1
        h_index = n_highres * cfg.n_channel_steps
        if not self.has_fusion_input:
            h_index += getattr(cfg, "n_time_channels", 0)
        hs = [input[:, :, :h_index, :, :]]
        hs_mask = [input_mask[:, :, :h_index, :, :]]
        recurrent_states = []

        fusion_input = input[:, :, h_index:, :, :]
        fusion_input_mask = input_mask[:, :, h_index:, :, :]
        if self.fusion_crop is not None and fusion_input.shape[2] != 0:
            # coarse fusion stream: the loader zero-pads it to the primary
            # grid so all inputs share one tensor; crop back to the native grid
            hc, wc = self.fusion_crop
            fusion_input = fusion_input[..., :hc, :wc]
            fusion_input_mask = fusion_input_mask[..., :hc, :wc]
        h_fusion = fusion_input
        h_fusion_mask = fusion_input_mask
        hs_fusion = []
        hs_fusion_mask = []
        recurrent_fusion_states = []

        # forward pass encoding layers
        for i in range(self.net_depth):
            if h_fusion.size()[2] != 0 and i == self.fusion_level:
                if not cfg.attention:
                    if h_fusion.shape[-2:] != hs[i].shape[-2:]:
                        h_fusion, h_fusion_mask = self._resize_fusion(
                            h_fusion, h_fusion_mask, tuple(hs[i].shape[-2:])
                        )
                    hs[i] = torch.cat([hs[i], h_fusion], dim=2)
                    hs_mask[i] = torch.cat([hs_mask[i], h_fusion_mask], dim=2)

            h, h_mask, recurrent_state = self.encoder[i](hs[i], hs_mask[i], None)

            # execute attention module if configured
            if cfg.attention and i >= (self.net_depth - self.attention_depth):
                attention_index = i - (self.net_depth - self.attention_depth)
                h_fusion, h_fusion_mask, attention_recurrent_state, attention = (
                    self.attention_module[attention_index](
                        h_fusion, h_fusion_mask, None, h
                    )
                )
                hs_fusion.append(attention)
                hs_fusion_mask.append(h_fusion_mask)
                recurrent_fusion_states.append(attention_recurrent_state)

            # save hidden states for skip connections
            hs.append(h)
            recurrent_states.append(recurrent_state)
            hs_mask.append(h_mask)

        # concat attentions
        if cfg.attention:
            hs[self.net_depth - self.attention_depth] = torch.cat(
                [hs[self.net_depth - self.attention_depth], fusion_input], dim=2
            )
            hs_mask[self.net_depth - self.attention_depth] = torch.cat(
                [hs_mask[self.net_depth - self.attention_depth], fusion_input_mask],
                dim=2,
            )
            for i in range(self.attention_depth):
                hs[i + (self.net_depth - self.attention_depth) + 1] = torch.cat(
                    [hs[i + (self.net_depth - self.attention_depth) + 1], hs_fusion[i]],
                    dim=2,
                )
                hs_mask[i + (self.net_depth - self.attention_depth) + 1] = torch.cat(
                    [
                        hs_mask[i + (self.net_depth - self.attention_depth) + 1],
                        hs_fusion_mask[i],
                    ],
                    dim=2,
                )

                if cfg.lstm_steps:
                    recurrent_state_h, recurrent_state_c = recurrent_states[
                        i + (self.net_depth - self.attention_depth)
                    ]
                    recurrent_fusion_state_h, recurrent_fusion_state_c = (
                        recurrent_fusion_states[i]
                    )
                    recurrent_state_h = torch.cat(
                        [recurrent_state_h, recurrent_fusion_state_h], dim=1
                    )
                    recurrent_state_c = torch.cat(
                        [recurrent_state_c, recurrent_fusion_state_c], dim=1
                    )
                    recurrent_states[i + (self.net_depth - self.attention_depth)] = (
                        recurrent_state_h,
                        recurrent_state_c,
                    )
                elif cfg.gru_steps:
                    recurrent_state_h = recurrent_states[
                        i + (self.net_depth - self.attention_depth)
                    ]
                    recurrent_fusion_state_h = recurrent_fusion_states[i]
                    recurrent_state_h = torch.cat(
                        [recurrent_state_h, recurrent_fusion_state_h], dim=1
                    )
                    recurrent_states[i + (self.net_depth - self.attention_depth)] = (
                        recurrent_state_h
                    )

        # # reverse all hidden states
        # if cfg.recurrent_steps:
        #     for i in range(self.net_depth):
        #         hs[i] = torch.flip(hs[i], (1,))
        #         hs_mask[i] = torch.flip(hs_mask[i], (1,))

        # collapse the time window to a single output field (e.g. daily)
        if self.time_pooling != "none" and cfg.recurrent_steps:
            for i in range(len(hs)):
                pool = self.time_pools[i]
                ref = hs[i].shape[2:]  # (C, H, W) of this level before pooling
                w_attn = pool.attention_weights(hs[i]) if pool.uses_attention else {}
                # pool the recurrent state of the matching encoder level with
                # the same weights so the decoder state is not biased toward
                # the last time step (skipped for fusion-concatenated states,
                # whose channel count exceeds the level's skip channels)
                if i > 0 and recurrent_states[i - 1] is not None:
                    state = recurrent_states[i - 1]
                    states = state if isinstance(state, tuple) else (state,)
                    if all(s.shape[1:] == ref for s in states):
                        pooled = tuple(
                            pool.apply_state(s, hs[i].shape[1], w_attn) for s in states
                        )
                        recurrent_states[i - 1] = (
                            pooled if isinstance(state, tuple) else pooled[0]
                        )
                hs[i] = pool(hs[i])
                hs_mask[i] = hs_mask[i].mean(dim=1, keepdim=True)

        h, h_mask = hs[self.net_depth], hs_mask[self.net_depth]

        # apply GNN layers at the bottleneck
        if self.gnn_layers:
            batch_size = h.shape[0]
            h = sequence_to_batch(h)
            h_mask = sequence_to_batch(h_mask)
            for gnn_block in self.gnn:
                h = gnn_block(h, h_mask)
            h = batch_to_sequence(h, batch_size)
            h_mask = batch_to_sequence(h_mask, batch_size)

        # forward pass decoding layers
        for i in range(self.net_depth):
            if cfg.recurrent_steps:
                h, h_mask, recurrent_state = self.decoder[i](
                    h,
                    hs[self.net_depth - i - 1],
                    h_mask,
                    hs_mask[self.net_depth - i - 1],
                    recurrent_states[self.net_depth - 1 - i],
                )
            else:
                h, h_mask, recurrent_state = self.decoder[i](
                    h,
                    hs[self.net_depth - i - 1],
                    h_mask,
                    hs_mask[self.net_depth - i - 1],
                    None,
                )

        h = self._apply_output(h, coarse_up=coarse_up)

        # return last element of output from last decoding layer
        return h

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_enc_bn:
            for i in range(self.net_depth):
                if hasattr(self.encoder[i].partial_conv, "bn"):
                    if isinstance(self.encoder[i].partial_conv.bn, nn.BatchNorm2d):
                        self.encoder[i].eval()
        # nn.Module.train/eval return the module (model.eval() chaining)
        return self
