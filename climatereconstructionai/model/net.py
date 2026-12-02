import torch
import torch.nn as nn

from .attention_module import AttentionEncoderBlock
from .conv_configs import (
    init_enc_conv_configs,
    init_dec_conv_configs,
    init_enc_conv_configs_orig,
    init_dec_conv_configs_orig,
)
from .encoder_decoder import EncoderBlock, DecoderBlock, sequence_to_batch, batch_to_sequence
from .bounds_scaler import bnd_exp, bnd_pass, bnd_sigmoid, constrain_bounds
from .temperature_constraints import (
    apply_dewpoint_depression,
    apply_temperature_range,
    target_norm_stats,
)
from .heads import HurdleGammaHead, hurdle_output_layout, smooth_coarse
from ..utils.normalizer import is_precip_data_type, target_data_types
from .graph_conv_module import GraphConvBlock
from .time_pooling import TimePooling
from .. import config as cfg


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
                out_channels,
            )
        else:
            enc_conv_configs = init_enc_conv_configs_orig(
                img_size, enc_dec_layers, out_channels, cfg.n_filters
            )
            dec_conv_configs = init_dec_conv_configs_orig(
                img_size, enc_dec_layers, out_channels, cfg.n_filters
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
            self.channel_fusion_depth = fusion_enc_layers + fusion_pool_layers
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
                activation = None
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
        self.hurdle_residual = bool(getattr(cfg, "hurdle_residual", False)) and bool(
            self.hurdle_types
        )
        if self.hurdle_types:
            self.hurdle_layout = hurdle_output_layout(target_types, self.hurdle_types)
            self.hurdle_head = HurdleGammaHead(
                dec_conv_configs[self.net_depth - 1]["out_channels"],
                len(self.hurdle_types),
                residual=self.hurdle_residual,
                offset=getattr(cfg, "hurdle_residual_offset", 0.1) if self.hurdle_residual else 1.0,
            )
        else:
            self.hurdle_layout = None
            self.hurdle_head = None
        if self.hurdle_residual:
            self._init_hurdle_residual(target_stats)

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

        # optional residual formulation for plain (non-hurdle) targets: the
        # coarse input field of the same variable is the base, the network
        # predicts the correction (--residual-data-types)
        self.residual_targets = None
        if getattr(cfg, "residual_data_types", None):
            self._init_residual(target_stats, target_types)

    def _init_residual(self, target_stats, target_types):
        res_types = list(cfg.residual_data_types)
        assert self.hurdle_head is None, (
            "--residual-data-types is for plain targets; use --hurdle-residual "
            "for hurdle variables"
        )
        assert not getattr(cfg, "channel_steps", None), (
            "--residual-data-types is not implemented for --channel-steps"
        )
        assert cfg.n_target_data > 0, "--residual-data-types requires --n-target-data > 0"
        missing = [t for t in res_types if t not in target_types]
        assert not missing, "residual types {} are not targets {}".format(missing, target_types)
        n_all = len(cfg.data_types)
        input_types = list(cfg.data_types[: n_all - cfg.n_target_data])
        in_idx = getattr(cfg, "residual_input_indices", None)
        if in_idx:
            # explicit: data type names are not unique (t2m, t2max, t2min are
            # all '2t' in the CERRA files)
            in_idx = [int(i) for i in in_idx]
            assert len(in_idx) == len(res_types), (
                "--residual-input-indices needs one index per --residual-data-types entry"
            )
        else:
            absent = [t for t in res_types if t not in input_types]
            assert not absent, (
                "no coarse input of type {} for the residual base (inputs: {}); "
                "use --residual-input-indices".format(absent, input_types)
            )
            in_idx = [input_types.index(t) for t in res_types]
        assert all(0 <= i < len(input_types) for i in in_idx), (
            "--residual-input-indices {} out of range for {} inputs".format(in_idx, len(input_types))
        )
        t_idx = [target_types.index(t) for t in res_types]

        if cfg.normalize_data and target_stats is not None:
            in_mean = [float(target_stats["mean"][i]) for i in in_idx]
            in_std = [float(target_stats["std"][i]) for i in in_idx]
            off = n_all - len(target_types)
            t_mean = [float(target_stats["mean"][off + c]) for c in t_idx]
            t_std = [float(target_stats["std"][off + c]) for c in t_idx]
        else:
            in_mean, in_std = [0.0] * len(in_idx), [1.0] * len(in_idx)
            t_mean, t_std = [0.0] * len(t_idx), [1.0] * len(t_idx)

        # persistent: evaluation (e.g. MPI-GE) decodes with the training statistics
        self.register_buffer("res_in_idx", torch.tensor(in_idx, dtype=torch.long))
        self.register_buffer("res_in_mean", torch.tensor(in_mean, dtype=torch.float32))
        self.register_buffer("res_in_std", torch.tensor(in_std, dtype=torch.float32))
        self.register_buffer(
            "res_in_log",
            torch.tensor([is_precip_data_type(input_types[i]) for i in in_idx], dtype=torch.bool),
        )
        self.register_buffer("res_t_mean", torch.tensor(t_mean, dtype=torch.float32))
        self.register_buffer("res_t_std", torch.tensor(t_std, dtype=torch.float32))
        self.register_buffer(
            "res_t_log",
            torch.tensor([is_precip_data_type(target_types[c]) for c in t_idx], dtype=torch.bool),
        )
        # std of the residual (target - base) in normalized target units; set
        # from training data by estimate_residual_scale() before training
        self.register_buffer("residual_scale", torch.ones(len(t_idx)))
        self.residual_targets = t_idx
        self.residual_block = int(getattr(cfg, "coarse_block", 20))

        # channels whose base enters through a constraint parameterization
        self.residual_via_constraint = set()
        if self.temperature_range is not None:
            pair = set(self.temperature_range)
            inside = pair & set(t_idx)
            assert not inside or inside == pair, (
                "--temperature-range with --residual-data-types needs both Tmax and Tmin as residual types"
            )
            self.residual_via_constraint |= inside
        if self.depression is not None:
            td, refs = self.depression
            if td in t_idx:
                assert all(r in t_idx for r in refs), (
                    "--dewpoint-depression with a residual dewpoint needs the reference "
                    "temperatures as residual types too"
                )
                self.residual_via_constraint.add(td)
        for c in t_idx:
            if c not in self.residual_via_constraint:
                assert self.binder.binders[c] in (bnd_pass, bnd_exp, bnd_sigmoid)

    def _residual_base(self, input, input_mask, t_out):
        # coarse base of each residual target: (base_n, base_phys), both
        # (B, t_out, n_res, H, W); base_n in normalized (log1p for precip)
        # target units, base_phys in physical units
        if t_out != input.shape[1]:
            assert t_out == 1, (
                "decoder output has {} time steps, input {}".format(t_out, input.shape[1])
            )
            s = cfg.recurrent_steps
            input, input_mask = input[:, s:s + 1], input_mask[:, s:s + 1]
        b, t, _, hh, ww = input.shape
        view = (1, 1, -1, 1, 1)
        x = input[:, :, self.res_in_idx]
        m = input_mask[:, :, self.res_in_idx].to(x.dtype)
        x = x * self.res_in_std.view(view) + self.res_in_mean.view(view)
        x = torch.where(self.res_in_log.view(view), torch.expm1(x).clamp_min(0.0), x)
        n = x.shape[2]
        phys = smooth_coarse(
            x.reshape(b * t, n, hh, ww), self.residual_block, m.reshape(b * t, n, hh, ww)
        ).reshape(b, t, n, hh, ww)
        trans = torch.where(self.res_t_log.view(view), torch.log1p(phys.clamp_min(0.0)), phys)
        base_n = (trans - self.res_t_mean.view(view)) / self.res_t_std.view(view)
        return base_n, phys

    def _add_residual(self, h, base_n):
        # base + correction for residual channels that are not handled by a
        # constraint. Bounded channels: the base is mapped through the inverse
        # of the bounds function, so the bound still holds and a zero network
        # output reproduces the base exactly
        channels = list(torch.unbind(h, dim=2))
        for j, c in enumerate(self.residual_targets):
            if c in self.residual_via_constraint:
                continue
            binder, params = self.binder.binders[c], self.binder.params[c]
            bj = base_n[:, :, j]
            if binder is bnd_pass:
                channels[c] = bj + self.residual_scale[j] * channels[c]
            elif binder is bnd_exp:
                y0 = params[0]
                sign = params[1] if len(params) > 1 else 1
                pre = sign * torch.log((sign * (bj - y0)).clamp_min(1e-4))
                channels[c] = pre + channels[c]
            else:  # bnd_sigmoid
                ymin, ymax = params
                q = ((bj - ymin) / (ymax - ymin)).clamp(1e-4, 1 - 1e-4)
                channels[c] = torch.log(q) - torch.log1p(-q) + channels[c]
        return torch.stack(channels, dim=2)

    @torch.no_grad()
    def estimate_residual_scale(self, batches, steady_mask=None):
        # std of (target - base) in normalized target units over the steady
        # mask, from a few training batches (image, mask, gt). Called once
        # before training; stored in the checkpoint
        if self.residual_targets is None:
            return
        n = len(self.residual_targets)
        s1 = torch.zeros(n, device=self.residual_scale.device, dtype=torch.float64)
        s2 = torch.zeros_like(s1)
        cnt = torch.zeros_like(s1)
        sm = None
        if steady_mask is not None:
            sm = steady_mask
            while sm.dim() > 2:
                sm = sm[0]
            sm = sm.to(self.residual_scale.device).bool()
        for image, mask, gt in batches:
            base_n, _ = self._residual_base(image, mask, image.shape[1])
            s = cfg.recurrent_steps
            base_n = base_n[:, s]
            gt_t = gt[:, s][:, list(cfg.gt_channels)]
            m_base = mask[:, s][:, self.res_in_idx] > 0
            for j, c in enumerate(self.residual_targets):
                r = (gt_t[:, c] - base_n[:, j]).double()
                valid = m_base[:, j]
                if sm is not None:
                    valid = valid & sm
                r = r[valid]
                s1[j] += r.sum()
                s2[j] += (r * r).sum()
                cnt[j] += r.numel()
        mean = s1 / cnt.clamp_min(1)
        std = (s2 / cnt.clamp_min(1) - mean * mean).clamp_min(1e-8).sqrt()
        self.residual_scale.copy_(std.to(self.residual_scale.dtype))
        return self.residual_scale

    def _init_hurdle_residual(self, target_stats):
        # locate the coarse input channel of each hurdle variable (same data
        # type among the inputs, e.g. 'tp' in --data-types tp,...,tp) and store
        # how to undo its normalization. Persistent buffers: at evaluation the
        # checkpoint's training statistics are used, not those of the eval data
        assert not getattr(cfg, "channel_steps", None), (
            "--hurdle-residual is not implemented for --channel-steps"
        )
        assert cfg.n_target_data > 0, "--hurdle-residual requires --n-target-data > 0"
        input_types = list(cfg.data_types[: len(cfg.data_types) - cfg.n_target_data])
        missing = [t for t in self.hurdle_types if t not in input_types]
        assert not missing, (
            "--hurdle-residual needs the coarse field of {} as an input data type "
            "(inputs: {})".format(missing, input_types)
        )
        idx = [input_types.index(t) for t in self.hurdle_types]
        if cfg.normalize_data and target_stats is not None:
            mean = [float(target_stats["mean"][i]) for i in idx]
            std = [float(target_stats["std"][i]) for i in idx]
        else:
            mean, std = [0.0] * len(idx), [1.0] * len(idx)
        self.register_buffer("hurdle_coarse_idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("hurdle_coarse_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("hurdle_coarse_std", torch.tensor(std, dtype=torch.float32))
        self.register_buffer(
            "hurdle_coarse_log",
            torch.tensor([is_precip_data_type(input_types[i]) for i in idx], dtype=torch.bool),
        )
        self.hurdle_coarse_block = int(getattr(cfg, "coarse_block", 20))

    def _coarse_up_from_input(self, input, input_mask, t_out):
        # input: (B, T, C, H, W), normalized (and log1p for precip types);
        # returns the smooth coarse field in raw units, (B * t_out, n_hurdle, H, W).
        # If the decoder output has one time step only (time pooling), the
        # coarse field of the target step cfg.recurrent_steps is used
        if t_out != input.shape[1]:
            assert t_out == 1, (
                "decoder output has {} time steps, input {}".format(t_out, input.shape[1])
            )
            s = cfg.recurrent_steps
            input, input_mask = input[:, s:s + 1], input_mask[:, s:s + 1]
        b, t, _, hh, ww = input.shape
        x = input[:, :, self.hurdle_coarse_idx]
        m = input_mask[:, :, self.hurdle_coarse_idx].to(x.dtype)
        view = (1, 1, -1, 1, 1)
        x = x * self.hurdle_coarse_std.view(view) + self.hurdle_coarse_mean.view(view)
        x = torch.where(self.hurdle_coarse_log.view(view), torch.expm1(x), x).clamp_min(0.0)
        n = x.shape[2]
        x = x.reshape(b * t, n, hh, ww)
        m = m.reshape(b * t, n, hh, ww)
        return smooth_coarse(x, self.hurdle_coarse_block, m)

    def _apply_hurdle_head(self, h, coarse_up=None):
        # h: (B, T, C, H, W) decoder output with C == out_channels; returns
        # (B, T, C_out, H, W) where each hurdle variable occupies 3 channels
        # (occurrence logit, gamma shape, conditional mean) and plain
        # variables keep their bounds-scaled channel
        b, t, c, hh, ww = h.shape
        n_out_total = self.hurdle_layout[-1][2] + self.hurdle_layout[-1][3]
        out = h.new_zeros(b, t, n_out_total, hh, ww)
        plain_channels = {}
        for target_idx, is_hurdle, out_start, n_out in self.hurdle_layout:
            if not is_hurdle:
                ch = h[:, :, target_idx:target_idx + 1]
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
        x = h.reshape(b * t, c, hh, ww)
        logit_p, k, mu = self.hurdle_head(x, coarse_up=coarse_up)
        j = 0
        for target_idx, is_hurdle, out_start, n_out in self.hurdle_layout:
            if is_hurdle:
                triple = torch.cat([logit_p[:, j:j + 1], k[:, j:j + 1], mu[:, j:j + 1]], dim=1)
                out[:, :, out_start:out_start + 3] = triple.reshape(b, t, 3, hh, ww)
                j += 1
        return out

    def _base_input_indices(self):
        idx = []
        if getattr(self, "hurdle_residual", False):
            idx += self.hurdle_coarse_idx.tolist()
        if self.residual_targets is not None:
            idx += self.res_in_idx.tolist()
        return sorted(set(idx))

    def forward(self, input, input_mask, coarse_up=None):
        # raw inputs for the residual base fields; with --hide-base-inputs the
        # base channels are masked out for the network (partial convolutions
        # treat them as missing), so a raw, non-detrended base does not feed
        # the trend back into the network when detrended _dt inputs are used
        raw_input, raw_mask = input, input_mask
        if getattr(cfg, "hide_base_inputs", False):
            idx = self._base_input_indices()
            if idx:
                keep = torch.ones(input.shape[2], dtype=input.dtype, device=input.device)
                keep[idx] = 0.0
                keep = keep.view(1, 1, -1, 1, 1)
                input_mask = input_mask * keep
                input = input * keep
        # create lists for skip connections
        # We split the inputs in case we use the attention module with different image dimension
        h_index = cfg.n_channel_steps
        hs = [input[:, :, :h_index, :, :]]
        hs_mask = [input_mask[:, :, :h_index, :, :]]
        recurrent_states = []

        fusion_input = input[:, :, h_index:, :, :]
        fusion_input_mask = input_mask[:, :, h_index:, :, :]
        h_fusion = fusion_input
        h_fusion_mask = fusion_input_mask
        hs_fusion = []
        hs_fusion_mask = []
        recurrent_fusion_states = []

        # forward pass encoding layers
        for i in range(self.net_depth):
            if h_fusion.size()[1] != 0 and hs[i].shape[3] == h_fusion.shape[3]:
                if not cfg.attention:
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

        if self.hurdle_head is not None:
            # train.py and evaluation call model(image, mask): derive the
            # coarse field from the input itself so no call site has to change
            if coarse_up is None and self.hurdle_residual:
                coarse_up = self._coarse_up_from_input(raw_input, raw_mask, h.shape[1])
            h = self._apply_hurdle_head(h, coarse_up=coarse_up)
        else:
            base_phys = None
            if self.residual_targets is not None:
                base_n, phys = self._residual_base(raw_input, raw_mask, h.shape[1])
                base_phys = {c: phys[:, :, j] for j, c in enumerate(self.residual_targets)}
                h = self._add_residual(h, base_n)
            if hasattr(self, "target_mean"):
                h = self.binder.scale(h, self.target_mean, self.target_std)
            else:
                h = self.binder.scale(h)
            # range first, so the depression references the constrained
            # temperatures (midpoint of Tmax/Tmin)
            if self.temperature_range is not None:
                tmax_idx, tmin_idx = self.temperature_range
                base, center_scale = None, 1.0
                if base_phys is not None and tmax_idx in self.residual_via_constraint:
                    base = (base_phys[tmax_idx], base_phys[tmin_idx])
                    j = [self.residual_targets.index(i) for i in (tmax_idx, tmin_idx)]
                    center_scale = 0.5 * (self.residual_scale[j[0]] + self.residual_scale[j[1]])
                h = apply_temperature_range(
                    h, tmax_idx, tmin_idx, self.target_mean, self.target_std,
                    self.dtr_scale, base=base, center_scale=center_scale,
                )
            if self.depression is not None:
                td_idx, ref_idx = self.depression
                base_dep = None
                if base_phys is not None and td_idx in self.residual_via_constraint:
                    t_ref = sum(base_phys[i] for i in ref_idx) / len(ref_idx)
                    base_dep = t_ref - base_phys[td_idx]
                h = apply_dewpoint_depression(
                    h, td_idx, ref_idx, self.target_mean, self.target_std,
                    self.depression_scale, base_depression=base_dep,
                )

        # return last element of output from last decoding layer
        return h

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_enc_bn:
            for i in range(self.net_depth):
                if hasattr(self.encoder[i].partial_conv, "bn"):
                    if isinstance(self.encoder[i].partial_conv.bn, nn.BatchNorm2d):
                        self.encoder[i].eval()
