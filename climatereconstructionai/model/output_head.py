import torch

from .bounds_scaler import bnd_pass, constrain_bounds
from .heads import HurdleGammaHead, hurdle_output_layout
from .temperature_constraints import (
    apply_dewpoint_depression,
    apply_temperature_range,
    target_norm_stats,
)
from ..utils.normalizer import target_data_types
from .. import config as cfg


class OutputHeadMixin:
    """Output post-processing shared by the networks (CRAINet, CoarseToFineNet).

    The network produces one channel per target variable, shaped
    (B, T, out_channels, H, W). ``_init_output`` builds the bounds scaling,
    the optional hurdle-gamma head and the optional physical-ordering
    parameterizations; ``_scale_output`` applies them. Attribute and buffer
    names are part of the checkpoint format and must not change.
    """

    def _init_output(self, bounds, target_stats, head_in_channels):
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
            self.hurdle_head = HurdleGammaHead(head_in_channels, len(self.hurdle_types))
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

    def _scale_output(self, h, coarse_up=None):
        # h: (B, T, out_channels, H, W) raw network output
        if self.hurdle_head is not None:
            return self._apply_hurdle_head(h, coarse_up=coarse_up)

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
        return h
