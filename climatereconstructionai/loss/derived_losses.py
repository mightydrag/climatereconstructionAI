import torch
from torch import nn

from .. import config as cfg
from ..utils.humidity import (
    KELVIN_OFFSET,
    vapour_pressure_deficit,
    vapour_pressure_deficit_from_rh,
)
from ..utils.normalizer import target_data_types

# physical range that keeps exp() in e0(T) finite early in training
T_MIN_C, T_MAX_C = -80.0, 60.0


class _DerivedTargetLoss(nn.Module):
    # L1 loss on a quantity derived from several target channels in physical
    # units. Outputs and targets are denormalized with the training
    # statistics; a pixel counts only if all involved channels are in the
    # region (valid or hole, times the steady mask).
    def __init__(self, names, key, train_stats=None, valid=True):
        super().__init__()
        target_types = target_data_types()
        missing = [n for n in names if n not in target_types]
        assert not missing, (
            "{} types {} are not target data types {}".format(key, missing, target_types)
        )
        self.idx = [target_types.index(n) for n in names]
        self.valid = valid
        self.key = key if not valid else key + "_valid"
        unit = getattr(cfg, "temperature_unit", "K")
        self.offset = KELVIN_OFFSET if unit == "K" else 0.0

        n_targets = len(target_types)
        mean, std = [0.0] * n_targets, [1.0] * n_targets
        if (
            train_stats is not None
            and getattr(cfg, "normalize_data", False)
            and len(train_stats["mean"]) > 0
        ):
            if getattr(cfg, "n_target_data", 0) > 0:
                start = len(cfg.data_types) - n_targets
            else:
                start = 0
            mean = [float(train_stats["mean"][start + i]) for i in range(n_targets)]
            std = [float(train_stats["std"][start + i]) for i in range(n_targets)]
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def denormalized(self, x, i):
        # channel i in the units of the data (no temperature offset)
        return x[:, i] * self.std[i] + self.mean[i]

    def physical(self, x, i):
        # temperature channel i in degC
        return self.denormalized(x, i) - self.offset

    def derived(self, x):
        raise NotImplementedError

    def forward(self, data_dict):
        output, gt = data_dict["output"], data_dict["gt"]
        mask, loss_mask = data_dict["mask"], data_dict["loss_mask"]

        weight = None
        for i in self.idx:
            m = mask[:, min(i, mask.shape[1] - 1)]
            m = m if self.valid else 1 - m
            if loss_mask is not None:
                m = m * loss_mask[:, min(i, loss_mask.shape[1] - 1)]
            weight = m if weight is None else weight * m

        diff = (self.derived(output) - self.derived(gt)).abs()
        loss = (weight * diff).sum() / weight.sum().clamp(min=1.0)
        return {self.key: loss}


class VPDLoss(_DerivedTargetLoss):
    # vapour pressure deficit in kPa (FAO-56) from the channels named by
    # --vpd-data-types, humidity channel last. With --vpd-humidity dewpoint
    # (default): 'T,Td' -> e0(T) - e0(Td), 'Tmax,Tmin,Td' ->
    # (e0(Tmax) + e0(Tmin)) / 2 - e0(Td) (Eqs. 11, 12, 14). With
    # --vpd-humidity relative_humidity: 'T,RH' or 'Tmax,Tmin,RH' (RH in %)
    # -> es * (1 - RH / 100) (Eq. 19)
    def __init__(self, train_stats=None, valid=True):
        names = list(getattr(cfg, "vpd_data_types", None) or [])
        self.humidity = getattr(cfg, "vpd_humidity", None) or "dewpoint"
        assert self.humidity in ("dewpoint", "relative_humidity"), (
            "--vpd-humidity must be 'dewpoint' or 'relative_humidity', got {}".format(
                self.humidity
            )
        )
        hum = "Td" if self.humidity == "dewpoint" else "RH"
        assert len(names) in (2, 3), (
            "--vpd-data-types must be 'T,{0}' or 'Tmax,Tmin,{0}', got {1}".format(hum, names)
        )
        super().__init__(names, "vpd", train_stats, valid)

    def derived(self, x):
        temps = [self.physical(x, i).clamp(T_MIN_C, T_MAX_C) for i in self.idx[:-1]]
        if self.humidity == "relative_humidity":
            # no clamp on RH: bound it in the model (--min-bounds/--max-bounds
            # 0/100) so the loss keeps its gradient everywhere
            rh = self.denormalized(x, self.idx[-1])
            return vapour_pressure_deficit_from_rh(temps, rh, clip=False)
        tdew = self.physical(x, self.idx[-1]).clamp(T_MIN_C, T_MAX_C)
        return vapour_pressure_deficit(temps, tdew, clip=False)


class DTRLoss(_DerivedTargetLoss):
    # diurnal temperature range Tmax - Tmin in K from the channels named by
    # --temperature-range 'Tmax,Tmin'
    def __init__(self, train_stats=None, valid=True):
        names = list(getattr(cfg, "temperature_range", None) or [])
        assert len(names) == 2, (
            "--temperature-range must be 'Tmax,Tmin', got {}".format(names)
        )
        super().__init__(names, "dtr", train_stats, valid)

    def derived(self, x):
        return self.physical(x, self.idx[0]) - self.physical(x, self.idx[1])
