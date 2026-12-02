import torch
import torch.nn.functional as F

# Output parameterizations that enforce physical orderings between target
# channels by construction. All functions act on z-normalized model output
# h of shape (B, T, C, H, W), work in physical units internally and write
# the constrained channels back z-normalized with their own statistics.


def target_norm_stats(target_stats, n_targets):
    # mean/std of the z-normalization of the target channels (the last
    # n_targets entries of the per-data-type statistics); identity if the
    # data is not normalized
    if target_stats is None or len(target_stats.get("mean", [])) == 0:
        return [0.0] * n_targets, [1.0] * n_targets
    mean = [float(m) for m in list(target_stats["mean"])[-n_targets:]]
    std = [float(s) for s in list(target_stats["std"])[-n_targets:]]
    return mean, std


def softplus_inverse(y):
    # inverse of softplus for y > 0
    return y + torch.log(-torch.expm1(-y))


def apply_temperature_range(h, tmax_idx, tmin_idx, mean, std, scale, base=None, center_scale=1.0):
    # Tmin <= Tmax via a midpoint / diurnal-range parameterization:
    #   Tmax = c + r / 2,  Tmin = c - r / 2,  r = scale * softplus(raw + b) >= 0
    # Internally the tmax channel holds the midpoint c and the tmin channel
    # the unconstrained range. The bias b makes a zero raw output reproduce
    # the climatological means exactly (Tmax = mean_max, Tmin = mean_min),
    # i.e. the same starting point as the unconstrained model.
    #
    # base: optional (Tmax_coarse, Tmin_coarse) in physical units, (B, T, H, W)
    # (--residual-data-types). A zero raw output then reproduces the coarse
    # midpoint and coarse diurnal range at every pixel instead of the
    # climatological means, i.e. the network only learns corrections
    # (residual formulation). center_scale scales the midpoint correction to
    # the typical size of the residual.
    mu_c = 0.5 * (mean[tmax_idx] + mean[tmin_idx])
    sd_c = 0.5 * (std[tmax_idx] + std[tmin_idx])
    if base is None:
        center = mu_c + sd_c * h[:, :, tmax_idx]
        dtr0 = torch.as_tensor(mean[tmax_idx] - mean[tmin_idx], dtype=h.dtype, device=h.device)
    else:
        bmax, bmin = base
        center = 0.5 * (bmax + bmin) + sd_c * center_scale * h[:, :, tmax_idx]
        dtr0 = (bmax - bmin).clamp_min(0.1)
    bias = softplus_inverse((dtr0 / scale).clamp_min(1e-3))
    dtr = scale * F.softplus(h[:, :, tmin_idx] + bias)
    channels = list(torch.unbind(h, dim=2))
    channels[tmax_idx] = (center + 0.5 * dtr - mean[tmax_idx]) / std[tmax_idx]
    channels[tmin_idx] = (center - 0.5 * dtr - mean[tmin_idx]) / std[tmin_idx]
    return torch.stack(channels, dim=2)


def apply_dewpoint_depression(h, td_idx, ref_idx, mean, std, scale, base_depression=None):
    # Td <= T_ref via Td = T_ref - scale * softplus(raw), with T_ref the mean
    # of the reference temperature channels in physical units. With
    # [Tmax, Tmin] as reference the FAO-56 VPD is non-negative as well,
    # because e0 is convex:
    # (e0(Tmax) + e0(Tmin)) / 2 >= e0((Tmax + Tmin) / 2) >= e0(Td).
    # Apply after apply_temperature_range so T_ref is the constrained midpoint.
    #
    # base_depression: optional coarse depression T_ref - Td in physical units,
    # (B, T, H, W) (--residual-data-types). A zero raw output then gives the
    # coarse depression instead of scale * log(2).
    t_ref = sum(h[:, :, i] * std[i] + mean[i] for i in ref_idx) / len(ref_idx)
    if base_depression is None:
        depression = scale * F.softplus(h[:, :, td_idx])
    else:
        bias = softplus_inverse((base_depression.clamp_min(0.05) / scale).clamp_min(1e-3))
        depression = scale * F.softplus(h[:, :, td_idx] + bias)
    td = t_ref - depression
    channels = list(torch.unbind(h, dim=2))
    channels[td_idx] = (td - mean[td_idx]) / std[td_idx]
    return torch.stack(channels, dim=2)
