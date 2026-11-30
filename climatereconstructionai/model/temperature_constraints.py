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


def apply_temperature_range(h, tmax_idx, tmin_idx, mean, std, scale):
    # Tmin <= Tmax via a midpoint / diurnal-range parameterization:
    #   Tmax = c + r / 2,  Tmin = c - r / 2,  r = scale * softplus(raw + b) >= 0
    # Internally the tmax channel holds the midpoint c and the tmin channel
    # the unconstrained range. The bias b makes a zero raw output reproduce
    # the climatological means exactly (Tmax = mean_max, Tmin = mean_min),
    # i.e. the same starting point as the unconstrained model.
    mu_c = 0.5 * (mean[tmax_idx] + mean[tmin_idx])
    sd_c = 0.5 * (std[tmax_idx] + std[tmin_idx])
    center = mu_c + sd_c * h[:, :, tmax_idx]
    dtr0 = torch.as_tensor(mean[tmax_idx] - mean[tmin_idx], dtype=h.dtype, device=h.device)
    bias = softplus_inverse((dtr0 / scale).clamp_min(1e-3))
    dtr = scale * F.softplus(h[:, :, tmin_idx] + bias)
    channels = list(torch.unbind(h, dim=2))
    channels[tmax_idx] = (center + 0.5 * dtr - mean[tmax_idx]) / std[tmax_idx]
    channels[tmin_idx] = (center - 0.5 * dtr - mean[tmin_idx]) / std[tmin_idx]
    return torch.stack(channels, dim=2)


def apply_dewpoint_depression(h, td_idx, ref_idx, mean, std, scale):
    # Td <= T_ref via Td = T_ref - scale * softplus(raw), with T_ref the mean
    # of the reference temperature channels in physical units. With
    # [Tmax, Tmin] as reference the FAO-56 VPD is non-negative as well,
    # because e0 is convex:
    # (e0(Tmax) + e0(Tmin)) / 2 >= e0((Tmax + Tmin) / 2) >= e0(Td).
    # Apply after apply_temperature_range so T_ref is the constrained midpoint.
    t_ref = sum(h[:, :, i] * std[i] + mean[i] for i in ref_idx) / len(ref_idx)
    depression = scale * F.softplus(h[:, :, td_idx])
    td = t_ref - depression
    channels = list(torch.unbind(h, dim=2))
    channels[td_idx] = (td - mean[td_idx]) / std[td_idx]
    return torch.stack(channels, dim=2)
