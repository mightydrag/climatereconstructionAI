import torch
import torch.nn.functional as F

from .. import config as cfg


def correlated_noise(shape, sigma_px, device, sigma_py=None):
    # spatially correlated unit-variance Gaussian field: white noise smoothed
    # with a separable Gaussian kernel, renormalized to unit std
    sigma_py = sigma_px if sigma_py is None else sigma_py
    z = torch.randn(shape, device=device)

    def kernel(sigma):
        ks = int(4 * sigma) | 1
        x = torch.arange(ks, device=device, dtype=z.dtype) - ks // 2
        g = torch.exp(-0.5 * (x / sigma) ** 2)
        return g / g.sum(), ks

    gx, kx = kernel(sigma_px)
    gy, ky = kernel(sigma_py)
    z = F.conv2d(z, gx.view(1, 1, 1, -1), padding=(0, kx // 2))
    z = F.conv2d(z, gy.view(1, 1, -1, 1), padding=(ky // 2, 0))
    return z / z.std(dim=(-2, -1), keepdim=True)


def sample_hurdle(logit_p, k, mu, sigma_px=6.0, z_occ=None, z_amt=None):
    # one spatially coherent sample from the hurdle-gamma distribution via a
    # Gaussian copula; occurrence and amount use independent correlated fields
    # so they can have different decorrelation lengths; the gamma quantile
    # uses the Wilson-Hilferty approximation (torch has no Gamma.icdf),
    # accurate for k ≳ 0.5 (the head floors k at 0.5)
    normal = torch.distributions.Normal(0.0, 1.0)
    b, _, h, w = logit_p.shape
    if z_occ is None:
        z_occ = correlated_noise((b, 1, h, w), sigma_px, logit_p.device)
    if z_amt is None:
        z_amt = correlated_noise((b, 1, h, w), sigma_px, logit_p.device)
    wet = normal.cdf(z_occ) < torch.sigmoid(logit_p)
    if (getattr(cfg, "hurdle_sampler", None) or "wh") == "exact":
        # exact gamma draw per cell (no spatial correlation of the amounts,
        # valid for any k); occurrence keeps the correlated field
        amt = torch.distributions.Gamma(k.clamp_min(1e-3), k.clamp_min(1e-3) / mu.clamp_min(1e-6)).sample()
    else:
        z = z_amt
        base = (1.0 - 1.0 / (9.0 * k) + z / (3.0 * k.sqrt())).clamp_min(1e-3)
        amt = mu * base ** 3
    if getattr(cfg, "hurdle_shift", False):
        # the gamma models the excess over the wet threshold (see hurdle loss)
        amt = amt + float(getattr(cfg, "hurdle_threshold", 0.1))
    return wet * amt


def sample_gaussian(mu, sigma, sigma_px=6.0, shared=None, rho=0.0):
    # one spatially coherent draw from N(mu, sigma) per sample: mu, sigma
    # (B, C, H, W) -> (B, C, H, W); correlated unit-variance noise per channel.
    # shared (B, 1, H, W) unit-variance noise + rho in [0, 1]: the noise of
    # this channel is sqrt(rho) * shared + sqrt(1 - rho) * own, so channels
    # drawn with the same `shared` field have error correlation rho
    b, c, h, w = mu.shape
    z = correlated_noise((b * c, 1, h, w), sigma_px, mu.device).reshape(b, c, h, w)
    if shared is not None and rho > 0:
        rho = min(max(float(rho), 0.0), 1.0)
        z = rho ** 0.5 * shared + (1.0 - rho) ** 0.5 * z
    return mu + sigma * z


def project_constraints(samples, names, temperature_range=None, dewpoint_depression=None):
    """Make drawn samples obey the parameterised constraints of the mean.

    samples: {channel index: tensor (B, H, W) in raw units}; names: target
    data types (index -> name). temperature_range 'tmax,tmin': where a draw
    has Tmin > Tmax both are set to their midpoint. dewpoint_depression
    'dewpoint,T1[,T2]': Td is capped at the (drawn) mean of the listed
    temperatures, the reference used by the model. Returns the names of the
    constraints that were applied (skipped if a channel was not drawn)."""
    idx = {n: i for i, n in enumerate(names)}
    applied = []
    if temperature_range:
        hi, lo = (idx.get(n) for n in temperature_range[:2])
        if hi in samples and lo in samples:
            tmax, tmin = samples[hi], samples[lo]
            bad = tmin > tmax
            mid = 0.5 * (tmax + tmin)
            samples[hi] = torch.where(bad, mid, tmax)
            samples[lo] = torch.where(bad, mid, tmin)
            applied.append("temperature_range")
    if dewpoint_depression:
        td = idx.get(dewpoint_depression[0])
        refs = [idx.get(n) for n in dewpoint_depression[1:]]
        if td in samples and refs and all(r in samples for r in refs):
            ref = sum(samples[r] for r in refs) / len(refs)
            samples[td] = torch.minimum(samples[td], ref)
            applied.append("dewpoint_depression")
    return applied


def sample_members(logit_p, k, mu, n_members=1, sigma_px=6.0, coarse_pr=None, max_corr=10.0):
    # draw an ensemble of (n_members, B, C, H, W) fields; if coarse_pr is
    # given, each member is rescaled so its pooled field matches the coarse
    # field (per-member conservation, not just of the mean)
    members = [sample_hurdle(logit_p, k, mu, sigma_px=sigma_px) for _ in range(n_members)]
    out = torch.stack(members)  # (N, B, C, H, W)
    if coarse_pr is not None:
        n, b, c, h, w = out.shape
        flat = out.reshape(n * b, c, h, w)
        pooled = F.adaptive_avg_pool2d(flat, coarse_pr.shape[-2:])
        corr = (coarse_pr / pooled.clamp_min(1e-6)).clamp(1.0 / max_corr, max_corr)
        corr = F.interpolate(corr, size=(h, w), mode="bilinear", align_corners=False)
        out = out * corr.reshape(n, b, c, h, w)
    return out
