"""Evaluation metrics following Wang & Tian (2024), Climate Dynamics 62:9651-9672
(doi:10.1007/s00382-024-07406-9), used there to evaluate SRDRN-QDM multivariate
bias correction and downscaling.

Implemented with NumPy only so the module stays usable without SciPy:
- KGE (Kling-Gupta efficiency, Kling et al. 2012)
- two-sample Kolmogorov-Smirnov statistic (KSS)
- RMSE / KGE / KSS stratified by observation percentile bins
  (1st, 33rd, 66th, 99th percentiles as bin edges)
- map (spatial) correlation between two fields, e.g. day-of-year climatologies
- per-grid-cell Spearman rank correlations between variable pairs
- drought characteristics from a SPEI series: average drought intensity of
  events (SPEI <= -1) and frequency of moderate / severe / extreme drought
"""

import numpy as np


def _valid_pair(sim, obs):
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    mask = np.isfinite(sim) & np.isfinite(obs)
    return sim[mask], obs[mask]


def rmse(sim, obs):
    sim, obs = _valid_pair(sim, obs)
    if sim.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((sim - obs) ** 2)))


def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    if denom == 0:
        return float("nan")
    return float((a * b).sum() / denom)


def kge(sim, obs):
    """Kling-Gupta efficiency (2012 version); 1 is perfect agreement."""
    sim, obs = _valid_pair(sim, obs)
    if sim.size < 2:
        return float("nan")
    r = _pearson(sim, obs)
    alpha = sim.std() / obs.std() if obs.std() > 0 else float("nan")
    beta = sim.mean() / obs.mean() if obs.mean() != 0 else float("nan")
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def ks_statistic(sim, obs):
    """Two-sample Kolmogorov-Smirnov statistic (max CDF distance)."""
    sim, obs = _valid_pair(sim, obs)
    if sim.size == 0 or obs.size == 0:
        return float("nan")
    all_vals = np.concatenate([sim, obs])
    cdf_sim = np.searchsorted(np.sort(sim), all_vals, side="right") / sim.size
    cdf_obs = np.searchsorted(np.sort(obs), all_vals, side="right") / obs.size
    return float(np.max(np.abs(cdf_sim - cdf_obs)))


def _average_ranks(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman_corr(a, b):
    a, b = _valid_pair(a, b)
    if a.size < 2:
        return float("nan")
    return _pearson(_average_ranks(a), _average_ranks(b))


def percentile_binned_skill(sim, obs, percentiles=(1, 33, 66, 99)):
    """RMSE, KGE and KSS of ``sim`` against ``obs`` stratified by observation
    percentile bins. For each grid cell the percentile thresholds are computed
    from ``obs``; bins are (-inf, p1], (p1, p33], (p33, p66], (p66, p99],
    (p99, inf) and all grid cells are pooled per bin.

    ``sim`` and ``obs`` have shape (time, ..., lat, lon); the trailing two axes
    are the grid. Returns a dict keyed by bin label.
    """
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    percentiles = tuple(percentiles)
    grid_shape = sim.shape[-2:]
    sim_flat = sim.reshape(-1, *grid_shape)
    obs_flat = obs.reshape(-1, *grid_shape)

    edges = np.percentile(
        np.where(np.isfinite(obs_flat), obs_flat, np.nan),
        percentiles,
        axis=0,
    )  # (n_percentiles, lat, lon)

    labels = (
        [f"<=p{percentiles[0]}"]
        + [f"p{percentiles[i]}-p{percentiles[i + 1]}" for i in range(len(percentiles) - 1)]
        + [f">p{percentiles[-1]}"]
    )
    results = {}
    for b in range(len(labels)):
        if b == 0:
            sel = obs_flat <= edges[0]
        elif b == len(labels) - 1:
            sel = obs_flat > edges[-1]
        else:
            sel = (obs_flat > edges[b - 1]) & (obs_flat <= edges[b])
        sel &= np.isfinite(sim_flat) & np.isfinite(obs_flat)
        results[labels[b]] = {
            "rmse": rmse(sim_flat[sel], obs_flat[sel]),
            "kge": kge(sim_flat[sel], obs_flat[sel]),
            "kss": ks_statistic(sim_flat[sel], obs_flat[sel]),
            "n": int(sel.sum()),
        }
    return results


def map_correlation(field_sim, field_obs):
    """Pearson correlation over the spatial dimensions of two fields
    (e.g. day-of-year average climatologies)."""
    sim = np.asarray(field_sim, dtype=float).ravel()
    obs = np.asarray(field_obs, dtype=float).ravel()
    ok = np.isfinite(sim) & np.isfinite(obs)      # skip masked cells
    return _pearson(sim[ok], obs[ok])


def dayofyear_climatology(values, dayofyear):
    """Mean over time for each day of year. ``values``: (time, lat, lon),
    ``dayofyear``: (time,) with values 1..366."""
    values = np.asarray(values, dtype=float)
    dayofyear = np.asarray(dayofyear)
    clim = np.full((366,) + values.shape[1:], np.nan)
    for doy in np.unique(dayofyear):
        clim[doy - 1] = np.nanmean(values[dayofyear == doy], axis=0)
    return clim


def intervariable_spearman_fields(data_vars):
    """Per-grid-cell Spearman correlation between every pair of variables.

    ``data_vars``: dict mapping variable name to an array (time, lat, lon).
    Returns a dict keyed by "varA|varB" with a (lat, lon) correlation field.
    """
    names = list(data_vars)
    fields = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = np.asarray(data_vars[names[i]], dtype=float)
            b = np.asarray(data_vars[names[j]], dtype=float)
            grid_shape = a.shape[-2:]
            a_flat = a.reshape(-1, *grid_shape)
            b_flat = b.reshape(-1, *grid_shape)
            corr = np.full(grid_shape, np.nan)
            for k in range(grid_shape[0]):
                for l in range(grid_shape[1]):
                    corr[k, l] = spearman_corr(a_flat[:, k, l], b_flat[:, k, l])
            fields[f"{names[i]}|{names[j]}"] = corr
    return fields


def drought_intensity(spei, threshold=-1.0):
    """Average intensity (mean SPEI) of drought events per grid cell, where an
    event month has SPEI <= ``threshold``. NaN where no drought occurs."""
    spei = np.asarray(spei, dtype=float)
    event = spei <= threshold
    n = event.sum(axis=0)
    total = np.where(event, spei, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        intensity = total / n
    return np.where(n > 0, intensity, np.nan)


DROUGHT_CATEGORIES = {
    "moderate": (-1.49, -1.0),
    "severe": (-1.99, -1.5),
    "extreme": (-np.inf, -2.0),
}


def drought_event_stats(spei, threshold=-1.0):
    """Drought event statistics along axis 0 of a SPEI series (one grid cell):
    (n_events, max_duration, mean_duration) of consecutive runs with
    SPEI <= threshold (durations in time steps, e.g. months). NaN months
    count as non-drought and break a run."""
    spei = np.asarray(spei, dtype=float)
    in_d = spei <= threshold
    n = in_d.shape[0]
    durations = []
    i = 0
    while i < n:
        if in_d[i]:
            j = i
            while j + 1 < n and in_d[j + 1]:
                j += 1
            durations.append(j - i + 1)
            i = j + 1
        else:
            i += 1
    if not durations:
        return 0, 0, float("nan")
    return len(durations), int(max(durations)), float(np.mean(durations))


def drought_category_frequency(spei, categories=None):
    """Fraction of months in each drought category per grid cell.

    Categories follow McKee et al. (1993) as in Wang & Tian (2024): moderate
    SPEI in [-1.49, -1.0], severe in [-1.99, -1.5], extreme < -2.0.
    """
    spei = np.asarray(spei, dtype=float)
    categories = categories or DROUGHT_CATEGORIES
    n_months = np.isfinite(spei).sum(axis=0)
    freq = {}
    for name, (low, high) in categories.items():
        in_cat = (spei >= low) & (spei <= high)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = in_cat.sum(axis=0) / n_months
        freq[name] = np.where(n_months > 0, f, np.nan)
    return freq
