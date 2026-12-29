"""Evaluation metrics following Wang & Tian (2024), Climate Dynamics 62:9651-9672
(doi:10.1007/s00382-024-07406-9), used there to evaluate SRDRN-QDM multivariate
bias correction and downscaling.

Implemented with NumPy only so the module stays usable without SciPy:
- KGE (Kling-Gupta efficiency, Kling et al. 2012)
- two-sample Kolmogorov-Smirnov statistic (KSS)
- RMSE / KGE / KSS stratified by observation percentile bins
  (1st, 33rd, 66th, 99th percentiles as bin edges)
- RMSE / KGE / KSS of root-zone water content (rzwc) stratified by soil
  water potential (SWP) class, using per-soil-class water retention curves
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


# ---------------------------------------------------------------------------
# Soil water potential (SWP) classes for root-zone water content (rzwc).
# Water retention curves of the three soil classes: volumetric water content
# theta [m3 m-3] at pF = log10(suction in hPa) on the uniform grid
# -1.00 .. 5.00 in steps of 0.05 ("pF  sand  ffl  loess" per row).
_RETENTION_TABLE = """
-1.00 0.391 0.343 0.419
-0.95 0.391 0.343 0.419
-0.90 0.391 0.343 0.419
-0.85 0.391 0.343 0.419
-0.80 0.391 0.343 0.419
-0.75 0.391 0.343 0.419
-0.70 0.391 0.343 0.419
-0.65 0.391 0.343 0.419
-0.60 0.391 0.343 0.419
-0.55 0.391 0.343 0.419
-0.50 0.391 0.343 0.419
-0.45 0.391 0.342 0.418
-0.40 0.391 0.342 0.418
-0.35 0.391 0.342 0.418
-0.30 0.391 0.342 0.418
-0.25 0.391 0.342 0.418
-0.20 0.391 0.342 0.418
-0.15 0.391 0.342 0.418
-0.10 0.391 0.341 0.418
-0.05 0.391 0.341 0.417
 0.00 0.391 0.341 0.417
 0.05 0.391 0.340 0.417
 0.10 0.391 0.340 0.416
 0.15 0.391 0.339 0.416
 0.20 0.391 0.338 0.416
 0.25 0.391 0.338 0.415
 0.30 0.391 0.337 0.415
 0.35 0.391 0.336 0.414
 0.40 0.391 0.334 0.413
 0.45 0.391 0.333 0.412
 0.50 0.391 0.331 0.411
 0.55 0.391 0.329 0.410
 0.60 0.391 0.327 0.409
 0.65 0.390 0.324 0.408
 0.70 0.390 0.321 0.406
 0.75 0.390 0.318 0.405
 0.80 0.389 0.314 0.403
 0.85 0.389 0.310 0.401
 0.90 0.388 0.305 0.398
 0.95 0.386 0.300 0.396
 1.00 0.384 0.294 0.393
 1.05 0.382 0.288 0.390
 1.10 0.378 0.281 0.387
 1.15 0.372 0.274 0.383
 1.20 0.365 0.267 0.379
 1.25 0.355 0.259 0.375
 1.30 0.342 0.251 0.371
 1.35 0.325 0.243 0.366
 1.40 0.305 0.235 0.361
 1.45 0.281 0.227 0.356
 1.50 0.255 0.218 0.351
 1.55 0.226 0.210 0.345
 1.60 0.198 0.202 0.339
 1.65 0.170 0.194 0.334
 1.70 0.145 0.186 0.328
 1.75 0.123 0.178 0.322
 1.80 0.104 0.171 0.316
 1.85 0.088 0.164 0.310
 1.90 0.074 0.157 0.304
 1.95 0.064 0.150 0.298
 2.00 0.055 0.144 0.292
 2.05 0.048 0.138 0.286
 2.10 0.043 0.132 0.280
 2.15 0.038 0.126 0.274
 2.20 0.035 0.121 0.268
 2.25 0.032 0.116 0.262
 2.30 0.030 0.111 0.256
 2.35 0.029 0.106 0.251
 2.40 0.027 0.102 0.245
 2.45 0.026 0.098 0.240
 2.50 0.025 0.094 0.235
 2.55 0.025 0.090 0.230
 2.60 0.024 0.087 0.225
 2.65 0.024 0.083 0.220
 2.70 0.024 0.080 0.215
 2.75 0.023 0.077 0.210
 2.80 0.023 0.074 0.205
 2.85 0.023 0.072 0.201
 2.90 0.023 0.069 0.196
 2.95 0.023 0.067 0.192
 3.00 0.023 0.064 0.188
 3.05 0.023 0.062 0.184
 3.10 0.023 0.060 0.180
 3.15 0.023 0.058 0.176
 3.20 0.023 0.056 0.172
 3.25 0.023 0.054 0.168
 3.30 0.023 0.053 0.165
 3.35 0.023 0.051 0.161
 3.40 0.023 0.050 0.158
 3.45 0.023 0.048 0.154
 3.50 0.023 0.047 0.151
 3.55 0.023 0.046 0.148
 3.60 0.023 0.044 0.145
 3.65 0.023 0.043 0.141
 3.70 0.023 0.042 0.138
 3.75 0.023 0.041 0.136
 3.80 0.023 0.040 0.133
 3.85 0.023 0.039 0.130
 3.90 0.023 0.038 0.127
 3.95 0.023 0.037 0.125
 4.00 0.023 0.037 0.122
 4.05 0.023 0.036 0.120
 4.10 0.023 0.035 0.117
 4.15 0.023 0.035 0.115
 4.20 0.023 0.034 0.112
 4.25 0.023 0.033 0.110
 4.30 0.023 0.033 0.108
 4.35 0.023 0.032 0.106
 4.40 0.023 0.032 0.104
 4.45 0.023 0.031 0.102
 4.50 0.023 0.031 0.100
 4.55 0.023 0.030 0.098
 4.60 0.023 0.030 0.096
 4.65 0.023 0.030 0.094
 4.70 0.023 0.029 0.092
 4.75 0.023 0.029 0.090
 4.80 0.023 0.028 0.089
 4.85 0.023 0.028 0.087
 4.90 0.023 0.028 0.085
 4.95 0.023 0.028 0.084
 5.00 0.023 0.027 0.082
"""

SOIL_CLASSES = ("sand", "ffl", "loess")
_RETENTION_ROWS = np.loadtxt(_RETENTION_TABLE.splitlines(), ndmin=2)
SOIL_RETENTION_PF = _RETENTION_ROWS[:, 0]
SOIL_RETENTION_THETA = {name: _RETENTION_ROWS[:, i + 1]
                        for i, name in enumerate(SOIL_CLASSES)}

# Default SWP class edges as negative suction in hPa, ascending: the classes
# are <-1200, -1200 to -500, -500 to -155, >-155 hPa.
DEFAULT_SWP_EDGES_HPA = (-1200.0, -500.0, -155.0)


def swp_edges_to_theta(edges_hpa, soil_class):
    """Per-cell volumetric water content thresholds [m3 m-3] of the SWP
    classes, from the retention curve of each cell's soil class.

    ``edges_hpa``: SWP bin edges as negative suction in hPa (any order);
    ``soil_class``: (lat, lon) array with the SOIL_CLASSES index per cell.
    Returns (n_edges, lat, lon) theta thresholds sorted by ascending edge,
    hence increasing (less suction -> more water); NaN where the soil class
    is invalid.
    """
    edges = np.sort(np.asarray(edges_hpa, dtype=float))
    pf_edges = np.log10(np.abs(edges))
    per_class = np.stack([
        np.interp(pf_edges, SOIL_RETENTION_PF, SOIL_RETENTION_THETA[name])
        for name in SOIL_CLASSES
    ])  # (n_classes, n_edges)
    soil_class = np.asarray(soil_class)
    valid = (soil_class >= 0) & (soil_class < len(SOIL_CLASSES))
    clipped = np.where(valid, soil_class, 0).astype(int)
    out = np.moveaxis(per_class[clipped], -1, 0)  # (n_edges, lat, lon)
    out[:, ~valid] = np.nan
    return out


def swp_binned_skill(sim, obs, soil_class, edges_hpa=DEFAULT_SWP_EDGES_HPA):
    """RMSE, KGE and KSS of ``sim`` against ``obs`` stratified by the soil
    water potential (SWP) class of the reference ``obs`` (rzwc, m3 m-3).

    The SWP class of each time step and grid cell follows from the reference
    water content through the retention curve of the cell's soil class; the
    classes are '<e0', 'e0 to e1', ..., '>e_last' for the ascending negative
    suction edges ``edges_hpa`` (default <-1200, -1200 to -500, -500 to -155,
    >-155 hPa). All grid cells are pooled per class.

    ``sim`` and ``obs`` have shape (time, ..., lat, lon); ``soil_class`` is
    (lat, lon) with the SOIL_CLASSES index per cell. Returns a dict keyed by
    class label.
    """
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    grid_shape = sim.shape[-2:]
    sim_flat = sim.reshape(-1, *grid_shape)
    obs_flat = obs.reshape(-1, *grid_shape)
    edges = np.sort(np.asarray(edges_hpa, dtype=float))
    thr = swp_edges_to_theta(edges, soil_class)  # (n_edges, lat, lon)
    labels = (
        [f"<{edges[0]:g}"]
        + [f"{edges[i]:g} to {edges[i + 1]:g}" for i in range(len(edges) - 1)]
        + [f">{edges[-1]:g}"]
    )
    results = {}
    for b in range(len(labels)):
        if b == 0:
            sel = obs_flat <= thr[0]
        elif b == len(labels) - 1:
            sel = obs_flat > thr[-1]
        else:
            sel = (obs_flat > thr[b - 1]) & (obs_flat <= thr[b])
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
