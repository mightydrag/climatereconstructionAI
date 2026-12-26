"""Local (per-grid-point or per-month-and-grid-point) standardisation of the
predictors (--local-norm).

The default normalisation (--normalize-data) z-scores each variable with one
mean and one standard deviation over the whole domain and period. With
--local-norm the time-varying *input* entries are first turned into
standardised anomalies against a climatology of the training period,

    gridpoint:  x'(t, y, x) = (x - mu(y, x)) / sd(y, x)
    monthly:    x'(t, y, x) = (x - mu(m(t), y, x)) / sd(m(t), y, x)

as in the predictor standardisation of the CORDEX ML benchmark (Rossby-UNet:
local monthly climatologies; DetUNet: grid-point z-scores). The usual global
z-score of --normalize-data is applied on top and is then close to (0, 1).

Scope, by design:
  * Inputs only. Targets keep the global statistics because the losses
    (hurdle-gamma, ASYM, VPD, DTR), the bounds and the Tmin<=Tmax / Td<=T
    parameterisations de-normalise targets with one scalar per variable.
  * Static entries (constant in time, e.g. orography and the terrain fields)
    are detected and left unchanged.
  * The statistics are computed on the training split only (after QDM and the
    precipitation transform), stored in the checkpoint (train_stats["local"])
    and reused for validation and evaluation, so a future climate (MPI-GE)
    reaches the network as an anomaly against the CERRA training climate
    instead of being re-centred away.
"""
import warnings

import numpy as np
import xarray as xr

from .. import config as cfg

MODES = ("none", "gridpoint", "monthly")


def local_norm_mode():
    mode = getattr(cfg, "local_norm", None) or "none"
    if mode not in MODES:
        raise ValueError("--local-norm must be one of {}, got '{}'".format(MODES, mode))
    return mode


def time_months(time_coord):
    """Calendar months (1-12) of a time coordinate, or None if undecodable."""
    try:
        return np.asarray(time_coord.dt.month)
    except (AttributeError, TypeError, ValueError):
        try:
            decoded = xr.decode_cf(time_coord.to_dataset(name="__time__"))["__time__"]
            return np.asarray(decoded.dt.month)
        except Exception:
            return None


def local_norm_entries(data_types, n_target_data):
    """Indices of the input entries --local-norm may act on."""
    if n_target_data <= 0:
        raise ValueError(
            "--local-norm requires --n-target-data > 0 (it standardises the "
            "inputs only, the targets keep the global statistics)"
        )
    n_inputs = len(data_types) - n_target_data
    selected = getattr(cfg, "local_norm_types", None)
    if selected:
        unknown = [t for t in selected if t not in data_types[:n_inputs]]
        if unknown:
            raise ValueError(
                "--local-norm-types {} are not input data types {}".format(
                    unknown, list(data_types[:n_inputs])
                )
            )
        return [i for i in range(n_inputs) if data_types[i] in selected]
    return list(range(n_inputs))


def _groups(mode, months):
    if mode == "gridpoint":
        return [(0, None)]
    return [(m - 1, m) for m in range(1, 13)]


def compute_entry_stats(arrays, months, mode, data_type):
    """Climatology of one entry over all its files.

    arrays: list of (T, H, W) arrays (one per file); months: matching list of
    month arrays (monthly mode). Returns {"mean", "std"} of shape (G, H, W)
    (G = 1 or 12), or None for a static entry (no variation in time).
    """
    n_groups = 1 if mode == "gridpoint" else 12
    shape = np.asarray(arrays[0]).shape[1:]
    s = np.zeros((n_groups,) + shape)
    s2 = np.zeros((n_groups,) + shape)
    n = np.zeros((n_groups,) + shape)
    low, high = np.full(shape, np.inf), np.full(shape, -np.inf)
    for f, a in enumerate(arrays):
        a = np.asarray(a, dtype="float64")
        finite = np.isfinite(a)
        low = np.minimum(low, np.where(finite, a, np.inf).min(axis=0))
        high = np.maximum(high, np.where(finite, a, -np.inf).max(axis=0))
        if mode == "monthly":
            if months is None or months[f] is None:
                raise ValueError(
                    "--local-norm monthly needs a decodable calendar 'time' "
                    "coordinate in every file of input '{}'".format(data_type)
                )
            if len(months[f]) != a.shape[0]:
                raise ValueError(
                    "time axis and months of input '{}' differ in length".format(data_type)
                )
        for g, m in _groups(mode, months):
            sel = a if m is None else a[months[f] == m]
            if sel.shape[0] == 0:
                continue
            valid = np.isfinite(sel)
            s[g] += np.where(valid, sel, 0.0).sum(axis=0)
            s2[g] += np.where(valid, sel * sel, 0.0).sum(axis=0)
            n[g] += valid.sum(axis=0)

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = s / n
        var = np.maximum(s2 / n - mean * mean, 0.0)
        std = np.sqrt(var)

    # static field (orography, terrain, land-sea fraction, ...): no change in time
    # in any cell. Tested on the range, not on std: std = sqrt(s2 / n - mean^2) of a
    # constant is not 0 but up to ~1e-7 * |mean| after a sum over many days, and the
    # field would be standardised to 0 (the network then gets no terrain).
    has_data = high >= low
    if not has_data.any():
        return None
    scale = max(np.abs(low[has_data]).max(), np.abs(high[has_data]).max())
    if (high[has_data] - low[has_data]).max() <= 1e-6 * scale:
        return None

    if mode == "monthly":
        # a month without training data (e.g. --input-months) falls back to
        # the all-period climatology of that cell
        n_all = n.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_all = s.sum(axis=0) / n_all
            std_all = np.sqrt(np.maximum(s2.sum(axis=0) / n_all - mean_all ** 2, 0.0))
        empty = n == 0
        mean = np.where(empty, mean_all[None], mean)
        std = np.where(empty, std_all[None], std)

    # floor: cells without variance (always dry, constant) or without data
    positive = std[np.isfinite(std) & (std > 0)]
    floor = 1e-3 * float(np.median(positive)) if positive.size else 1.0
    std = np.where(np.isfinite(std) & (std > floor), std, floor)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return {"data_type": data_type, "mean": mean.astype("float32"), "std": std.astype("float32")}


def apply_entry_stats(a, months, stats, mode):
    """Standardised anomalies of one file's (T, H, W) array."""
    a = np.asarray(a)
    mean, std = stats["mean"], stats["std"]
    if mean.shape[1:] != a.shape[1:]:
        raise ValueError(
            "--local-norm statistics of '{}' are on a {} grid, the data on a {} "
            "grid".format(stats["data_type"], mean.shape[1:], a.shape[1:])
        )
    if mode == "gridpoint":
        return ((a - mean[0]) / std[0]).astype("float32")
    if months is None or len(months) != a.shape[0]:
        raise ValueError(
            "--local-norm monthly needs a decodable calendar 'time' coordinate "
            "in every file of input '{}'".format(stats["data_type"])
        )
    out = np.empty(a.shape, dtype="float32")
    for m in range(1, 13):
        idx = months == m
        if idx.any():
            out[idx] = (a[idx] - mean[m - 1]) / std[m - 1]
    return out


def local_normalization(img_data, img_months, data_types, local_stats=None):
    """Compute (if local_stats is None) and apply --local-norm in place.

    img_data: per entry a list of per-file arrays (modified in place);
    img_months: per entry a list of per-file month arrays (or None).
    Returns the statistics, to be stored as train_stats["local"].
    """
    mode = local_norm_mode()
    entries = local_norm_entries(data_types, cfg.n_target_data)
    if local_stats is None:
        local_stats = {"mode": mode, "entries": {}}
        for i in entries:
            months = img_months[i] if img_months is not None else None
            local_stats["entries"][i] = compute_entry_stats(
                img_data[i], months, mode, data_types[i]
            )
    else:
        if local_stats.get("mode") != mode:
            raise ValueError(
                "--local-norm {} differs from the mode the model was trained with "
                "({})".format(mode, local_stats.get("mode"))
            )
        if sorted(local_stats["entries"]) != sorted(entries):
            raise ValueError(
                "--local-norm acts on input entries {}, but the model was trained "
                "with entries {}".format(entries, sorted(local_stats["entries"]))
            )

    for i, stats in local_stats["entries"].items():
        if stats is None:
            continue
        if stats["data_type"] != data_types[i]:
            raise ValueError(
                "--local-norm statistics of entry {} belong to '{}', the data type "
                "is '{}'".format(i, stats["data_type"], data_types[i])
            )
        months = img_months[i] if img_months is not None else None
        img_data[i] = [
            apply_entry_stats(a, months[f] if months is not None else None, stats, mode)
            for f, a in enumerate(img_data[i])
        ]
    return local_stats
