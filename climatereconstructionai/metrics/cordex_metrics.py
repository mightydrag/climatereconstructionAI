import json
import os

import numpy as np
import xarray as xr

# CORDEX-ML-Bench evaluation metrics (arXiv:2606.29172, Section 2.4 / Table 3).
# All metrics are computed at the grid-point level and spatially averaged over
# the domain unless stated otherwise. Fields are expected as (time, y, x).

WET_DAY_THRESHOLD = 1.0  # mm day-1, wet-day threshold for SDII
PRECIP_NAMES = ("pr", "tp", "precip", "prate", "prsn")
EPS = 1e-12


def _as_fields(pred, ref):
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    assert pred.shape == ref.shape, f"shape mismatch: {pred.shape} vs {ref.shape}"
    assert pred.ndim == 3, f"expected (time, y, x) fields, got {pred.shape}"
    return pred, ref


def _is_precip(variable):
    return variable in PRECIP_NAMES or variable.endswith("pr")


def _years_from_time(time):
    if time is None:
        return None
    return np.asarray(xr.Dataset({"t": ("t", time)})["t"].dt.year.values)


def rmse(pred, ref):
    pred, ref = _as_fields(pred, ref)
    return float(np.sqrt(np.nanmean((pred - ref) ** 2)))


def spatial_rmse(map_pred, map_ref):
    map_pred = np.asarray(map_pred, dtype=float)
    map_ref = np.asarray(map_ref, dtype=float)
    return float(np.sqrt(np.nanmean((map_pred - map_ref) ** 2)))


def climatology(field):
    field, _ = _as_fields(field, field)
    return np.nanmean(field, axis=0)


def clim_rmse(pred, ref):
    pred, ref = _as_fields(pred, ref)
    return spatial_rmse(climatology(pred), climatology(ref))


def sdii(field, wet_day_threshold=WET_DAY_THRESHOLD):
    field, _ = _as_fields(field, field)
    wet = field >= wet_day_threshold
    total = np.where(wet, field, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.nansum(total, axis=0) / np.nansum(wet, axis=0)
    return out


def sdii_rmse(pred, ref, wet_day_threshold=WET_DAY_THRESHOLD):
    pred, ref = _as_fields(pred, ref)
    return spatial_rmse(
        sdii(pred, wet_day_threshold), sdii(ref, wet_day_threshold)
    )


def _annual_stat(field, years, stat):
    field, _ = _as_fields(field, field)
    years = np.asarray(years)
    out = []
    for year in np.unique(years):
        sel = field[years == year]
        if stat == "max":
            out.append(np.nanmax(sel, axis=0))
        elif stat == "mean":
            out.append(np.nanmean(sel, axis=0))
        else:
            raise ValueError(stat)
    return np.stack(out, axis=0)  # (year, y, x)


def rx1day_rmse(pred, ref, years):
    pred, ref = _as_fields(pred, ref)
    return spatial_rmse(
        np.nanmean(_annual_stat(pred, years, "max"), axis=0),
        np.nanmean(_annual_stat(ref, years, "max"), axis=0),
    )


def txx_rmse(pred, ref, years):
    pred, ref = _as_fields(pred, ref)
    return spatial_rmse(
        np.nanmean(_annual_stat(pred, years, "max"), axis=0),
        np.nanmean(_annual_stat(ref, years, "max"), axis=0),
    )


def iav_rmse(pred, ref, years):
    pred, ref = _as_fields(pred, ref)
    return spatial_rmse(
        np.nanstd(_annual_stat(pred, years, "mean"), axis=0),
        np.nanstd(_annual_stat(ref, years, "mean"), axis=0),
    )


def _radial_psd(field):
    field = np.where(np.isnan(field), np.nanmean(field), field)
    spectrum = np.fft.fftshift(np.fft.fft2(field))
    psd = np.abs(spectrum) ** 2
    ny, nx = field.shape
    y, x = np.indices((ny, nx))
    radius = np.sqrt((y - ny // 2) ** 2 + (x - nx // 2) ** 2).astype(int)
    return np.array([psd[radius == k].mean() for k in range(radius.max() + 1)])


def ralsd(pred, ref):
    pred, ref = _as_fields(pred, ref)
    daily = []
    for p, r in zip(pred, ref):
        log_p = np.log(_radial_psd(p) + EPS)
        log_r = np.log(_radial_psd(r) + EPS)
        daily.append(np.sqrt(np.mean((log_r - log_p) ** 2)))
    return float(np.nanmean(daily))


def _pooled_histograms(pred, ref, n_bins):
    pred, ref = _as_fields(pred, ref)
    pooled_pred = pred.ravel()
    pooled_ref = ref.ravel()
    pooled_pred = pooled_pred[~np.isnan(pooled_pred)]
    pooled_ref = pooled_ref[~np.isnan(pooled_ref)]
    lo = min(pooled_pred.min(), pooled_ref.min())
    hi = max(pooled_pred.max(), pooled_ref.max())
    counts_pred, edges = np.histogram(pooled_pred, bins=n_bins, range=(lo, hi))
    counts_ref, _ = np.histogram(pooled_ref, bins=n_bins, range=(lo, hi))
    return counts_pred, counts_ref, edges


def perkins_skill_score(pred, ref, n_bins=100):
    counts_pred, counts_ref, _ = _pooled_histograms(pred, ref, n_bins)
    hist_pred = counts_pred / counts_pred.sum()
    hist_ref = counts_ref / counts_ref.sum()
    return float(np.sum(np.minimum(hist_pred, hist_ref)))


def log_histogram_distance(pred, ref, n_bins=100, min_bin_count=10):
    counts_pred, counts_ref, _ = _pooled_histograms(pred, ref, n_bins)
    valid = (counts_pred > min_bin_count) & (counts_ref > min_bin_count)
    hist_pred = counts_pred[valid] / counts_pred.sum()
    hist_ref = counts_ref[valid] / counts_ref.sum()
    return float(np.sqrt(np.mean((np.log(hist_ref) - np.log(hist_pred)) ** 2)))


def climate_signal_error(
    pred, ref, years, historical_period, future_period, relative=False
):
    pred, ref = _as_fields(pred, ref)
    years = np.asarray(years)
    hist = (years >= historical_period[0]) & (years <= historical_period[1])
    fut = (years >= future_period[0]) & (years <= future_period[1])
    assert hist.any() and fut.any(), "time axis does not cover both periods"
    m_hist_pred, m_hist_ref = climatology(pred[hist]), climatology(ref[hist])
    m_fut_pred, m_fut_ref = climatology(pred[fut]), climatology(ref[fut])
    if relative:
        signal_pred = (m_fut_pred - m_hist_pred) / m_hist_pred
        signal_ref = (m_fut_ref - m_hist_ref) / m_hist_ref
        scale = 100.0  # expressed as a percentage
    else:
        signal_pred = m_fut_pred - m_hist_pred
        signal_ref = m_fut_ref - m_hist_ref
        scale = 1.0
    return float(scale * spatial_rmse(signal_pred, signal_ref))


def compute_cordex_metrics(
    pred,
    ref,
    variable,
    time=None,
    historical_period=(1981, 2000),
    future_period=(2041, 2060),
    wet_day_threshold=WET_DAY_THRESHOLD,
    n_bins=100,
    min_bin_count=10,
):
    pred, ref = _as_fields(pred, ref)
    years = _years_from_time(time)
    metrics = {
        "RMSE": rmse(pred, ref),
        "Clim": clim_rmse(pred, ref),
        "RALSD": ralsd(pred, ref),
    }
    is_precip = _is_precip(variable)
    if is_precip:
        metrics["SDII"] = sdii_rmse(pred, ref, wet_day_threshold)
        metrics["LHD"] = log_histogram_distance(pred, ref, n_bins, min_bin_count)
        if years is not None:
            metrics["Rx1day"] = rx1day_rmse(pred, ref, years)
    else:
        metrics["PSS"] = perkins_skill_score(pred, ref, n_bins)
        if years is not None:
            metrics["TXx"] = txx_rmse(pred, ref, years)
            metrics["IAV"] = iav_rmse(pred, ref, years)
    if years is not None:
        hist = (years >= historical_period[0]) & (years <= historical_period[1])
        fut = (years >= future_period[0]) & (years <= future_period[1])
        if hist.any() and fut.any():
            metrics["dM_signal_error"] = climate_signal_error(
                pred, ref, years, historical_period, future_period,
                relative=is_precip,
            )
    return metrics


def evaluate_cordex_metrics_from_files(
    eval_dir,
    eval_names,
    data_types,
    n_target_data,
    historical_period=(1981, 2000),
    future_period=(2041, 2060),
    out_name="cordex_metrics.json",
):
    results = {}
    for j, name in enumerate(eval_names):
        i_data = -n_target_data + j
        var = data_types[i_data]
        out_file = f"{eval_dir}/data/{name}_output.nc"
        gt_file = f"{eval_dir}/data/{name}_gt.nc"
        if not (os.path.exists(out_file) and os.path.exists(gt_file)):
            print(f"CORDEX metrics: skipping {var}, missing {out_file} or {gt_file}")
            continue
        ds_out = xr.open_dataset(out_file)
        ds_gt = xr.open_dataset(gt_file)
        da_out = ds_out[var]
        da_gt = ds_gt[var]
        for dim in ("member", "ensemble"):
            if dim in da_out.dims:
                da_out = da_out.mean(dim)
            if dim in da_gt.dims:
                da_gt = da_gt.mean(dim)
        pred = np.squeeze(da_out.transpose("time", ...).values)
        ref = np.squeeze(da_gt.transpose("time", ...).values)
        time = ds_out["time"].values if "time" in ds_out.coords else None
        results[var] = compute_cordex_metrics(
            pred, ref, var, time=time,
            historical_period=historical_period, future_period=future_period,
        )
        ds_out.close()
        ds_gt.close()
    out_file = os.path.join(eval_dir, out_name)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"CORDEX-ML-Bench metrics written to {out_file}")
    return results
