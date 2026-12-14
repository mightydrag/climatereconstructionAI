"""Evaluation with the metrics of Wang & Tian (2024), Climate Dynamics
62:9651-9672 (doi:10.1007/s00382-024-07406-9): KGE, Kolmogorov-Smirnov
statistic, percentile-stratified RMSE/KGE/KSS, map correlation of the
day-of-year climatology, Spearman intervariable correlation fields and, for
SPEI, drought intensity and drought-category frequencies.

Writes a paper_skill.json summary plus paper_skill_maps.npz into the
evaluation directory.
"""

import json
import os

import numpy as np
import xarray as xr

from . import config as cfg
from .utils import paper_metrics as pm

PERCENTILES = (1, 33, 66, 99)


def _load_member(eval_path, lead_year, var):
    ds_out = xr.open_dataset(f"{eval_path}_ly{lead_year}_output.nc")
    ds_gt = xr.open_dataset(f"{eval_path}_ly{lead_year}_gt.nc")
    time = ds_gt.time
    out = np.squeeze(ds_out[var].values)
    gt = np.squeeze(ds_gt[var].values)
    doy = time.dt.dayofyear.values
    return out, gt, doy


def evaluate_paper_skill(arg_file=None, prog_func=None):

    cfg.set_evaluate_args(arg_file, prog_func)

    eval_dir = cfg.evaluation_dirs[0]
    if not os.path.exists(eval_dir):
        os.makedirs(eval_dir)

    summary = {"lead_year": cfg.lead_year, "variables": {}}
    maps = {}
    ens_mean = {}

    for var in cfg.data_types:
        eval_path = [f"{eval_dir}/data/{name}" for name in cfg.eval_names]
        outs, gts, doy = [], [], None
        for path in eval_path:
            out, gt, doy = _load_member(path, cfg.lead_year, var)
            outs.append(out)
            gts.append(gt)
        out_ens = np.array(outs)  # (member, time, lat, lon)
        gt_ens = np.array(gts)

        out_mean = np.nanmean(out_ens, axis=0)
        gt_mean = np.nanmean(gt_ens, axis=0)
        ens_mean[var] = (out_mean, gt_mean)

        var_summary = {
            "rmse": pm.rmse(out_mean, gt_mean),
            "kge": pm.kge(out_mean, gt_mean),
            "kss": pm.ks_statistic(out_mean, gt_mean),
            "percentile_bins": pm.percentile_binned_skill(
                out_mean, gt_mean, percentiles=PERCENTILES
            ),
        }

        clim_out = pm.dayofyear_climatology(out_mean, doy)
        clim_gt = pm.dayofyear_climatology(gt_mean, doy)
        var_summary["map_correlation_doy_climatology"] = float(
            np.nanmean(
                [
                    pm.map_correlation(clim_out[d], clim_gt[d])
                    for d in range(clim_out.shape[0])
                    if np.isfinite(clim_out[d]).any()
                ]
            )
        )

        if "spei" in var.lower():
            intensity = pm.drought_intensity(gt_mean)
            freq = pm.drought_category_frequency(gt_mean)
            var_summary["drought_intensity_gt"] = "paper_skill_maps.npz"
            maps[f"drought_intensity_gt_{var}"] = intensity
            for name, f in freq.items():
                maps[f"drought_freq_{name}_gt_{var}"] = f
            out_intensity = pm.drought_intensity(out_mean)
            out_freq = pm.drought_category_frequency(out_mean)
            maps[f"drought_intensity_out_{var}"] = out_intensity
            for name, f in out_freq.items():
                maps[f"drought_freq_{name}_out_{var}"] = f

        summary["variables"][var] = var_summary

    if len(cfg.data_types) > 1:
        out_vars = {v: ens_mean[v][0] for v in cfg.data_types}
        gt_vars = {v: ens_mean[v][1] for v in cfg.data_types}
        out_corr = pm.intervariable_spearman_fields(out_vars)
        gt_corr = pm.intervariable_spearman_fields(gt_vars)
        pair_summary = {}
        for pair in out_corr:
            maps[f"spearman_out_{pair}"] = out_corr[pair]
            maps[f"spearman_gt_{pair}"] = gt_corr[pair]
            diff = out_corr[pair] - gt_corr[pair]
            maps[f"spearman_diff_{pair}"] = diff
            pair_summary[pair] = {
                "rmse_diff": pm.rmse(out_corr[pair], gt_corr[pair]),
                "map_correlation": pm.map_correlation(out_corr[pair], gt_corr[pair]),
            }
        summary["intervariable_spearman"] = pair_summary

    with open(f"{eval_dir}/paper_skill.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(f"{eval_dir}/paper_skill_maps.npz", **maps)


if __name__ == "__main__":
    evaluate_paper_skill()
