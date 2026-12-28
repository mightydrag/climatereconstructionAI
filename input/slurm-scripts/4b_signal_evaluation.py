"""Climate-change-signal evaluation: downscaled MPI-GE scenario vs the GCM's
own signal.

Gonzalez-Abad & Gutierrez (2025, Artif. Intell. Earth Syst. 4(4), e240121,
doi:10.1175/AIES-D-24-0121.1) judge a downscaling model in a future scenario
by comparing its climate change signal (scenario minus historical) with the
signal of the driving GCM itself, per index: spatial pattern and magnitude
(their Figs. 7-10, incl. MPI-ESM1-2-LR). They also report the spread of the
signal over training replicas; here the spread is over the MPI-GE members.

This script reads the outputs of two 4b_climate_evaluation.py runs (step 7 of
WORKFLOW_mpi_ge.md), one historical and one scenario:

  <hist-dir>/<tag>_climate_maps.nc       member-mean maps nn_/coarse_<metric>_<season>
  <hist-dir>/<tag>_climate_members.csv   per-member area means (metric, season, source,
                                         member, value)
  <scen-dir>/ ... same

and computes, per metric and season (default ANN):

  delta NN   = nn_scenario - nn_historical        (the downscaled signal, member mean)
  delta GCM  = coarse_scenario - coarse_historical (the driving model's own signal;
               for precipitation the raw MPI field, as in step 7)
  signal RMSE       sqrt(mean_cells (deltaNN - deltaGCM)^2)
  pattern corr      Pearson correlation of deltaNN and deltaGCM over the cells
  magnitude diff    area mean of deltaNN - area mean of deltaGCM
  magnitude ratio   area mean of deltaNN / area mean of deltaGCM (NaN if the GCM
                    signal is ~0); 1 = same magnitude as the GCM

The paper's indices are the defaults (--metrics): mean, R01 (wet_day_freq),
SDII (wet_day_intensity), Rx1day and P99 for precipitation; mean, P02/P98,
std and the temperature threshold frequencies for temperature-like variables.
Distance metrics (KSS, LHD, RALSD, quantile distance) are scalar summaries of
a period, not fields: their "signal" is not defined and they are skipped.

Member spread of the signal: from the two members.csv files, per member
m: delta_area(m) = value_scenario(m) - value_historical(m) (area means),
reported as mean / std / min / max over the members. The maps.nc files hold
only the member-mean maps, so the spread is of the area-mean signal, not of
each member's map.

Outputs (--out-dir):
  <tag>_signal_stats.txt    the table below
  <tag>_signal.csv          one row per metric x season x score, plus the member
                            spread of the area-mean signal
  <tag>_signal_maps.nc      delta_NN, delta_GCM and (delta_NN - delta_GCM) maps
  <tag>_signal_maps.png     per metric (ANN): GCM signal, NN signal, difference
                            (the analogue of the paper's Figs. 7-10)

Note (as in the paper): a good historical 4b assessment cannot certify the
scenario; extrapolation failures show up only in this signal comparison.

Example (after steps 6 and 7 of WORKFLOW_mpi_ge.md):
    python3 input/slurm-scripts/4b_signal_evaluation.py \\
        --hist-dir evaluations/tp_startday/<run>/mpi-historical/analysis_climate_1985-2014 \\
        --scen-dir evaluations/tp_startday/<run>/mpi-ssp370/analysis_climate_2071-2100 \\
        --var tp_startday --out-dir .../analysis_signal_2071-2100 --tag tp_startday_ssp370
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate_extras import SEASONS  # noqa: E402

PAPER_PRECIP = ("mean", "wet_day_freq", "wet_day_intensity", "rx1day", "q99")
PAPER_TEMP = ("mean", "std", "q2", "q98", "interannual_std")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hist-dir", required=True,
                   help="output dir of 4b for the historical run (one *_climate_maps.nc)")
    p.add_argument("--scen-dir", required=True,
                   help="output dir of 4b for the scenario run")
    p.add_argument("--var", default=None,
                   help="variable key; tp*/pr* -> the paper's precipitation index set, "
                        "else the temperature set (default: from the tag)")
    p.add_argument("--metrics", default=None,
                   help="comma-separated metric keys (default: the paper's set, restricted "
                        "to what both runs have)")
    p.add_argument("--seasons", default="ANN",
                   help="comma-separated seasons, e.g. ANN or ANN,DJF,JJA (default ANN)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)
    var = a.var or Path(a.scen_dir).name
    precip = var.lower().split("_")[0] in ("tp", "pr", "precip", "precipitation")
    if a.metrics is None:
        a.metrics = ",".join(PAPER_PRECIP if precip else PAPER_TEMP)
    a.tag = a.tag or f"{var}_signal_{Path(a.scen_dir).name}"
    return a


def find_outputs(directory):
    """The one <tag>_climate_maps.nc / _climate_members.csv pair of a 4b run."""
    directory = Path(directory)
    maps = sorted(glob.glob(str(directory / "*_climate_maps.nc")))
    if len(maps) != 1:
        raise SystemExit(f"ERROR: {directory}: expected exactly one *_climate_maps.nc, "
                         f"found {len(maps)}: {maps}")
    maps = maps[0]
    csv = maps.replace("_climate_maps.nc", "_climate_members.csv")
    if not Path(csv).is_file():
        raise SystemExit(f"ERROR: {csv} not found (run 4b_climate_evaluation.py first)")
    return maps, csv


def load_maps(path):
    import xarray as xr
    with xr.open_dataset(path) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
        return {k: np.asarray(ds[k].values, dtype="float64") for k in ds.data_vars}, lat, lon


def signal_scores(dnn, dgcm):
    """Spatial scores of one signal map pair; all NaN-safe."""
    ok = np.isfinite(dnn) & np.isfinite(dgcm)
    if not ok.any():
        return dict(signal_rmse=np.nan, pattern_corr=np.nan, magnitude_diff=np.nan,
                    magnitude_ratio=np.nan, n_cells=0)
    a, b = dnn[ok], dgcm[ok]
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    if a.std() > 0 and b.std() > 0:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = np.nan
    ma, mb = float(np.mean(a)), float(np.mean(b))
    ratio = ma / mb if abs(mb) > 1e-12 else np.nan
    return dict(signal_rmse=rmse, pattern_corr=corr, magnitude_diff=ma - mb,
                magnitude_ratio=ratio, n_cells=int(ok.sum()))


def member_signal(csv_hist, csv_scen, metric, season):
    """Per-member area-mean signal delta(m) = scen(m) - hist(m) for source 'nn'
    (and 'coarse'); members are matched by their label."""
    out = {}
    for src in ("nn", "coarse"):
        h = csv_hist[(csv_hist.metric == metric) & (csv_hist.season == season)
                     & (csv_hist.source == src)].set_index("member")["value"]
        s = csv_scen[(csv_scen.metric == metric) & (csv_scen.season == season)
                     & (csv_scen.source == src)].set_index("member")["value"]
        common = h.index.intersection(s.index)
        if len(common):
            out[src] = (s[common].astype("float64") - h[common].astype("float64"))
    return out


def main(argv=None):
    a = parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seasons = [s.strip() for s in a.seasons.split(",") if s.strip()]
    for s in seasons:
        if s not in SEASONS:
            raise SystemExit(f"ERROR: unknown season {s!r}; choose from {list(SEASONS)}")
    metrics_wanted = [m.strip() for m in a.metrics.split(",") if m.strip()]

    maps_h, csv_h = find_outputs(a.hist_dir)
    maps_s, csv_s = find_outputs(a.scen_dir)
    mh, lat, lon = load_maps(maps_h)
    ms_, lat_s, lon_s = load_maps(maps_s)
    if not (np.allclose(lat, lat_s) and np.allclose(lon, lon_s)):
        raise SystemExit("ERROR: historical and scenario grids differ")
    ch = pd.read_csv(csv_h)
    cs = pd.read_csv(csv_s)
    print(f"historical: {maps_h}\nscenario  : {maps_s}")

    rows, map_out = [], {}
    lines = [f"Climate-change-signal evaluation: {a.tag}",
             f"historical : {a.hist_dir}",
             f"scenario   : {a.scen_dir}",
             "delta NN = nn_scenario - nn_historical (member-mean maps); delta GCM = "
             "coarse_scenario - coarse_historical.",
             "signal RMSE / pattern corr / magnitude diff / magnitude ratio compare the "
             "two signals over the cells (ratio 1 = same magnitude as the GCM).",
             "member spread: per-member area-mean signal from the two members.csv files.", ""]
    hdr = (f"{'metric':<30s}{'seas':>5s}{'dNN mean':>11s}{'dGCM mean':>11s}"
           f"{'sig RMSE':>10s}{'pat corr':>9s}{'mag diff':>10s}{'mag ratio':>10s}"
           f"{'memb std':>9s}")
    lines.append(hdr)

    keys = sorted(k for k in ms_ if k.startswith("nn_") and k in mh)
    keys = [k for k in keys if any(k == f"nn_{m}_{s}" for m in metrics_wanted for s in seasons)]
    skipped = [m for m in metrics_wanted
               if not any(k == f"nn_{m}_{s}" for k in mh for s in seasons)]
    if skipped:
        print(f"note: not in the 4b outputs (skipped): {', '.join(skipped)}")

    for key in keys:
        parts = key[len("nn_"):].rsplit("_", 1)
        metric, season = parts[0], parts[1]
        dnn = ms_[f"nn_{metric}_{season}"] - mh[f"nn_{metric}_{season}"]
        has_coarse = f"coarse_{metric}_{season}" in ms_ and f"coarse_{metric}_{season}" in mh
        if has_coarse:
            dgcm = ms_[f"coarse_{metric}_{season}"] - mh[f"coarse_{metric}_{season}"]
            sc = signal_scores(dnn, dgcm)
            map_out[f"delta_GCM_{metric}_{season}"] = dgcm
            map_out[f"signal_residual_{metric}_{season}"] = dnn - dgcm
        else:
            dgcm = None
            sc = signal_scores(dnn, np.full_like(dnn, np.nan))
        map_out[f"delta_NN_{metric}_{season}"] = dnn
        spread = member_signal(ch, cs, metric, season)
        nn_sp = spread.get("nn")
        memb_std = float(nn_sp.std()) if nn_sp is not None and len(nn_sp) > 1 else np.nan
        dnn_mean = float(np.nanmean(dnn))
        dgcm_mean = float(np.nanmean(dgcm)) if dgcm is not None else np.nan
        lines.append(f"{metric:<30s}{season:>5s}{dnn_mean:11.4g}{dgcm_mean:11.4g}"
                     f"{sc['signal_rmse']:10.4g}{sc['pattern_corr']:9.3f}"
                     f"{sc['magnitude_diff']:10.4g}{sc['magnitude_ratio']:10.3f}{memb_std:9.3g}")
        row = dict(metric=metric, season=season, delta_nn_mean=dnn_mean,
                   delta_gcm_mean=dgcm_mean, **sc, member_spread_std=memb_std)
        rows.append(row)
        for src, s in spread.items():
            for mem, v in s.items():
                rows.append(dict(metric=metric, season=season, source=src, member=mem,
                                 member_signal_area=float(v)))

    text = "\n".join(lines)
    print(text)
    (out_dir / f"{a.tag}_signal_stats.txt").write_text(text + "\n")
    pd.DataFrame(rows).to_csv(out_dir / f"{a.tag}_signal.csv", index=False)

    try:
        import xarray as xr
        full = {k: xr.DataArray(v, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
                for k, v in map_out.items()}
        xr.Dataset(full).to_netcdf(out_dir / f"{a.tag}_signal_maps.nc")
    except Exception as e:
        print(f"WARNING: signal maps not written ({e})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ann = [k for k in map_out if k.startswith("delta_NN_") and k.endswith("_ANN")]
        metrics = sorted({k[len("delta_NN_"):-len("_ANN")] for k in ann})
        per_page = 4
        for p0 in range(0, len(metrics), per_page):
            chunk = metrics[p0:p0 + per_page]
            fig, axes = plt.subplots(len(chunk), 3, figsize=(13.5, 3.1 * len(chunk)),
                                     squeeze=False, layout="constrained")
            for r, metric in enumerate(chunk):
                dgcm = map_out.get(f"delta_GCM_{metric}_ANN")
                dnn = map_out[f"delta_NN_{metric}_ANN"]
                res = map_out.get(f"signal_residual_{metric}_ANN")
                panels = [("GCM signal", dgcm), ("NN signal", dnn),
                          ("NN - GCM", res if res is not None else np.full_like(dnn, np.nan))]
                allv = np.concatenate([p[1][np.isfinite(p[1])] for p in panels])
                for c, (title, v) in enumerate(panels):
                    ax = axes[r, c]
                    if c < 2 and allv.size:
                        d = np.percentile(np.abs(allv), 98)
                        im = ax.pcolormesh(lon, lat, v, cmap="RdBu_r",
                                           vmin=-d if d > 0 else None, vmax=d if d > 0 else None,
                                           shading="auto")
                    else:
                        dd = np.nanpercentile(np.abs(v), 98) if np.isfinite(v).any() else 1
                        im = ax.pcolormesh(lon, lat, v, cmap="magma_r",
                                           vmin=0, vmax=dd if dd > 0 else None, shading="auto")
                    fig.colorbar(im, ax=ax, shrink=0.85)
                    ax.set_title(f"{title}\narea mean {np.nanmean(v):.4g}", fontsize=8)
                    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat))))
                    ax.tick_params(labelsize=6)
            fig.suptitle(f"{a.tag}: climate change signal, scenario minus historical "
                         "[Gonzalez-Abad & Gutierrez 2025, Figs. 7-10]", fontsize=10)
            path = out_dir / f"{a.tag}_signal_maps{'' if p0 == 0 else p0 // per_page + 1}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"  figure {path.name}")
    except Exception as e:
        print(f"WARNING: signal figure not written ({e})")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
