#!/usr/bin/env python3
"""Evaluation metrics of two downscaling intercomparisons for several runs
(models x training replicas), one PDF per paper.

[GA25] Gonzalez-Abad, J. and J. M. Gutierrez, 2025: Are Deep Learning Methods
  Suitable for Downscaling Global Climate Projections? An Intercomparison for
  Temperature and Precipitation over Spain. Artif. Intell. Earth Syst., 4(4),
  e240121, doi:10.1175/AIES-D-24-0121.1.
[CMB26] Rampal, N., et al., 2026: CORDEX-ML-Bench: A Benchmark for Data-Driven
  Regional Climate Downscaling -- Experiment Design and Overview. Submitted to
  JAMES, arXiv:2606.29172. Metric code: c3s-cordex-ml/ml-evaluation
  (`ml-eval benchmark`, branch feature/ml-benchmark, MIT licence), which
  produced the paper's scorecards.

[GA25] Table 4, per grid cell over the whole test period (paired, reanalysis-
driven runs):
  temperature: P02 bias, mean bias, P98 bias, TNn (Tmin) / TXx (Tmax) bias
    (mean over the years of the annual min / max), RMSE, std ratio
  precipitation: relative bias (%) of mean, P99, R01 (share of days >= 1 mm),
    Rx1day (mean annual maximum), SDII (mean of the wet days); RMSE;
    interannual variability ratio
  Figures as the paper's: violins over the cells of ONE randomly chosen replica
  per model ("selecting one prediction at random from these replicas", Sect. 5)
  with its spatial median, black dashed lines = min-max of the replicas'
  spatial medians (Figs. 2, 4); maps of the mean and std over replicas (Figs. 3,
  6); precipitation histograms pooled over all cells for 0-150, 0-25 and 0-5 mm
  (log y; Fig. 5), optionally also at single points (--hist-points).

[CMB26] Table 3, as computed by `ml-eval benchmark` (scalar per run):
  rmse       RMSE of the daily values over time and cells
  clim_mean  mean over the cells of |bias of the climatological mean|
  sdii       mean over the cells of |bias of the mean annual SDII| (pr, >= 1 mm)
  rx1day/txx mean over the cells of |bias of the mean annual maximum|
  ralsd      sqrt(mean_k (10 log10(PSD_ref(k) / PSD_nn(k)))^2) of the radially
             averaged power spectra, each averaged over all days first
             (NaN cells set to 0, wavenumbers up to N/2)
  lhd        (pr) sqrt(mean_b (10 log10 p_ref(b) - 10 log10 p_nn(b))^2) of the
             normalised histograms of all days and cells, bins 0..600 mm/day
             in 10 mm steps, only bins with > 10 counts in both
  pss        (tasmax) Perkins skill score sum_b min(p_ref, p_nn), 100 bins
             over the reference range, all days and cells
  iav        (tasmax) mean over the cells of |bias of the std of the annual means|
  The paper's text calls clim_mean, sdii, rx1day/txx "RMSE"; the code (and so
  the published scorecards) uses the mean absolute bias -- reproduced here,
  with the spatial RMSE given as well. Lower is better except PSS. The
  climate-change-signal error needs future reference fields (perfect-model
  setting) and is not computed. The overall rank averages the per-metric ranks.

Ensembles: each run is one field (e.g. --nn-suffix sample for a stochastic
head); several runs with the same LABEL are training replicas, reported as
mean / min / max over replicas. Variables: precipitation uses the pr sets;
every other variable the temperature sets (TNn for names containing 'min',
TXx otherwise; [CMB26] is defined for tasmax only).

RUNS
  --run LABEL=SPEC, repeated. SPEC is an args file of a reconstruction run
  (4a_analysis_script.py config-file mode) or, if it starts with '--', a string
  of 4a manual-mode options ("--path-original ... --path-nn ... --var tp
  --year-min 2011 --year-max 2020"). --common "..." is appended to every run.

Example
  python 4c_intercomparison_metrics.py --out-dir /work/.../intercomparison \\
      --tag tp_ceu0125 --common "--year-min 2016 --year-max 2025" \\
      --run MSE=input/levante/eval-cnn-cerra-tp-ceu0125-daily-mse-paper-r1.txt \\
      --run MSE=input/levante/eval-cnn-cerra-tp-ceu0125-daily-mse-paper-r2.txt \\
      --run ASYM=input/levante/eval-cnn-cerra-tp-ceu0125-daily-asym-paper-r1.txt \\
      --hist-points "Hamburg:53.55:9.99,Zugspitze:47.42:10.98"

Outputs (--out-dir): <tag>_gonzalez_abad_2025.pdf, <tag>_cordex_ml_bench.pdf
(--papers), <tag>_intercomparison.csv (per run and metric; GA25: spatial
median / mean / p10 / p90), <tag>_intercomparison_maps.nc (GA25 maps, mean and
std over replicas).
"""
import argparse
import importlib.util
import shlex
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

GA25 = ("Gonzalez-Abad & Gutierrez (2025), Artif. Intell. Earth Syst. 4(4), "
        "doi:10.1175/AIES-D-24-0121.1")
CMB26 = ("Rampal et al. (2026), CORDEX-ML-Bench, arXiv:2606.29172; metrics as in "
         "ml-evaluation `ml-eval benchmark`")

# [GA25] key: (paper name, description, unit, target, scope)
GA_METRICS = {
    "p02_bias": ("P02 bias", "bias of the 2nd percentile", "var", 0.0, "temp"),
    "mean_bias": ("Mean bias", "bias of the mean", "var", 0.0, "temp"),
    "p98_bias": ("P98 bias", "bias of the 98th percentile", "var", 0.0, "temp"),
    "tnn_bias": ("TNn", "bias of the annual minimum of daily Tmin", "var", 0.0, "tmin"),
    "txx_bias": ("TXx", "bias of the annual maximum of daily Tmax", "var", 0.0, "tmax"),
    "std_ratio": ("Std ratio", "std(NN) / std(ref) of the daily values", "-", 1.0, "temp"),
    "mean_relbias": ("Mean bias (%)", "relative bias of the mean", "%", 0.0, "precip"),
    "p99_relbias": ("P99 bias (%)", "relative bias of the 99th percentile", "%", 0.0, "precip"),
    "r01_relbias": ("R01 bias (%)", "relative bias of the share of wet days (>= 1 mm)", "%", 0.0, "precip"),
    "rx1day_relbias": ("Rx1day bias (%)", "relative bias of the mean annual maximum", "%", 0.0, "precip"),
    "sdii_relbias": ("SDII bias (%)", "relative bias of the mean wet-day amount", "%", 0.0, "precip"),
    "rmse": ("RMSE", "root mean square error of the daily values", "var", 0.0, "all"),
    "iav_ratio": ("Interannual var. (ratio)", "std of the annual means, NN / ref", "-", 1.0, "precip"),
}
# [CMB26] key: (scorecard name, description, unit, higher_is_better, scope)
CMB_METRICS = {
    "rmse": ("RMSE", "RMSE of the daily values (time x cells)", "var", False, "all"),
    "clim_mean": ("Clim Mean", "mean |bias of the climatological mean|", "var", False, "all"),
    "sdii": ("SDII", "mean |bias of the mean annual SDII (>= 1 mm)|", "mm/day", False, "precip"),
    "rx1day": ("Rx1day", "mean |bias of the mean annual maximum|", "var", False, "precip"),
    "txx": ("TXx", "mean |bias of the mean annual maximum|", "var", False, "temp"),
    "ralsd": ("RALSD", "log-spectral distance of the time-mean radial PSD", "dB", False, "all"),
    "lhd": ("LHD", "log histogram distance, 10 mm bins 0-600, >10 counts", "dB", False, "precip"),
    "pss": ("PSS", "Perkins skill score, 100 bins over the reference range", "-", True, "temp"),
    "iav": ("IAV", "mean |bias of the std of the annual means|", "var", False, "temp"),
    "clim_mean_rmse": ("(Clim Mean RMSE)", "spatial RMSE of the climatological-mean bias", "var", False, "all"),
    "sdii_rmse": ("(SDII RMSE)", "spatial RMSE of the SDII bias", "mm/day", False, "precip"),
    "rx1day_rmse": ("(Rx1day RMSE)", "spatial RMSE of the mean annual maximum bias", "var", False, "precip"),
    "txx_rmse": ("(TXx RMSE)", "spatial RMSE of the mean annual maximum bias", "var", False, "temp"),
}
CMB_RANKED = ("rmse", "clim_mean", "sdii", "rx1day", "txx", "ralsd", "lhd", "pss", "iav")
HIST_RANGES = ((0, 150, 1.0), (0, 25, 0.25), (0, 5, 0.05))   # mm/day: lo, hi, bin width


def load_4a():
    path = Path(__file__).with_name("4a_analysis_script.py")
    spec = importlib.util.spec_from_file_location("analysis4a", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_argv(spec, common):
    argv = shlex.split(spec) if spec.lstrip().startswith("--") else ["--args-file", spec]
    return argv + shlex.split(common or "")


def load_run(m4a, argv):
    """Daily NN and reference fields of one run over all its years, via the
    4a input resolution: dict(nn, ref (T, H, W) float32, dates, lat, lon,
    var, var_file, unit)."""
    old = sys.argv
    sys.argv = ["4a_analysis_script.py"] + argv
    try:
        args = m4a.parse_args()
    finally:
        sys.argv = old
    m4a.NN_SUFFIX = args.nn_suffix
    m4a.apply_token_overrides(args)
    args.var_file = args.var_file or None
    args.var_file_nn = args.var_file_nn or None
    args.mask_file = args.mask_file or None
    var, _, _, files, mask_file, _, _, _ = m4a.resolve_inputs(args)
    args.var = args.var or var              # config mode: needed to find the file variable
    if mask_file and "{" in str(mask_file):
        mask_file = m4a.subst_tokens(mask_file, var)
    years = sorted(files)
    m4a.check_files([f for pair in files.values() for f in pair])
    var_file = m4a.detect_var_file(args, files[years[0]][1])
    var_file_nn = m4a.detect_var_file_nn(args, str(files[years[0]][0]), var_file)
    keep_mask = m4a.build_keep_mask(args, mask_file, files[years[0]][1])
    nn_l, ref_l, dates = [], [], []
    lat = lon = unit = None
    for y in years:
        nn, ref = m4a.load_pair(str(files[y][0]), str(files[y][1]), {"time": args.chunk_time},
                                var_file, var_file_nn=var_file_nn, keep_mask=keep_mask,
                                rename_nn=args.rename_nn)
        lat_n, lon_n = m4a.detect_spatial_names(ref)
        nn_l.append(nn.transpose("time", lat_n, lon_n).values.astype("float32"))
        ref_l.append(ref.transpose("time", lat_n, lon_n).values.astype("float32"))
        dates.append(pd.DatetimeIndex([pd.Timestamp(str(t)[:10]) for t in ref["time"].values]))
        if lat is None:
            lat, lon = ref[lat_n].values, ref[lon_n].values
            unit = str(ref.attrs.get("units", "")).strip()
    return dict(nn=np.concatenate(nn_l), ref=np.concatenate(ref_l),
                dates=pd.DatetimeIndex(np.concatenate([d.values for d in dates])),
                lat=lat, lon=lon, var=var, var_file=var_file, unit=unit, years=years,
                files=files, args=args)


def kind_of(m4a, var, var_file, forced):
    if forced != "auto":
        return forced
    names = [str(var).lower(), str(var_file).lower()]
    if m4a.is_precip(var, var_file):
        return "precip"
    if any("min" in n for n in names):
        return "tmin"
    if any("max" in n for n in names):
        return "tmax"
    return "temp"


def applies(scope, kind):
    if scope == "all":
        return True
    if scope == "temp":
        return kind in ("temp", "tmin", "tmax")
    return scope == kind


def radial_average(p):
    """Radial average of a 2-D field around its centre (ml-evaluation
    utils.radial_average)."""
    y, x = np.indices(p.shape)
    c = np.array([(x.max() - x.min()) / 2.0, (y.max() - y.min()) / 2.0])
    r = np.hypot(x - c[0], y - c[1]).astype(np.int32)
    return np.bincount(r.ravel(), p.ravel()) / np.maximum(np.bincount(r.ravel()), 1)


def mean_psd(x, chunk=366):
    """Time-mean radially averaged power spectrum of (T, H, W) fields (NaN -> 0,
    power / (H W), wavenumbers below N/2), as ml-evaluation diagnostics.psd."""
    T, H, W = x.shape
    nmax = max(H, W) // 2 + (max(H, W) % 2)
    acc, n = None, 0
    for i in range(0, T, chunk):
        f = np.fft.fftshift(np.fft.fft2(np.nan_to_num(x[i:i + chunk].astype("float64")),
                                        axes=(-2, -1)), axes=(-2, -1))
        p = np.abs(f) ** 2 / (H * W)
        s = np.array([radial_average(q) for q in p]).sum(0)
        acc = s if acc is None else acc + s
        n += p.shape[0]
    return (acc / n)[:nmax]


def ralsd(psd_ref, psd_nn):
    ratio = psd_ref / np.clip(psd_nn, 1e-30, None)
    return float(np.sqrt(np.mean((10.0 * np.log10(np.clip(ratio, 1e-30, None))) ** 2)))


def hist_metric(a0, a1, bins, kind, min_freq=10):
    """PSS or LHD of two samples (ml-evaluation calc_pdf_metric_nparray)."""
    p = np.histogram(a0, bins=bins)[0].astype("float64")
    q = np.histogram(a1, bins=bins)[0].astype("float64")
    if kind == "pss":
        # as ml-evaluation: each histogram normalised over its values inside the
        # bins (values outside the reference range are ignored); no overlap -> 0
        if p.sum() == 0 or q.sum() == 0:
            return 0.0
        return float(np.sum(np.minimum(p / p.sum(), q / q.sum())))
    ok = (p > min_freq) & (q > min_freq)
    pn, qn = p / p.sum(), q / q.sum()
    if not ok.any():
        return np.nan
    d = 10.0 * (np.log10(np.clip(pn[ok], 1e-10, None)) - np.log10(np.clip(qn[ok], 1e-10, None)))
    return float(np.sqrt(np.mean(d ** 2)))


def run_metrics(nn, ref, dates, kind, wet_thr, mm_scale, points):
    """[GA25] per-cell maps, [CMB26] scalars, PSDs and histogram counts of one run.
    mm_scale: file unit per mm/day (wet threshold for 1 mm/day)."""
    T, H, W = ref.shape
    x = nn.reshape(T, -1)
    r = ref.reshape(T, -1)
    ok = np.isfinite(x) & np.isfinite(r)
    cells = ok.any(0)
    xs = np.where(ok, x, np.nan)[:, cells].astype("float64")
    rs = np.where(ok, r, np.nan)[:, cells].astype("float64")
    ga, cmb, extra = {}, {}, {}

    def full(v):
        a = np.full(H * W, np.nan)
        a[cells] = v
        return a.reshape(H, W)

    yrs = dates.year.values
    uy = np.unique(yrs)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mx, mr = np.nanmean(xs, 0), np.nanmean(rs, 0)
        ga["rmse"] = full(np.sqrt(np.nanmean((xs - rs) ** 2, axis=0)))
        cmb["rmse"] = float(np.sqrt(np.nanmean((xs - rs) ** 2)))
        cmb["clim_mean"] = float(np.nanmean(np.abs(mx - mr)))
        cmb["clim_mean_rmse"] = float(np.sqrt(np.nanmean((mx - mr) ** 2)))
        annmax_x = np.stack([np.nanmax(xs[yrs == y], 0) for y in uy])
        annmax_r = np.stack([np.nanmax(rs[yrs == y], 0) for y in uy])
        amx, amr = np.nanmean(annmax_x, 0), np.nanmean(annmax_r, 0)
        ym_x = np.stack([np.nanmean(xs[yrs == y], 0) for y in uy])
        ym_r = np.stack([np.nanmean(rs[yrs == y], 0) for y in uy])
        if kind == "precip":
            def rel(a, b):
                return 100 * (a - b) / np.where(np.abs(b) > 1e-12, b, np.nan)
            ga["mean_relbias"] = full(rel(mx, mr))
            ga["p99_relbias"] = full(rel(np.nanquantile(xs, 0.99, 0), np.nanquantile(rs, 0.99, 0)))
            n = np.isfinite(xs).sum(0)
            wx, wr = xs >= wet_thr, rs >= wet_thr
            ga["r01_relbias"] = full(rel(wx.sum(0) / n, wr.sum(0) / n))
            sx = np.where(wx, xs, 0).sum(0) / np.where(wx.sum(0) > 0, wx.sum(0), np.nan)
            sr = np.where(wr, rs, 0).sum(0) / np.where(wr.sum(0) > 0, wr.sum(0), np.nan)
            ga["sdii_relbias"] = full(rel(sx, sr))
            ga["rx1day_relbias"] = full(rel(amx, amr))
            ga["iav_ratio"] = full(np.nanstd(ym_x, 0) / np.nanstd(ym_r, 0)) if len(uy) > 1 \
                else full(np.full(xs.shape[1], np.nan))
            # [CMB26]: SDII per year (mean of the wet days), averaged over years, in mm/day
            sd_x = np.nanmean(np.stack([np.nanmean(np.where(xs[yrs == y] >= wet_thr, xs[yrs == y],
                                                            np.nan), 0) for y in uy]), 0)
            sd_r = np.nanmean(np.stack([np.nanmean(np.where(rs[yrs == y] >= wet_thr, rs[yrs == y],
                                                            np.nan), 0) for y in uy]), 0)
            d = (sd_x - sd_r) / mm_scale
            cmb["sdii"] = float(np.nanmean(np.abs(d)))
            cmb["sdii_rmse"] = float(np.sqrt(np.nanmean(d ** 2)))
            cmb["rx1day"] = float(np.nanmean(np.abs(amx - amr)))
            cmb["rx1day_rmse"] = float(np.sqrt(np.nanmean((amx - amr) ** 2)))
            a0, a1 = rs[np.isfinite(rs)] / mm_scale, xs[np.isfinite(xs)] / mm_scale
            cmb["lhd"] = hist_metric(a0, a1, np.linspace(0.0, 600.0, 61), "lhd")
            # [GA25] Fig. 5 histograms (mm/day), pooled and at points
            extra["hist"] = {}
            for lo, hi, w in HIST_RANGES:
                b = np.arange(lo, hi + w / 2, w)
                extra["hist"][(lo, hi)] = (np.histogram(a0, b)[0], np.histogram(a1, b)[0], b)
            extra["points"] = {}
            flat_idx = np.flatnonzero(cells)
            for name, (i, j) in points.items():
                k = np.searchsorted(flat_idx, i * W + j)
                if k < flat_idx.size and flat_idx[k] == i * W + j:
                    p0, p1 = rs[:, k] / mm_scale, xs[:, k] / mm_scale
                    p0, p1 = p0[np.isfinite(p0)], p1[np.isfinite(p1)]
                    extra["points"][name] = {
                        (lo, hi): (np.histogram(p0, np.arange(lo, hi + w / 2, w))[0],
                                   np.histogram(p1, np.arange(lo, hi + w / 2, w))[0],
                                   np.arange(lo, hi + w / 2, w))
                        for lo, hi, w in HIST_RANGES}
        else:
            ga["mean_bias"] = full(mx - mr)
            qx = np.nanquantile(xs, [0.02, 0.98], 0)
            qr = np.nanquantile(rs, [0.02, 0.98], 0)
            ga["p02_bias"] = full(qx[0] - qr[0])
            ga["p98_bias"] = full(qx[1] - qr[1])
            ga["std_ratio"] = full(np.nanstd(xs, 0) / np.nanstd(rs, 0))
            if kind == "tmin":
                ga["tnn_bias"] = full(np.nanmean([np.nanmin(xs[yrs == y], 0) for y in uy], 0)
                                      - np.nanmean([np.nanmin(rs[yrs == y], 0) for y in uy], 0))
            else:
                ga["txx_bias"] = full(amx - amr)
            cmb["txx"] = float(np.nanmean(np.abs(amx - amr)))
            cmb["txx_rmse"] = float(np.sqrt(np.nanmean((amx - amr) ** 2)))
            a0, a1 = rs[np.isfinite(rs)], xs[np.isfinite(xs)]
            cmb["pss"] = hist_metric(a0, a1, np.linspace(a0.min(), a0.max(), 101), "pss")
            if len(uy) > 1:
                cmb["iav"] = float(np.nanmean(np.abs(np.nanstd(ym_x, 0) - np.nanstd(ym_r, 0))))
    psd_r, psd_x = mean_psd(ref), mean_psd(nn)
    cmb["ralsd"] = ralsd(psd_r, psd_x)
    extra["psd"] = (psd_r, psd_x)
    extra["nan_share"] = float(1 - cells.mean())
    return ga, cmb, extra


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=SPEC",
                   help="Run: LABEL=args-file or LABEL='--4a options'; same LABEL = replicas")
    p.add_argument("--common", default="", help="4a options appended to every run")
    p.add_argument("--kind", choices=("auto", "precip", "tmin", "tmax", "temp"), default="auto",
                   help="Metric set; auto from the variable name (tp/pr -> precip, *min* -> "
                        "tmin (TNn), else temperature with TXx)")
    p.add_argument("--wet-threshold", default="auto",
                   help="Wet day: value >= threshold; auto = 1 mm/day in the file unit")
    p.add_argument("--papers", default="ga25,cmb26",
                   help="Which PDFs: ga25 (Gonzalez-Abad & Gutierrez 2025), cmb26 "
                        "(CORDEX-ML-Bench); comma-separated")
    p.add_argument("--violin-replica", choices=("random", "median", "first"), default="random",
                   help="[GA25] replica whose cells form the violin: random (as the paper, "
                        "--seed), the one with the median spatial median, or the first")
    p.add_argument("--seed", type=int, default=0, help="Seed of the random replica choice")
    p.add_argument("--hist-points", default="",
                   help="[GA25] Fig. 5 point histograms: 'name:lat:lon,...' (nearest cell)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="intercomparison")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    m4a = load_4a()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers = {s.strip().lower() for s in a.papers.split(",") if s.strip()}

    runs = []
    for spec in a.run:
        if "=" not in spec:
            raise SystemExit(f"--run '{spec}': expected LABEL=SPEC")
        label, s = spec.split("=", 1)
        runs.append((label.strip(), s.strip()))
    models = list(dict.fromkeys(lab for lab, _ in runs))

    res = {m: [] for m in models}          # model -> list of (ga, cmb, extra)
    info = None
    for i, (label, spec) in enumerate(runs):
        print(f"=== run {i + 1}/{len(runs)}: {label} ({spec}) ===")
        d = load_run(m4a, run_argv(spec, a.common))
        kind = kind_of(m4a, d["var"], d["var_file"], a.kind)
        mm_scale = m4a.resolve_wet_threshold("auto", "tp", "tp", d["unit"]) or 1.0
        wet = (m4a.resolve_wet_threshold(a.wet_threshold, d["var"], d["var_file"], d["unit"])
               or mm_scale) if kind == "precip" else None
        if info is None:
            points = {}
            for tok in [t for t in a.hist_points.split(",") if t.strip()]:
                name, la, lo = tok.split(":")
                points[name.strip()] = (int(np.abs(d["lat"] - float(la)).argmin()),
                                        int(np.abs(d["lon"] - float(lo)).argmin()))
            info = dict(var=d["var"], unit=d["unit"], lat=d["lat"], lon=d["lon"], kind=kind,
                        wet=wet, years=(d["years"][0], d["years"][-1]), points=points,
                        mm_scale=mm_scale)
        res[label].append(run_metrics(d["nn"], d["ref"], d["dates"], kind, wet,
                                      mm_scale, info["points"]))
        del d

    kind = info["kind"]
    ga_keys = [k for k, v in GA_METRICS.items() if applies(v[4], kind) and k in res[models[0]][0][0]]
    cmb_keys = [k for k, v in CMB_METRICS.items() if applies(v[4], kind) and k in res[models[0]][0][1]]

    rng = np.random.default_rng(a.seed)
    pick = {}
    for m in models:
        n = len(res[m])
        if a.violin_replica == "random":
            pick[m] = int(rng.integers(n))
        elif a.violin_replica == "first":
            pick[m] = 0
        else:
            k0 = ga_keys[0]
            meds = [np.nanmedian(r[0][k0]) for r in res[m]]
            pick[m] = int(np.argsort(meds)[len(meds) // 2])

    rows = []
    for m in models:
        for r, (ga, cmb, _) in enumerate(res[m]):
            for k in ga_keys:
                v = ga[k][np.isfinite(ga[k])]
                rows.append(dict(paper="GA25", model=m, replica=r + 1, metric=k,
                                 value=np.median(v) if v.size else np.nan,
                                 mean=v.mean() if v.size else np.nan,
                                 p10=np.percentile(v, 10) if v.size else np.nan,
                                 p90=np.percentile(v, 90) if v.size else np.nan))
            for k in cmb_keys:
                rows.append(dict(paper="CMB26", model=m, replica=r + 1, metric=k,
                                 value=cmb.get(k, np.nan)))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{a.tag}_intercomparison.csv", index=False)

    try:
        import xarray as xr
        ds = {}
        for m in models:
            for k in ga_keys:
                stack = np.stack([r[0][k] for r in res[m]])
                ds[f"{m}_{k}_mean"] = (("lat", "lon"), np.nanmean(stack, 0))
                ds[f"{m}_{k}_std"] = (("lat", "lon"), np.nanstd(stack, 0))
        xr.Dataset(ds, coords={"lat": info["lat"], "lon": info["lon"]}).to_netcdf(
            out_dir / f"{a.tag}_intercomparison_maps.nc")
    except Exception as e:
        print(f"WARNING: maps file not written ({e})")

    import matplotlib
    matplotlib.use("Agg")
    if "ga25" in papers:
        write_ga25_pdf(out_dir / f"{a.tag}_gonzalez_abad_2025.pdf", a, info, models, res,
                       ga_keys, df, pick)
    if "cmb26" in papers:
        write_cmb26_pdf(out_dir / f"{a.tag}_cordex_ml_bench.pdf", a, info, models, res,
                        cmb_keys, df)


def unit_of(u, info):
    return (info["unit"] or "file unit") if u == "var" else u


def text_page(pdf, title, lines, size=8):
    import matplotlib.pyplot as plt
    for p0 in range(0, max(len(lines), 1), 62):
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.96, title + (" (cont.)" if p0 else ""), fontsize=12, weight="bold",
                 va="top")
        fig.text(0.04, 0.91, "\n".join(lines[p0:p0 + 62]), family="monospace", fontsize=size,
                 va="top")
        pdf.savefig(fig)
        plt.close(fig)


def run_header(info, models, res):
    return [f"Variable: {info['var']} ({info['kind']})   period {info['years'][0]}-"
            f"{info['years'][1]}   unit: {info['unit'] or 'file unit'}"
            + (f"   wet day: >= {info['wet']:g}" if info["wet"] is not None else ""),
            "Runs: " + ", ".join(f"{m} ({len(res[m])} replica{'s' if len(res[m]) > 1 else ''})"
                                 for m in models)]


def write_ga25_pdf(path, a, info, models, res, keys, df, pick):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    lines = [f"Metrics of {GA25}, Table 4", *run_header(info, models, res), "",
             f"{'key':<16s}{'paper name':<26s}{'unit':<11s}{'target':>7s}  description"]
    for k in keys:
        n, d, u, t, _ = GA_METRICS[k]
        lines.append(f"{k:<16s}{n:<26s}{unit_of(u, info):<11s}{t:7g}  {d}")
    lines += ["", "Per grid cell over the whole test period; bias = NN - reference; relative "
              "bias = 100 (NN - ref) / ref.",
              "Not fixed by the paper's text, chosen here: percentiles over all days (wet and "
              "dry); std ratio of the daily values;",
              "interannual variability = ratio of the standard deviations of the annual means.",
              f"Violins: cells of one replica per model ({a.violin_replica}"
              + (f", seed {a.seed}" if a.violin_replica == "random" else "")
              + "; paper: one at random), its spatial median (blue);",
              "black dashed = min-max of the replicas' spatial medians; grey line = target. Maps: "
              "mean and std over replicas.",
              "Stochastic heads: evaluate a sample (--nn-suffix sample), as the paper's STO "
              "models (larger RMSE by construction).",
              "Not covered: the climate-change-signal comparison of GCM-driven projections "
              "(paper Figs. 7-10)."]
    tab = [f"{'metric':<16s}{'model':<16s}{'violin rep.':>12s}{'rep. min':>10s}{'rep. max':>10s}"
           f"{'p10':>10s}{'p90':>10s}", "-" * 84]
    for k in keys:
        for m in models:
            s = df[(df.paper == "GA25") & (df.metric == k) & (df.model == m)]
            v = s["value"].values
            tab.append(f"{k:<16s}{m:<16s}{v[pick[m]]:12.4g}{v.min():10.4g}{v.max():10.4g}"
                       f"{s.p10.values[pick[m]]:10.4g}{s.p90.values[pick[m]]:10.4g}")
        tab.append("")
    tab.append("violin rep. = spatial median of the replica shown in the violins; rep. min/max = "
               "range of the replicas' spatial medians;")
    tab.append("p10/p90 = 10th/90th percentile over the cells of that replica.")
    with PdfPages(path) as pdf:
        text_page(pdf, f"Gonzalez-Abad & Gutierrez (2025) metrics: {a.tag}", lines)
        text_page(pdf, f"Spatial summaries: {a.tag}", tab, size=7.5)

        ncol = min(3, len(keys))
        nrow = int(np.ceil(len(keys) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow), squeeze=False)
        for ax, k in zip(axes.ravel(), keys):
            for j, m in enumerate(models):
                meds = np.array([np.nanmedian(r[0][k]) for r in res[m]])
                v = res[m][pick[m]][0][k]
                v = v[np.isfinite(v)]
                if v.size > 1:
                    parts = ax.violinplot(v, positions=[j], widths=0.8, showextrema=False)
                    for b in parts["bodies"]:
                        b.set_facecolor("0.75")
                        b.set_edgecolor("0.4")
                        b.set_alpha(0.8)
                ax.plot([j - 0.3, j + 0.3], [meds[pick[m]]] * 2, color="C0", lw=2)
                if len(meds) > 1:
                    for y in (meds.min(), meds.max()):
                        ax.plot([j - 0.35, j + 0.35], [y, y], "k--", lw=0.8)
            ax.axhline(GA_METRICS[k][3], color="0.5", lw=1)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=20, fontsize=8)
            u = unit_of(GA_METRICS[k][2], info)
            ax.set_title(GA_METRICS[k][0] + ("" if f"({u})" in GA_METRICS[k][0] else f" [{u}]"),
                         fontsize=9)
        for ax in axes.ravel()[len(keys):]:
            ax.axis("off")
        fig.suptitle(f"{a.tag}: per-cell values of one replica (violin), its spatial median "
                     "(blue), replica range (dashed)  [paper Figs. 2/4]", fontsize=10)
        fig.tight_layout()
        fig.savefig(path.with_name(f"{a.tag}_ga25_violins.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        if info["kind"] == "precip":
            sets = [("all grid points", lambda e: e["hist"])]
            sets += [(n, (lambda n: lambda e: e["points"].get(n))(n)) for n in info["points"]]
            fig, axes = plt.subplots(len(sets), len(HIST_RANGES),
                                     figsize=(5 * len(HIST_RANGES), 3.2 * len(sets)), squeeze=False)
            for r, (name, get) in enumerate(sets):
                for c, (lo, hi, _) in enumerate(HIST_RANGES):
                    ax = axes[r, c]
                    first = get(res[models[0]][pick[models[0]]][2])
                    if not first:
                        ax.axis("off")
                        continue
                    h0, _, b = first[(lo, hi)]
                    ctr = 0.5 * (b[1:] + b[:-1])
                    ax.plot(ctr, h0, color="k", lw=1.6, label="reference")
                    for j, m in enumerate(models):
                        e = get(res[m][pick[m]][2])
                        if e:
                            ax.plot(ctr, e[(lo, hi)][1], color=f"C{j}", lw=1, label=m)
                    ax.set_yscale("log")
                    ax.set_xlim(lo, hi)
                    ax.set_title(f"{name}: {lo}-{hi} mm", fontsize=9)
                    ax.set_xlabel("precipitation [mm/day]")
                axes[r, 0].set_ylabel("count")
            axes[0, 0].legend(fontsize=7)
            fig.suptitle(f"{a.tag}: precipitation histograms (test period)  [paper Fig. 5]",
                         fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        lat, lon = info["lat"], info["lon"]
        multi = any(len(res[m]) > 1 for m in models)
        for what in ("mean", "std") if multi else ("mean",):
            for p0 in range(0, len(keys), 4):
                chunk = keys[p0:p0 + 4]
                fig, axes = plt.subplots(len(chunk), len(models),
                                         figsize=(3.6 * len(models) + 1.2, 3.3 * len(chunk)),
                                         squeeze=False, layout="constrained")
                for r, k in enumerate(chunk):
                    t = GA_METRICS[k][3]
                    stacks = [np.stack([x[0][k] for x in res[m]]) for m in models]
                    vals = [np.nanmean(s, 0) if what == "mean" else np.nanstd(s, 0) for s in stacks]
                    allv = np.concatenate([v[np.isfinite(v)] for v in vals])
                    if what == "mean":
                        dd = np.percentile(np.abs(allv - t), 98) if allv.size else 1
                        vmin, vmax, cmap = t - dd, t + dd, "RdBu_r"
                    else:
                        vmin, vmax, cmap = 0, (np.percentile(allv, 98) if allv.size else 1), "viridis"
                    im = None
                    for c, (m, v) in enumerate(zip(models, vals)):
                        ax = axes[r, c]
                        im = ax.pcolormesh(lon, lat, v, cmap=cmap, vmin=vmin, vmax=vmax,
                                           shading="auto")
                        ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat))))
                        ax.set_title(f"{m}: {GA_METRICS[k][0]} ({what})\nmedian "
                                     f"{np.nanmedian(v):.3g}", fontsize=8)
                        ax.tick_params(labelsize=6)
                    fig.colorbar(im, ax=list(axes[r]), shrink=0.85)
                fig.suptitle(f"{a.tag}: {what} over replicas  [paper Figs. 3/6]", fontsize=10)
                pdf.savefig(fig)
                plt.close(fig)
    print(f"[GA25] PDF written to {path}")


def write_cmb26_pdf(path, a, info, models, res, keys, df):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    nan_share = max(e[2]["nan_share"] for m in models for e in res[m])
    lines = [f"Metrics of {CMB26}", *run_header(info, models, res), "",
             f"{'key':<16s}{'scorecard name':<18s}{'unit':<11s}{'better':<8s}description"]
    for k in keys:
        n, d, u, hib, _ = CMB_METRICS[k]
        lines.append(f"{k:<16s}{n:<18s}{unit_of(u, info):<11s}{'higher' if hib else 'lower':<8s}{d}")
    lines += ["", "Computed as `ml-eval benchmark` (ml-evaluation, branch feature/ml-benchmark), "
              "which produced the paper's scorecards:",
              "clim_mean / sdii / rx1day / txx / iav are the area mean of |bias| (the paper's "
              "Table 3 calls them RMSE; spatial RMSE in brackets).",
              "RALSD from the time-mean radially averaged spectra of the whole grid with NaN set "
              "to 0 (as the code; the paper's text averages per day).",
              f"Share of cells that are NaN in the first run: {nan_share:.0%}"
              + (" -- masked cells enter the spectra as zeros, so RALSD compares the land-sea "
                 "edges as well." if nan_share > 0.01 else "."),
              "Each run is a single field (no ensemble mean); replicas: mean, min and max of the "
              "scalar. Overall rank: per-metric ranks of",
              "the replica means, averaged with equal weights (as the paper's Fig. 13). Not "
              "computed: the climate-change-signal error",
              "(needs future reference fields in a perfect-model setting).",
              "[CMB26] defines the temperature metrics for tasmax; for other temperature-like "
              "variables they are applied as they are."]
    # scorecard table
    agg = {}
    for m in models:
        for k in keys:
            v = df[(df.paper == "CMB26") & (df.model == m) & (df.metric == k)]["value"].values
            agg[(m, k)] = (np.nanmean(v), np.nanmin(v), np.nanmax(v))
    ranked = [k for k in CMB_RANKED if k in keys]
    ranks = pd.DataFrame(index=models, columns=ranked, dtype=float)
    for k in ranked:
        vals = pd.Series({m: agg[(m, k)][0] for m in models})
        ranks[k] = vals.rank(ascending=not CMB_METRICS[k][3], method="min")
    overall = ranks.mean(axis=1).rank(method="min")
    tab = [f"{'model':<18s}" + "".join(f"{CMB_METRICS[k][0]:>12s}" for k in ranked)
           + f"{'mean rank':>11s}{'overall':>9s}", "-" * (18 + 12 * len(ranked) + 20)]
    for m in sorted(models, key=lambda m: overall[m]):
        tab.append(f"{m:<18s}" + "".join(f"{agg[(m, k)][0]:12.4g}" for k in ranked)
                   + f"{ranks.loc[m].mean():11.2f}{int(overall[m]):9d}")
    tab += ["", "Replica range (min .. max):",
            f"{'model':<18s}" + "".join(f"{CMB_METRICS[k][0]:>20s}" for k in ranked)]
    for m in models:
        tab.append(f"{m:<18s}" + "".join(
            f"{f'{agg[(m, k)][1]:.3g} .. {agg[(m, k)][2]:.3g}':>20s}" for k in ranked))
    extra_keys = [k for k in keys if k not in ranked]
    if extra_keys:
        tab += ["", "Spatial RMSE variants (paper Table 3 wording):"]
        for m in models:
            tab.append(f"{m:<18s}" + "".join(f"{CMB_METRICS[k][0]:>18s} {agg[(m, k)][0]:<9.4g}"
                                             for k in extra_keys))
    with PdfPages(path) as pdf:
        text_page(pdf, f"CORDEX-ML-Bench metrics: {a.tag}", lines)
        text_page(pdf, f"Scorecard (replica means): {a.tag}", tab, size=7.5)
        # scorecard heatmap of ranks
        fig, ax = plt.subplots(figsize=(1.3 * len(ranked) + 3, 0.5 * len(models) + 2))
        order = sorted(models, key=lambda m: overall[m])
        im = ax.imshow(ranks.loc[order].values, cmap="viridis_r", aspect="auto",
                       vmin=1, vmax=max(len(models), 2))
        for i, m in enumerate(order):
            for j, k in enumerate(ranked):
                ax.text(j, i, f"{agg[(m, k)][0]:.3g}", ha="center", va="center", fontsize=8,
                        color="w" if ranks.loc[m, k] > len(models) / 2 else "k")
        ax.set_xticks(range(len(ranked)))
        ax.set_xticklabels([CMB_METRICS[k][0] for k in ranked])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{m} (#{int(overall[m])})" for m in order])
        fig.colorbar(im, ax=ax, label="rank (1 = best)")
        ax.set_title(f"{a.tag}: scorecard, values = replica means, colour = rank  [paper Figs. 11-13]",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(path.with_name(f"{a.tag}_cmb26_scorecard.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)
        # PSDs
        fig, ax = plt.subplots(figsize=(7, 4.5))
        p_ref = res[models[0]][0][2]["psd"][0]
        k = np.arange(1, p_ref.size)
        ax.loglog(k, p_ref[1:], "k", lw=2, label="reference")
        for j, m in enumerate(models):
            for r, e in enumerate(res[m]):
                ax.loglog(k, e[2]["psd"][1][1:], color=f"C{j}", lw=1, alpha=0.8,
                          label=m if r == 0 else None)
        ax.set_xlabel("radial wavenumber (1/domain)")
        ax.set_ylabel("time-mean power")
        ax.legend(fontsize=8)
        ax.set_title(f"{a.tag}: radially averaged power spectra (basis of RALSD)", fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(f"[CMB26] PDF written to {path}")


if __name__ == "__main__":
    main()
