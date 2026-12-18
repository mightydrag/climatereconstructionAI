#!/usr/bin/env python3
"""Metrics of the Spain intercomparison of Gonzalez-Abad & Gutierrez (2025)
for several runs (models x training replicas), as one PDF.

Gonzalez-Abad, J. and J. M. Gutierrez, 2025: Are Deep Learning Methods Suitable
for Downscaling Global Climate Projections? An Intercomparison for Temperature
and Precipitation over Spain. Artif. Intell. Earth Syst., 4(4),
doi:10.1175/AIES-D-24-0121.1 (preprint arXiv:2411.05850).

Their Table 4, computed per grid cell over the whole evaluation (test) period
of reanalysis-driven ("perfect predictor") runs:

  temperature (Tmin / Tmax; also used for other non-precipitation variables)
    P02 bias, mean bias, P98 bias                  [unit]     target 0
    TNn bias (Tmin) / TXx bias (Tmax): mean over the years of the annual
      minimum / maximum                            [unit]     target 0
    RMSE                                           [unit]     target 0
    Std. ratio: std(NN) / std(ref) of the daily values         target 1
  precipitation
    mean, P99, R01 (share of wet days, >= --wet-threshold), Rx1day (mean
      annual maximum), SDII (mean on wet days): relative bias
      100 * (NN - ref) / ref                       [%]        target 0
    RMSE                                           [unit]     target 0
    Interannual variability ratio: std(annual means NN) / std(annual means ref)
                                                               target 1
Choices where the paper's text does not fix them (stated in the PDF): bias =
NN - reference; percentiles over all days of the period (wet and dry);
std ratio of the daily values; interannual variability as the ratio of the
standard deviations of the annual means.

As in the paper, every run gives one value per grid cell; the figures show, per
model, the distribution over the cells (violin) of the replica with the median
spatial median, the spatial median of each replica (dots) and the min-max range
of the replicas' spatial medians (dashed); the maps show the mean and the std
over the replicas. The climate-change-signal part of the paper (GCM-driven
projections against the GCM's own signal) is not covered here.

RUNS
  --run LABEL=SPEC, repeated. SPEC is either an args file of a reconstruction
  run (4a_analysis_script.py config-file mode) or, if it starts with '--', a
  string of 4a manual-mode options ("--path-original ... --path-nn ... --var tp
  --year-min 2011 --year-max 2020"). Runs with the same LABEL are replicas of
  one model. --common "..." is appended to every run's 4a options (e.g.
  "--year-min 2011 --year-max 2020 --nn-suffix sample").

Example
  python 4c_intercomparison_metrics.py --out-dir /work/.../intercomparison \\
      --tag tp_ceu0125 --common "--year-min 2011 --year-max 2020" \\
      --run MSE=input/levante/eval-cnn-cerra-tp-ceu0125-daily-mse-paper-r1.txt \\
      --run MSE=input/levante/eval-cnn-cerra-tp-ceu0125-daily-mse-paper-r2.txt \\
      --run SQR=input/levante/eval-cnn-cerra-tp-ceu0125-daily-sqr-paper-r1.txt \\
      --run ASYM=input/levante/eval-cnn-cerra-tp-ceu0125-daily-asym-paper-r1.txt

Outputs (--out-dir): <tag>_intercomparison.pdf, <tag>_intercomparison.csv
(spatial median / p10 / p90 per run and metric), <tag>_intercomparison_maps.nc.
"""
import argparse
import importlib.util
import shlex
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = ("Gonzalez-Abad & Gutierrez (2025), Artif. Intell. Earth Syst. 4(4), "
         "doi:10.1175/AIES-D-24-0121.1, Table 4")

# key: (paper name, description, unit ('var', '%', '-'), target, variables)
METRICS = {
    "p02_bias": ("P02 bias", "bias of the 2nd percentile", "var", 0.0, "temp"),
    "mean_bias": ("Mean bias", "bias of the mean", "var", 0.0, "temp"),
    "p98_bias": ("P98 bias", "bias of the 98th percentile", "var", 0.0, "temp"),
    "tnn_bias": ("TNn", "bias of the annual minimum of daily Tmin", "var", 0.0, "tmin"),
    "txx_bias": ("TXx", "bias of the annual maximum of daily Tmax", "var", 0.0, "tmax"),
    "std_ratio": ("Std. ratio", "std(NN) / std(ref) of the daily values", "-", 1.0, "temp"),
    "mean_relbias": ("Mean bias", "relative bias of the mean", "%", 0.0, "precip"),
    "p99_relbias": ("P99 bias", "relative bias of the 99th percentile", "%", 0.0, "precip"),
    "r01_relbias": ("R01 bias", "relative bias of the share of wet days", "%", 0.0, "precip"),
    "rx1day_relbias": ("Rx1day bias", "relative bias of the mean annual maximum", "%", 0.0, "precip"),
    "sdii_relbias": ("SDII bias", "relative bias of the mean wet-day amount", "%", 0.0, "precip"),
    "rmse": ("RMSE", "root mean square error of the daily values", "var", 0.0, "all"),
    "iav_ratio": ("Interannual var.", "std of the annual means, NN / ref", "-", 1.0, "precip"),
}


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
                lat=lat, lon=lon, var=var, var_file=var_file, unit=unit, years=years)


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


def cell_metrics(nn, ref, dates, kind, wet_thr):
    """Per-cell metric maps (H, W) of one run."""
    T, H, W = ref.shape
    x = nn.reshape(T, -1)
    r = ref.reshape(T, -1)
    ok = np.isfinite(x) & np.isfinite(r)
    x = np.where(ok, x, np.nan).astype("float64")
    r = np.where(ok, r, np.nan).astype("float64")
    cells = ok.any(0)
    out = {}

    def full(v):
        a = np.full(H * W, np.nan)
        a[cells] = v
        return a.reshape(H, W)

    xs, rs = x[:, cells], r[:, cells]
    yrs = dates.year.values
    uy = np.unique(yrs)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        out["rmse"] = full(np.sqrt(np.nanmean((xs - rs) ** 2, axis=0)))
        mx, mr = np.nanmean(xs, 0), np.nanmean(rs, 0)
        if kind == "precip":
            rel = lambda a, b: 100 * (a - b) / np.where(np.abs(b) > 1e-12, b, np.nan)  # noqa: E731
            out["mean_relbias"] = full(rel(mx, mr))
            out["p99_relbias"] = full(rel(np.nanquantile(xs, 0.99, 0), np.nanquantile(rs, 0.99, 0)))
            n = np.isfinite(xs).sum(0)
            wx, wr = xs >= wet_thr, rs >= wet_thr
            out["r01_relbias"] = full(rel(wx.sum(0) / n, wr.sum(0) / n))
            sx = np.where(wx, xs, 0).sum(0) / np.where(wx.sum(0) > 0, wx.sum(0), np.nan)
            sr = np.where(wr, rs, 0).sum(0) / np.where(wr.sum(0) > 0, wr.sum(0), np.nan)
            out["sdii_relbias"] = full(rel(sx, sr))
            ax = np.nanmean([np.nanmax(xs[yrs == y], 0) for y in uy], 0)
            ar = np.nanmean([np.nanmax(rs[yrs == y], 0) for y in uy], 0)
            out["rx1day_relbias"] = full(rel(ax, ar))
            yx = np.stack([np.nanmean(xs[yrs == y], 0) for y in uy])
            yr = np.stack([np.nanmean(rs[yrs == y], 0) for y in uy])
            out["iav_ratio"] = full(np.nanstd(yx, 0) / np.nanstd(yr, 0)) if len(uy) > 1 \
                else full(np.full(xs.shape[1], np.nan))
        else:
            out["mean_bias"] = full(mx - mr)
            qx = np.nanquantile(xs, [0.02, 0.98], 0)
            qr = np.nanquantile(rs, [0.02, 0.98], 0)
            out["p02_bias"] = full(qx[0] - qr[0])
            out["p98_bias"] = full(qx[1] - qr[1])
            out["std_ratio"] = full(np.nanstd(xs, 0) / np.nanstd(rs, 0))
            if kind == "tmin":
                out["tnn_bias"] = full(np.nanmean([np.nanmin(xs[yrs == y], 0) for y in uy], 0)
                                       - np.nanmean([np.nanmin(rs[yrs == y], 0) for y in uy], 0))
            if kind == "tmax":
                out["txx_bias"] = full(np.nanmean([np.nanmax(xs[yrs == y], 0) for y in uy], 0)
                                       - np.nanmean([np.nanmax(rs[yrs == y], 0) for y in uy], 0))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=SPEC",
                   help="Run: LABEL=args-file or LABEL='--4a options'; same LABEL = replicas")
    p.add_argument("--common", default="", help="4a options appended to every run")
    p.add_argument("--kind", choices=("auto", "precip", "tmin", "tmax", "temp"), default="auto",
                   help="Metric set; auto from the variable name (tp/pr -> precip, *min* -> "
                        "tmin, *max* -> tmax, else temperature set without TNn/TXx)")
    p.add_argument("--wet-threshold", default="auto",
                   help="Wet day: value >= threshold; auto = 1 mm/day in the file unit")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="intercomparison")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    m4a = load_4a()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for spec in a.run:
        if "=" not in spec:
            raise SystemExit(f"--run '{spec}': expected LABEL=SPEC")
        label, s = spec.split("=", 1)
        runs.append((label.strip(), s.strip()))
    models = list(dict.fromkeys(lab for lab, _ in runs))

    results = {m: [] for m in models}       # model -> list of {metric: map}
    info = None
    for i, (label, spec) in enumerate(runs):
        print(f"=== run {i + 1}/{len(runs)}: {label} ({spec}) ===")
        d = load_run(m4a, run_argv(spec, a.common))
        kind = kind_of(m4a, d["var"], d["var_file"], a.kind)
        wet = m4a.resolve_wet_threshold(a.wet_threshold, d["var"], d["var_file"], d["unit"]) \
            if kind == "precip" else None
        if kind == "precip" and wet is None:
            wet = 1.0
        if info is None:
            info = dict(var=d["var"], unit=d["unit"], lat=d["lat"], lon=d["lon"], kind=kind,
                        wet=wet, years=(d["years"][0], d["years"][-1]))
        results[label].append(cell_metrics(d["nn"], d["ref"], d["dates"], kind, wet))
        del d

    kind = info["kind"]
    keys = [k for k, v in METRICS.items() if applies(v[4], kind)]
    keys = [k for k in keys if k in results[models[0]][0]]

    # ---- spatial summaries ------------------------------------------------
    rows = []
    for m in models:
        for r, res in enumerate(results[m]):
            for k in keys:
                v = res[k][np.isfinite(res[k])]
                rows.append(dict(model=m, replica=r + 1, metric=k, paper_name=METRICS[k][0],
                                 median=np.median(v) if v.size else np.nan,
                                 mean=v.mean() if v.size else np.nan,
                                 p10=np.percentile(v, 10) if v.size else np.nan,
                                 p90=np.percentile(v, 90) if v.size else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{a.tag}_intercomparison.csv", index=False)

    # ---- maps file ----------------------------------------------------------
    try:
        import xarray as xr
        ds = {}
        for m in models:
            for k in keys:
                stack = np.stack([res[k] for res in results[m]])
                ds[f"{m}_{k}_mean"] = (("lat", "lon"), np.nanmean(stack, 0))
                ds[f"{m}_{k}_std"] = (("lat", "lon"), np.nanstd(stack, 0))
        xr.Dataset(ds, coords={"lat": info["lat"], "lon": info["lon"]}).to_netcdf(
            out_dir / f"{a.tag}_intercomparison_maps.nc")
    except Exception as e:
        print(f"WARNING: maps file not written ({e})")

    write_pdf(out_dir / f"{a.tag}_intercomparison.pdf", a, info, models, results, keys, df)


def unit_of(k, info):
    u = METRICS[k][2]
    return info["unit"] or "file unit" if u == "var" else u


def write_pdf(path, a, info, models, results, keys, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def text_page(pdf, title, lines, size=8):
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.96, title, fontsize=12, weight="bold", va="top")
        fig.text(0.04, 0.91, "\n".join(lines), family="monospace", fontsize=size, va="top")
        pdf.savefig(fig)
        plt.close(fig)

    n_rep = {m: len(results[m]) for m in models}
    lines = [f"Metrics of {PAPER}",
             f"Variable: {info['var']} ({info['kind']})   period {info['years'][0]}-{info['years'][1]}"
             f"   unit: {info['unit'] or 'file unit'}"
             + (f"   wet day: >= {info['wet']:g}" if info["wet"] is not None else ""),
             "Runs: " + ", ".join(f"{m} ({n_rep[m]} replica{'s' if n_rep[m] > 1 else ''})"
                                  for m in models), "",
             f"{'key':<16s}{'paper name':<18s}{'unit':<11s}{'target':>7s}  description"]
    for k in keys:
        n, d, _, t, _ = METRICS[k]
        lines.append(f"{k:<16s}{n:<18s}{unit_of(k, info):<11s}{t:7g}  {d}")
    lines += ["", "Per grid cell over the whole period; bias = NN - reference; relative bias = "
              "100 (NN - ref) / ref.",
              "Not fixed by the paper's text, chosen here: percentiles over all days (wet and "
              "dry); std ratio of the daily values;",
              "interannual variability = ratio of the standard deviations of the annual means.",
              "Figures: violin = cells of the replica with the median spatial median; dots = "
              "spatial median of each replica;",
              "dashed = min-max of the replicas' spatial medians; grey line = target. Maps: mean "
              "and std over replicas.",
              "RMSE is a day-by-day score: meaningful only for reanalysis-driven runs (paired "
              "days), not for free GCM runs.",
              "Not covered: the paper's climate-change-signal comparison of GCM-driven projections."]
    hdr = f"{'metric':<16s}{'model':<16s}{'median':>10s}{'rep. min':>10s}{'rep. max':>10s}" \
          f"{'p10':>10s}{'p90':>10s}"
    tab = [hdr, "-" * len(hdr)]
    for k in keys:
        for m in models:
            s = df[(df.metric == k) & (df.model == m)]
            med_rep = s["median"].values
            i_med = int(np.argsort(med_rep)[len(med_rep) // 2])
            tab.append(f"{k:<16s}{m:<16s}{np.median(med_rep):10.4g}{med_rep.min():10.4g}"
                       f"{med_rep.max():10.4g}{s.p10.values[i_med]:10.4g}{s.p90.values[i_med]:10.4g}")
        tab.append("")
    tab.append("median = median over replicas of the spatial median; rep. min/max = range of the "
               "replicas' spatial medians;")
    tab.append("p10/p90 = 10th/90th percentile over the cells of the median replica.")

    with PdfPages(path) as pdf:
        text_page(pdf, f"Intercomparison metrics: {a.tag}", lines)
        for p0 in range(0, len(tab), 60):
            text_page(pdf, f"Spatial summaries: {a.tag}" + (" (cont.)" if p0 else ""),
                      tab[p0:p0 + 60], size=7.5)

        # violins (paper's evaluation figure)
        ncol = min(3, len(keys))
        nrow = int(np.ceil(len(keys) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow), squeeze=False)
        for ax, k in zip(axes.ravel(), keys):
            for j, m in enumerate(models):
                meds = np.array([np.nanmedian(r[k]) for r in results[m]])
                i_med = int(np.argsort(meds)[len(meds) // 2])
                v = results[m][i_med][k]
                v = v[np.isfinite(v)]
                if v.size > 1:
                    parts = ax.violinplot(v, positions=[j], widths=0.8, showextrema=False)
                    for b in parts["bodies"]:
                        b.set_facecolor(f"C{j}")
                        b.set_alpha(0.45)
                ax.plot([j] * len(meds), meds, "k.", ms=5)
                if len(meds) > 1:
                    for y in (meds.min(), meds.max()):
                        ax.plot([j - 0.35, j + 0.35], [y, y], "k--", lw=0.8)
            ax.axhline(METRICS[k][3], color="0.5", lw=1)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=20, fontsize=8)
            ax.set_title(f"{METRICS[k][0]} [{unit_of(k, info)}]", fontsize=9)
        for ax in axes.ravel()[len(keys):]:
            ax.axis("off")
        fig.suptitle(f"{a.tag}: per-cell values (violin), replica spatial medians (dots, "
                     "dashed = range)", fontsize=10)
        fig.tight_layout()
        fig.savefig(path.with_name(f"{a.tag}_intercomparison_violins.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # maps: mean (and std) over replicas
        lat, lon = info["lat"], info["lon"]
        multi = any(n > 1 for n in n_rep.values())
        for what in ("mean", "std") if multi else ("mean",):
            for p0 in range(0, len(keys), 4):
                chunk = keys[p0:p0 + 4]
                fig, axes = plt.subplots(len(chunk), len(models),
                                         figsize=(3.6 * len(models) + 1.2, 3.3 * len(chunk)),
                                         squeeze=False, layout="constrained")
                for r, k in enumerate(chunk):
                    t = METRICS[k][3]
                    stacks = [np.stack([res[k] for res in results[m]]) for m in models]
                    vals = [np.nanmean(s, 0) if what == "mean" else np.nanstd(s, 0) for s in stacks]
                    allv = np.concatenate([v[np.isfinite(v)] for v in vals])
                    if what == "mean":
                        d = np.percentile(np.abs(allv - t), 98) if allv.size else 1
                        vmin, vmax, cmap = t - d, t + d, "RdBu_r"
                    else:
                        vmin, vmax, cmap = 0, (np.percentile(allv, 98) if allv.size else 1), "viridis"
                    for c, (m, v) in enumerate(zip(models, vals)):
                        ax = axes[r, c]
                        im = ax.pcolormesh(lon, lat, v, cmap=cmap, vmin=vmin, vmax=vmax,
                                           shading="auto")
                        ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat))))
                        ax.set_title(f"{m}: {METRICS[k][0]} ({what})\nmedian "
                                     f"{np.nanmedian(v):.3g}", fontsize=8)
                        ax.tick_params(labelsize=6)
                    fig.colorbar(im, ax=list(axes[r]), shrink=0.85)
                fig.suptitle(f"{a.tag}: {what} over replicas", fontsize=10)
                pdf.savefig(fig)
                plt.close(fig)
    print(f"Intercomparison PDF written to {path}")


if __name__ == "__main__":
    main()
