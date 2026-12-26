#!/usr/bin/env python3
"""Which width of the spatially correlated noise (--hurdle-sigma-px) fits?

A hurdle-gamma run predicts a rain distribution per grid cell. The `sample` file
is ONE draw from it, made with two noise fields (occurrence, amount) smoothed
with a Gaussian of --hurdle-sigma-px cells. This script draws again from the
saved distributions (<name>_hurdle_params.nc) with several widths, 0 = every
cell on its own, and compares the fields with the reference. No GPU and no new
inference. The distribution of every single cell is the same for all widths;
only the link between neighbouring cells changes.

Use it on runs whose days belong to the reference days (ERA5-driven, not
MPI-GE), and choose the width on the VALIDATION years.

  python 4d_noise_width.py input/levante/eval-cnn-cerra-tp-....txt \\
      --years 2015-2019 --out-dir evaluations/noise_width

Measures (all over the cells valid in both fields):
  RALSD       log spectral distance of the time-mean spectra [dB], as in 4c
  block sd, P99, Rx1day
              bias [%] of the standard deviation, the 99th percentile and the mean
              annual maximum of the means over b x b cells. 1 x 1 must be the
              same for all widths up to chance (check). Too small for large
              blocks: neighbouring cells do not get wet together.
  wet area sd bias [%] of the day-to-day standard deviation of the wet share
  block CRPS  error of the whole set of draws for the block means, day by day
              (fair ensemble CRPS, file unit). A proper score: it is best for the
              true joint distribution and punishes too wide AND too narrow noise.
All but the CRPS are means over the draws. The file "expected value" (or the
--nn-suffix chosen) is listed for comparison, its CRPS is the absolute error.

Noise: same kernel as utils/sampling.py, but drawn on a padded area and scaled
with the exact standard deviation, so the cell distributions are exact up to the
edge. utils/sampling.py pads with zeros, its noise is too weak within about
2 widths of the box edge (no effect for gerbox in the middle of ger32).

Outputs (--out-dir): <tag>_noise_width.csv / .txt / .png, and
<tag>_noise_width_example.png with one day (--example-day, default the day with
the largest variation between the cells among the days with 40-60 % wet area).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def load_4c():
    spec = importlib.util.spec_from_file_location(
        "inter4c", HERE / "4c_intercomparison_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def noise(shape, sigma, gen):
    """Unit-variance Gaussian fields (T, 1, H, W); correlation as
    utils.sampling.correlated_noise(sigma), without its edge effect."""
    import torch
    import torch.nn.functional as F
    t, h, w = shape
    if sigma <= 0:
        return torch.randn((t, 1, h, w), generator=gen)
    ks = int(4 * sigma) | 1
    x = torch.arange(ks, dtype=torch.float32) - ks // 2
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / torch.sqrt((g ** 2).sum())          # white noise in -> variance 1 out
    z = torch.randn((t, 1, h + ks - 1, w + ks - 1), generator=gen)
    z = F.conv2d(z, g.view(1, 1, 1, -1))
    return F.conv2d(z, g.view(1, 1, -1, 1))


def draw(par, sigma, gen, chunk=128):
    """One draw (T, H, W) from the parameters (p, k, mu) with the function used
    by the evaluation (utils.sampling.sample_hurdle)."""
    import torch
    from climatereconstructionai.utils.sampling import sample_hurdle
    p, k, mu = par
    out = np.empty(p.shape, dtype=np.float32)
    for i in range(0, p.shape[0], chunk):
        q = [torch.from_numpy(a[i:i + chunk]).unsqueeze(1) for a in (p, k, mu)]
        shape = p[i:i + chunk].shape
        out[i:i + chunk] = sample_hurdle(
            torch.logit(q[0].double(), eps=1e-9).float(), q[1], q[2],
            z_occ=noise(shape, sigma, gen), z_amt=noise(shape, sigma, gen))[:, 0].numpy()
    return out


def load_params(m4a, d, suffix):
    """(p, k, mu) on the grid and the days of the reference, and the attributes."""
    import xarray as xr
    parts, attrs = [], None
    for y in d["years"]:
        f = m4a.hurdle_params_file(d["files"][y][0], suffix)
        if f is None or not f.exists():
            raise SystemExit(f"parameter file not found: {f}\n(written by the evaluation of a "
                             "hurdle run, next to the output file)")
        with xr.open_dataset(f) as ds:
            la, lo = m4a.detect_spatial_names(ds)
            a = np.stack([ds[v].transpose("time", la, lo).values.astype("float32")
                          for v in ("p_wet", "gamma_shape", "wet_mean")])
            if a.shape[2:] != d["ref"].shape[1:] or not np.allclose(ds[la], d["lat"], atol=1e-3) \
                    or not np.allclose(ds[lo], d["lon"], atol=1e-3):
                raise SystemExit(f"{f}: grid differs from the reference")
            # same rule as the output file in 4a: equal length -> same days
            days = d["dates"][d["dates"].year == y]
            if a.shape[1] != len(days):
                t = pd.DatetimeIndex([pd.Timestamp(str(x)[:10]) for x in ds["time"].values])
                idx = t.get_indexer(days)
                if (idx < 0).any():
                    raise SystemExit(f"{f}: {int((idx < 0).sum())} days of the output are missing")
                a = a[:, idx]
            now = (ds.attrs.get("hurdle_threshold"), ds.attrs.get("hurdle_shift"))
            if attrs is not None and now != attrs:
                raise SystemExit(f"{f}: hurdle threshold / shift differ between the years")
            attrs = now
        parts.append(a)
    return np.concatenate(parts, axis=1), attrs


def psd(m4c, x):
    """Time-mean radial spectrum; equal to m4c.mean_psd, which averages each day
    radially, but the radial average is done once, on the mean power."""
    T, H, W = x.shape
    acc = np.zeros((H, W))
    for i in range(0, T, 256):
        acc += (np.abs(np.fft.fft2(x[i:i + 256].astype("float64"))) ** 2).sum(0)
    n = max(H, W) // 2 + max(H, W) % 2
    return m4c.radial_average(np.fft.fftshift(acc / (T * H * W)))[:n]


def crps_fair(draws, y):
    """Mean fair CRPS of an ensemble (M, N) for y (N,); M = 1: absolute error."""
    m = draws.shape[0]
    e = np.abs(draws - y).mean(0)
    if m == 1:
        return float(e.mean())
    s = np.sort(draws, axis=0)
    w = 2 * np.arange(1, m + 1) - m - 1
    return float((e - (w[:, None] * s).sum(0) / (m * (m - 1))).mean())


def evaluate(m4a, m4c, make, n_draws, ref, valid, years, sizes, wet_thr, min_frac=0.5):
    """Rows {(measure, block): value} of the fields make(0..n_draws-1)."""
    def blocks(x, b):
        return m4a.block_means(x, valid, b, min_frac)

    def stats(v):
        v = v.astype("float64")
        fin = np.isfinite(v)
        use = fin.any(0)
        rx = np.mean([np.nanmax(np.where(fin, v, -np.inf)[years == y][:, use], axis=0)
                      for y in np.unique(years)], axis=0)
        rx = rx[np.isfinite(rx)]
        return np.std(v[fin]), np.quantile(v[fin], 0.99), rx.mean()

    def wet_sd(x):
        return np.std((valid & (x >= wet_thr)).sum((1, 2)) / valid.sum((1, 2)))

    if "ref" not in evaluate.__dict__ or evaluate.ref[0] is not ref:
        rb = {b: blocks(ref, b) for b in sizes}
        rb = {b: v for b, v in rb.items() if np.isfinite(v).any()}
        evaluate.ref = (ref, rb, {b: stats(v) for b, v in rb.items()},
                        psd(m4c, np.where(valid, ref, 0)), wet_sd(ref))
    _, rb, rs, rp, rw = evaluate.ref

    acc, ens, spectra = {}, {b: [] for b in rb if b > 1}, []
    for i in range(n_draws):
        x = np.where(valid, make(i), 0.0)
        spectra.append(psd(m4c, x))
        row = {("ralsd", 0): m4c.ralsd(rp, spectra[-1]),
               ("wet_area_sd", 0): 100 * (wet_sd(x) / rw - 1)}
        for b in rb:
            v = blocks(x, b)
            for name, a, r in zip(("sd", "p99", "rx1day"), stats(v), rs[b]):
                row[(name, b)] = 100 * (a / r - 1) if r > 0 else np.nan
            if b > 1:
                ens[b].append(v[np.isfinite(rb[b])])
        for k, v in row.items():
            acc.setdefault(k, []).append(v)
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    for b, v in ens.items():
        out[("crps", b)] = crps_fair(np.stack(v).astype("float64"),
                                     rb[b][np.isfinite(rb[b])].astype("float64"))
    return out, np.mean(spectra, 0), rp


NAMES = {"ralsd": "RALSD [dB]", "wet_area_sd": "wet area sd bias [%]", "sd": "block sd bias [%]",
         "p99": "block P99 bias [%]", "rx1day": "block Rx1day bias [%]", "crps": "block CRPS"}


def label(s):
    return "independent" if s == 0 else f"{s:g} cells"


def colours(widths):
    """0 in orange (a different kind of draw), the widths light to dark blue."""
    ramp = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
    pos = [w for w in widths if w > 0]
    pick = np.linspace(0, len(ramp) - 1, max(len(pos), 1)).round().astype(int)
    c = {w: ramp[i] for w, i in zip(pos, pick)}
    c[0] = "#eb6834"
    return c


RC = {"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9,
      "ytick.labelsize": 9, "figure.titlesize": 12, "legend.fontsize": 9,
      "legend.title_fontsize": 9}


def figure(path, res, spectra, ref_psd, widths, sizes, n_max, km):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context(RC):
        col = colours(widths)
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
        k = np.arange(1, len(ref_psd))
        for w in widths:
            ax[0].plot(n_max * km / k, 10 * np.log10(spectra[w][1:] / ref_psd[1:]),
                       color=col[w], lw=2, label=label(w))
        ax[0].set_xscale("log")
        ax[0].set(xlabel="wavelength [km]", ylabel="power, draw / reference [dB]",
                  title="Spectrum (above 0: too rough)")
        b = [s for s in sizes if ("sd", s) in res[widths[0]]]
        for w in widths:
            ax[1].plot(range(len(b)), [res[w][("sd", s)] for s in b], "o-", ms=7, color=col[w], lw=2)
        ax[1].set_xticks(range(len(b)), [f"{s}" for s in b])
        ax[1].set(xlabel="block edge [cells]", ylabel="bias of the standard deviation [%]",
                  title="Variability of block means")
        bc = [s for s in sizes if ("crps", s) in res[widths[0]]]
        for i, s in enumerate(bc):
            y = np.array([res[w][("crps", s)] for w in widths])
            ax[2].plot(range(len(widths)), 100 * (y / y.min() - 1), "o-", ms=7, lw=2,
                       color=plt.cm.Greys(0.4 + 0.55 * i / max(len(bc) - 1, 1)), label=f"{s} cells")
        ax[2].set_xticks(range(len(widths)), ["0" if w == 0 else f"{w:g}" for w in widths])
        ax[2].set(xlabel="noise width [cells], 0 = independent",
                  ylabel="CRPS above the best width [%]", title="Daily block means (lower is better)")
        ax[2].legend(frameon=False, title="block edge")
        for a in ax:
            a.axhline(0, color="#52514e", lw=1)
            a.grid(color="#e1e0d9", lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
        fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", frameon=False,
                   ncols=len(widths), title="noise width (left and middle)")
        fig.savefig(path, dpi=150)
        plt.close(fig)


def example(path, ref, valid, mean, fields, widths, lat, lon, day, unit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    panels = [("reference", ref)] + ([("expected value", mean)] if mean is not None else []) \
        + [("draw, " + label(w), fields[w]) for w in widths]
    nc = min(4, len(panels))
    nr = -(-len(panels) // nc)
    fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 4 * nr), squeeze=False,
                           constrained_layout=True)
    norm = PowerNorm(0.5, 0, max(float(np.quantile(ref[valid], 0.995)), 1e-6))
    for a, (t, f) in zip(ax.flat, panels):
        im = a.pcolormesh(lon, lat, np.where(valid, f, np.nan), cmap="Blues", norm=norm)
        a.set_title(t, fontsize=10)
        a.set_aspect(1 / np.cos(np.deg2rad(float(np.mean(lat)))))
    for a in ax.flat[len(panels):]:
        a.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.7, label=unit or "file unit", extend="max")
    fig.suptitle(f"{day:%Y-%m-%d}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="eval config of the run (input/levante/eval-cnn-cerra-...txt), or "
                                  "a string of 4a manual-mode options starting with '--'")
    p.add_argument("--years", required=True, help="e.g. 2015-2019 (the validation years)")
    p.add_argument("--widths", default="0,3,6,9,12", help="noise widths in cells; 0 = independent")
    p.add_argument("--draws", type=int, default=10, help="draws per width")
    p.add_argument("--blocks", default="1,5,10,20,40", help="block edges in cells")
    p.add_argument("--common", default="", help="further options of 4a_analysis_script.py")
    p.add_argument("--params-suffix", default="hurdle_params")
    p.add_argument("--hurdle-shift", choices=("auto", "0", "1"), default="auto",
                   help="auto = attribute of the parameter files")
    p.add_argument("--example-day", default=None, help="YYYY-MM-DD")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default=None, help="default: name of the config")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    import torch
    from climatereconstructionai import config as cfg
    m4c = load_4c()
    m4a = m4c.load_4a()
    y0, _, y1 = a.years.partition("-")
    y0, y1 = int(y0), int(y1 or y0)
    widths = sorted({float(w) for w in a.widths.split(",")})
    if widths[0] < 0 or a.draws < 2:
        raise SystemExit("--widths must be >= 0 and --draws >= 2")
    sizes = m4a.parse_int_list(a.blocks)
    hint = (f"asked for {y0}-{y1}, but the config lists %s (--test-names). Use the eval config "
            "with which these years were evaluated.")
    try:
        d = m4c.load_run(m4a, m4c.run_argv(a.config,
                                           f"{a.common} --year-min {y0} --year-max {y1}"))
    except ValueError as e:
        if "No reference files" in str(e):
            raise SystemExit(hint % "none of them")
        raise
    if d["years"] != list(range(y0, y1 + 1)):
        raise SystemExit(hint % f"only {d['years']}")
    par, (thr, shift) = load_params(m4a, d, a.params_suffix)
    if a.hurdle_shift != "auto":
        shift = int(a.hurdle_shift)
    elif shift is None:
        raise SystemExit("the parameter files do not say if --hurdle-shift was used; "
                         "pass --hurdle-shift 0 or 1")
    cfg.hurdle_threshold, cfg.hurdle_shift = float(0.1 if thr is None else thr), bool(int(shift))
    cfg.hurdle_sampler = "wh"

    ok = np.isfinite(d["ref"]) & np.isfinite(par).all(0) & np.isfinite(d["nn"])
    if not ok.any():
        raise SystemExit("no cell with reference and parameters")
    r, c = np.flatnonzero(ok.any((0, 2))), np.flatnonzero(ok.any((0, 1)))
    box = (slice(None), slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1))
    keep = ok.any((1, 2))
    valid = ok[box][keep]
    ref = np.where(valid, d["ref"][box][keep], 0).astype("float32")
    nn = np.where(valid, d["nn"][box][keep], 0).astype("float32")
    par = np.stack([np.where(valid, q[box][keep], fill).astype("float32")
                    for q, fill in zip(par, (0.0, 1.0, 1.0))])
    dates, lat, lon = d["dates"][keep], d["lat"][box[1]], d["lon"][box[2]]
    unit, years = d["unit"], dates.year.values
    wet = m4a.resolve_wet_threshold("auto", "tp", "tp", unit) or 1.0
    print(f"{len(dates)} days, {int(valid.any(0).sum())} cells, threshold "
          f"{cfg.hurdle_threshold:g}, shift {cfg.hurdle_shift}, {a.draws} draws per width")

    share = (valid & (ref >= wet)).sum((1, 2)) / valid.sum((1, 2))
    if a.example_day:
        i_ex = dates.get_indexer([pd.Timestamp(a.example_day)])[0]
        if i_ex < 0:
            raise SystemExit(f"--example-day {a.example_day} is not in the data")
    else:
        sd = ref.std((1, 2))
        mid = (share > 0.4) & (share < 0.6)
        i_ex = int(np.argmax(np.where(mid, sd, -1) if mid.any() else sd))

    res, spectra, ex = {}, {}, {}
    for n, w in enumerate(widths):
        gen = torch.Generator().manual_seed(a.seed * 1000 + n)

        def make(i):
            x = draw(par, w, gen)
            if i == 0:
                ex[w] = x[i_ex]
            return x
        res[w], spectra[w], ref_psd = evaluate(m4a, m4c, make, a.draws, ref, valid, years,
                                               sizes, wet)
        print(f"  width {label(w)}: done", flush=True)
    is_mean = d["args"].nn_suffix == "output"
    nn_name = "expected value" if is_mean else d["args"].nn_suffix
    res[nn_name] = evaluate(m4a, m4c, lambda i: nn, 1, ref, valid, years, sizes, wet)[0]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or (Path(a.config).stem if not a.config.lstrip().startswith("--") else "run")
    order = {k: i for i, k in enumerate(NAMES)}
    keys = sorted(res[widths[0]], key=lambda k: (order[k[0]], k[1]))
    cols = widths + [nn_name]
    head = f"{'':<32s}" + "".join(f"{c if isinstance(c, str) else label(c):>16s}" for c in cols) \
        + "   best width"
    lines = [f"{tag}: {y0}-{y1}, {a.draws} draws per width, CRPS in {unit or 'file unit'}", head]
    rows = []
    for k in keys:
        v = np.array([res[w][k] for w in widths])
        # the marginals do not depend on the width: 1 x 1 is only a check
        chosen = k[1] != 1 and np.isfinite(v).any()
        best = widths[int(np.nanargmin(np.abs(v)))] if chosen else None
        name = NAMES[k[0]] + (f" {k[1]}x{k[1]}" if k[1] else "")
        prec = 4 if k[0] == "crps" else 1 if k[0] != "ralsd" else 2
        lines.append(f"{name:<32s}" + "".join(f"{res[c][k]:>16.{prec}f}" for c in cols)
                     + ("   " + label(best) if chosen else "   (check)"))
        rows += [dict(measure=k[0], block=k[1], field=c, value=res[c][k]) for c in cols]
    lines.append("Differences of about 1 % between two widths can be chance: compare with another "
                 "--seed\nor more --draws before preferring one.")
    text = "\n".join(lines)
    print("\n" + text)
    (out / f"{tag}_noise_width.txt").write_text(text + "\n")
    pd.DataFrame(rows).to_csv(out / f"{tag}_noise_width.csv", index=False)
    km = float(np.abs(np.diff(lat)).mean()) * 111.2
    figure(out / f"{tag}_noise_width.png", res, spectra, ref_psd, widths, sizes,
           max(ref.shape[1:]), km)
    import matplotlib
    with matplotlib.rc_context(RC):
        example(out / f"{tag}_noise_width_example.png", ref[i_ex], valid[i_ex],
                nn[i_ex] if is_mean else None, ex, widths, lat, lon, dates[i_ex], unit)
    print(f"\nwritten to {out}/{tag}_noise_width*")


if __name__ == "__main__":
    main()
