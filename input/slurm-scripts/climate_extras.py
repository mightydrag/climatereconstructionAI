"""The parts of the 4a evaluation that are valid for a free-running climate model
(used by 4b_climate_evaluation.py): point / area statistics (Hamburg), Q-Q plots,
box plots of the bias over the grid cells, spatial structure (wet area, block
means), the CORDEX-ML-Bench distances LHD (histogram) and RALSD (spectrum), and a heatmap of the gap closed. Everything compares statistics of the
whole period; no day of the model is compared with the same day of the reference.
"""
import warnings

import numpy as np
import pandas as pd

SEASONS = {"ANN": tuple(range(1, 13)), "DJF": (12, 1, 2), "MAM": (3, 4, 5),
           "JJA": (6, 7, 8), "SON": (9, 10, 11)}
QQ_LEVELS = np.concatenate([np.arange(1, 99) / 100, 1 - np.geomspace(0.01, 0.0005, 12)])
STYLE = {"reference": dict(color="k"), "NN": dict(color="C0"),
         "coarse": dict(color="C1", ls="--")}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def point_cells(lat, lon, mask, plat, plon, radius_km):
    """Indices (among the valid cells) of all cells within radius_km of the point,
    or of the nearest valid cell (radius 0); empty if that is over 50 km away."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    dist = haversine_km(plat, plon, la.ravel()[mask], lo.ravel()[mask])
    if not dist.size:
        return np.array([], dtype=int), None
    near = int(np.argmin(dist))
    where = (float(la.ravel()[mask][near]), float(lo.ravel()[mask][near]))
    if dist[near] > 50:
        return np.array([], dtype=int), where
    if radius_km > 0:
        return np.where(dist <= max(radius_km, dist[near]))[0], where
    return np.array([near]), where


def block_matrix(shape, mask, size, min_valid=0.5):
    """(cells, blocks) matrix that averages the valid cells over size x size blocks
    (size None: the whole area); blocks with too few valid cells are left out."""
    from scipy.sparse import csr_matrix
    ny, nx = shape
    iy, ix = np.divmod(np.where(mask)[0], nx)
    ids = np.zeros(iy.size, int) if size is None else (iy // size) * (nx // size + 1) + ix // size
    _, inv, count = np.unique(ids, return_inverse=True, return_counts=True)
    ok = np.ones(count.size, bool) if size is None else count >= min_valid * size ** 2
    new = np.cumsum(ok) - 1
    use = ok[inv]
    return csr_matrix((1.0 / count[inv[use]], (np.where(use)[0], new[inv[use]])),
                      shape=(iy.size, int(ok.sum())))


def block_stats(x, dates, w):
    """Mean over the blocks of: std, P95, P99, mean annual maximum of block means."""
    if w.shape[1] == 0:
        return None
    b = np.asarray(w.T @ np.nan_to_num(x).T).T
    years = dates.year.values
    q = np.quantile(b, [0.95, 0.99], axis=0)
    rx = np.mean([b[years == y].max(0) for y in np.unique(years)], axis=0)
    return dict(std=b.std(0).mean(), p95=q[0].mean(), p99=q[1].mean(), rx1day=rx.mean())


def bounding_box(shape, mask):
    """Slices of the smallest rectangle with all valid cells."""
    m = mask.reshape(shape)
    iy, ix = np.where(m.any(1))[0], np.where(m.any(0))[0]
    return slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1)


def radial_bins(ny, nx, dy, dx):
    """(bin of every rfft2 coefficient, weight, wavenumber of the bins in 1/km).
    Bins have the width 1 / (longest side) up to the shorter Nyquist wavenumber;
    dy, dx: grid spacing in km. Bin 0 (the area mean) and larger k are left out."""
    ky, kx = np.fft.fftfreq(ny, dy)[:, None], np.fft.rfftfreq(nx, dx)[None, :]
    dk = 1 / max(ny * dy, nx * dx)
    b = np.rint(np.hypot(ky, kx) / dk).astype(int)
    n = int(np.floor(0.5 / max(dy, dx) / dk))
    w = np.full(b.shape, 2.0)            # rfft2 holds one half of the spectrum
    w[:, 0] = 1
    if nx % 2 == 0:
        w[:, -1] = 1
    w[(b < 1) | (b > n)] = 0
    return np.where(w > 0, b, 0), w, np.arange(1, n + 1) * dk


def radial_psd_sum(fields, bins, weight, n_bins):
    """Radially averaged power spectrum, summed over the days (T, ny, nx)."""
    power = np.zeros(bins.shape)
    for f in fields:
        power += np.abs(np.fft.rfft2(f)) ** 2
    total = np.bincount(bins.ravel(), (power * weight).ravel(), n_bins + 1)
    count = np.bincount(bins.ravel(), weight.ravel(), n_bins + 1)
    return (total[1:] / np.maximum(count[1:], 1)) / fields.shape[1] / fields.shape[2]


def ralsd(psd, ref):
    """Log spectral distance [dB] of two (period-mean) spectra."""
    ok = (psd > 0) & (ref > 0)
    return float(np.sqrt(np.mean((10 * np.log10(psd[ok] / ref[ok])) ** 2))) if ok.any() else np.nan


def lhd(counts, ref, min_count=10):
    """Logarithmic histogram distance [dB]: RMS difference of the log frequencies
    over the bins with more than min_count values in both histograms."""
    ok = (counts > min_count) & (ref > min_count)
    if not ok.any():
        return np.nan
    f, g = counts[ok] / counts.sum(), ref[ok] / ref.sum()
    return float(np.sqrt(np.mean((10 * np.log10(f / g)) ** 2)))


class Extras:
    """Collects the small per-dataset summaries while 4b holds the full field."""

    def __init__(self, a, lat, lon, mask, quantiles):
        self.a, self.lat, self.lon, self.mask = a, lat, lon, mask
        self.shape = (len(lat), len(lon))
        self.quantiles = quantiles
        self.data = {"reference": [], "NN": [], "coarse": []}
        n = int(mask.sum())
        k = min(n, a.doy_max_cells)
        self.sample = np.sort(np.random.default_rng(0).choice(n, k, replace=False))
        self.cells, self.where = np.array([], dtype=int), None
        if a.point_stats:
            self.cells, self.where = point_cells(lat, lon, mask, a.point_lat, a.point_lon,
                                                 a.point_radius_km)
            if not self.cells.size:
                print(f"WARNING: no valid grid cell near {a.point_name}: no point statistics")
        sizes = [int(s) for s in a.spatial_block_sizes.split(",") if s.strip()]
        self.blocks = {}
        if a.precip and n:
            for s in sizes:
                w = block_matrix(self.shape, mask, s)
                if w.shape[1]:
                    self.blocks[f"{s}x{s} cells"] = w
            self.blocks["whole area"] = block_matrix(self.shape, mask, None)
        # histogram bins (LHD) are fixed when the reference is added
        self.width = a.lhd_bin_width or (1.0 if a.precip else 0.5)
        self.origin = 0.0
        self.box = None
        if n and min(self.shape) > 1:
            sy, sx = bounding_box(self.shape, mask)
            la = np.asarray(lat, float)[sy]
            ny, nx = la.size, sx.stop - sx.start
            if min(ny, nx) >= 8:
                dy = 111.2 * abs(la[-1] - la[0]) / (ny - 1)
                lo = np.asarray(lon, float)[sx]
                dx = 111.2 * abs(lo[-1] - lo[0]) / (nx - 1) * np.cos(np.radians(la.mean()))
                self.box = (sy, sx)
                self.rad = radial_bins(ny, nx, dy, dx)
                self.valid_share = float(mask.reshape(self.shape)[sy, sx].mean())

    def add(self, source, x, dates, season_metrics, ref=None):
        """x (T, valid cells). ref: Extras.data entry of the reference (for KSS)."""
        a, d = self.a, {}
        months = dates.month.values
        d["qq"] = np.nanquantile(x[:, self.sample], QQ_LEVELS) if self.sample.size else None
        if self.cells.size:
            p = np.ascontiguousarray(x[:, self.cells])
            d["point"] = season_metrics(
                p, dates, list(dates.year), self.quantiles, a.precip, a.wet_threshold,
                ref=None if ref is None else ref["point_ref"])
            if ref is None:      # season_metrics drops the helper arrays only with ref
                d["point_ref"] = {s: dict(m) for s, m in d["point"].items()}
            d["point_qq"] = np.nanquantile(p, QQ_LEVELS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pm = [p[months == m] for m in range(1, 13)]
                d["month_mean"] = np.array([np.nanmean(v) if v.size else np.nan for v in pm])
                d["month_std"] = np.array([np.nanstd(v) if v.size else np.nan for v in pm])
                d["month_wet"] = np.array([np.mean(v[np.isfinite(v)] >= a.wet_threshold)
                                           if np.isfinite(v).any() else np.nan for v in pm])
        if self.blocks:
            ok = np.isfinite(x)
            d["wet_area"] = ((x >= a.wet_threshold) & ok).sum(1) / np.maximum(ok.sum(1), 1)
            d["blocks"] = {k: block_stats(x, dates, w) for k, w in self.blocks.items()}
        self._distribution(d, x, months)
        self.data[source].append(d)
        return d

    def _distribution(self, d, x, months):
        """Histogram counts and mean spectrum per season."""
        if not self.data["reference"]:
            self.origin = 0.0 if self.a.precip else self.width * np.floor(np.nanmin(x) / self.width)
        d["hist"], d["psd"] = {}, {}
        base = int(round(100 / self.width))      # room for values below the reference
        for s, mons in SEASONS.items():
            if s == "ANN":
                continue
            xs = x[np.isin(months, mons)]
            v = xs[np.isfinite(xs)]
            i = np.floor((v - self.origin) / self.width).astype(np.int64) + base
            d["hist"][s] = np.bincount(np.clip(i, 0, None), minlength=1).astype(float)
            if self.box and len(xs):
                bins, weight, k = self.rad
                psd = np.zeros(k.size)
                for j in range(0, len(xs), 200):
                    part = np.nan_to_num(xs[j:j + 200])
                    full = np.zeros((len(part), self.mask.size), dtype="float32")
                    full[:, self.mask] = part
                    full = full.reshape(-1, *self.shape)[:, self.box[0], self.box[1]]
                    psd += radial_psd_sum(full, bins, weight, k.size)
                d["psd"][s] = (psd, len(xs))
        n = max(h.size for h in d["hist"].values())
        d["hist"] = {s: np.pad(h, (0, n - h.size)) for s, h in d["hist"].items()}
        d["hist"]["ANN"] = sum(d["hist"].values())
        if d["psd"]:
            d["psd"]["ANN"] = (sum(p for p, _ in d["psd"].values()),
                               sum(m for _, m in d["psd"].values()))
            d["psd"] = {s: p / m for s, (p, m) in d["psd"].items()}

    def distances(self):
        """[(metric, season, [NN members], [coarse members])] of LHD and RALSD."""
        out, ref = [], self.data["reference"][0]

        def hist(d, s):
            h, r = d["hist"][s], ref["hist"][s]
            n = max(h.size, r.size)
            return lhd(np.pad(h, (0, n - h.size)), np.pad(r, (0, n - r.size)))
        for metric, f, key in (("lhd", hist, "hist"),
                               ("ralsd", lambda d, s: ralsd(d["psd"][s], ref["psd"][s]), "psd")):
            for s in SEASONS:
                if all(s in d[key] for r in self.data.values() for d in r):
                    out.append((metric, s, [f(d, s) for d in self.data["NN"]],
                                [f(d, s) for d in self.data["coarse"]]))
        return out

    # -------------------------------------------------------------- text
    def point_label(self):
        a, n = self.a, self.cells.size
        return (f"{a.point_name}, {n} cells within {a.point_radius_km:g} km" if a.point_radius_km > 0
                else f"{a.point_name}, grid cell {self.where[0]:.2f} N {self.where[1]:.2f} E")

    def point_table(self, gap):
        """Rows (metric, season, reference, NN, NN std, coarse, gap closed)."""
        ref = self.data["reference"][0]["point"]
        rows = []
        for metric in ("kss", *ref["ANN"]):
            for s in ref:
                if metric.startswith("_") or metric not in self.data["NN"][0]["point"][s]:
                    continue
                vals = {k: [float(np.nanmean(d["point"][s][metric])) for d in self.data[k]]
                        for k in ("NN", "coarse")}
                r = 0.0 if metric == "kss" else float(np.nanmean(ref[s][metric]))
                nn = float(np.mean(vals["NN"]))
                sd = float(np.std(vals["NN"])) if len(vals["NN"]) > 1 else np.nan
                c = float(np.mean(vals["coarse"])) if vals["coarse"] else np.nan
                rows.append(dict(metric=metric, season=s, reference=r, nn=nn, nn_std=sd, coarse=c,
                                 gap=gap(metric, nn, r, c, float(np.nanmean(ref["ANN"]["std"])))))
        return rows

    def text(self, gap):
        coarse = bool(self.data["coarse"])
        out = []
        head = f"{'reference':>12s}{'NN':>12s}{'(std)':>10s}" + (
            f"{'coarse':>12s}{'gap closed':>12s}" if coarse else "")
        if self.cells.size:
            out += ["", f"=== {self.point_label()} (mean over the cells) ===",
                    f"{'metric':<34s}{'season':>7s}{head}"]
            for r in self.point_table(gap):
                line = (f"{r['metric']:<34s}{r['season']:>7s}{r['reference']:12.4f}"
                        f"{r['nn']:12.4f}{r['nn_std']:10.4f}")
                out.append(line + (f"{r['coarse']:12.4f}{r['gap']:12.3f}" if coarse else ""))
        if self.blocks:
            out += ["", "=== Spatial structure ===",
                    f"Daily wet area (share of cells >= {self.a.wet_threshold:g}):",
                    f"{'':<41s}{head}"]
            for lab, f in (("mean", np.mean), ("std over the days", np.std),
                           ("P95", lambda v: np.quantile(v, 0.95)),
                           ("share of days with < 1 % wet", lambda v: np.mean(v < 0.01)),
                           ("share of days with > 90 % wet", lambda v: np.mean(v > 0.9))):
                out.append(self._row(lab, lambda d: f(d["wet_area"]), gap, coarse))
            out += ["Statistics of block means (file unit, mm/day). Rain that is too patchy "
                    "gives too small a std and P99 for large blocks:"]
            for k in self.blocks:
                for m in ("std", "p95", "p99", "rx1day"):
                    out.append(self._row(f"{k}: {m}", lambda d: d["blocks"][k][m], gap, coarse))
        return out

    def _row(self, label, f, gap, coarse):
        r = float(f(self.data["reference"][0]))
        nn = [float(f(d)) for d in self.data["NN"]]
        sd = np.std(nn) if len(nn) > 1 else np.nan
        line = f"{label:<41s}{r:12.4f}{np.mean(nn):12.4f}{sd:10.4f}"
        if coarse:
            c = float(np.mean([f(d) for d in self.data["coarse"]]))
            line += f"{c:12.4f}{gap('', float(np.mean(nn)), r, c, None):12.3f}"
        return line

    # ------------------------------------------------------------ figures
    def _lines(self, ax, x, key, sub=None, x_is_ref=False):
        for src, runs in self.data.items():
            if not runs or (x_is_ref and src == "reference"):
                continue
            arr = np.array([d[key] for d in runs])
            if len(arr) > 1:
                ax.fill_between(x, arr.min(0), arr.max(0), color=STYLE[src]["color"],
                                alpha=0.2, lw=0)
            ax.plot(x, arr.mean(0), lw=1.6, marker="o", ms=3, **STYLE[src],
                    label=src + (" (member mean, range)" if len(arr) > 1 else ""))

    def _qq(self, ax, key, unit):
        ref = self.data["reference"][0][key]
        self._lines(ax, ref, key, x_is_ref=True)
        for src, runs in self.data.items():
            if src == "reference" or not runs:
                continue
            arr = np.array([d[key] for d in runs])
            if len(arr) > 1:
                for row in arr:
                    ax.plot(ref, row, color=STYLE[src]["color"], lw=0.4, alpha=0.3)
        top = max(np.nanmax(d[key]) for r in self.data.values() for d in r)
        low = min(np.nanmin(d[key]) for r in self.data.values() for d in r)
        ax.plot([low, top], [low, top], "k-", lw=0.8)
        i = int(np.argmin(abs(QQ_LEVELS - 0.99)))
        ax.axvline(ref[i], color="0.6", lw=0.8, ls=":")
        ax.text(ref[i], low, " P99", fontsize=7, color="0.4", va="bottom")
        if self.a.precip:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(left=max(low, 1e-3))
            ax.set_ylim(bottom=max(low, 1e-3))
        ax.set_xlabel(f"reference quantiles {unit}")
        ax.set_ylabel(f"model quantiles {unit}")
        ax.legend(fontsize=7)

    def figures(self, save, unit, maps, table, metric_info):
        import matplotlib.pyplot as plt
        a = self.a
        unit = f"[{unit}]" if unit else ""
        jobs = [("climate_qq", self._fig_qq), ("climate_bias_boxes", self._fig_boxes)]
        if self.cells.size:
            jobs.insert(0, (f"point_{a.point_name.lower().replace(' ', '_')}", self._fig_point))
        if self.blocks:
            jobs.append(("climate_spatial", self._fig_spatial))
        jobs.append(("climate_lhd_ralsd", self._fig_distances))
        if self.data["coarse"]:
            jobs.append(("climate_gap_closed", self._fig_gap))
        for name, f in jobs:
            try:
                fig = f(plt, unit, maps, table, metric_info)
                fig.tight_layout()
                save(fig, name)
            except Exception as e:
                print(f"WARNING: figure {name} not written ({e})")

    def _fig_qq(self, plt, unit, *_):
        fig, ax = plt.subplots(figsize=(5.4, 5.2))
        self._qq(ax, "qq", unit)
        ax.set_title(f"{self.a.tag}: quantiles P1 to P99.95 of the daily values", fontsize=9)
        return fig

    def _fig_point(self, plt, unit, *_):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        m = np.arange(1, 13)
        self._lines(axes[0], m, "month_mean")
        axes[0].set_title("Monthly mean")
        axes[0].set_ylabel(f"{self.a.var} {unit}")
        if self.a.precip:
            self._lines(axes[1], m, "month_wet")
            axes[1].set_title(f"Share of wet days (>= {self.a.wet_threshold:g})")
        else:
            self._lines(axes[1], m, "month_std")
            axes[1].set_title("Standard deviation of the daily values")
        for ax in axes[:2]:
            ax.set_xticks(m)
            ax.set_xticklabels(list("JFMAMJJASOND"))
        axes[0].legend(fontsize=7)
        self._qq(axes[2], "point_qq", unit)
        axes[2].set_title("Quantiles of the daily values")
        fig.suptitle(f"{self.point_label()}: {self.a.tag}")
        return fig

    def _fig_boxes(self, plt, unit, maps, table, metric_info):
        """Relative bias (%) per cell where the unit allows it."""
        names = [k[len("nn_"):-len("_ANN")] for k in maps if k.startswith("nn_") and k.endswith("_ANN")]
        rel, dif = [], []
        for n in names:
            if f"ref_{n}_ANN" not in maps:
                continue
            btype = metric_info(n)[3]
            group = rel if (btype == "ratio" or (self.a.precip and metric_info(n)[2] == "var")) else (
                dif if metric_info(n)[2] == "-" else None)
            if group is not None:
                group.append(n)
        groups = [("Relative bias per grid cell [%]", rel, True),
                  ("Difference per grid cell (metrics without unit)", dif, False)]
        groups = [g for g in groups if g[1]]
        fig, axes = plt.subplots(1, len(groups), squeeze=False, figsize=(15, 5),
                                 gridspec_kw=dict(width_ratios=[len(g[1]) + 1 for g in groups]))
        srcs = [("nn", "C0", "NN")] + ([("coarse", "C1", "coarse")] if self.data["coarse"] else [])
        small = 0.2 * np.nanmedian(np.abs(maps["ref_mean_ANN"])) if self.a.precip else 1e-6
        for ax, (title, keys, relative) in zip(axes[0], groups):
            keep = []
            for n in keys:
                ref = np.asarray(maps[f"ref_{n}_ANN"], dtype="float64")
                if relative and np.nanmedian(np.abs(ref)) < small:
                    continue        # percent of nearly 0 mm, e.g. P02 or P50 of rain
                keep.append(n)
                for j, (s, col, _) in enumerate(srcs):
                    v = np.asarray(maps[f"{s}_{n}_ANN"], dtype="float64") - ref
                    if relative:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            v = 100 * v / np.where(np.abs(ref) > 1e-6, np.abs(ref), np.nan)
                    v = v[np.isfinite(v)]
                    ax.boxplot([v], positions=[len(keep) - 1 + (j - (len(srcs) - 1) / 2) * 0.36],
                               widths=0.3, whis=(5, 95), showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=col, alpha=0.5), medianprops=dict(color="k"))
            ax.axhline(0, color="k", lw=0.8, ls="--")
            ax.set_xticks(range(len(keep)))
            ax.set_xticklabels(keep, rotation=40, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
        for _, col, lab in srcs:
            axes[0][0].plot([], [], "s", color=col, alpha=0.5, label=lab)
        axes[0][0].legend(fontsize=8)
        fig.suptitle(f"{self.a.tag}: model minus reference, whole year "
                     "(box 25-75 %, whiskers 5-95 % of the cells)", fontsize=10)
        return fig

    def _fig_spatial(self, plt, unit, *_):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        q = np.linspace(0, 1, 101)
        for src, runs in self.data.items():
            if runs:
                v = np.mean([np.quantile(d["wet_area"], q) for d in runs], axis=0)
                axes[0].plot(100 * q, 100 * v, lw=1.8, label=src, **STYLE[src])
        axes[0].set_xlabel("share of days [%]")
        axes[0].set_ylabel("wet area smaller than [% of the cells]")
        axes[0].set_title("Daily wet area")
        axes[0].legend(fontsize=8)
        keys = list(self.blocks)
        for ax, (m, lab) in zip(axes[1:], (("std", "Standard deviation"), ("p99", "P99"))):
            for src in ("NN", "coarse"):
                if self.data[src]:
                    v = [np.mean([d["blocks"][k][m] for d in self.data[src]])
                         / self.data["reference"][0]["blocks"][k][m] for k in keys]
                    ax.plot(range(len(keys)), v, marker="o", label=src, **STYLE[src])
            ax.axhline(1, color="k", lw=0.8)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([k.replace(" cells", "") for k in keys], rotation=20)
            ax.set_title(f"{lab} of block means, model / reference")
        fig.suptitle(f"{self.a.tag}: spatial structure")
        return fig

    def _fig_distances(self, plt, unit, *_):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        value = {(m, s): (np.mean(nn), np.mean(c) if c else np.nan)
                 for m, s, nn, c in self.distances()}
        base = int(round(100 / self.width))
        for src, runs in self.data.items():
            if not runs:
                continue
            j = {"NN": 0, "coarse": 1}.get(src)

            def label(metric):
                return src if j is None else f"{src}: {metric.upper()} {value[metric, 'ANN'][j]:.2f} dB"
            n = max(d["hist"]["ANN"].size for d in runs)
            h = np.mean([np.pad(d["hist"]["ANN"], (0, n - d["hist"]["ANN"].size))
                         for d in runs], axis=0)
            i = np.where(h > 10)[0]
            x = self.origin + (i - base + 0.5) * self.width
            axes[0].plot(x, h[i] / h.sum(), lw=1.6, label=label("lhd"), **STYLE[src])
            if self.box:
                axes[1].plot(1 / self.rad[2], np.mean([d["psd"]["ANN"] for d in runs], axis=0),
                             lw=1.6, label=label("ralsd"), **STYLE[src])
        axes[0].set_yscale("log")
        axes[0].set_xlabel(f"daily value {unit}, bins of {self.width:g}")
        axes[0].set_ylabel("share of all values")
        axes[0].set_title("Histogram of all days and cells")
        axes[0].legend(fontsize=8)
        if self.box:
            axes[1].set_xscale("log")
            axes[1].set_yscale("log")
            axes[1].invert_xaxis()
            axes[1].set_xlabel("wavelength [km] (small scales on the right)")
            axes[1].set_ylabel("power")
            axes[1].set_title("Mean spatial spectrum of the daily fields")
            axes[1].legend(fontsize=8)
        else:
            axes[1].axis("off")
        fig.suptitle(f"{self.a.tag}: whole year")
        return fig

    def _fig_gap(self, plt, unit, maps, table, metric_info):
        df = pd.DataFrame(table)
        g = df.pivot(index="metric", columns="season", values="gap").reindex(
            index=list(dict.fromkeys(df.metric)), columns=["ANN", "DJF", "MAM", "JJA", "SON"])
        g = g.dropna(how="all")
        has_spread = "nn_std" in df.columns and df["nn_std"].notna().any()
        ncols = 2 if has_spread else 1
        fig, axes = plt.subplots(1, ncols, figsize=(7 + 4.5 * (ncols - 1), 1.5 + 0.32 * len(g)),
                                 squeeze=False,
                                 gridspec_kw=dict(width_ratios=[len(g.columns), 1.6] if ncols == 2 else [1]))
        ax = axes[0, 0]
        im = ax.imshow(g.values.astype(float), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(g.values.astype(float)):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if abs(v) > 0.7 else "k")
        ax.set_xticks(range(g.shape[1]))
        ax.set_xticklabels(g.columns)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g.index, fontsize=8)
        fig.colorbar(im, ax=ax, extend="min")
        ax.set_title("Gap closed, member mean (1 = same as the reference, 0 = no better\n"
                     "than the coarse input, < 0 = worse; blank = no gap)", fontsize=9)
        if has_spread:
            ax2 = axes[0, 1]
            metrics = list(g.index)
            spread = []
            for m in metrics:
                sub = df[df.metric == m]
                vals = sub["nn_std"].dropna().values
                spread.append(vals if len(vals) else np.array([np.nan]))
            parts = ax2.violinplot(spread, positions=range(len(metrics)), widths=0.6,
                                   showmeans=True, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor("C0")
                body.set_alpha(0.5)
                body.set_edgecolor("C0")
            parts["cmeans"].set_color("k")
            parts["cmeans"].set_linewidth(1.2)
            ax2.set_xticks(range(len(metrics)))
            ax2.set_xticklabels(metrics, rotation=40, ha="right", fontsize=7)
            ax2.axhline(0, color="k", lw=0.6, ls="--")
            ax2.set_ylabel("NN std over members")
            ax2.set_title("Member spread of the NN value\n(violin = distribution over seasons)",
                          fontsize=8)
        fig.suptitle(f"{self.a.tag}: gap closed vs the coarse input", fontsize=10)
        return fig

