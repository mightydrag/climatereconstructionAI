import argparse
import json
import warnings

import numpy as np

DEFAULT_PRECIP_NAMES = ("tp", "precip", "pr", "prate")
DEFAULT_N_QUANTILES = 101
_EPS = 1e-12

QDM_REFERENCE = (
    "Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015). Bias correction of "
    "GCM precipitation by quantile mapping: How well do methods preserve changes "
    "in quantiles and extremes? Journal of Climate, 28(17), 6938-6959. "
    "https://doi.org/10.1175/JCLI-D-14-00754.1"
)


def _str_list(arg):
    return arg.split(",")


def _to_array_time(x, time):
    if hasattr(x, "values") and hasattr(x, "dims") and "time" in getattr(x, "dims", ()):
        if time is None:
            time = x["time"].values
        x = x.values
    return np.asarray(x, dtype=np.float64), time


def _group_indices(time, n_time, group_by_month):
    if not group_by_month:
        return np.zeros(n_time, dtype=int)
    if time is None:
        raise ValueError(
            "group_by_month=True requires a time coordinate (np.datetime64 array "
            "or xarray DataArray with a 'time' dimension)"
        )
    t = np.asarray(time)
    if not np.issubdtype(t.dtype, np.datetime64):
        raise ValueError("time must be a np.datetime64 array or pandas/xarray time index")
    return (t.astype("datetime64[M]").astype(int) % 12).astype(int)


def _interp_per_cell(x, xp, fp, clip=True, time_chunk=128, cell_chunk=4096):
    # x: (m, n) values, xp/fp: (n, q) per-cell non-decreasing grids.
    # Linear interpolation of fp at x per cell; NaN in x propagates to NaN.
    m, n = x.shape
    q = xp.shape[1]
    out = np.full((m, n), np.nan, dtype=np.float64)
    nan_mask = np.isnan(x)
    for t0 in range(0, m, time_chunk):
        t1 = min(t0 + time_chunk, m)
        for s in range(0, n, cell_chunk):
            e = min(s + cell_chunk, n)
            xc = x[t0:t1, s:e]
            xpc = xp[s:e]
            fpc = fp[s:e]
            if clip:
                xc = np.clip(xc, xpc[:, 0][None, :], xpc[:, -1][None, :])
            idx = (xc[:, :, None] >= xpc[None, :, :]).sum(axis=2)
            idx = np.clip(idx, 1, q - 1)
            mt, mc = xc.shape
            xp_b = np.broadcast_to(xpc[None, :, :], (mt, mc, q))
            fp_b = np.broadcast_to(fpc[None, :, :], (mt, mc, q))
            xp_lo = np.take_along_axis(xp_b, (idx - 1)[..., None], axis=2)[..., 0]
            xp_hi = np.take_along_axis(xp_b, idx[..., None], axis=2)[..., 0]
            fp_lo = np.take_along_axis(fp_b, (idx - 1)[..., None], axis=2)[..., 0]
            fp_hi = np.take_along_axis(fp_b, idx[..., None], axis=2)[..., 0]
            denom = xp_hi - xp_lo
            w = np.where(denom > 0, (xc - xp_lo) / np.where(denom > 0, denom, 1.0), 0.0)
            out[t0:t1, s:e] = np.where(
                nan_mask[t0:t1, s:e], np.nan, fp_lo + w * (fp_hi - fp_lo)
            )
    return out


def _as_1d(c, name):
    c = np.asarray(c, dtype=np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError(
            "{} must be a non-empty 1-D coordinate (rectilinear grid), got shape {}".format(
                name, c.shape
            )
        )
    return c


def _align_lon(dst_lon, src_lon):
    # express target longitudes in the source convention (e.g. 0..360 vs
    # -180..180): shift each by a multiple of 360 to lie within +-180 deg of
    # the centre of the source domain
    centre = 0.5 * (np.min(src_lon) + np.max(src_lon))
    return dst_lon - 360.0 * np.round((dst_lon - centre) / 360.0)


def _axis_spacing(src):
    return float(np.max(np.abs(np.diff(src)))) if src.size > 1 else np.inf


def _check_coverage(src, dst, axis):
    tol = _axis_spacing(src) * (1.0 + 1e-6)
    dist = np.min(np.abs(dst[:, None] - src[None, :]), axis=1)
    bad = dist > tol
    if np.any(bad):
        raise ValueError(
            "{} target coordinates {} lie more than one grid spacing ({}) outside "
            "the source grid [{}, {}] -- grids do not match".format(
                axis, dst[bad][:5], tol, src.min(), src.max()
            )
        )


def _axis_nearest(src, dst, axis):
    _check_coverage(src, dst, axis)
    return np.abs(dst[:, None] - src[None, :]).argmin(axis=1)


def _axis_linear(src, dst, axis):
    # bracketing source indices + weight of the upper one; clamped at the edges
    _check_coverage(src, dst, axis)
    order = np.argsort(src)
    s = src[order]
    pos = np.clip(np.searchsorted(s, dst), 1, len(s) - 1) if len(s) > 1 else np.zeros(len(dst), int)
    if len(s) == 1:
        return order[pos], order[pos], np.zeros(len(dst))
    lo, hi = pos - 1, pos
    w = np.clip((dst - s[lo]) / (s[hi] - s[lo]), 0.0, 1.0)
    return order[lo], order[hi], w


def _grid_coords(da):
    # last two dims of a (..., lat, lon) DataArray -> 1-D coordinate values
    ydim, xdim = da.dims[-2], da.dims[-1]
    if ydim not in da.coords or xdim not in da.coords:
        raise ValueError(
            "Variable '{}' has no 1-D coordinates for dims ({}, {})".format(
                da.name, ydim, xdim
            )
        )
    return np.asarray(da[ydim].values, dtype=np.float64), np.asarray(
        da[xdim].values, dtype=np.float64
    )


class QuantileDeltaMapping:
    """Univariate quantile delta mapping (QDM) per grid cell and variable.

    Implements the QDM of Cannon et al. (2015, doi:10.1175/JCLI-D-14-00754.1):
    for a value x of the model/driving data, tau = F_mod_hist(x), and the
    corrected value is
      additive (interval) variables: F_ref_hist^-1(tau) + F_mod_fut^-1(tau) - F_mod_hist^-1(tau)
      multiplicative (ratio) variables: F_ref_hist^-1(tau) * F_mod_fut^-1(tau) / F_mod_hist^-1(tau)
    With mod_fut = mod_hist this reduces to empirical quantile mapping (EQM).

    Typical use case: a model trained on a reference dataset (e.g. CERRA) is
    driven with another dataset (e.g. MPI-GE). QDM is fitted on the overlap
    period of both datasets and maps the driving data into the reference space
    while preserving the driving data's own (e.g. scenario) changes.
    """

    def __init__(
        self,
        data_types,
        n_quantiles=DEFAULT_N_QUANTILES,
        group_by_month=False,
        ratio=None,
        precip_names=DEFAULT_PRECIP_NAMES,
    ):
        self.data_types = list(data_types)
        self.n_quantiles = int(n_quantiles)
        self.tau = (np.arange(self.n_quantiles) + 0.5) / self.n_quantiles
        self.group_by_month = bool(group_by_month)
        self.n_groups = 12 if self.group_by_month else 1
        self.precip_names = tuple(precip_names)
        if ratio is None:
            ratio = {}
        self.ratio = {
            dt: bool(ratio.get(dt, dt in self.precip_names)) for dt in self.data_types
        }
        self.n_lat = None
        self.n_lon = None
        self.q_ref = {}
        self.q_mod = {}
        self.q_fut = {}
        # optional 1-D grid coordinates of the fitting grid (needed for regrid)
        self.lat = None
        self.lon = None

    def _check_grid(self, shape):
        if self.n_lat is None:
            self.n_lat, self.n_lon = shape[1], shape[2]
        elif (self.n_lat, self.n_lon) != (shape[1], shape[2]):
            raise ValueError(
                "Spatial shape {} does not match the QDM grid ({}, {}). "
                "Regrid the data to the fitting grid first.".format(
                    shape[1:], self.n_lat, self.n_lon
                )
            )

    def _quantiles_per_group(self, x2d, groups):
        ncell = x2d.shape[1]
        out = np.full((self.n_groups, ncell, self.n_quantiles), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for g in range(self.n_groups):
                sel = x2d[groups == g]
                if sel.shape[0] == 0:
                    continue
                out[g] = np.nanquantile(sel, self.tau, axis=0).T
        return out

    def fit(self, data_type, ref, mod, time=None, mod_fut=None, fut_time=None):
        """Fit QDM transfer functions for one variable.

        ref, mod: (time, lat, lon) arrays (numpy or xarray) of the reference
        (e.g. CERRA) and the model/driving data (e.g. MPI-GE) over the
        calibration period. mod_fut: same for the application period (used for
        the QDM delta); if None, the calibration model data is used (EQM).
        """
        if data_type not in self.data_types:
            raise ValueError(
                "Unknown data type '{}'. Known: {}".format(data_type, self.data_types)
            )
        ref, time = _to_array_time(ref, time)
        mod, _ = _to_array_time(mod, None)
        if mod_fut is not None:
            mod_fut, fut_time = _to_array_time(mod_fut, fut_time)
        if ref.shape != mod.shape or ref.ndim != 3:
            raise ValueError(
                "ref and mod must have identical (time, lat, lon) shapes, got "
                "{} and {}".format(ref.shape, mod.shape)
            )
        self._check_grid(ref.shape)
        groups = _group_indices(time, ref.shape[0], self.group_by_month)
        r = ref.reshape(ref.shape[0], -1)
        m = mod.reshape(mod.shape[0], -1)
        if mod_fut is not None:
            f = mod_fut.reshape(mod_fut.shape[0], -1)
            f_groups = _group_indices(fut_time, mod_fut.shape[0], self.group_by_month)
        else:
            f, f_groups = m, groups
        self.q_ref[data_type] = self._quantiles_per_group(r, groups)
        self.q_mod[data_type] = self._quantiles_per_group(m, groups)
        self.q_fut[data_type] = self._quantiles_per_group(f, f_groups)
        return self

    def apply(self, data_type, x, time=None):
        """Apply QDM to one variable: x is (time, lat, lon), returns corrected."""
        if data_type not in self.q_ref:
            raise ValueError(
                "No fitted QDM for data type '{}'. Fitted: {}".format(
                    data_type, list(self.q_ref)
                )
            )
        x, time = _to_array_time(x, time)
        if x.ndim != 3:
            raise ValueError("x must be (time, lat, lon), got {}".format(x.shape))
        self._check_grid(x.shape)
        groups = _group_indices(time, x.shape[0], self.group_by_month)
        ncell = x.shape[1] * x.shape[2]
        x2d = x.reshape(x.shape[0], ncell)
        out = np.full_like(x2d, np.nan)
        tau_grid = np.broadcast_to(self.tau[None, :], (ncell, self.n_quantiles))
        for g in range(self.n_groups):
            sel = groups == g
            if not np.any(sel):
                continue
            xg = x2d[sel]
            q_mod_g = self.q_mod[data_type][g]
            q_ref_g = self.q_ref[data_type][g]
            q_fut_g = self.q_fut[data_type][g]
            tau = _interp_per_cell(xg, q_mod_g, tau_grid, clip=True)
            q_ref_at = _interp_per_cell(tau, tau_grid, q_ref_g, clip=True)
            q_mod_at = _interp_per_cell(tau, tau_grid, q_mod_g, clip=True)
            q_fut_at = _interp_per_cell(tau, tau_grid, q_fut_g, clip=True)
            if self.ratio[data_type]:
                denom = np.where(q_mod_at > _EPS, q_mod_at, 1.0)
                r = np.where(q_mod_at > _EPS, q_fut_at / denom, 1.0)
                corr = np.maximum(q_ref_at * r, 0.0)
            else:
                corr = q_ref_at + (q_fut_at - q_mod_at)
            out[sel] = corr
        return out.reshape(x.shape)

    def apply_channel(self, data_type, arr):
        """Alias kept for readability at call sites applying one loaded channel."""
        return self.apply(data_type, arr)

    def regrid(self, dst_lat, dst_lon, src_lat=None, src_lon=None, method="nearest"):
        """Return a copy of this QDM with its transfer functions on another grid.

        Typical use: fit on the native coarse grid of the driving data (e.g.
        2 deg MPI-GE vs. CERRA conservatively remapped to 2 deg), then move the
        quantile tables to the high-resolution grid the loader reads (e.g. the
        2 deg values filled onto the 0.1 deg grid).

        method="nearest" (default): every target cell gets the tables of the
            nearest source cell. This is exactly consistent with inputs that
            are coarse values filled onto the fine grid (nearest-neighbour
            "filled" fields): each fine cell is corrected with the transfer
            function of the coarse cell its values came from.
        method="bilinear": bilinear interpolation of the quantile tables
            (a convex combination of quantile functions is again a valid
            quantile function). Only appropriate if the fine-grid inputs are
            themselves bilinearly interpolated. NaN neighbours (e.g. sea cells)
            are left out and the remaining weights are renormalized.

        Coordinates are 1-D (rectilinear grids). src_lat/src_lon default to the
        coordinates stored at fit time. Longitudes are compared modulo 360.
        Target cells lying more than one source grid spacing outside the
        source grid raise an error (catches mismatched grids / lon conventions).
        """
        if method not in ("nearest", "bilinear"):
            raise ValueError("method must be 'nearest' or 'bilinear', got '{}'".format(method))
        src_lat = self.lat if src_lat is None else src_lat
        src_lon = self.lon if src_lon is None else src_lon
        if src_lat is None or src_lon is None:
            raise ValueError(
                "Source grid coordinates unknown: pass src_lat/src_lon (the QDM "
                "was fitted without stored coordinates)"
            )
        src_lat = _as_1d(src_lat, "src_lat")
        src_lon = _as_1d(src_lon, "src_lon")
        dst_lat = _as_1d(dst_lat, "dst_lat")
        dst_lon = _as_1d(dst_lon, "dst_lon")
        if self.n_lat is not None and (len(src_lat), len(src_lon)) != (self.n_lat, self.n_lon):
            raise ValueError(
                "Source coordinates ({}, {}) do not match the QDM grid ({}, {})".format(
                    len(src_lat), len(src_lon), self.n_lat, self.n_lon
                )
            )
        dst_lon_adj = _align_lon(dst_lon, src_lon)
        if method == "nearest":
            ilat = _axis_nearest(src_lat, dst_lat, "lat")
            ilon = _axis_nearest(src_lon, dst_lon_adj, "lon")
            corners = [(ilat, ilon, None)]
        else:
            lat_lo, lat_hi, wlat = _axis_linear(src_lat, dst_lat, "lat")
            lon_lo, lon_hi, wlon = _axis_linear(src_lon, dst_lon_adj, "lon")
            corners = [
                (lat_lo, lon_lo, np.outer(1 - wlat, 1 - wlon)),
                (lat_lo, lon_hi, np.outer(1 - wlat, wlon)),
                (lat_hi, lon_lo, np.outer(wlat, 1 - wlon)),
                (lat_hi, lon_hi, np.outer(wlat, wlon)),
            ]

        nslat, nslon = len(src_lat), len(src_lon)
        ndlat, ndlon = len(dst_lat), len(dst_lon)

        def _remap(table):
            # table: (n_groups, nslat*nslon, q) -> (n_groups, ndlat*ndlon, q)
            g, _, q = table.shape
            t = table.reshape(g, nslat, nslon, q)
            if method == "nearest":
                out = t[:, ilat[:, None], ilon[None, :], :]
                return out.reshape(g, ndlat * ndlon, q)
            acc = np.zeros((g, ndlat, ndlon, q))
            wsum = np.zeros((g, ndlat, ndlon, q))
            for ia, io, w in corners:
                val = t[:, ia[:, None], io[None, :], :]
                valid = ~np.isnan(val)
                wb = np.where(valid, w[None, :, :, None], 0.0)
                acc += np.where(valid, val, 0.0) * wb
                wsum += wb
            with np.errstate(invalid="ignore", divide="ignore"):
                out = np.where(wsum > 0, acc / np.where(wsum > 0, wsum, 1.0), np.nan)
            return out.reshape(g, ndlat * ndlon, q)

        new = QuantileDeltaMapping(
            self.data_types,
            n_quantiles=self.n_quantiles,
            group_by_month=self.group_by_month,
            ratio=dict(self.ratio),
            precip_names=self.precip_names,
        )
        new.tau = self.tau
        new.n_lat, new.n_lon = ndlat, ndlon
        new.lat, new.lon = dst_lat, dst_lon
        for dt in self.q_ref:
            new.q_ref[dt] = _remap(self.q_ref[dt])
            new.q_mod[dt] = _remap(self.q_mod[dt])
            new.q_fut[dt] = _remap(self.q_fut[dt])
        return new

    def save(self, path):
        meta = {
            "data_types": self.data_types,
            "n_quantiles": self.n_quantiles,
            "group_by_month": self.group_by_month,
            "n_groups": self.n_groups,
            "n_lat": self.n_lat,
            "n_lon": self.n_lon,
            "ratio": self.ratio,
            "precip_names": list(self.precip_names),
            "reference": QDM_REFERENCE,
        }
        arrays = {"meta": np.array(json.dumps(meta)), "tau": self.tau}
        if self.lat is not None and self.lon is not None:
            arrays["lat"] = np.asarray(self.lat, dtype=np.float64)
            arrays["lon"] = np.asarray(self.lon, dtype=np.float64)
        for dt in self.data_types:
            if dt in self.q_ref:
                arrays["{}__q_ref".format(dt)] = self.q_ref[dt]
                arrays["{}__q_mod".format(dt)] = self.q_mod[dt]
                arrays["{}__q_fut".format(dt)] = self.q_fut[dt]
        with open(path, "wb") as fh:
            np.savez(fh, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as npz:
            meta = json.loads(str(npz["meta"]))
            qdm = cls(
                meta["data_types"],
                n_quantiles=meta["n_quantiles"],
                group_by_month=meta["group_by_month"],
                ratio=meta["ratio"],
                precip_names=meta.get("precip_names", DEFAULT_PRECIP_NAMES),
            )
            qdm.tau = npz["tau"]
            qdm.n_lat = meta["n_lat"]
            qdm.n_lon = meta["n_lon"]
            if "lat" in npz and "lon" in npz:
                qdm.lat = npz["lat"]
                qdm.lon = npz["lon"]
            for dt in meta["data_types"]:
                key = "{}__q_ref".format(dt)
                if key in npz:
                    qdm.q_ref[dt] = npz[key]
                    qdm.q_mod[dt] = npz["{}__q_mod".format(dt)]
                    qdm.q_fut[dt] = npz["{}__q_fut".format(dt)]
        return qdm


def load_qdm(path):
    return QuantileDeltaMapping.load(path)


def _parse_period(period):
    if period is None:
        return None
    parts = period.split("-")
    if len(parts) == 1:
        return (parts[0], parts[0] + "-12-31")
    return (parts[0], parts[1] + "-12-31")


def _open_stack(files, var, period):
    import xarray as xr

    if isinstance(files, str):
        files = [files]
    da = xr.open_mfdataset(list(files), combine="by_coords")[var]
    if period is not None:
        da = da.sel(time=slice(period[0], period[1]))
    return da.load()


def fit_qdm_from_netcdf(
    ref_files,
    mod_files,
    data_types,
    out_path,
    mod_fut_files=None,
    hist_period=None,
    fut_period=None,
    n_quantiles=DEFAULT_N_QUANTILES,
    group_by_month=False,
    precip_names=DEFAULT_PRECIP_NAMES,
):
    """Fit QDM from NetCDF files and save the transfer functions to out_path (.npz).

    ref_files: reference dataset (e.g. CERRA) over the calibration period.
    mod_files: driving dataset (e.g. MPI-GE historical) over the same period.
    mod_fut_files: optional driving dataset of the application period (e.g.
    MPI-GE scenario) used for the QDM delta; defaults to mod_files (EQM).
    """
    hist_period = _parse_period(hist_period)
    fut_period = _parse_period(fut_period) if fut_period is not None else hist_period
    qdm = QuantileDeltaMapping(
        list(data_types),
        n_quantiles=n_quantiles,
        group_by_month=group_by_month,
        precip_names=precip_names,
    )
    for dt in data_types:
        ref = _open_stack(ref_files, dt, hist_period)
        mod = _open_stack(mod_files, dt, hist_period)
        mod_fut = _open_stack(mod_fut_files, dt, fut_period) if mod_fut_files else None
        qdm.fit(dt, ref, mod, mod_fut=mod_fut)
        if qdm.lat is None:
            try:
                qdm.lat, qdm.lon = _grid_coords(ref)
            except ValueError:
                pass  # no 1-D coords: regrid then needs explicit src coords
    qdm.save(out_path)
    return qdm


def _grid_from_netcdf(path, var=None):
    import xarray as xr

    ds = xr.open_dataset(path)
    if var is None:
        cands = [v for v in ds.data_vars if ds[v].ndim >= 2]
        if not cands:
            raise ValueError("No 2-D+ variable found in {} to read the grid from".format(path))
        var = cands[0]
    return _grid_coords(ds[var])


def regrid_qdm_file(qdm_path, out_path, dst_grid_file, src_grid_file=None,
                    grid_var=None, method="nearest"):
    """Load a fitted QDM, move its tables to the grid of dst_grid_file, save.

    The target grid is read from the last two dims of grid_var (default: the
    first 2-D+ variable) in dst_grid_file, e.g. one of the filled 0.1 deg input
    files. src_grid_file is only needed if the QDM has no stored coordinates.
    """
    qdm = load_qdm(qdm_path)
    dst_lat, dst_lon = _grid_from_netcdf(dst_grid_file, grid_var)
    src_lat = src_lon = None
    if src_grid_file is not None:
        src_lat, src_lon = _grid_from_netcdf(src_grid_file, grid_var)
    new = qdm.regrid(dst_lat, dst_lon, src_lat=src_lat, src_lon=src_lon, method=method)
    new.save(out_path)
    return new


def apply_qdm_to_netcdf(in_path, out_path, qdm_path, data_types=None):
    """Apply a fitted QDM to all matching variables of a NetCDF file."""
    import xarray as xr

    qdm = load_qdm(qdm_path)
    ds = xr.open_dataset(in_path)
    out = ds.copy()
    for dt in data_types or qdm.data_types:
        if dt not in ds:
            continue
        da = ds[dt]
        if da.ndim != 3 or "time" not in da.dims:
            raise ValueError(
                "Variable '{}' must be (time, lat, lon) to apply QDM, got {}".format(
                    dt, da.dims
                )
            )
        time = da["time"].values if qdm.group_by_month else None
        out[dt] = (da.dims, qdm.apply(dt, da, time=time))
    history = out.attrs.get("history", "")
    out.attrs["history"] = (
        "Input bias-corrected with quantile delta mapping (QDM; {})\n{}".format(
            QDM_REFERENCE, history
        )
    )
    out.to_netcdf(out_path)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="quantile_mapping",
        description="Quantile delta mapping (QDM) bias correction of climate "
        "fields per grid cell (Cannon et al. 2015, doi:10.1175/JCLI-D-14-00754.1). "
        "Typical use: map driving data (e.g. MPI-GE) into the reference space "
        "(e.g. CERRA) a model was trained on.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fitp = sub.add_parser("fit", help="Fit QDM from NetCDF files and save a .npz")
    fitp.add_argument("--ref", required=True, help="Reference NetCDF file(s), comma separated (e.g. CERRA)")
    fitp.add_argument("--mod", required=True, help="Model/driving NetCDF file(s) to correct, comma separated (e.g. MPI-GE historical)")
    fitp.add_argument("--mod-fut", default=None, help="Driving NetCDF file(s) of the application period for the QDM delta (default: --mod, i.e. EQM)")
    fitp.add_argument("--vars", required=True, type=_str_list, help="Comma separated variable names")
    fitp.add_argument("--hist-period", default=None, help="Calibration period YYYY or YYYY-YYYY")
    fitp.add_argument("--fut-period", default=None, help="Application period YYYY or YYYY-YYYY (default: --hist-period)")
    fitp.add_argument("--n-quantiles", type=int, default=DEFAULT_N_QUANTILES)
    fitp.add_argument("--group-by-month", action="store_true", help="Fit separate transfer functions per calendar month")
    fitp.add_argument("--out", required=True, help="Output .npz file with the fitted transfer functions")

    app = sub.add_parser("apply", help="Apply a fitted QDM to a NetCDF file")
    app.add_argument("--in", dest="in_path", required=True, help="Input NetCDF file (e.g. MPI-GE)")
    app.add_argument("--out", required=True, help="Output NetCDF file with corrected fields")
    app.add_argument("--qdm", required=True, help="Fitted QDM .npz file (from 'fit')")
    app.add_argument("--vars", default=None, type=_str_list, help="Comma separated variables to correct (default: all in the .npz)")

    rg = sub.add_parser(
        "regrid",
        help="Move a fitted QDM (.npz) to another grid, e.g. fit on the native 2 deg "
        "grid and regrid to the 0.1 deg grid the loader reads",
    )
    rg.add_argument("--qdm", required=True, help="Fitted QDM .npz file (source grid)")
    rg.add_argument("--dst-grid", required=True, help="NetCDF file on the target grid (e.g. a filled 0.1 deg input file)")
    rg.add_argument("--src-grid", default=None, help="NetCDF file on the source grid (only if the .npz has no stored coordinates)")
    rg.add_argument("--grid-var", default=None, help="Variable to read the grid from (default: first 2-D+ variable)")
    rg.add_argument("--method", default="nearest", choices=("nearest", "bilinear"),
                    help="nearest (default; matches coarse values filled onto the fine grid) or bilinear")
    rg.add_argument("--out", required=True, help="Output .npz on the target grid")

    args = parser.parse_args(argv)
    if args.command == "regrid":
        regrid_qdm_file(
            args.qdm, args.out, args.dst_grid, src_grid_file=args.src_grid,
            grid_var=args.grid_var, method=args.method,
        )
    elif args.command == "fit":
        fit_qdm_from_netcdf(
            args.ref.split(","),
            args.mod.split(","),
            args.vars,
            args.out,
            mod_fut_files=args.mod_fut.split(",") if args.mod_fut else None,
            hist_period=args.hist_period,
            fut_period=args.fut_period,
            n_quantiles=args.n_quantiles,
            group_by_month=args.group_by_month,
        )
    else:
        apply_qdm_to_netcdf(args.in_path, args.out, args.qdm, data_types=args.vars)


if __name__ == "__main__":
    main()
