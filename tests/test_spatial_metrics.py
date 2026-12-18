import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"


def _load():
    spec = importlib.util.spec_from_file_location("analysis4a", ROOT / "4a_analysis_script.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _field(values, year):
    t = np.arange(f"{year}-01-01", f"{year + 1}-01-01", dtype="datetime64[D]")[:values.shape[0]]
    lat = 50 + 0.1 * np.arange(values.shape[1])
    lon = 5 + 0.1 * np.arange(values.shape[2])
    return xr.DataArray(values, dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": lat, "lon": lon}, name="tp")


def _smooth_rain(rng, T, H, W, sigma=6):
    # coherent rain: smoothed noise, thresholded and exponentiated
    from scipy.ndimage import gaussian_filter
    z = np.stack([gaussian_filter(rng.standard_normal((H, W)), sigma) for _ in range(T)])
    z /= z.std(axis=(1, 2), keepdims=True)
    z += rng.standard_normal((T, 1, 1))           # day-to-day large-scale signal
    return np.where(z > 0.5, np.exp(z), 0.0)


def test_block_means_ignores_invalid_and_crops():
    m = _load()
    x = np.arange(2 * 5 * 5, dtype=float).reshape(2, 5, 5)
    v = np.ones_like(x, dtype=bool)
    v[0, 0, 0] = False
    out = m.block_means(x, v, 2, 0.5)
    assert out.shape == (2, 4)                    # 5x5 cropped to 4x4 -> 2x2 blocks
    assert out[0, 0] == pytest.approx(np.mean([1, 5, 6]))
    assert out[1, 3] == pytest.approx(np.mean(x[1, 2:4, 2:4]))


def test_spatial_metrics_flags_independent_noise(tmp_path, monkeypatch):
    m = _load()
    rng = np.random.default_rng(0)
    T, H, W = 200, 40, 40
    ref = _smooth_rain(rng, T, H, W)
    # same per-cell marginals: coherent = whole fields reordered in time,
    # independent = every cell's series reordered on its own
    coherent = ref[rng.permutation(T)]
    indep = np.stack([ref[rng.permutation(T), i, j] for i in range(H) for j in range(W)],
                     axis=1).reshape(T, H, W)
    data = {}

    def fake_load_pair(f_nn, f_ref, *a, **k):
        return data[f_nn], data[f_ref]

    monkeypatch.setattr(m, "load_pair", fake_load_pair)
    args = SimpleNamespace(spatial_metrics="auto", spatial_block_sizes="5,10,20",
                           spatial_min_valid=0.5, wet_threshold="auto",
                           area_mask_file=None, area_mask_var=None, rename_nn="",
                           coarse_interp="nearest")
    res = {}
    for name, nn in (("coherent", coherent), ("indep", indep)):
        data.clear()
        data[f"nn_{name}"] = _field(nn, 2001)
        data["ref"] = _field(ref, 2001)
        out = tmp_path / name
        out.mkdir()
        lines = m.spatial_metrics(args, "tp", [2001], {2001: (f"nn_{name}", "ref")}, {}, {},
                                  None, None, None, "tp", None, None, None, out, "tp", unit="mm")
        assert lines and (out / "tp_spatial.png").exists()
        import pandas as pd
        res[name] = pd.read_csv(out / "tp_spatial.csv")

    def get(name, scale, col):
        df = res[name]
        return float(df[df.scale.str.startswith(scale) & (df.field == "NN output")][col].iloc[0])

    # both keep the variance of single cells' block means roughly at small scale,
    # but only the coherent draw keeps the domain-mean variance
    assert get("coherent", "domain", "var_ratio") == pytest.approx(1.0, rel=0.05)
    assert get("indep", "domain", "var_ratio") < 0.5
    assert get("indep", "20x20", "var_ratio") < get("indep", "5x5", "var_ratio")
    # the wet-area fraction of the independent draw varies far less from day to day
    assert get("indep", "wet_area_fraction", "sd") < 0.6 * get("coherent", "wet_area_fraction", "sd")
