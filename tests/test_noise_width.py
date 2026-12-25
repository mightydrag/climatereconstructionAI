"""4d_noise_width.py: the width used to make the data is found again."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")
pytest.importorskip("dask")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"


def _load():
    spec = importlib.util.spec_from_file_location("nw", ROOT / "4d_noise_width.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_noise_variance_and_correlation():
    m = _load()
    z = m.noise((4000, 30, 30), 3, torch.Generator().manual_seed(0))[:, 0].numpy()
    assert np.abs(z.std(0) - 1).max() < 0.06          # also at the edges
    r = np.mean(z[:, :, 0] * z[:, :, 3])
    assert abs(r - np.exp(-9 / 36)) < 0.03
    z0 = m.noise((4000, 30, 30), 0, torch.Generator().manual_seed(0))[:, 0].numpy()
    assert abs(np.mean(z0[:, :, 0] * z0[:, :, 1])) < 0.02


def test_fair_crps():
    m = _load()
    x = np.random.default_rng(0).normal(size=(5, 40))
    y = np.zeros(40)
    pairs = np.abs(x[:, None] - x[None]).sum((0, 1)) / (2 * 5 * 4)
    assert np.isclose(m.crps_fair(x, y), (np.abs(x).mean(0) - pairs).mean())


def test_psd_same_as_4c():
    m = _load()
    m4c = m.load_4c()
    x = np.random.default_rng(0).gamma(1, 2, (20, 31, 24))
    assert np.allclose(m.psd(m4c, x), m4c.mean_psd(x))


@pytest.mark.parametrize("shift", [0, 1])
def test_finds_true_width(tmp_path, monkeypatch, shift):
    m = _load()
    from climatereconstructionai import config as cfg
    for k, v in (("hurdle_shift", bool(shift)), ("hurdle_threshold", 0.1), ("hurdle_sampler", "wh")):
        monkeypatch.setattr(cfg, k, v, raising=False)
    n, H, W = 365, 60, 50
    rng = np.random.default_rng(1)
    lat, lon = 47 + 0.1 * np.arange(H), 6 + 0.1 * np.arange(W)
    gen = torch.Generator().manual_seed(5)
    for y in (2015, 2017):
        p = np.clip(0.5 + 0.3 * rng.normal(size=(n, 1, 1)), 0.05, 0.95) * np.ones((n, H, W))
        par = np.stack([p, np.full_like(p, 0.8), np.full_like(p, 5.0)]).astype("float32")
        ref = m.draw(par, 5, gen)
        ref[:, :6, :4] = np.nan                       # cells outside the area
        co = dict(time=pd.date_range(f"{y}-01-01", periods=n), lat=lat, lon=lon)
        dims = ("time", "lat", "lon")
        xr.Dataset({"tp": (dims, ref)}, co).to_netcdf(tmp_path / f"ref_{y}.nc")
        xr.Dataset({"tp": (dims, p.astype("float32") * (5 + 0.1 * shift))}, co).to_netcdf(
            tmp_path / f"nn_{y}_output.nc")
        xr.Dataset({k: (dims, v) for k, v in zip(("p_wet", "gamma_shape", "wet_mean"), par)}, co,
                   dict(hurdle_threshold=0.1, hurdle_shift=shift)).to_netcdf(
            tmp_path / f"nn_{y}_hurdle_params.nc")
    spec = (f"--path-original {tmp_path} --path-nn {tmp_path} --var tp "
            "--file-pattern-ref ref_{year}.nc --file-pattern-nn nn_{year}_output.nc")
    args = ["--widths", "0,5,12", "--draws", "4", "--blocks", "1,5,10,20", "--tag", "t",
            "--out-dir", str(tmp_path / "out")]
    m.main([spec, "--years", "2015"] + args)
    df = pd.read_csv(tmp_path / "out" / "t_noise_width.csv")
    df = df[df.field != "expected value"].astype({"field": float})
    for k in ("ralsd", "sd", "crps", "wet_area_sd"):
        # CRPS of 5 x 5 blocks: 5 and 12 cells differ by less than the sampling noise
        use = (df.measure == k) & (df.block != 1) & ~((k == "crps") & (df.block == 5))
        for b, g in df[use].groupby("block"):
            assert g.loc[g.value.abs().idxmin(), "field"] == 5, (k, b)
    one = df[(df.measure == "sd") & (df.block == 1)].value
    assert one.abs().max() < 6                         # same cells for every width
    assert (tmp_path / "out" / "t_noise_width.png").exists()
    assert (tmp_path / "out" / "t_noise_width_example.png").exists()
