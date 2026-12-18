import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("matplotlib")
pytest.importorskip("dask")

ROOT = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"


def _load():
    spec = importlib.util.spec_from_file_location("inter", ROOT / "4c_intercomparison_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, values, year, name):
    t = pd.date_range(f"{year}-01-01", periods=values.shape[0], freq="D")
    lat = 40 + 0.1 * np.arange(values.shape[1])
    lon = -5 + 0.1 * np.arange(values.shape[2])
    xr.Dataset({name: (("time", "lat", "lon"), values.astype("float32"))},
               coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(path)


@pytest.mark.parametrize("var", ["tp", "t2min"])
def test_intercomparison_pdf(tmp_path, var):
    m = _load()
    rng = np.random.default_rng(0)
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    shape = (365, 10, 12)

    def draw(scale=1.0, shift=0.0):
        if var == "tp":
            wet = rng.random(shape) < 0.4
            return np.where(wet, rng.gamma(0.8, 5 * scale, shape), 0.0)
        return 280 + shift + 8 * np.sin(np.arange(365) / 58.0)[:, None, None] \
            + rng.normal(0, 3 * scale, shape)

    ref = {y: draw() for y in (2011, 2012)}
    for y, v in ref.items():
        _write(ref_dir / f"ref_{y}.nc", v, y, var)
    runs = []
    for model, scale, shift in (("GOOD", 1.0, 0.0), ("SMOOTH", 0.6, 1.0)):
        for r in (1, 2):
            d = tmp_path / f"{model}{r}"
            d.mkdir()
            for y in ref:
                # NN = reference + noise (paired days), scaled for the 'smooth' model
                noise = rng.normal(0, 0.3, shape)
                v = ref[y] * scale + shift + noise
                _write(d / f"nn_{y}.nc", np.clip(v, 0, None) if var == "tp" else v, y, var)
            runs += ["--run", f"{model}=--path-original {ref_dir} --path-nn {d} --var {var} "
                              f"--file-pattern-ref ref_{{year}}.nc --file-pattern-nn nn_{{year}}.nc"]
    out = tmp_path / "out"
    m.main(runs + ["--hist-points", "P1:40.3:-4.5", "--common", "--year-min 2011 --year-max 2012", "--out-dir", str(out),
                   "--tag", var])
    for name in ("gonzalez_abad_2025", "cordex_ml_bench"):
        assert (out / f"{var}_{name}.pdf").stat().st_size > 10_000
    df = pd.read_csv(out / f"{var}_intercomparison.csv")
    cmb = df[df.paper == "CMB26"]
    df = df[df.paper == "GA25"].rename(columns={"value": "median"})
    if var == "tp":
        assert {"mean_relbias", "p99_relbias", "r01_relbias", "rx1day_relbias",
                "sdii_relbias", "rmse", "iav_ratio"} <= set(df.metric)
        good = df[(df.model == "GOOD") & (df.metric == "mean_relbias")]["median"].abs().max()
        bad = df[(df.model == "SMOOTH") & (df.metric == "mean_relbias")]["median"].abs().min()
        assert good < bad
    else:
        assert {"p02_bias", "mean_bias", "p98_bias", "tnn_bias", "rmse", "std_ratio"} <= set(df.metric)
        assert "txx_bias" not in set(df.metric)
        sr = df[(df.model == "SMOOTH") & (df.metric == "std_ratio")]["median"]
        assert (sr < 0.9).all()
        assert {"rmse", "clim_mean", "txx", "ralsd", "pss", "iav"} <= set(cmb.metric)
        pss = cmb[cmb.metric == "pss"].groupby("model")["value"].mean()
        assert pss["GOOD"] > pss["SMOOTH"]
    if var == "tp":
        assert {"rmse", "clim_mean", "sdii", "rx1day", "ralsd", "lhd"} <= set(cmb.metric)
