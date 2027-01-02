"""4a evaluation: derived VPD, per-metric fraction of gap closed at the point
(Hamburg) and dry-day frequency change."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("dask")

SCRIPTS = Path(__file__).resolve().parents[1] / "input" / "slurm-scripts"
SCRIPT = SCRIPTS / "4a_analysis_script.py"
YEARS = (2020, 2021)
LAT = np.array([53.35, 53.45, 53.55, 53.65])
LON = np.array([9.79, 9.89, 9.99, 10.09, 10.19])
HH = (2, 2)     # cell nearest to Hamburg (53.5511N / 9.9937E)
SHORT = {"t2m": "2t", "t2max": "2tmax", "t2min": "2tmin",
         "dewpoint": "dewpoint", "tp": "tp"}


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("analysis4a_vpd", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, var, values, year, units=None, name=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    time = pd.date_range(f"{year}-01-01", periods=values.shape[0])
    da = xr.DataArray(values.astype("float32"), dims=("time", "lat", "lon"),
                      coords={"time": time, "lat": LAT, "lon": LON},
                      attrs={"units": units} if units else {})
    da.to_dataset(name=name or SHORT[var]).to_netcdf(path)
    return path


def _vpd_run(root, nn_units=None, era5=False):
    """Joint Tmax/Tmin/Td run in the repository layout: one cerra_data folder
    and one --test-names list per variable, NN files without units."""
    rng = np.random.default_rng(0)
    nn_dir = root / "evaluations" / "t2max+t2min+dewpoint" / "run" / "data"
    lists = {v: [] for v in ("t2max", "t2min", "dewpoint")}
    for y in YEARS:
        season = 10 * np.sin(np.arange(365) / 365 * 2 * np.pi)[:, None, None]
        tmin = 281 + season + rng.normal(0, 2, (365, 4, 5))
        ref = {"t2min": tmin, "t2max": tmin + rng.uniform(3, 12, tmin.shape),
               "dewpoint": tmin - rng.uniform(0, 4, tmin.shape)}
        for v, val in ref.items():
            f = _write(root / "cerra_data" / v / f"cerra_dm_{v}_{y}_remapcon_d01_ger32_01deg.nc",
                       v, val, y, "K")
            lists[v].append(str(f))
            _write(nn_dir / f"cerra_dm_{v}_ger32_{y}_crai_output.nc", v,
                   val + rng.normal(0, 0.5, val.shape), y, nn_units)
        if era5:
            products = {
                "t2max": ("t2max", "day", "t2max", ref["t2max"] + 0.7),
                "t2min": ("t2min", "day", "t2min", ref["t2min"] - 0.4),
                "dewpoint": ("2d", "dm", "2d", ref["dewpoint"] - 0.3),
            }
            for key, (folder, prefix, name, val) in products.items():
                _write(root / "era5_data" / folder /
                       f"era5_{prefix}_{folder}_{y}_remapcon_ger32_2deg.nc",
                       key, val, y, "K", name=name)
    for v, fs in lists.items():
        p = root / "data" / "test" / v / f"cerra_{v}_test.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(fs))
    # mask: first row of the box is outside the evaluated region
    mask = np.ones((4, 5), dtype="float32")
    mask[0] = 0
    mf = root / "steady_mask.nc"
    xr.Dataset({"2tmax": (("lat", "lon"), mask)}, {"lat": LAT, "lon": LON}).to_netcdf(mf)
    args_file = root / "eval.txt"
    args_file.write_text("\n".join([
        "--config-name t2max+t2min+dewpoint", "--run-name run", "--region ger32",
        f"--evaluation-dirs {root / 'evaluations'}", f"--data-root-dir {root / 'data'}",
        "--data-types 2tmax,2tmin,dewpoint", "--n-target-data 3",
        "--test-names " + ",".join(f"{v}/cerra_{v}_test.json" for v in lists),
        f"--steady-mask-file {mf}"]) + "\n")
    return args_file, nn_dir


def _run(*argv):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, argv)],
                          capture_output=True, text=True,
                          env={**os.environ, "MPLBACKEND": "Agg"})


# ---------------------------------------------------------------- VPD
def _t2m_files(root):
    files, values = {}, {}
    for y in YEARS:
        t = 285 + np.arange(365)[:, None, None] * 0.01 + np.zeros((365, 4, 5))
        td = t - 5
        nn = _write(root / "nn" / f"cerra_dm_t2m_ger32_{y}_crai_output.nc",
                    "t2m", t, y, "K")
        ref = _write(root / "cerra_data" / "t2m" /
                     f"cerra_dm_t2m_{y}_remapcon_d01_ger32_01deg.nc",
                     "t2m", t, y, "K")
        _write(root / "nn" / f"cerra_dm_dewpoint_ger32_{y}_crai_output.nc",
               "dewpoint", td, y, "K")
        _write(root / "cerra_data" / "dewpoint" /
               f"cerra_dm_dewpoint_{y}_remapcon_d01_ger32_01deg.nc",
               "dewpoint", td, y, "K")
        files[y] = (nn, ref)
        values[y] = (t, td)
    return files, values


def test_daily_era5_t2m_dewpoint_baseline(m, tmp_path):
    files, values = _t2m_files(tmp_path)
    for y, (t, td) in values.items():
        _write(tmp_path / "era5_data" / "2t" /
               f"era5_dm_2t_{y}_remapcon_ger32_2deg.nc",
               "t2m", t + 1, y, "K", name="2t")
        _write(tmp_path / "era5_data" / "2d" /
               f"era5_dm_2d_{y}_remapcon_ger32_2deg.nc",
               "dewpoint", td - 1, y, "K", name="2d")

    out = m.derive_era5_vpd_baseline("t2m", files, tmp_path / "out")

    assert out == tmp_path / "out" / "vpd_era5"

    def e0(t):
        return 0.6108 * np.exp(17.27 * t / (t + 237.3))

    for y, (t, td) in values.items():
        t = t + 1 - 273.15
        td = td - 1 - 273.15
        want = np.maximum(e0(t) - e0(td), 0)
        with xr.open_dataset(out / f"vpd_{y}.nc") as ds:
            np.testing.assert_allclose(ds["vpd"].values, want, rtol=1e-6, atol=1e-6)
            assert ds["vpd"].attrs["method"] == "FAO-56 Eq. 11/14"


def test_era5_vpd_baseline_does_not_mix_sources(m, tmp_path):
    files, values = _t2m_files(tmp_path)
    for y, (t, td) in values.items():
        _write(tmp_path / "era5_data" / "2t" /
               f"era5_dm_2t_{y}_remapcon_ger32_2deg.nc",
               "t2m", t, y, "K", name="2t")
        _write(tmp_path / "cerra_data" / "dewpoint" /
               f"cerra_dm_dewpoint_{y}_remapcon_d01_ger32_2deg.nc",
               "dewpoint", td, y, "K")

    assert m.derive_era5_vpd_baseline("t2m", files, tmp_path / "out") is None
    assert not (tmp_path / "out" / "vpd_era5").exists()


@pytest.mark.parametrize("era5", [False, True])
def test_vpd_end_to_end_config_mode(m, tmp_path, era5):
    args_file, nn_dir = _vpd_run(tmp_path, era5=era5)
    out = tmp_path / "out"
    r = _run("--args-file", args_file, "--var", "t2max", "--output-dir", out,
             "--derive-vpd", 1, "--seasonal", "--figures-pdf", 0,
             "--fgc-error", "mae")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    ref = {v: xr.open_dataset(tmp_path / "cerra_data" / v /
                              f"cerra_dm_{v}_2020_remapcon_d01_ger32_01deg.nc")[SHORT[v]] - 273.15
           for v in ("t2max", "t2min", "dewpoint")}

    def e0(t):
        return 0.6108 * np.exp(17.27 * t / (t + 237.3))

    want = np.maximum((e0(ref["t2max"]) + e0(ref["t2min"])) / 2 - e0(ref["dewpoint"]), 0)
    got = xr.open_dataset(out / "vpd_ref" / "vpd_2020.nc")["vpd"]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    assert got.attrs["units"] == "kPa"
    # NN files have no units attribute: Kelvin recognised by the values
    nn = xr.open_dataset(out / "vpd_nn" / "vpd_2020.nc")["vpd"]
    assert float(nn.max()) < 10 and abs(float((nn - got).mean())) < 0.1

    maps = xr.open_dataset(next((out / "vpd").glob("vpd_2020-2021_maps.nc")))
    bias = maps["bias"]
    assert np.isnan(bias[0]).all() and np.isfinite(bias[1:]).all()   # mask handed on
    assert list((out / "vpd").glob("*_point_hamburg_fgc.csv"))
    assert list(out.glob("*_point_hamburg_value_distribution.png"))
    assert list((out / "vpd").glob("*_point_hamburg_value_distribution.png"))
    assert list(out.glob("combined_*.png"))

    stats = next((out / "vpd").glob("*_stats.txt")).read_text()
    if not era5:
        assert "FGC baseline:   climatology" in stats
        return

    assert "FGC baseline:   files of --fgc-baseline" in stats
    assert str(out / "vpd_era5" / "vpd_2020.nc") in stats
    num = np.zeros((len(LAT), len(LON)))
    den = np.zeros_like(num)
    for y in YEARS:
        with xr.open_dataset(out / "vpd_nn" / f"vpd_{y}.nc") as ds:
            nn = ds["vpd"].values
        with xr.open_dataset(out / "vpd_ref" / f"vpd_{y}.nc") as ds:
            ref = ds["vpd"].values
        with xr.open_dataset(out / "vpd_era5" / f"vpd_{y}.nc") as ds:
            base = ds["vpd"].values
        err = np.abs(nn - ref)
        gap = np.abs(base - ref)
        valid = np.isfinite(err) & np.isfinite(gap)
        valid[:, 0, :] = False
        num += np.where(valid, err, 0).sum(axis=0)
        den += np.where(valid, gap, 0).sum(axis=0)
    ratio = np.full_like(num, np.nan)
    np.divide(num, den, out=ratio, where=den > 0)
    expected = 1 - ratio
    np.testing.assert_allclose(maps["fraction_gap_closed"].values[1:], expected[1:],
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("units, value, want", [
    ("K", 300.0, 26.85), (None, 300.0, 26.85), ("degC", 20.0, 20.0), (None, 20.0, 20.0)])
def test_kelvin_detection(m, tmp_path, units, value, want):
    f = _write(tmp_path / "x.nc", "t2max", np.full((3, 4, 5), value), 2020, units)
    np.testing.assert_allclose(m.read_temperature_c(f, "t2max"), want, atol=1e-3)


def test_vpd_missing_ingredient_is_named(m, tmp_path):
    ref = tmp_path / "cerra_data" / "t2max" / "cerra_dm_t2max_2020_x_01deg.nc"
    nn = tmp_path / "data" / "cerra_dm_t2max_ger_2020_crai_output.nc"
    with pytest.raises(FileNotFoundError, match="t2min"):
        m.derive_vpd("t2max", {2020: (nn, ref)}, tmp_path)


def test_vpd_reference_in_sibling_folder(m, tmp_path):
    ref = tmp_path / "cerra_data" / "t2max" / "cerra_dm_t2max_2020_x_01deg.nc"
    nn = tmp_path / "data" / "cerra_dm_t2max_ger_2020_crai_output.nc"
    got = m.vpd_ingredient_files("t2max", {2020: (nn, ref)}, "dewpoint")[2020]
    assert got == (tmp_path / "data" / "cerra_dm_dewpoint_ger_2020_crai_output.nc",
                   tmp_path / "cerra_data" / "dewpoint" / "cerra_dm_dewpoint_2020_x_01deg.nc")


@pytest.mark.parametrize("types, n, env, want", [
    ("t850,2tmax,2tmin,dewpoint", 3, {}, ["t2max"]),
    ("t850,2t,dewpoint", 2, {}, ["t2m"]),
    ("t850,tp", 1, {}, []),
    ("2tmax,2tmin,dewpoint,tp", 1, {}, []),          # only inputs, not targets
    ("t850,2tmax,2tmin,dewpoint", 3, {"DERIVE_VPD": "0"}, []),
])
def test_slurm_script_switches_vpd_on_once(tmp_path, types, n, env, want):
    (tmp_path / ".bashrc").write_text("mamba() { :; }\n")
    args_file = tmp_path / "a.txt"
    args_file.write_text(f"--config-name x\n--data-types {types}\n--n-target-data {n}\n")
    stub = tmp_path / "stub.py"
    stub.write_text("import sys\na = sys.argv\n"
                    "print('CALL', a[a.index('--var') + 1], '--derive-vpd' in a)\n")
    r = subprocess.run(["bash", str(SCRIPTS / "4a_slurm_evaluation.sh")],
                       capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path),
                            "SLURM_JOB_ID": "1", "SLURM_JOB_NAME": "t",
                            "ARGS_FILE": str(args_file), "PYTHON_SCRIPT": str(stub), **env})
    assert r.returncode == 0, r.stdout + r.stderr
    calls = [ln.split()[1:] for ln in r.stdout.splitlines() if ln.startswith("CALL")]
    assert len(calls) == n
    assert [v for v, on in calls if on == "True"] == want


# ------------------------------------------------- point FGC, dry days
def _tp_run(root, coarse=True):
    rng = np.random.default_rng(1)
    for y in YEARS:
        ref = np.where(rng.random((365, 4, 5)) < 0.4, rng.gamma(0.8, 6, (365, 4, 5)), 0.0)
        nn = np.where(rng.random(ref.shape) < 0.1, 1.5, ref * rng.uniform(0.7, 1.3, ref.shape))
        base = np.where(rng.random(ref.shape) < 0.35, 2.0, ref * rng.uniform(0.4, 1.6, ref.shape))
        nn[5, 2, 2] = np.nan
        _write(root / "ref" / f"tp_{y}.nc", "tp", ref, y, "mm")
        _write(root / "nn" / f"tp_{y}.nc", "tp", nn, y, "mm")
        if coarse:
            _write(root / "base" / f"tp_{y}.nc", "tp", base, y, "mm")
    argv = ["--path-original", root / "ref", "--path-nn", root / "nn", "--var", "tp",
            "--file-pattern-nn", "tp_{year}.nc", "--file-pattern-ref", "tp_{year}.nc",
            "--year-min", YEARS[0], "--year-max", YEARS[-1], "--output-dir", root / "out",
            "--figures-pdf", 0, "--spatial-metrics", "off", "--fgc-error", "mae",
            "--fgc-tail", "lt:abs:1,le:0.7",
            "--fgc-baseline", root / "base" / "tp_{year}.nc" if coarse else "climatology"]
    return argv, root / "out"


def _series(root, which):
    return np.concatenate([xr.open_dataset(root / which / f"tp_{y}.nc")["tp"].values
                           for y in YEARS]).astype("float64")


def test_point_fgc_and_dry_days_end_to_end(tmp_path):
    argv, out = _tp_run(tmp_path)
    r = _run(*argv)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    maps = xr.open_dataset(next(out.glob("tp_2020-2021_maps.nc")))
    t = pd.read_csv(next(out.glob("*_point_hamburg_fgc.csv"))).set_index("metric")
    assert next(out.glob("*_point_hamburg_fgc.png")).stat().st_size > 0

    # a one-cell point must reproduce the per-cell maps at that cell
    for metric, name in (("MAE", "fraction_gap_closed"),
                         ("Dry freq", "fraction_gap_closed_dryfreq"),
                         ("MAE < 1", "fraction_gap_closed_tail_lt_abs1"),
                         ("MAE < 1 any", "fraction_gap_closed_tail_lt_abs1_any"),
                         ("MAE <= p70", "fraction_gap_closed_tail_le_p70"),
                         ("Var ratio", "fraction_gap_closed_varratio")):
        np.testing.assert_allclose(t.loc[metric, "fgc"], maps[name].values[HH],
                                   atol=2e-4, err_msg=metric)

    # dry days against an independent calculation
    ref, nn, base = (_series(tmp_path, k) for k in ("ref", "nn", "base"))
    ok = np.isfinite(nn)
    f = {k: ((v < 1) & ok).sum(0) / ok.sum(0) for k, v in
         (("nn", nn), ("ref", ref), ("base", base))}
    np.testing.assert_allclose(maps["dry_freq_change"], 100 * (f["nn"] - f["ref"]), atol=0.01)
    np.testing.assert_allclose(maps["dry_freq_change_coarse"], 100 * (f["base"] - f["ref"]),
                               atol=0.01)
    np.testing.assert_allclose(maps["fraction_gap_closed_dryfreq"],
                               1 - abs(f["nn"] - f["ref"]) / abs(f["base"] - f["ref"]), atol=1e-6)
    np.testing.assert_allclose(maps["dry_freq_change"], -maps["wet_freq_change"], atol=1e-6)
    np.testing.assert_allclose(t.loc["Dry freq", ["nn", "baseline"]].astype(float),
                               [100 * (f[k] - f["ref"])[HH] for k in ("nn", "base")], atol=1e-3)
    stats = next(out.glob("*_stats.txt")).read_text()
    assert "Fraction of gap closed per metric at Hamburg" in stats
    assert "Dry-day frequency at Hamburg" in stats and "Dry-day freq. FGC:" in stats


def test_climatology_baseline_has_no_dry_day_fgc(tmp_path):
    argv, out = _tp_run(tmp_path, coarse=False)
    r = _run(*argv)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    maps = xr.open_dataset(next(out.glob("tp_2020-2021_maps.nc")))
    assert "dry_freq_change" in maps and "fraction_gap_closed_dryfreq" not in maps
    t = pd.read_csv(next(out.glob("*_point_hamburg_fgc.csv"))).set_index("metric")
    np.testing.assert_allclose(t.loc["MAE", "fgc"], maps["fraction_gap_closed"].values[HH],
                               atol=2e-4)
    assert np.isnan(t.loc["Dry freq", "fgc"]) and np.isnan(t.loc["Delta mean", "fgc"])


def test_freq_gap_closed_needs_a_gap(m):
    assert m.freq_gap_closed(0.6, 0.5, 0.7, 0.05) == pytest.approx(0.5)
    assert np.isnan(m.freq_gap_closed(0.69, 0.69, 0.7, 0.05))


def test_masked_point_gives_no_rows(m):
    x = np.full((10, 1), np.nan)
    assert m.point_fgc_rows(x, x, x, True, "mae", 0.05, [0.5]) == []
