"""notebooks/2a_grid_change_cerra_ger.py on synthetic files: masks 1 / 0 from
the data the model reads, statics of STATIC_YEAR only, steady regions from
variables.py, existing files skipped unless overwrite."""
import importlib.util
import os

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "notebooks", "2a_grid_change_cerra_ger.py")

N_DAYS = 4
# ger16 box: 0.1 deg cell centres 2.05..17.95 E, 43.05..58.95 N; 2 deg: 8 x 8
LAT_HR = np.round(np.arange(43.05, 59.0, 0.1), 2)
LON_HR = np.round(np.arange(2.05, 18.0, 0.1), 2)
LAT_C = np.arange(44.0, 59.0, 2.0)
LON_C = np.arange(3.0, 18.0, 2.0)
SEA = (LAT_HR[:, None] > 55.0) & (LON_HR[None, :] < 6.0)      # "sea" corner


@pytest.fixture()
def grid_change(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("grid_change_2a", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.C = mod.load_config()
    mod.V = mod.C._VARTAB
    C = mod.C
    data, era5 = tmp_path / "cerra", tmp_path / "era5"
    C.BASE.update(data_root=str(data), mask_folder=str(data / "mask"))
    monkeypatch.setattr(C, "era5_root", str(era5))
    monkeypatch.setattr(C, "splits", {"train": (2000, 2000), "val": (2001, 2001),
                                      "test": (2002, 2002)})
    return mod


def _write(path, name, values, lat, lon, ntime):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    da = xr.DataArray(values.astype("float32"), dims=("time", "lat", "lon"),
                      coords={"time": np.arange(ntime), "lat": lat, "lon": lon}, name=name)
    da.time.attrs["units"] = "days since 2000-01-01"
    da.to_netcdf(path)


def synthesize(mod, tasks):
    """every input file a task needs: 0.1 deg (NaN at sea for land-only products)
    or 2 deg, statics with one time step"""
    for t in tasks:
        for f in mod.needed_inputs(t):
            if os.path.isfile(f):
                continue
            name = os.path.basename(f)
            short = t.names[-1] if "era5_" in name and f == t.src else t.names[0]
            if "land_sea_mask" in name:
                short = "lsm"
            static = f"_{mod.V.STATIC_YEAR}_" in name and any(
                f"cerra_dm_{k}_" in name for k in mod.V.static_keys())
            ntime = 1 if static else N_DAYS
            if "_01deg" in name:
                vals = np.random.rand(ntime, LAT_HR.size, LON_HR.size)
                if "land_sea_mask" in name:
                    vals[:] = np.where(SEA, 0.0, 1.0)
                elif "land" in name:                  # land-only product: NaN at sea
                    vals[:, SEA] = np.nan
                _write(f, short, vals, LAT_HR, LON_HR, ntime)
            else:
                _write(f, short, np.random.rand(ntime, LAT_C.size, LON_C.size),
                       LAT_C, LON_C, ntime)


VPD = "vpd-ger16-daily-joint-upper-atmo-q-boxland"      # filled, CERRA + ERA5 q
NATIVE = "vpd-ger16-daily-joint-asym-q-vpdloss-boxland"  # native, terrain statics


def run(mod, exps, **kw):
    tasks, _ = mod.collect_tasks(exps, kw.get("mode", "masks"), mod.SPLITS)
    synthesize(mod, tasks)
    return mod.run(exps, isolate=False, **kw)


def _vals(path):
    with xr.open_dataset(path) as ds:
        return ds[list(ds.data_vars)[0]].values


def test_masks_one_or_zero_and_statics_only_static_year(grid_change):
    mod = grid_change
    written = run(mod, [VPD, NATIVE])
    outs = [t.out for t in written]
    assert outs and all(os.path.isfile(o) for o in outs)
    for t in written:
        v = _vals(t.out)
        assert v.dtype == np.int8 and set(np.unique(v)) <= {0, 1}, t.out
    # statics: one file of STATIC_YEAR each, no other years
    statics = [o for o in outs if "_filled_mask_" in o and any(
        f"cerra_dm_{k}_" in os.path.basename(o) for k in mod.V.static_keys())]
    assert statics and all(f"_{mod.V.STATIC_YEAR}_" in o for o in statics)
    # land-only target (t2max, remapcon_d01_land_thr0.5): 0 at sea (NaN data), 1 on land
    t2max = [o for o in outs if "cerra_dm_t2max_2000_" in o and "filled_mask_01deg" in o]
    v = _vals(t2max[0])
    assert (v[:, SEA] == 0).all() and (v[:, ~SEA] == 1).all()
    # native 2 deg input masks: from the filled (nnfill) 2 deg file -> 2 deg grid
    native = [o for o in outs if "filled_mask_2deg" in o]
    assert native and _vals(native[0]).shape[1:] == (LAT_C.size, LON_C.size)


def test_steady_masks_from_variables_regions(grid_change):
    mod = grid_change
    written = run(mod, [VPD])
    steady = {os.path.basename(t.out): t for t in written if t.kind == "steady"}
    # only from the CERRA fields of variables.py (statics, tp, t2m, t2max, t2min,
    # rzwc), plus the targets without their own under their name (dewpoint <- t2m)
    expect = {f"cerra_dm_{v}_ger16_boxland_steady_mask_01deg.nc"
              for v in mod.V.steady_keys() + ["dewpoint"]}
    assert set(steady) == expect
    for v in ("q850", "mslp", "t850", "u"):
        assert f"cerra_dm_{v}_ger16_boxland_steady_mask_01deg.nc" not in steady
    dew = steady["cerra_dm_dewpoint_ger16_boxland_steady_mask_01deg.nc"]
    t2m = steady["cerra_dm_t2m_ger16_boxland_steady_mask_01deg.nc"]
    assert dew.src == t2m.src and "/t2m/" in dew.src
    v = _vals(steady["cerra_dm_t2max_ger16_boxland_steady_mask_01deg.nc"].out)
    assert v.shape[0] == N_DAYS
    assert (v[0][SEA] == 0).all() and (v[0][~SEA] == 1).all()
    np.testing.assert_array_equal(_vals(dew.out), _vals(t2m.out))
    with xr.open_dataset(dew.out) as ds:
        assert list(ds.data_vars) == ["dewpoint"]
    # the ger16 region on a larger grid keeps only the 16 x 16 deg box
    lat = np.round(np.arange(35.05, 67.0, 0.1), 2)
    lon = np.round(np.arange(-5.95, 26.0, 0.1), 2)
    d2 = xr.DataArray(np.ones((lat.size, lon.size)), dims=("lat", "lon"),
                      coords={"lat": lat, "lon": lon})
    cells = mod.region_cells("ger16", d2, d2)
    assert cells.sum() == 160 * 160
    with pytest.raises(KeyError):
        mod.region_cells("nowhere", d2, d2)


def test_existing_files_skipped_unless_overwrite(grid_change):
    mod = grid_change
    first = run(mod, [VPD])
    assert first
    assert run(mod, [VPD]) == []                    # second run: everything exists
    again = run(mod, [VPD], overwrite=True)
    assert {t.out for t in again} == {t.out for t in first}


def test_filled_mode_block_fills_with_nan_at_missing_cells(grid_change):
    mod = grid_change
    written = run(mod, [VPD], mode="filled")
    filled = [t for t in written if t.kind == "filled"]
    names = {os.path.basename(t.out) for t in filled}
    assert "cerra_dm_t2max_2000_ger16_lowres_values_2deg_filled_highres_grid_01deg.nc" in names
    assert "era5_dm_q850_2000_ger16_lowres_values_2deg_filled_highres_grid_01deg.nc" in names
    t = next(t for t in filled if "cerra_dm_t2max_2000" in t.out)
    v = _vals(t.out)
    assert np.isnan(v[:, SEA]).all() and np.isfinite(v[:, ~SEA]).all()
    # 20 x 20 fine cells per 2 deg cell carry one value
    assert np.unique(v[0, 60:80, 100:120]).size == 1
    q = _vals(next(t for t in filled if "era5_dm_q850_2000" in t.out).out)
    assert np.isfinite(q).all()                     # ERA5: no land mask


def test_vars_only_the_listed_variables(grid_change):
    mod = grid_change
    tasks, _ = mod.collect_tasks([VPD], "filled", mod.SPLITS)
    synthesize(mod, tasks)
    written = mod.run([VPD], mode="filled", isolate=False, variables=["t2max"])
    assert written and {mod.task_var(t) for t in written} == {"t2max"}
    assert {t.kind for t in written} == {"mask", "steady", "filled"}
    # an ERA5 input (q850 is read from ERA5); a *_era5 twin would match by q850 too
    q = mod.run([VPD], isolate=False, variables=["q850"])
    assert q and {mod.task_var(t) for t in q} <= {"q850", "q850_era5"}
    # the rest is still to do: nothing of it was written
    rest = mod.run([VPD], isolate=False, dry_run=True)
    assert rest and not {mod.task_var(t) for t in rest} & {"t2max", "q850", "q850_era5"}
    with pytest.raises(ValueError):
        mod.collect_tasks([VPD], "masks", mod.SPLITS, ["no_such_var"])


def test_steady_regions_all_writes_every_region(grid_change):
    mod = grid_change
    tasks, _ = mod.collect_tasks([VPD], "masks", mod.SPLITS, steady_regions=["all"])
    steady = {os.path.basename(t.out) for t in tasks if t.kind == "steady"}
    for region in mod.V.STEADY_REGIONS:
        infix = f"_{region}" if region else ""
        for v in mod.V.steady_keys() + ["dewpoint"]:
            assert f"cerra_dm_{v}_ger16{infix}_steady_mask_01deg.nc" in steady, (region, v)
    # default: only the experiment's own region (boxland)
    tasks, _ = mod.collect_tasks([VPD], "masks", mod.SPLITS)
    steady = {os.path.basename(t.out) for t in tasks if t.kind == "steady"}
    assert steady and all("_boxland_steady_mask" in n for n in steady)
    # a list; unknown names fail
    tasks, _ = mod.collect_tasks([VPD], "masks", mod.SPLITS, steady_regions=["gerbox", "ger16"])
    steady = {os.path.basename(t.out) for t in tasks if t.kind == "steady"}
    assert any("_gerbox_steady_mask" in n for n in steady)
    assert any("_ger16_ger16_steady_mask" in n for n in steady)
    assert not any("_boxland_steady_mask" in n for n in steady)
    with pytest.raises(KeyError):
        mod.collect_tasks([VPD], "masks", mod.SPLITS, steady_regions=["nowhere"])
    # written and readable: the gerbox masks hold only land inside the box
    written = run(mod, [VPD], steady_regions=["gerbox"])
    out = next(t.out for t in written
               if t.out.endswith("cerra_dm_t2max_ger16_gerbox_steady_mask_01deg.nc"))
    v = _vals(out)
    assert set(np.unique(v)) <= {0, 1} and 0 < v.sum() < v.size
