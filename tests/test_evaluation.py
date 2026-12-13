import os

import pytest

testdir = "tests/"

# data/ is gitignored (DKRZ only); skip the evaluation runs where it is absent
pytestmark = pytest.mark.skipif(
    not os.path.exists("data/train/20cr-1ens.nc"),
    reason="training data data/train/20cr-1ens.nc not available",
)


@pytest.mark.evaluation
def test_evaluation_run():
    from climatereconstructionai import evaluate
    evaluate(testdir + "in/evaluation/minimum-1.inp")


@pytest.mark.evaluation
def test_comp_netcdf():
    import xarray as xr
    ds_ref = xr.open_dataset(testdir + "ref/minimum-1_infilled.nc")
    ds_run = xr.open_dataset(testdir + "out/evaluation/minimum-1_infilled.nc")
    # assert ds_ref.equals(ds_run)
    xr.testing.assert_allclose(ds_ref, ds_run, rtol=1e-15, atol=1e-8)
