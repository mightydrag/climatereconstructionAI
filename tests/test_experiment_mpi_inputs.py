import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))
import experiment_mpi_inputs as M  # noqa: E402


def test_tp_startday_inputs():
    reg, keys = M.mpi_inputs(["tp-ger32-startday-*"])
    assert reg == "ger32"
    assert {"q850_era5", "z500_era5", "q850_lead1", "mslp_lead1_era5"} <= set(keys)
    assert "orography" not in keys and len(keys) == len(set(keys))


def test_errors():
    with pytest.raises(ValueError, match="different boxes"):
        M.mpi_inputs(["tp-*", "rzwc-*"])
    with pytest.raises(ValueError, match="no experiment"):
        M.mpi_inputs(["nope"])
