"""Test isolation: the config module keeps global state that tests mutate
via setup_cfg(); restore it after every test so one file cannot leak settings
(e.g. local_norm) into another."""
import os

import pytest

# the tests use experiments of notebooks/cerra_experiments_old.py as fixtures
# (CERRA predictors, native inputs, ...); load them with the working set
os.environ.setdefault("CERRA_OLD_EXPERIMENTS", "1")

from climatereconstructionai import config as cfg


@pytest.fixture(autouse=True)
def _restore_config_globals():
    snapshot = dict(vars(cfg))
    yield
    current = vars(cfg)
    for key in list(current):
        if key not in snapshot:
            del current[key]
    current.update(snapshot)
