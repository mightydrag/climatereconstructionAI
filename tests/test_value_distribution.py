import importlib.util
from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("xarray")
pytest.importorskip("dask")

SCRIPT = (Path(__file__).resolve().parents[1] / "input" / "slurm-scripts" /
          "4a_analysis_script.py")


def _load():
    spec = importlib.util.spec_from_file_location("analysis4a_distribution", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_value_distribution_uses_paired_finite_samples():
    m = _load()
    nn = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.inf]])
    ref = np.array([[2.0, 4.0, np.nan], [8.0, 10.0, 12.0]])

    fig = m.value_distribution_figure(nn, ref, "t2m", False, "Hamburg")

    assert fig is not None
    try:
        ax_hist, ax_cdf = fig.axes
        lines = {line.get_label(): line for line in ax_cdf.lines}
        np.testing.assert_array_equal(lines["NN"].get_xdata(), [1.0, 4.0, 5.0])
        np.testing.assert_array_equal(lines["Reference"].get_xdata(), [2.0, 8.0, 10.0])
        np.testing.assert_array_equal(lines["NN"].get_ydata(), [1 / 3, 2 / 3, 1.0])
        assert ax_hist.get_title() == "Distribution of values, Hamburg"
        assert ax_cdf.get_title() == "Empirical CDF, Hamburg"
    finally:
        plt.close(fig)


def test_value_distribution_includes_baseline_on_common_samples():
    m = _load()
    nn = np.array([1.0, 2.0, 3.0, 4.0])
    ref = np.array([2.0, 3.0, 4.0, 5.0])
    baseline = np.array([0.0, np.nan, 6.0, np.inf])

    fig = m.value_distribution_figure(nn, ref, "t2m", False, "Hamburg", baseline)

    assert fig is not None
    try:
        ax_cdf = fig.axes[1]
        lines = {line.get_label(): line for line in ax_cdf.lines}
        assert set(lines) == {"NN", "Reference", "FGC baseline"}
        np.testing.assert_array_equal(lines["NN"].get_xdata(), [1.0, 3.0])
        np.testing.assert_array_equal(lines["Reference"].get_xdata(), [2.0, 4.0])
        np.testing.assert_array_equal(lines["FGC baseline"].get_xdata(), [0.0, 6.0])
    finally:
        plt.close(fig)


def test_value_distribution_handles_empty_and_constant_samples():
    m = _load()
    assert m.value_distribution_figure([np.nan], [1.0], "t2m", False, "empty") is None

    fig = m.value_distribution_figure([2.0, 2.0], [2.0, 2.0],
                                      "t2m", False, "constant")
    assert fig is not None
    try:
        ax_cdf = fig.axes[1]
        np.testing.assert_array_equal(ax_cdf.lines[0].get_xdata(), [2.0, 2.0])
        assert np.isfinite(ax_cdf.lines[0].get_ydata()).all()
    finally:
        plt.close(fig)
