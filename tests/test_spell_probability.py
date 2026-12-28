"""4a: probability of being inside a long dry spell."""
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dask")
pytest.importorskip("xarray")
pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location(
        "analysis4a", ROOT / "input/slurm-scripts/4a_analysis_script.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def in_spell(m, dry, L):
    state = np.where(dry, 0, 1).astype(np.int8)
    return m.spell_stats(state, 0, L, np.zeros(len(dry), int), 1)[1]


@pytest.mark.parametrize("L", [1, 2, 3, 5, 9, 12])
def test_equals_all_possible_sequences(m, L):
    q = np.random.default_rng(0).random((9, 3))
    q[4, 1] = 0                                     # a missing day ends the spell
    want = np.zeros_like(q)
    for seq in itertools.product((False, True), repeat=9):
        dry = np.array(seq)[:, None] * np.ones((1, 3), bool)
        want += np.where(dry, q, 1 - q).prod(0) * in_spell(m, dry, L)
    assert np.allclose(m.spell_probability(q, L, block=2), want, atol=1e-5)


def test_certain_days_give_the_yes_no_spells(m):
    dry = np.random.default_rng(1).random((400, 20)) < 0.8
    assert np.array_equal(m.spell_probability(dry.astype(float), 10) > 0.5, in_spell(m, dry, 10))


def test_block_scores(m):
    rng = np.random.default_rng(2)
    q = np.repeat(rng.beta(1, 0.3, (219, 1)), 10, 0) * np.ones((1, 40))       # P(dry)
    dry = rng.random(q.shape) < q
    st = {"reference": np.where(dry, 0, 1).astype(np.int8)}
    st["coarse input"] = np.zeros_like(st["reference"])                       # always dry
    masks = {f: m.spell_stats(s, 0, 10, np.zeros(len(s), int), 1)[1] for f, s in st.items()}
    lines, maps = [], {}
    p_wet = 1 - q
    p_wet[100, 3] = np.nan
    m.spell_prob_block(lambda s="": lines.append(s), maps, lambda v: v, "dry", 10, p_wet, masks, st, 6)
    val = {k.strip(): float(v) for k, v in (x.split(":") for x in lines if ":" in x)
           if len(v.split()) == 1}
    assert val["skill (BSS) vs climatology, 0 = none"] > 0.2
    assert val["skill (BSS) vs coarse input"] > 0.5
    # perfect daily probabilities: right number of days
    assert val["days per year, expected from probability"] == pytest.approx(
        val["days per year, reference"], rel=0.05)
    assert set(maps) == {"dry_spell_prob_bss_clim", "dry_spell_prob_days"}
