"""Unit tests for data handling (run: python -m pytest -q)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np

from gridstab import config as C
from gridstab.data import augment_permutations, load_raw, permute_nodes, split


def test_dataset_loads_and_is_consistent():
    df = load_raw()
    assert len(df) == 10_000
    assert set(df.y.unique()) == {0, 1}


def test_split_is_disjoint_and_stratified():
    df = load_raw()
    tr, va, te = split(df, 42)
    assert len(tr) + len(va) + len(te) == len(df)
    keys = lambda d: set(map(tuple, d[C.RAW_FEATURES].round(10).values))
    assert not keys(tr) & keys(te) and not keys(va) & keys(te)
    for part in (tr, va, te):
        assert abs(part.y.mean() - df.y.mean()) < 0.01


def test_augmentation_preserves_physics_and_labels():
    df = load_raw().head(50)
    aug = augment_permutations(df)
    assert len(aug) == 6 * len(df)
    # producer node untouched, power balance kept, labels unchanged
    for col in ("tau1", "p1", "g1", "y", "stab"):
        assert np.allclose(np.tile(df[col].values, 6), aug[col].values)
    assert np.allclose(aug[C.P].sum(axis=1), 0, atol=1e-9)
    # each consumer's (tau, p, g) triple moves together
    swapped = permute_nodes(df, (3, 2, 4))
    assert np.allclose(swapped.tau2, df.tau3) and np.allclose(swapped.p2, df.p3)
    assert np.allclose(swapped.g2, df.g3) and np.allclose(swapped.tau3, df.tau2)
