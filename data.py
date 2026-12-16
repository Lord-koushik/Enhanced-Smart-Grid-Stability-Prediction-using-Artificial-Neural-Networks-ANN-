"""Loading, validation, leakage-safe splitting and physics-aware augmentation."""
from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    """Load the UCI Electrical Grid Stability data and run sanity checks."""
    df = pd.read_csv(path)
    expected = C.RAW_FEATURES + [C.TARGET_CONT, C.TARGET_LABEL]
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[expected].isna().any().any():
        raise ValueError("Dataset contains missing values")
    # Energy balance: producer output equals total consumption.
    balance = (df[C.P].sum(axis=1)).abs().max()
    if balance > 1e-6:
        raise ValueError(f"Power balance violated (max residual {balance:.2e})")
    # Label must agree with the sign of the characteristic root.
    if not ((df[C.TARGET_CONT] > 0) == (df[C.TARGET_LABEL] == C.POSITIVE_CLASS)).all():
        raise ValueError("stabf label inconsistent with sign of stab")
    df = df.drop_duplicates().reset_index(drop=True)
    df["y"] = (df[C.TARGET_LABEL] == C.POSITIVE_CLASS).astype(int)
    return df


def split(df: pd.DataFrame, seed: int, test_size=C.TEST_SIZE, val_size=C.VAL_SIZE):
    """Stratified train/val/test split on ORIGINAL simulations.

    Splitting happens before any augmentation, so no permuted copy of a test
    simulation can leak into training.
    """
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["y"], random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["y"], random_state=seed)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def consumer_permutations():
    """All 3! = 6 orderings of the consumer nodes (identity first)."""
    return list(permutations(C.CONSUMER_NODES))


def permute_nodes(df: pd.DataFrame, perm) -> pd.DataFrame:
    """Relabel consumer nodes: node k takes the parameters of node perm[k]."""
    out = df.copy()
    for src_vars in (C.TAU, C.P, C.G):
        prefix = src_vars[0][:-1]
        for new_node, old_node in zip(C.CONSUMER_NODES, perm):
            out[f"{prefix}{new_node}"] = df[f"{prefix}{old_node}"].values
    return out


def augment_permutations(df: pd.DataFrame) -> pd.DataFrame:
    """Symmetry-based augmentation.

    In the star topology every consumer is coupled to the producer in the same
    way, so swapping consumer labels yields a physically identical system with
    the same stability. Each simulation therefore gives 6 valid samples.
    """
    parts = []
    for i, perm in enumerate(consumer_permutations()):
        part = permute_nodes(df, perm)
        part["perm_id"] = i
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def xy(df: pd.DataFrame, features=C.MODEL_FEATURES):
    return df[features].to_numpy(dtype=np.float32), df["y"].to_numpy(dtype=np.int32)
