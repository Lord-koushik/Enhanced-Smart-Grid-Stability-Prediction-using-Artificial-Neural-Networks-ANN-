"""Evaluation metrics and robustness tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

from . import config as C
from .data import consumer_permutations, permute_nodes


def classification_metrics(y_true, proba, threshold=0.5) -> dict:
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def permutation_consistency(predict_fn, df: pd.DataFrame) -> float:
    """Share of samples whose predicted class is identical under all 6
    relabelings of the consumer nodes (a physically equivalent system must get
    the same answer)."""
    preds = np.stack([predict_fn(permute_nodes(df, p)) for p in consumer_permutations()])
    return float((preds == preds[0]).all(axis=0).mean())


def add_gaussian_noise(df: pd.DataFrame, rel_sigma: float, ref_std: pd.Series,
                       seed: int = 0) -> pd.DataFrame:
    """Measurement-noise stress test: add N(0, (rel_sigma * feature_std)^2) to every
    input, then restore physical consistency (p1 balances the consumers)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in C.MODEL_FEATURES:
        out[col] = df[col] + rng.normal(0, rel_sigma * ref_std[col], len(df))
    out["p1"] = -(out["p2"] + out["p3"] + out["p4"])
    return out
