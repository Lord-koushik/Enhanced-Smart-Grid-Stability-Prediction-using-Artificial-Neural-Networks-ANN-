"""ANN model, training pipeline (preprocessing + balancing + augmentation + TTA)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from . import config as C
from .data import augment_permutations, consumer_permutations, permute_nodes, xy


@dataclass
class HParams:
    hidden: tuple = (64, 32, 16)
    activation: str = "relu"
    dropout: float = 0.0
    l2: float = 0.0
    batchnorm: bool = False
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 200
    patience: int = 20


@dataclass
class PipelineConfig:
    name: str = "ann"
    features: list = field(default_factory=lambda: list(C.MODEL_FEATURES))
    scale: bool = True              # StandardScaler fitted on training data only
    augment: bool = False           # consumer-node permutation augmentation (train)
    balance: str = "none"           # none | class_weight | smote | undersample
    tta: bool = False               # average predictions over the 6 permutations
    threshold: float = 0.5
    hparams: HParams = field(default_factory=HParams)

    def to_dict(self):
        d = asdict(self)
        d["hparams"]["hidden"] = list(d["hparams"]["hidden"])
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        hp = dict(d.pop("hparams"))
        hp["hidden"] = tuple(hp["hidden"])
        return PipelineConfig(**d, hparams=HParams(**hp))


def build_ann(n_features: int, hp: HParams) -> tf.keras.Model:
    """Fully-connected feed-forward network with a sigmoid output."""
    reg = tf.keras.regularizers.l2(hp.l2) if hp.l2 > 0 else None
    inputs = tf.keras.Input(shape=(n_features,), name="grid_state")
    x = inputs
    for i, units in enumerate(hp.hidden):
        x = tf.keras.layers.Dense(units, kernel_regularizer=reg,
                                  use_bias=not hp.batchnorm, name=f"dense_{i}")(x)
        if hp.batchnorm:
            x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.Activation(hp.activation, name=f"act_{i}")(x)
        if hp.dropout > 0:
            x = tf.keras.layers.Dropout(hp.dropout, name=f"drop_{i}")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="p_unstable")(x)
    model = tf.keras.Model(inputs, outputs, name="grid_stability_ann")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=hp.lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                 tf.keras.metrics.AUC(name="auc")],
    )
    return model


def set_seed(seed: int):
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # pragma: no cover
        pass


class GridStabilityPipeline:
    """End-to-end: augmentation -> scaling -> balancing -> ANN -> (TTA) predict."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.scaler: StandardScaler | None = None
        self.model: tf.keras.Model | None = None
        self.history: dict | None = None
        self.train_seconds: float | None = None

    # ---------------------------------------------------------------- utils
    def _transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X).astype(np.float32) if self.scaler else X

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, val: pd.DataFrame, seed: int = 42,
            verbose: int = 0):
        cfg, hp = self.cfg, self.cfg.hparams
        set_seed(seed)
        tr = augment_permutations(train) if cfg.augment else train
        X, y = xy(tr, cfg.features)
        Xv, yv = xy(val, cfg.features)

        if cfg.scale:
            self.scaler = StandardScaler().fit(X)
        X, Xv = self._transform(X), self._transform(Xv)

        class_weight = None
        if cfg.balance == "class_weight":
            w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
            class_weight = {0: float(w[0]), 1: float(w[1])}
        elif cfg.balance == "smote":
            X, y = SMOTE(random_state=seed).fit_resample(X, y)
        elif cfg.balance == "undersample":
            X, y = RandomUnderSampler(random_state=seed).fit_resample(X, y)
        elif cfg.balance != "none":
            raise ValueError(f"Unknown balance strategy {cfg.balance}")

        self.model = build_ann(X.shape[1], hp)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=hp.patience,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=max(3, hp.patience // 3),
                                                 min_lr=1e-5),
        ]
        t0 = time.time()
        h = self.model.fit(X, y, validation_data=(Xv, yv), epochs=hp.epochs,
                           batch_size=hp.batch_size, class_weight=class_weight,
                           callbacks=callbacks, verbose=verbose, shuffle=True)
        self.train_seconds = time.time() - t0
        self.history = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        return self

    # -------------------------------------------------------------- predict
    def _predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = xy(df.assign(y=0) if "y" not in df else df, self.cfg.features)
        return self.model.predict(self._transform(X), batch_size=4096, verbose=0).ravel()

    def predict_proba(self, df: pd.DataFrame, tta: bool | None = None) -> np.ndarray:
        """P(unstable). With TTA, averages over all 6 consumer-node orderings."""
        tta = self.cfg.tta if tta is None else tta
        if not tta:
            return self._predict_raw(df)
        return np.mean([self._predict_raw(permute_nodes(df, p))
                        for p in consumer_permutations()], axis=0)

    def predict(self, df: pd.DataFrame, tta: bool | None = None) -> np.ndarray:
        return (self.predict_proba(df, tta) >= self.cfg.threshold).astype(int)

    # ------------------------------------------------------------- persist
    def save(self, directory: Path):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / "ann.keras")
        if self.scaler is not None:
            joblib.dump(self.scaler, directory / "scaler.joblib")
        (directory / "pipeline_config.json").write_text(
            json.dumps(self.cfg.to_dict(), indent=2))
        if self.history:
            (directory / "history.json").write_text(json.dumps(self.history))

    @classmethod
    def load(cls, directory: Path):
        directory = Path(directory)
        cfg = PipelineConfig.from_dict(
            json.loads((directory / "pipeline_config.json").read_text()))
        pipe = cls(cfg)
        pipe.model = tf.keras.models.load_model(directory / "ann.keras")
        sp = directory / "scaler.joblib"
        pipe.scaler = joblib.load(sp) if sp.exists() else None
        return pipe
