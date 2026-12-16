"""Random-search hyperparameter optimisation for the ANN.

Selection uses ONLY the validation split (test set is never touched).
Objective: validation log-loss of the symmetry-averaged (TTA) prediction.

    python tune.py --trials 20
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from gridstab import config as C
from gridstab.data import load_raw, split
from gridstab.model import GridStabilityPipeline, HParams, PipelineConfig

SPACE = {
    "hidden": [(64, 32, 16), (128, 64, 32), (256, 128, 64), (128, 128, 64, 32),
               (256, 256, 128, 64), (64, 64)],
    "activation": ["relu", "elu", "swish"],
    "dropout": [0.0, 0.1, 0.2],
    "l2": [0.0, 1e-5, 1e-4],
    "batchnorm": [False, True],
    "lr": [3e-4, 1e-3, 3e-3],
    "batch_size": [128, 256, 512],
}


def sample(rng):
    return {k: rng.choice(v) for k, v in SPACE.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--balance", default="class_weight")
    ap.add_argument("--out", default=str(C.REPORTS_DIR / "tuning_results.json"))
    args = ap.parse_args()

    df = load_raw()
    train, val, _test = split(df, args.seed)
    rng = random.Random(args.seed)
    results = []
    for t in range(args.trials):
        # trial 0 = default architecture, the rest are random samples
        params = sample(rng) if t else {k: getattr(HParams(), k) for k in SPACE}
        hp = HParams(**{k: params[k] for k in SPACE}, epochs=300, patience=25)
        cfg = PipelineConfig(name=f"trial_{t}", augment=True, balance=args.balance,
                             tta=True, hparams=hp)
        pipe = GridStabilityPipeline(cfg).fit(train, val, seed=args.seed)
        p = pipe.predict_proba(val)
        res = {"trial": t, **{k: (list(v) if isinstance(v, tuple) else v)
                               for k, v in hp.__dict__.items()},
               "val_logloss": float(log_loss(val.y, np.clip(p, 1e-7, 1 - 1e-7))),
               "val_accuracy": float(accuracy_score(val.y, p >= 0.5)),
               "epochs_run": len(pipe.history["loss"]),
               "train_seconds": round(pipe.train_seconds, 1)}
        results.append(res)
        print(json.dumps(res), flush=True)

    results.sort(key=lambda r: (r["val_logloss"], -r["val_accuracy"]))
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("BEST:", json.dumps(results[0]))


if __name__ == "__main__":
    main()
