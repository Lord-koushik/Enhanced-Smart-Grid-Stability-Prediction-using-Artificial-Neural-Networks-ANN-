"""Train a single model configuration and print test metrics.

    python train.py                       # final config (tuned hyperparameters)
    python train.py --no-augment --balance none --no-tta   # plain ANN
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from gridstab import config as C
from gridstab.data import load_raw, split
from gridstab.metrics import classification_metrics, permutation_consistency
from gridstab.model import GridStabilityPipeline, HParams, PipelineConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--balance", default="class_weight",
                    choices=["none", "class_weight", "smote", "undersample"])
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--default-hparams", action="store_true",
                    help="ignore reports/tuning_results.json")
    ap.add_argument("--save", default=None, help="directory to save the model")
    args = ap.parse_args()

    hp = HParams()
    tuned = C.REPORTS_DIR / "tuning_results.json"
    if tuned.exists() and not args.default_hparams:
        best = json.loads(tuned.read_text())[0]
        hp = HParams(**{k: (tuple(best[k]) if k == "hidden" else best[k])
                        for k in HParams().__dict__})
    cfg = PipelineConfig(balance=args.balance, augment=not args.no_augment,
                         tta=not args.no_tta, hparams=hp)
    print("Config:", json.dumps(cfg.to_dict(), indent=1))

    train, val, test = split(load_raw(), args.seed)
    pipe = GridStabilityPipeline(cfg).fit(train, val, seed=args.seed, verbose=2)
    m = classification_metrics(test.y, pipe.predict_proba(test))
    m["perm_consistency"] = permutation_consistency(pipe.predict, test)
    print(json.dumps({k: round(float(v), 4) for k, v in m.items()}, indent=1))
    if args.save:
        pipe.save(args.save)
        print("saved to", args.save)


if __name__ == "__main__":
    main()
