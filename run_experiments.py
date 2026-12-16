"""Full experimental study.

  1. Ablation: what each enhancement adds (5 seeds, each with its own split)
  2. Class-balancing strategies compared (3 seeds)
  3. Classical ML baselines on the same splits
  4. Robustness: measurement noise + node-relabelling consistency
  5. Final model trained, evaluated on held-out test, saved to models/final

    python run_experiments.py            # uses reports/tuning_results.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance  # noqa: F401  (doc reference)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gridstab import config as C
from gridstab.data import (augment_permutations, consumer_permutations, load_raw,
                           permute_nodes, split, xy)
from gridstab.metrics import (add_gaussian_noise, classification_metrics,
                              permutation_consistency)
from gridstab.model import GridStabilityPipeline, HParams, PipelineConfig

OUT = C.REPORTS_DIR / "experiments"
OUT.mkdir(parents=True, exist_ok=True)


def tuned_hparams() -> HParams:
    path = C.REPORTS_DIR / "tuning_results.json"
    best = json.loads(path.read_text())[0]
    return HParams(**{k: (tuple(best[k]) if k == "hidden" else best[k])
                      for k in HParams().__dict__})


def evaluate(pipe, test, tta):
    proba = pipe.predict_proba(test, tta=tta)
    m = classification_metrics(test.y, proba)
    m["perm_consistency"] = permutation_consistency(
        lambda d: pipe.predict(d, tta=tta), test)
    return m


def summarise(rows, group="stage"):
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in (group, "seed") and
           pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(group, sort=False)[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


# --------------------------------------------------------------------- 1. ablation
def ablation(df, hp_best):
    default = HParams()
    stages = [
        ("Baseline ANN", PipelineConfig(features=list(C.RAW_FEATURES), scale=False,
                                        hparams=default), False),
        ("+ Preprocessing", PipelineConfig(hparams=default), False),
        ("+ Class balancing", PipelineConfig(balance="class_weight", hparams=default),
         False),
        ("+ Augmentation (6x)", PipelineConfig(balance="class_weight", augment=True,
                                               hparams=default), False),
        ("+ Symmetry TTA", None, True),   # re-uses the previous stage's model
        ("+ Tuned ANN (final)", PipelineConfig(balance="class_weight", augment=True,
                                               tta=True, hparams=hp_best), True),
    ]
    rows = []
    for seed in C.SEEDS:
        train, val, test = split(df, seed)
        prev = None
        for name, cfg, tta in stages:
            pipe = prev if cfg is None else GridStabilityPipeline(cfg).fit(train, val, seed)
            m = evaluate(pipe, test, tta)
            rows.append({"stage": name, "seed": seed, **m,
                         "train_seconds": pipe.train_seconds})
            prev = pipe
            print(f"[ablation] seed={seed} {name:24s} acc={m['accuracy']:.4f} "
                  f"f1={m['f1']:.4f} cons={m['perm_consistency']:.3f}", flush=True)
    return rows


# ----------------------------------------------------------- 2. balancing compare
def balancing(df, hp_best, seeds=C.SEEDS[:3]):
    rows = []
    for seed in seeds:
        train, val, test = split(df, seed)
        for strat in ["none", "class_weight", "smote", "undersample"]:
            cfg = PipelineConfig(balance=strat, augment=True, tta=True, hparams=hp_best)
            pipe = GridStabilityPipeline(cfg).fit(train, val, seed)
            m = evaluate(pipe, test, True)
            rows.append({"strategy": strat, "seed": seed, **m})
            print(f"[balance] seed={seed} {strat:12s} acc={m['accuracy']:.4f} "
                  f"recall={m['recall']:.4f} spec={m['specificity']:.4f}", flush=True)
    return rows


# --------------------------------------------------------------- 3. ML baselines
def sk_proba(model, df, tta):
    if not tta:
        return model.predict_proba(xy(df)[0])[:, 1]
    return np.mean([model.predict_proba(xy(permute_nodes(df, p))[0])[:, 1]
                    for p in consumer_permutations()], axis=0)


def baselines(df):
    models = {
        "Logistic Regression": lambda s: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)),
        "SVM (RBF)": lambda s: make_pipeline(
            StandardScaler(), SVC(probability=True, random_state=s)),
        "Random Forest": lambda s: RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=s),
        "Gradient Boosting": lambda s: HistGradientBoostingClassifier(random_state=s),
    }
    rows = []
    for seed in C.SEEDS:
        train, val, test = split(df, seed)
        tr = pd.concat([train, val])  # no early stopping needed -> use val too
        for name, make in models.items():
            for aug in (False, True):
                if aug and name == "SVM (RBF)":
                    continue  # O(n^2) kernel on 54k rows is impractical
                data = augment_permutations(tr) if aug else tr
                t0 = time.time()
                mdl = make(seed).fit(*xy(data))
                m = classification_metrics(test.y, sk_proba(mdl, test, aug))
                label = name + (" + aug/TTA" if aug else "")
                rows.append({"model": label, "seed": seed, **m,
                             "train_seconds": time.time() - t0})
                print(f"[baseline] seed={seed} {label:32s} acc={m['accuracy']:.4f}",
                      flush=True)
    return rows


# ----------------------------------------------------- 4/5. final model + robustness
def final_and_robustness(df, hp_best, seed=42):
    train, val, test = split(df, seed)
    final = GridStabilityPipeline(PipelineConfig(
        name="final", balance="class_weight", augment=True, tta=True,
        hparams=hp_best)).fit(train, val, seed)
    final.save(C.MODELS_DIR / "final")
    base = GridStabilityPipeline(PipelineConfig(
        name="baseline", features=list(C.RAW_FEATURES), scale=False,
        hparams=HParams())).fit(train, val, seed)
    base.save(C.MODELS_DIR / "baseline")

    proba = final.predict_proba(test)
    test_metrics = classification_metrics(test.y, proba)
    test_metrics["perm_consistency"] = permutation_consistency(final.predict, test)
    pd.DataFrame({"y_true": test.y, "p_unstable": proba,
                  "p_unstable_baseline": base.predict_proba(test)}).to_csv(
        OUT / "test_predictions.csv", index=False)

    ref_std = train[C.MODEL_FEATURES].std()
    noise_rows = []
    for sigma in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]:
        for name, pipe in [("Baseline ANN", base), ("Enhanced ANN", final)]:
            accs = []
            for rep in range(5):
                noisy = add_gaussian_noise(test, sigma, ref_std, seed=rep)
                accs.append(classification_metrics(test.y, pipe.predict_proba(noisy))
                            ["accuracy"])
            noise_rows.append({"model": name, "sigma": sigma,
                               "accuracy_mean": float(np.mean(accs)),
                               "accuracy_std": float(np.std(accs))})
        print(f"[noise] sigma={sigma}", flush=True)

    # Permutation feature importance (accuracy drop when one input is shuffled).
    rng = np.random.default_rng(seed)
    base_acc = test_metrics["accuracy"]
    imp = []
    for col in C.MODEL_FEATURES:
        drops = []
        for _ in range(5):
            shuffled = test.copy()
            shuffled[col] = rng.permutation(shuffled[col].values)
            if col in ("p2", "p3", "p4"):
                shuffled["p1"] = -(shuffled[["p2", "p3", "p4"]].sum(axis=1))
            drops.append(base_acc - classification_metrics(
                test.y, final.predict_proba(shuffled))["accuracy"])
        imp.append({"feature": col, "importance_mean": float(np.mean(drops)),
                    "importance_std": float(np.std(drops))})

    return {"test_metrics": test_metrics, "noise": noise_rows, "importance": imp,
            "n_params": int(final.model.count_params()),
            "train_seconds": final.train_seconds,
            "epochs_run": len(final.history["loss"])}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*",
                    default=["ablation", "balancing", "baselines", "final"])
    parts = ap.parse_args().only
    t0 = time.time()
    df = load_raw()
    if "baselines" in parts:
        bl = baselines(df)
        (OUT / "baselines_raw.json").write_text(json.dumps(bl, indent=1))
        summarise(bl, "model").to_csv(OUT / "baselines_summary.csv", index=False)
    if not set(parts) - {"baselines"}:
        return
    hp_best = tuned_hparams()
    print("Tuned hyperparameters:", hp_best, flush=True)

    if "ablation" in parts:
        abl = ablation(df, hp_best)
        (OUT / "ablation_raw.json").write_text(json.dumps(abl, indent=1))
        summarise(abl).to_csv(OUT / "ablation_summary.csv", index=False)

    if "balancing" in parts:
        bal = balancing(df, hp_best)
        (OUT / "balancing_raw.json").write_text(json.dumps(bal, indent=1))
        summarise(bal, "strategy").to_csv(OUT / "balancing_summary.csv", index=False)

    if "final" in parts:
        fin = final_and_robustness(df, hp_best)
        fin["hparams"] = {k: (list(v) if isinstance(v, tuple) else v)
                          for k, v in hp_best.__dict__.items()}
        (OUT / "final.json").write_text(json.dumps(fin, indent=1))
    print(f"Done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
