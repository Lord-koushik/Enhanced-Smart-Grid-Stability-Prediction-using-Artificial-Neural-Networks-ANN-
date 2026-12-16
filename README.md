# Enhanced Smart Grid Stability Prediction using Artificial Neural Networks

**Python · TensorFlow/Keras · scikit-learn · imbalanced-learn · Power Systems**

An ANN that classifies whether a decentralised smart grid is **stable or unstable** from its operating parameters. The model gets more accurate and more robust through preprocessing, class balancing, **physics-aware data augmentation**, **symmetry-based test-time augmentation (TTA)** and hyperparameter optimisation.

| | Baseline ANN | **Enhanced ANN (final)** |
|---|---|---|
| Test accuracy (5 seeds/splits) | 95.51 ± 0.63 % | **98.64 ± 0.39 %** |
| Test error rate | 4.49 % | **1.36 % (−70 %)** |
| F1 / MCC / ROC-AUC | 0.965 / 0.903 / 0.992 | **0.989 / 0.971 / 0.999** |
| Same answer for physically identical grids | 90.7 % | **100 %** |
| Accuracy with 10 % input noise (seed 42) | 94.46 % | **96.59 %** |

Best single split (seed 42): **99.00 % accuracy**, recall on unstable grids 99.5 %, ROC-AUC 0.9992.

![ablation](reports/figures/ablation_error_rate.png)

---

## 1. Problem & data

The **Decentral Smart Grid Control (DSGC)** concept ties the electricity price to the grid frequency, so producers and consumers react to price changes and help keep the grid balanced. Whether a grid stays stable depends on how quickly each participant reacts and how strongly they respond to price.

The dataset is the UCI *Electrical Grid Stability Simulated Data* (Arzamasov, 2018, CC BY 4.0). It has 10,000 simulations of a **4-node star grid**: one producer at the centre (node 1) and three consumers (nodes 2–4).

| Inputs | Meaning |
|---|---|
| `tau1–tau4` | reaction time of each participant (0.5–10 s) |
| `p1–p4` | nominal power; p2–p4 consumed ∈ [−2, −0.5], p1 = −(p2+p3+p4) |
| `g1–g4` | price-elasticity coefficient γ (0.05–1 s⁻¹) |
| **Target** `stabf` | *stable* / *unstable*. It comes from `stab`, the largest real part of the characteristic-equation roots (> 0 ⇒ unstable) |

Classes are 63.8 % unstable and 36.2 % stable.

## 2. Pipeline

```
raw CSV ─► validation ─► stratified split (70/10/20, on ORIGINAL sims)
        ─► train-only augmentation (×6 node permutations)
        ─► drop collinear p1 + leakage column stab ─► StandardScaler (fit on train)
        ─► class balancing (class weights | SMOTE | undersampling)
        ─► ANN (Adam, BCE, L2, EarlyStopping, ReduceLROnPlateau)
        ─► symmetry TTA: average P(unstable) over all 6 node orderings
```

**Key ideas**

1. **Leakage-safe preprocessing.** `p1` is an exact linear combination of `p2–p4`, so it is dropped. `stab` defines the label, so it is excluded from the inputs. The data is split *before* augmentation, so no permuted copy of a test grid can end up in training. The scaler is fitted on training data only.
2. **Physics-aware augmentation.** In a star topology every consumer is coupled to the producer in the same way. Relabelling consumers 2–4 therefore gives the *same physical system with the same stability*. Each training simulation yields all 3! = 6 orderings, so 7,000 training simulations become 42,000 valid samples.
3. **Symmetry TTA.** At inference the model scores all 6 orderings and averages them. This works as a free 6-member ensemble and guarantees identical predictions for physically identical grids.
4. **Class balancing.** Class weights, SMOTE and random undersampling are compared on equal terms.
5. **Hyperparameter optimisation.** A 20-trial random search over depth/width, activation, dropout, L2, batch norm, learning rate and batch size, selected on **validation log-loss only**. Winner: `256-128-64`, swish, L2 = 1e-4, Adam lr = 3e-4, batch 512, 44k parameters.

## 3. Results

All numbers are on held-out test sets (2,000 simulations each). They are averaged over **5 seeds, each with its own train/val/test split**.

### 3.1 Ablation: what each step adds

| Stage (cumulative) | Accuracy % | F1 | MCC | ROC-AUC | Recall (unstable) | Specificity (stable) | Symmetry consistency |
|---|---|---|---|---|---|---|---|
| Baseline ANN (12 raw unscaled inputs) | 95.51 ± 0.63 | 0.9648 | 0.9030 | 0.9920 | 0.9630 | 0.9412 | 0.907 |
| + Preprocessing | 95.58 ± 0.33 | 0.9654 | 0.9042 | 0.9921 | 0.9672 | 0.9356 | 0.897 |
| + Class balancing (class weights) | 95.52 ± 0.36 | 0.9647 | 0.9034 | 0.9921 | 0.9607 | 0.9456 | 0.892 |
| + Augmentation (6×) | 97.41 ± 0.39 | 0.9796 | 0.9444 | 0.9974 | 0.9732 | 0.9757 | 0.943 |
| + Symmetry TTA | 98.07 ± 0.56 | 0.9848 | 0.9585 | 0.9983 | 0.9807 | 0.9807 | **1.000** |
| **+ Tuned ANN (final)** | **98.64 ± 0.39** | **0.9893** | **0.9706** | **0.9990** | **0.9893** | **0.9812** | **1.000** |

What the ablation shows:
- Preprocessing mainly **halves the run-to-run variance** (std 0.63 → 0.33).
- Class weighting on its own does not raise accuracy. It does shift errors toward the minority *stable* class (specificity 93.6 → 94.6 %).
- The big gains come from **using the physics**: augmentation plus TTA cut the error rate from 4.4 % to 1.9 %. Tuning brings it down to 1.36 %.

### 3.2 Class-balancing strategies (final architecture, 3 seeds)

| Strategy | Accuracy % | Recall (unstable) | Specificity (stable) | MCC |
|---|---|---|---|---|
| None | 98.52 ± 0.53 | 0.9898 | 0.9770 | 0.9679 |
| Class weights | 98.57 ± 0.51 | 0.9898 | 0.9784 | 0.9690 |
| SMOTE | 98.52 ± 0.63 | 0.9882 | 0.9797 | 0.9679 |
| Random undersampling | 98.73 ± 0.38 | 0.9877 | **0.9866** | **0.9727** |

The imbalance here is mild (64/36), so every strategy lands within run-to-run noise on accuracy. Undersampling gives the most even per-class recall (98.8 % / 98.7 %). Class weights are used in the final model because they were chosen before testing and keep all the data.

### 3.3 Enhanced ANN vs classical ML (same 5 splits)

| Model | Accuracy % |
|---|---|
| Logistic Regression | 81.28 ± 0.80 |
| Random Forest | 92.08 ± 0.61 |
| Random Forest + aug/TTA | 93.71 ± 0.89 |
| Gradient Boosting | 94.17 ± 0.62 |
| Gradient Boosting + aug/TTA | 95.64 ± 0.60 |
| SVM (RBF) | 96.06 ± 0.53 |
| **Enhanced ANN** | **98.64 ± 0.39** |

The symmetry tricks help the tree models too, but the ANN still roughly halves the error of the best classical model.

![comparison](reports/figures/model_comparison.png)

### 3.4 Robustness & interpretability

| Gaussian input noise, seed-42 test set (σ, % of feature std) | 0 | 5 | 10 | 20 |
|---|---|---|---|---|
| Baseline ANN | 95.50 | 95.55 | 94.46 | 91.35 |
| Enhanced ANN | **99.00** | **98.19** | **96.59** | **93.01** |

| | |
|---|---|
| ![noise](reports/figures/noise_robustness.png) | ![importance](reports/figures/feature_importance.png) |

**Permutation importance** shows that stability is driven by **reaction times τ** and **price elasticities γ**. The nominal powers `p` carry almost no information, which matches the published analyses of this dataset. Higher τ and higher γ both push the grid toward instability (see `reports/figures/eda_overview.png`).

Other figures: `confusion_matrix.png`, `roc_pr_curves.png`, `training_curves.png` in `reports/figures/`.

## 4. Project structure

```
smart-grid-stability-ann/
├── data/raw/Data_for_UCI_named.csv      UCI dataset (CC BY 4.0)
├── src/gridstab/
│   ├── config.py                        paths, feature names, seeds
│   ├── data.py                          load/validate, leakage-safe split, permutation augmentation
│   ├── model.py                         ANN builder + GridStabilityPipeline (fit / TTA predict / save / load)
│   └── metrics.py                       metrics, symmetry-consistency test, noise injection
├── tune.py                              random-search hyperparameter optimisation
├── run_experiments.py                   ablation, balancing study, baselines, robustness, final model
├── make_figures.py                      renders reports/figures/*.png
├── train.py                             train one configuration
├── predict.py                           CLI inference with the saved model
├── notebooks/Smart_Grid_Stability_ANN.ipynb   executed walkthrough
├── models/final/                        trained model (ann.keras, scaler.joblib, config, history)
├── models/baseline/                     baseline ANN for comparison
├── reports/tuning_results.json          all 20 tuning trials
├── reports/experiments/                 raw + summary results (CSV/JSON), test predictions
└── tests/test_data.py                   unit tests (split leakage, augmentation physics)
```

## 5. How to run

```bash
pip install -r requirements.txt
python -m pytest -q                       # 3 tests

# Use the trained model
python predict.py --tau 2.96 3.08 8.38 9.78 --p -0.78 -1.26 -1.72 --g 0.65 0.86 0.89 0.96
python predict.py --csv new_states.csv --out predictions.csv

# Reproduce everything (CPU, ~1.5 h on 2 cores; much faster with more cores/GPU)
python tune.py --trials 20                # ~35 min
python run_experiments.py                 # ablation, balancing, baselines, final model
python make_figures.py
python train.py                           # single run of the final configuration (~3 min)
```

Open `notebooks/Smart_Grid_Stability_ANN.ipynb` for the step-by-step walkthrough. It also runs on Google Colab after uploading the folder.

## 6. Limitations & next steps

- The data is **simulated** for a single 4-node star topology with fixed coupling, damping and averaging time. Real deployment would need retraining on PMU/SCADA measurements.
- For larger, meshed grids, a **graph neural network** would build the same permutation symmetry directly into the architecture. TTA and augmentation are the "data-level" version of that idea.
- `stab` could also be regressed directly, as a multi-task output, to give a stability *margin* and not just a class.

## References

- V. Arzamasov, K. Böhm, P. Jochem, "Towards Concise Models of Grid Stability," IEEE SmartGridComm, 2018.
- B. Schäfer et al., "Taming instabilities in power grid networks by decentralized control," *Eur. Phys. J. Special Topics* 225 (2016) 569–582.
- Dataset: Arzamasov, V. (2018). *Electrical Grid Stability Simulated Data*. UCI ML Repository. https://doi.org/10.24432/C5PG66 (CC BY 4.0).
