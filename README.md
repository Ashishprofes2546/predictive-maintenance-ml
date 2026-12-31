# Predictive Maintenance: Machine Failure & Failure-Type Prediction

End-to-end Classical Machine Learning project built on the **AI4I 2020 Predictive Maintenance Dataset** (UCI ML Repository — 10,000 industrial milling machine telemetry records).

## Highlights
- **Leakage-Free Engineering:** Caught & eliminated target leakage (`TWF/HDF/PWF/OSF/RNF` sub-flags) and wrapped physics feature creation + scaling + encoding inside a single Scikit-Learn `Pipeline` + `ColumnTransformer`.
- **Physics-Inspired Feature Engineering:** Engineered `Temp_diff`, `Power`, and `Overstrain` — lifting Linear baseline F1 (`0.31 → 0.38`) and enabling **100% recall on Heat (`HDF`), Power (`PWF`), and Overstrain (`OSF`) failures** on the held-out test set.
- **Business Cost Optimization:** Swept Out-of-Fold probabilities (`X_train` only) to minimize asymmetric factory cost (`FP = $200` inspection vs `FN = $5,000` breakdown), cutting held-out test maintenance cost from **`$340,000` → `$41,000` (87.9% savings)** — saving an extra **`$34,000`** over the default `0.50` threshold without retraining.

## Project Structure
```text
predictive-maintenance-ml/
├── data/raw/                       # Raw dataset (ai4i2020.csv)
├── src/
│   ├── step1_audit.py              # Dataset audit, leakage removal & stratified split
│   ├── step2_eda_features.py       # Train-only EDA & physics feature engineering
│   ├── step3_baselines.py          # Leakage-free Pipeline & Dummy/Logistic baselines
│   ├── step4_model_showdown.py     # Ch 4-7 model showdown (5-fold Stratified CV)
│   └── step5_tune_and_evaluate.py  # Tuning, cost threshold, test eval & error analysis
├── models/                         # Saved pipeline metadata & serialized artifacts
└── README.md
```

## Milestones
- [x] Project scaffolding & Git setup
- [x] Milestone 1: Problem Framing, Dataset Audit & Leakage-Free Split
- [x] Milestone 2: EDA & Physics-Inspired Feature Engineering
- [x] Milestone 3: Preprocessing Pipeline & Dummy/Linear Baseline
- [x] Milestone 4: Model Showdown (Logistic, SVM, Decision Tree, RF, Gradient Boosting)
- [x] Milestone 5: Hyperparameter Tuning, Cost-Sensitive Thresholding & Error Analysis
- [ ] Milestone 6: Failure-Mode Multiclass Diagnosis & Interactive Demo App

---

## Key EDA Findings (Train Set Only)
- **Heavy Class Imbalance:** Only `3.39%` machine failures (`96.61%` healthy) → Accuracy is misleading; evaluated with **PR-AUC, F1, Precision/Recall, and Business Cost**.
- **Product Quality Signal (`Type`):** Low-quality parts (`L`: `4.08%`) fail **2x more often** than High-quality parts (`H`: `2.03%`).
- **Physics Features Beat Individual Sensors:**
  - `Temp_diff` (`-0.111`) beats both raw temperatures (`+0.086`, `+0.041`).
  - `Overstrain = Tool wear × Torque` (`+0.186`) nearly **2x** raw `Tool wear` (`+0.099`).
  - `Power = Torque × ω` (`+0.176`) over **4x** raw `Rotational speed` (`-0.040`).
- **Multicollinearity Detected:** `Torque` vs `RPM` = `-0.874`, `Air temp` vs `Process temp` = `+0.876`.

---

## Model Progression (5-Fold Stratified CV on Train Set)

| Rank | Model | Precision | Recall | F1 | ROC-AUC | **PR-AUC** |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Gradient Boosting** *(Winner)* | 0.9576 | 0.8303 | **0.8894** | **0.9821** | **0.9103** |
| 2 | Random Forest (`200 trees, balanced`) | **0.9702** | 0.7563 | 0.8491 | 0.9735 | 0.8876 |
| 3 | Hist Gradient Boosting | 0.9385 | 0.7786 | 0.8509 | 0.9762 | 0.8815 |
| 4 | Decision Tree (`depth=6, balanced`) | 0.4010 | **0.8857** | 0.5517 | 0.9168 | 0.7908 |
| 5 | SVC (`RBF, balanced`) | 0.3086 | 0.8707 | 0.4552 | 0.9620 | 0.6825 |
| 6 | Logistic Regression (default) | 0.7743 | 0.2510 | 0.3784 | 0.9141 | 0.5005 |
| 7 | Balanced Logistic Regression | 0.1618 | 0.8415 | 0.2713 | 0.9233 | 0.4586 |
| 8 | Dummy Classifier | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0339 |

---

## Final Held-Out Test Evaluation & Business Impact (`2,000` Unseen Rows)
- **Tuned Gradient Boosting Generalization:** `CV PR-AUC = 0.9090` → **`Test PR-AUC = 0.9036`** (`Test ROC-AUC = 0.9679`) — virtually zero overfitting!
- **Cost Assumptions:** Inspection (`FP`) = `$200`, Unplanned Breakdown (`FN`) = `$5,000`.

| Strategy | Threshold (`t`) | Precision | Recall | F1 | FP / FN | Total Cost | **Savings vs No-ML** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reactive Maintenance (No ML) | — | — | 0.0000 | — | `0 / 68` | `$340,000` | `$0` (0.0%) |
| Default Classifier | `0.5000` | **1.0000** | 0.7794 | 0.8760 | `0 / 15` | `$75,000` | `$265,000` (77.9%) |
| OOF F1-Optimal | `0.4510` | **1.0000** | 0.7941 | **0.8852** | `0 / 14` | `$70,000` | `$270,000` (79.4%) |
| **OOF Cost-Optimal** | **`0.0300`** | 0.3787 | **0.9412** | 0.5401 | `105 / 4` | **`$41,000`** | **`$299,000` (87.9%)** |

### Error Analysis (Post-Mortem on the 4 Remaining False Negatives)
Inspecting the `4 / 68` missed test failures against ground-truth failure mode flags revealed:
- **Heat Dissipation (`HDF`), Power (`PWF`), Overstrain (`OSF`):** **`0 missed` (100% caught!)** — validates the engineered physics features.
- **Tool Wear (`TWF`):** `3 missed` — tool replacement/failure in AI4I 2020 occurs stochastically across a 200–240 min window.
- **Raw Dataset Label Anomaly:** `1 missed` — known UCI AI4I edge case where `Machine failure = 1` despite all 5 failure mode flags (`TWF..RNF`) being `0`.
