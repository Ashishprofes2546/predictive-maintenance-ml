# Predictive Maintenance: Two-Stage Machine Failure & Root-Cause Diagnosis

End-to-end Classical Machine Learning system built on the **AI4I 2020 Predictive Maintenance Dataset** (UCI ML Repository — 10,000 industrial milling machine telemetry records).

## System Architecture
```text
Raw Sensor Telemetry (6 features: Type, Air Temp, Process Temp, RPM, Torque, Tool Wear)
   │
   ▼  FunctionTransformer  ──► +3 Physics Features (Temp_diff, Power [W], Overstrain)
   ▼  ColumnTransformer    ──► StandardScaler (8 numeric) + OneHotEncoder (Type)
   │
   ├──► Stage 1: Binary Early Warning (Tuned Gradient Boosting + Cost-Optimal Threshold t = 0.03)
   │       └─ Minimizes asymmetric factory cost: FP = $200 inspection vs FN = $5,000 breakdown
   │
   └──► Stage 2: Root-Cause Diagnosis (MultiOutputClassifier on TWF / HDF / PWF / OSF)
           └─ Identifies exact failure mode + actionable maintenance recommendation
```

## Key Engineering Highlights
- **Zero Data Leakage:** Identified & dropped target-leaking failure sub-flags (`TWF/HDF/PWF/OSF/RNF`) and row IDs (`UDI`, `Product ID`); kept `Type` after EDA proved Low-quality parts (`L`: `4.08%`) fail **2x** more than High-quality parts (`H`: `2.03%`). Wrapped all feature engineering, scaling, and encoding inside a single Scikit-Learn `Pipeline`.
- **Physics-Inspired Features:** Engineered `Temp_diff`, `Power`, and `Overstrain`, jumping Logistic Regression F1 (`0.31 → 0.38`) and enabling **100% test recall** on Heat (`HDF`), Power (`PWF`), and Overstrain (`OSF`) failures.
- **Business Cost Optimization:** Swept Out-of-Fold probabilities (`X_train` only) to pick `t = 0.03`, slashing held-out test maintenance costs from **`$340,000` → `$41,000` (87.9% savings)** — saving an extra **`$34,000`** over the default `0.50` threshold without retraining.
- **Hybrid Safety Guard:** Post-mortem error analysis exposed that `TWF` (Tool Wear Failure) triggers stochastically across `200–240 min`; added a deterministic wear-threshold guard alongside ML probabilities in `src/predict.py`.

## Project Structure
```text
predictive-maintenance-ml/
├── assets/
│   ├── 01_eda_breakdowns_correlation.png
│   ├── 02_model_showdown.png
│   └── 03_best_model_evaluation.png
├── data/raw/ai4i2020.csv           # UCI AI4I 2020 dataset (10,000 rows)
├── src/
│   ├── step1_audit.py              # Dataset audit, leakage removal & stratified split
│   ├── step2_eda_features.py       # Train-only EDA & physics feature engineering
│   ├── step3_baselines.py          # Leakage-free Pipeline & Dummy/Logistic baselines
│   ├── step4_model_showdown.py     # Ch 4-7 model showdown (5-fold Stratified CV)
│   ├── step5_tune_and_evaluate.py  # Tuning, cost threshold, test eval & error analysis
│   ├── step6_failure_diagnosis.py  # Stage-2 multilabel failure-mode classifier
│   ├── generate_plots.py           # Reproducible README visualization generator
│   └── predict.py                  # Interactive two-stage inference CLI
├── models/model_metadata.json      # Tuned hyperparameters, thresholds & metrics
├── requirements.txt
└── README.md
```

## Milestones
- [x] Project scaffolding & Git setup
- [x] Milestone 1: Problem Framing, Dataset Audit & Leakage-Free Split
- [x] Milestone 2: EDA & Physics-Inspired Feature Engineering
- [x] Milestone 3: Preprocessing Pipeline & Dummy/Linear Baseline
- [x] Milestone 4: Model Showdown (Logistic, SVM, Decision Tree, RF, Gradient Boosting)
- [x] Milestone 5: Hyperparameter Tuning, Cost-Sensitive Thresholding & Error Analysis
- [x] Milestone 6: Failure-Mode Multilabel Diagnosis & Two-Stage Inference CLI

---

## EDA: Failure Breakdown & Feature Correlation (Train Set Only)
![Failure Breakdown and Feature Correlation](assets/01_eda_breakdowns_correlation.png)

---

## Stage 1: Model Progression (5-Fold Stratified CV on Train Set)
![Model Showdown Progression](assets/02_model_showdown.png)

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
![Winning Model Evaluation Dashboard](assets/03_best_model_evaluation.png)

- **Generalization:** `CV PR-AUC = 0.9090` → **`Test PR-AUC = 0.9036`** (`Test ROC-AUC = 0.9679`).
- **Cost Assumptions:** False Positive inspection = `$200`, False Negative unplanned breakdown = `$5,000`.

| Strategy | Threshold (`t`) | Precision | Recall | F1 | FP / FN | Total Cost | **Savings vs No-ML** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reactive Maintenance (No ML) | — | — | 0.0000 | — | `0 / 68` | `$340,000` | `$0` (0.0%) |
| Default Classifier | `0.5000` | **1.0000** | 0.7794 | 0.8760 | `0 / 15` | `$75,000` | `$265,000` (77.9%) |
| OOF F1-Optimal | `0.4510` | **1.0000** | 0.7941 | **0.8852** | `0 / 14` | `$70,000` | `$270,000` (79.4%) |
| **OOF Cost-Optimal** | **`0.0300`** | 0.3787 | **0.9412** | 0.5401 | `105 / 4` | **`$41,000`** | **`$299,000` (87.9%)** |

### Error Analysis (4 Remaining False Negatives on Test Set)
- **`HDF`, `PWF`, `OSF`:** **`0 missed` (100% caught!)**
- **`TWF`:** `3 missed` (stochastic wear-out across `200–240 min`)
- **Dataset Label Anomaly:** `1 missed` (`Machine failure = 1` with all 5 failure flags `= 0`)

---

## Stage 2: Multilabel Failure-Mode Diagnosis (Held-Out Test Set)
*(Excludes `RNF` — pure irreducible random failure noise.)*

| Failure Mode | Precision | Recall | F1 | **Test PR-AUC** | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PWF** (Power Failure) | **1.00** | **1.00** | **1.00** | **1.0000** | 13 |
| **OSF** (Overstrain Failure) | **1.00** | **1.00** | **1.00** | **1.0000** | 16 |
| **HDF** (Heat Dissipation) | 0.93 | 0.97 | **0.95** | **0.9906** | 29 |
| **TWF** (Tool Wear — stochastic) | 0.00 | 0.00 | 0.00 | 0.0477 | 10 |
| **Micro Average** | **0.97** | **0.84** | **0.90** | — | 68 |

---

## Quick Start
```bash
pip install -r requirements.txt

# 1. Train & evaluate Stage-1 detector (saves models/failure_detector.joblib)
python src/step5_tune_and_evaluate.py

# 2. Train & evaluate Stage-2 root-cause diagnoser (saves models/failure_diagnoser.joblib)
python src/step6_failure_diagnosis.py

# 3. Run two-stage inference demo (or pass --interactive for custom sensor inputs)
python src/predict.py
python src/predict.py --interactive
```
