# Predictive Maintenance: Machine Failure & Failure-Type Prediction

End-to-end Classical Machine Learning project built using the **AI4I 2020 Predictive Maintenance Dataset** (UCI ML Repository).

## Project Goal
1. **Binary Early Warning:** Predict whether an industrial milling machine will fail before breakdown (handling heavy class imbalance + business cost optimization).
2. **Failure Mode Diagnosis:** Identify *which* specific failure mode is occurring (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).
3. **Production-Ready Pipeline:** Clean, leakage-free Scikit-Learn `Pipeline` + `ColumnTransformer`, full model comparison (Baseline → Linear/Logistic → SVM → Decision Tree → Random Forest → Gradient Boosting), error analysis, and an interactive prediction app.

## Project Structure
```text
predictive-maintenance-ml/
├── data/raw/          # Raw dataset (ai4i2020.csv)
├── notebooks/         # EDA & experimentation
├── src/               # Modular ML pipeline code
├── models/            # Saved trained pipelines
└── README.md
```

## Progress
- [x] Project scaffolding & Git setup
- [x] Milestone 1: Problem Framing, Dataset Audit & Leakage-Free Split
- [x] Milestone 2: EDA & Physics-Inspired Feature Engineering

## Key EDA Findings (Train Set Only)
- **Heavy Class Imbalance:** Only `3.39%` machine failures (`96.61%` healthy) → Accuracy is misleading; evaluate with **PR-AUC, F1, Precision/Recall, and Business Cost**.
- **Product Quality Signal (`Type`):** Low-quality parts (`L`: `4.08%`) fail **2x more often** than High-quality parts (`H`: `2.03%`).
- **Physics Features Beat Individual Sensors:**
  - `Temp_diff` (`-0.111`) beats both raw temperatures (`+0.086`, `+0.041`).
  - `Overstrain = Tool wear × Torque` (`+0.186`) nearly **2x** raw `Tool wear` (`+0.099`).
  - `Power = Torque × ω` (`+0.176`) over **4x** raw `Rotational speed` (`-0.040`).
- **Multicollinearity Detected:** `Torque` vs `RPM` = `-0.874`, `Air temp` vs `Process temp` = `+0.876` → requires scaling & regularization for linear/SVM models.

## Milestone 3: Baseline CV Results (5-Fold Stratified, Train Set Only)
Adding the 3 physics features (`Temp_diff`, `Power`, `Overstrain`) inside a leakage-free `Pipeline` boosted Logistic Regression F1 from `0.3119` → `0.3784`:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy Classifier (`most_frequent`) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0339 |
| Logistic Regression (default) | 0.7743 | 0.2510 | 0.3784 | 0.9141 | **0.5005** |
| Logistic Regression (`class_weight="balanced"`) | 0.1618 | **0.8415** | 0.2713 | 0.9233 | 0.4586 |

*Key Takeaway:* Even with physics features, linear models cap out at `PR-AUC ≈ 0.50` because failure rules (e.g., power extremes, combined thermal+speed thresholds) are **non-linear** → motivates SVM & Tree Ensembles in Milestone 4.
- [x] Milestone 3: Preprocessing Pipeline & Dummy/Linear Baseline
- [ ] Milestone 4: Model Showdown (Logistic, SVM, Decision Tree, RF, Gradient Boosting)
- [ ] Milestone 5: Hyperparameter Tuning, Cost-Sensitive Thresholding & Error Analysis
- [ ] Milestone 6: Failure-Mode Multiclass/Multilabel Extension & Interactive Demo App
