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
- [ ] Milestone 2: EDA & Physics-Inspired Feature Engineering
- [ ] Milestone 3: Preprocessing Pipeline & Dummy/Linear Baseline
- [ ] Milestone 4: Model Showdown (Logistic, SVM, Decision Tree, RF, Gradient Boosting)
- [ ] Milestone 5: Hyperparameter Tuning, Cost-Sensitive Thresholding & Error Analysis
- [ ] Milestone 6: Failure-Mode Multiclass/Multilabel Extension & Interactive Demo App
