"""Milestone 5: Hyperparameter tuning, cost-sensitive thresholding, final test evaluation & error analysis."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from step3_baselines import DATA_PATH, DROP_COLS, build_pipeline

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
COST_FP = 200    # Unnecessary inspection cost ($)
COST_FN = 5000   # Unplanned machine breakdown cost ($)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df["Machine failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_pipe = build_pipeline(GradientBoostingClassifier(random_state=42))

    param_dist = {
        "model__n_estimators": [100, 150, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
        "model__max_depth": [3, 4, 5],
        "model__min_samples_leaf": [1, 3, 5, 10],
        "model__subsample": [0.8, 1.0],
    }

    random_search = RandomizedSearchCV(
        base_pipe,
        param_distributions=param_dist,
        n_iter=10,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    best_pipeline = random_search.best_estimator_

    print(f"Best CV PR-AUC: {random_search.best_score_:.4f}")
    print(f"Best Params   : {random_search.best_params_}")

    # Step 2: Out-of-fold probabilities on X_train ONLY (zero test leakage)
    oof_probs = cross_val_predict(
        best_pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    # Step 3a: F1-optimal threshold on OOF
    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_f1_idx = int(np.argmax(f1_scores))
    best_f1_t = float(thresholds[best_f1_idx])

    # Step 3b: Business cost-optimal threshold on OOF
    best_cost_t, min_oof_cost = 0.50, float("inf")
    for t in np.arange(0.02, 0.95, 0.01):
        preds = (oof_probs >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_train, preds).ravel()
        cost = int(fp * COST_FP + fn * COST_FN)
        if cost < min_oof_cost:
            min_oof_cost = cost
            best_cost_t = float(round(t, 2))

    print(f"\nOOF F1-Optimal Threshold   : {best_f1_t:.4f} (OOF F1: {f1_scores[best_f1_idx]:.4f})")
    print(f"OOF Cost-Optimal Threshold : {best_cost_t:.2f} (OOF Min Cost: ${min_oof_cost:,})")

    # Step 4: Final ONE-TIME evaluation on held-out X_test
    test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    test_pr_auc = average_precision_score(y_test, test_probs)
    test_roc_auc = roc_auc_score(y_test, test_probs)
    no_ml_cost = int(y_test.sum() * COST_FN)

    print("\n=== FINAL HELD-OUT TEST EVALUATION ===")
    print(f"Test PR-AUC : {test_pr_auc:.4f} | Test ROC-AUC: {test_roc_auc:.4f}")
    print(f"Reactive Maintenance (No ML) Cost: ${no_ml_cost:,} ({int(y_test.sum())} breakdowns)")

    operating_points = [
        ("Default", 0.50),
        ("F1-Optimal", best_f1_t),
        ("Cost-Optimal", best_cost_t),
    ]
    test_summary = {}
    for label, t in operating_points:
        preds = (test_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = int(fp * COST_FP + fn * COST_FN)
        saved = no_ml_cost - cost
        prc = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        print(
            f"{label:12s} (t={t:.4f}) | P={prc:.4f} R={rec:.4f} F1={f1:.4f} "
            f"| FP={fp:3d} FN={fn:2d} | Cost=${cost:,} | Saved=${saved:,} ({saved/no_ml_cost*100:.1f}%)"
        )
        test_summary[label] = {
            "threshold": round(t, 4),
            "precision": round(float(prc), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "fp": int(fp),
            "fn": int(fn),
            "cost_usd": cost,
            "saved_usd": saved,
        }

    # Step 5: Error Analysis on Cost-Optimal False Negatives
    test_preds_cost = (test_probs >= best_cost_t).astype(int)
    fn_idx = X_test.index[(y_test == 1) & (test_preds_cost == 0)]
    failure_flags = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    missed_breakdown = df.loc[fn_idx, failure_flags].sum()
    unlabeled_anomalies = int((df.loc[fn_idx, failure_flags].sum(axis=1) == 0).sum())

    print("\n=== ERROR ANALYSIS (Cost-Optimal False Negatives) ===")
    print(f"Total missed failures: {len(fn_idx)} / {int(y_test.sum())}")
    print(missed_breakdown)
    print(f"Label anomalies (Machine failure=1 with all 5 sub-flags=0): {unlabeled_anomalies}")

    # Save trained pipeline & metadata for production / demo app
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODELS_DIR / "failure_detector.joblib")
    metadata = {
        "model": "GradientBoostingClassifier",
        "best_params": random_search.best_params_,
        "cv_pr_auc": round(float(random_search.best_score_), 4),
        "test_pr_auc": round(float(test_pr_auc), 4),
        "test_roc_auc": round(float(test_roc_auc), 4),
        "best_f1_threshold": round(best_f1_t, 4),
        "best_cost_threshold": best_cost_t,
        "cost_assumptions_usd": {"fp_inspection": COST_FP, "fn_breakdown": COST_FN},
        "no_ml_test_cost_usd": no_ml_cost,
        "test_operating_points": test_summary,
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nSaved pipeline -> {MODELS_DIR / 'failure_detector.joblib'}")
    print(f"Saved metadata -> {MODELS_DIR / 'model_metadata.json'}")


if __name__ == "__main__":
    main()
