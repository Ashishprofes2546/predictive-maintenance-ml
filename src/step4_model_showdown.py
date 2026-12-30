"""Milestone 4: Full model showdown across Ch 4, 5, 6, and 7 on 5-fold Stratified CV."""

from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from step3_baselines import DATA_PATH, DROP_COLS, build_pipeline


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df["Machine failure"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Balanced Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000
        ),
        "SVC (RBF, balanced)": SVC(
            kernel="rbf", class_weight="balanced", random_state=42
        ),
        "Decision Tree (depth=6, balanced)": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=42
        ),
        "Random Forest (200 trees, balanced)": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["average_precision", "f1", "precision", "recall", "roc_auc"]

    results = []
    for name, model in models.items():
        pipe = build_pipeline(model)
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        results.append(
            {
                "Model": name,
                "Mean Precision": scores["test_precision"].mean(),
                "Mean Recall": scores["test_recall"].mean(),
                "Mean F1": scores["test_f1"].mean(),
                "Mean ROC-AUC": scores["test_roc_auc"].mean(),
                "Mean PR-AUC": scores["test_average_precision"].mean(),
            }
        )

    summary_df = (
        pd.DataFrame(results)
        .sort_values(by="Mean PR-AUC", ascending=False)
        .reset_index(drop=True)
    )
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
