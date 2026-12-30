"""Milestone 3: Leakage-free preprocessing pipeline and baseline model evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"
DROP_COLS = ["Machine failure", "UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temp_diff",
    "Power",
    "Overstrain",
]
CAT_COLS = ["Type"]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create mechanical & thermal physics features inside the pipeline."""
    out = df.copy()
    out["Temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power"] = (out["Rotational speed [rpm]"] * 2 * np.pi / 60) * out["Torque [Nm]"]
    out["Overstrain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def build_pipeline(model) -> Pipeline:
    """Build a leakage-free Feature Engineering -> Preprocessing -> Model pipeline."""
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    return Pipeline(
        [
            ("physics", FunctionTransformer(add_physics_features)),
            ("prep", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df["Machine failure"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipelines = {
        "Dummy Classifier": build_pipeline(DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1000)),
        "Balanced Logistic Regression": build_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["average_precision", "f1", "precision", "recall", "roc_auc"]

    results = []
    for name, pipe in pipelines.items():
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

    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
