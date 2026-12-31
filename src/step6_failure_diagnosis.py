"""Milestone 6: Stage-2 Multilabel Failure-Mode Diagnosis (TWF, HDF, PWF, OSF)."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier

from step3_baselines import DATA_PATH, DROP_COLS, build_pipeline

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF"]  # RNF excluded: pure stochastic noise


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y_binary = df["Machine failure"]

    # Reuse identical stratified split indices from Milestones 1-5
    X_train, X_test, _, _ = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    Y_train_multi = df.loc[X_train.index, FAILURE_MODES]
    Y_test_multi = df.loc[X_test.index, FAILURE_MODES]

    multi_pipe = build_pipeline(
        MultiOutputClassifier(GradientBoostingClassifier(random_state=42))
    )
    multi_pipe.fit(X_train, Y_train_multi)

    Y_pred_multi = multi_pipe.predict(X_test)
    print("=== Stage-2 Multilabel Failure-Mode Diagnosis (Held-Out Test Set) ===")
    print(
        classification_report(
            Y_test_multi,
            Y_pred_multi,
            target_names=FAILURE_MODES,
            zero_division=0,
        )
    )

    # Also report per-mode PR-AUC (threshold-independent ranking quality)
    proba_list = multi_pipe.predict_proba(X_test)
    print("=== Per-Mode Test PR-AUC ===")
    for idx, mode in enumerate(FAILURE_MODES):
        mode_probs = proba_list[idx][:, 1]
        ap = average_precision_score(Y_test_multi[mode], mode_probs)
        print(f"  {mode}: PR-AUC = {ap:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(multi_pipe, MODELS_DIR / "failure_diagnoser.joblib")
    print(f"\nSaved Stage-2 diagnoser -> {MODELS_DIR / 'failure_diagnoser.joblib'}")


if __name__ == "__main__":
    main()
