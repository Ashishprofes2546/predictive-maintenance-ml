"""Milestone 1: Dataset audit and leakage-free stratified train/test split."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"

DROP_COLS = [
    "Machine failure",  # Target
    "UDI",              # Row ID (no predictive value)
    "Product ID",       # Unique serial ID (no predictive value)
    "TWF",              # Target leakage (failure mode flag)
    "HDF",              # Target leakage (failure mode flag)
    "PWF",              # Target leakage (failure mode flag)
    "OSF",              # Target leakage (failure mode flag)
    "RNF",              # Target leakage (failure mode flag)
]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values per column:\n", df.isnull().sum())
    print("\nColumn dtypes:\n", df.dtypes)

    overall_fail_pct = df["Machine failure"].mean() * 100
    print(f"\nOverall Machine failure rate: {overall_fail_pct:.4f}%")

    X = df.drop(columns=DROP_COLS)
    y = df["Machine failure"]

    print(f"\nClean X shape: {X.shape}")
    print(f"Features kept ({len(X.columns)}): {list(X.columns)}")
    print(f"y shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_fail_pct = (y_train.sum() / len(y_train)) * 100
    test_fail_pct = (y_test.sum() / len(y_test)) * 100

    print(f"\nTrain shape: {X_train.shape} | Failure rate: {train_fail_pct:.4f}%")
    print(f"Test  shape: {X_test.shape} | Failure rate: {test_fail_pct:.4f}%")


if __name__ == "__main__":
    main()
