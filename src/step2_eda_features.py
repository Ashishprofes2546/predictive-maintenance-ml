"""Milestone 2: Train-only EDA and physics-inspired feature engineering."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"
DROP_COLS = ["Machine failure", "UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific mechanical & thermal features without leaking target info."""
    out = df.copy()
    out["Temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power"] = (out["Rotational speed [rpm]"] * 2 * np.pi / 60) * out["Torque [Nm]"]
    out["Overstrain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df["Machine failure"]

    # Always split BEFORE any exploration or feature analysis
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = X_train.copy()
    train_df["Machine failure"] = y_train

    print("=== Summary Statistics (Train Only) ===")
    print(train_df.describe().T[["mean", "std", "min", "50%", "max"]])

    print("\n=== Failure Rate by Product Quality Type (%) ===")
    print((train_df.groupby("Type")["Machine failure"].mean() * 100).round(4))

    train_df = add_physics_features(train_df)

    print("\n=== Correlation with Machine Failure (Sorted by |corr|) ===")
    corr_matrix = train_df.corr(numeric_only=True)
    target_corr = corr_matrix["Machine failure"].drop("Machine failure")
    print(target_corr.reindex(target_corr.abs().sort_values(ascending=False).index).round(4))

    print("\n=== Key Multicollinearity Checks ===")
    print(f"Torque vs Rotational speed : {corr_matrix.loc['Torque [Nm]', 'Rotational speed [rpm]']:.4f}")
    print(f"Air temp vs Process temp   : {corr_matrix.loc['Air temperature [K]', 'Process temperature [K]']:.4f}")


if __name__ == "__main__":
    main()
