"""Generate publication-quality visual charts for the GitHub README."""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

import step3_baselines  # noqa: F401
from step3_baselines import DATA_PATH, DROP_COLS, add_physics_features

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
MODELS_DIR = ROOT_DIR / "models"

COST_FP = 200
COST_FN = 5000

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFA"


def plot_01_eda_breakdowns_and_corr(df: pd.DataFrame, X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Graph 1: Failure mode breakdown, product quality risk & physics correlation heatmap."""
    train_df = add_physics_features(X_train.copy())
    train_df["Machine failure"] = y_train

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.35]})

    # Left: Failure mode counts on train set (showing root-cause distribution)
    modes = ["HDF", "OSF", "PWF", "TWF", "RNF"]
    mode_labels = [
        "HDF\n(Heat)",
        "OSF\n(Overstrain)",
        "PWF\n(Power)",
        "TWF\n(Tool Wear)",
        "RNF\n(Random)",
    ]
    mode_counts = df.loc[X_train.index, modes].sum().values
    palette = ["#E63946", "#F77F00", "#457B9D", "#2A9D8F", "#8D99AE"]

    bars = axes[0].bar(mode_labels, mode_counts, color=palette, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Failure Breakdown by Mode (Train Set, n=8,000)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_ylabel("Failure Count", fontsize=11)
    axes[0].set_ylim(0, max(mode_counts) * 1.22)

    for bar, val in zip(bars, mode_counts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Inset text box with Type failure rates
    type_rates = train_df.groupby("Type")["Machine failure"].mean() * 100
    note = (
        "Failure Rate by Quality Type:\n"
        f"• Low (L):    {type_rates['L']:.2f}% (2x High!)\n"
        f"• Medium (M): {type_rates['M']:.2f}%\n"
        f"• High (H):   {type_rates['H']:.2f}%"
    )
    axes[0].text(
        0.97,
        0.95,
        note,
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF8E7", edgecolor="#D4A373"),
    )

    # Right: Correlation heatmap (raw + engineered physics features)
    short_names = {
        "Air temperature [K]": "Air Temp",
        "Process temperature [K]": "Process Temp",
        "Rotational speed [rpm]": "RPM",
        "Torque [Nm]": "Torque",
        "Tool wear [min]": "Tool Wear",
        "Temp_diff": "Temp_diff*",
        "Power": "Power*",
        "Overstrain": "Overstrain*",
        "Machine failure": "Failure (y)",
    }
    corr = train_df[list(short_names.keys())].rename(columns=short_names).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        annot_kws={"size": 8.5},
        ax=axes[1],
    )
    axes[1].set_title("Sensor & Engineered Physics Features (*) Correlation", fontsize=12, fontweight="bold", pad=12)
    plt.setp(axes[1].get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle("Milestone 1–2: Failure Breakdown & Feature Correlation (Train Only)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = ASSETS_DIR / "01_eda_breakdowns_correlation.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_02_model_showdown() -> None:
    """Graph 2: Model progression across Ch 3-7 (5-fold Stratified CV)."""
    data = [
        ("Dummy Classifier\n(Ch 3)", 0.0339, 0.0000),
        ("Balanced LogReg\n(Ch 4)", 0.4586, 0.2713),
        ("Logistic Regression\n(Ch 4)", 0.5005, 0.3784),
        ("SVC — RBF Kernel\n(Ch 5)", 0.6825, 0.4552),
        ("Decision Tree\n(Ch 6)", 0.7908, 0.5517),
        ("Hist Gradient Boosting\n(Ch 7)", 0.8815, 0.8509),
        ("Random Forest\n(Ch 7 Bagging)", 0.8876, 0.8491),
        ("Gradient Boosting\n(Ch 7 Winner)", 0.9103, 0.8894),
    ]
    models = [d[0] for d in data]
    pr_aucs = [d[1] for d in data]
    f1s = [d[2] for d in data]

    y = np.arange(len(models))
    h = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bars_pr = ax.barh(y + h / 2, pr_aucs, height=h, label="Mean PR-AUC (Primary)", color="#1D3557", edgecolor="black", linewidth=0.5)
    bars_f1 = ax.barh(y - h / 2, f1s, height=h, label="Mean F1 Score", color="#2A9D8F", edgecolor="black", linewidth=0.5)

    # Highlight winning model bars
    bars_pr[-1].set_color("#E63946")
    bars_f1[-1].set_color("#F4A261")

    for bar, val in zip(bars_pr, pr_aucs):
        ax.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    for bar, val in zip(bars_f1, f1s):
        ax.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("5-Fold Stratified CV Score (Train Set Only)", fontsize=11, fontweight="bold")
    ax.set_title("Milestone 3–4: Model Progression — Linear to Non-Linear Ensembles", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=10)

    fig.tight_layout()
    out = ASSETS_DIR / "02_model_showdown.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_03_best_model_evaluation(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Graph 3: Winning Tuned Gradient Boosting — PR Curve, Cost vs Threshold, & Test Confusion Matrix."""
    best_pipeline = joblib.load(MODELS_DIR / "failure_detector.joblib")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    best_cost_t = float(meta["best_cost_threshold"])
    best_f1_t = float(meta["best_f1_threshold"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        best_pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    test_probs = best_pipeline.predict_proba(X_test)[:, 1]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1: Held-out Test Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    test_ap = average_precision_score(y_test, test_probs)
    axes[0].plot(rec, prec, color="#1D3557", linewidth=2.4, label=f"Tuned GB (PR-AUC = {test_ap:.4f})")
    axes[0].fill_between(rec, prec, alpha=0.12, color="#457B9D")

    pts = meta["test_operating_points"]
    markers = [
        ("Default", "o", "#495057", (-95, -36)),
        ("F1-Optimal", "s", "#2A9D8F", (-12, -52)),
        ("Cost-Optimal", "*", "#E63946", (-92, 10)),
    ]
    for label, mk, col, offset in markers:
        p = pts[label]["precision"]
        r = pts[label]["recall"]
        t = pts[label]["threshold"]
        size = 160 if mk == "*" else 75
        axes[0].scatter([r], [p], marker=mk, s=size, color=col, zorder=5, edgecolor="black", linewidth=0.7)
        axes[0].annotate(
            f"{label}\n(t={t:.2f})",
            xy=(r, p),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
        )

    axes[0].set_xlabel("Recall (Failures Caught)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Precision (True Alarms)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("Held-Out Test PR Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlim(0, 1.03)
    axes[0].set_ylim(0, 1.06)
    axes[0].legend(loc="lower left", fontsize=9.5)

    # Panel 2: Business Cost vs Threshold t (Test set curve + vertical lines)
    t_grid = np.arange(0.02, 0.95, 0.01)
    test_costs = []
    for t in t_grid:
        _, fp, fn, _ = confusion_matrix(y_test, (test_probs >= t).astype(int)).ravel()
        test_costs.append((fp * COST_FP + fn * COST_FN) / 1000.0)

    axes[1].plot(t_grid, test_costs, color="#E63946", linewidth=2.3, label="Held-Out Test Cost")
    axes[1].axhline(340, color="#6C757D", linestyle="--", linewidth=1.4, label="No-ML Reactive ($340k)")
    axes[1].axvline(best_cost_t, color="#2A9D8F", linestyle=":", linewidth=2.0, label=f"OOF Cost-Opt t={best_cost_t:.2f} ($41k)")
    axes[1].axvline(0.50, color="#457B9D", linestyle="-.", linewidth=1.5, label="Default t=0.50 ($75k)")
    axes[1].scatter([best_cost_t], [41.0], color="#2A9D8F", s=110, zorder=5, edgecolor="black")
    axes[1].annotate(
        "Sweet Spot: $41k\n($299k Saved = 87.9%!)",
        xy=(best_cost_t, 41.0),
        xytext=(0.16, 115),
        fontsize=9,
        fontweight="bold",
        color="#1B6B5F",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F8F5", edgecolor="#2A9D8F"),
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.4),
    )
    axes[1].set_xlabel("Decision Threshold (t)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Total Factory Cost ($ Thousands)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("Cost-Sensitive Threshold Optimization", fontsize=12, fontweight="bold")
    axes[1].legend(loc="center right", fontsize=8.5)

    # Panel 3: Confusion Matrix at Cost-Optimal Threshold t = 0.03
    cm = confusion_matrix(y_test, (test_probs >= best_cost_t).astype(int))
    cell_labels = np.array([
        [f"TN\n{cm[0, 0]}\n(Normal OK)", f"FP\n{cm[0, 1]}\n($200 check)"],
        [f"FN\n{cm[1, 0]}\n(3 TWF + 1 Anom.)", f"TP\n{cm[1, 1]}\n(100% HDF/PWF/OSF!)"],
    ])
    sns.heatmap(
        cm,
        annot=cell_labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 9.5, "fontweight": "bold"},
        xticklabels=["Pred: Safe (0)", "Pred: Alert (1)"],
        yticklabels=["Actual: Safe (0)", "Actual: Failure (1)"],
        ax=axes[2],
    )
    axes[2].set_title(f"Test Confusion Matrix (t = {best_cost_t:.2f} | Recall 94.1%)", fontsize=12, fontweight="bold")

    fig.suptitle("Milestone 5: Winning Model Evaluation — Tuned Gradient Boosting (Held-Out Test)", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = ASSETS_DIR / "03_best_model_evaluation.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df["Machine failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    plot_01_eda_breakdowns_and_corr(df, X_train, y_train)
    plot_02_model_showdown()
    plot_03_best_model_evaluation(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
