"""Interactive Two-Stage Predictive Maintenance Inference CLI.

Stage 1: Binary Failure Early Warning (Cost-Optimal threshold from OOF tuning).
Stage 2: Multilabel Failure-Mode Diagnosis (TWF, HDF, PWF, OSF) + Maintenance Advice.
"""

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

# Required so joblib can resolve add_physics_features inside FunctionTransformer
import step3_baselines  # noqa: F401

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF"]

MODE_ACTIONS = {
    "HDF": "Heat Dissipation Failure -> Inspect cooling system & reduce load/air temp.",
    "PWF": "Power Failure            -> Check spindle power draw (torque x RPM out of safe band).",
    "OSF": "Overstrain Failure       -> Immediate tool replacement & lower cutting torque.",
    "TWF": "Tool Wear Failure        -> Tool approaching wear limit (>=200 min); schedule swap.",
}

DEMO_MACHINES = [
    (
        "Healthy Operation (M-type)",
        {"Type": "M", "Air temperature [K]": 298.5, "Process temperature [K]": 309.0,
         "Rotational speed [rpm]": 1520, "Torque [Nm]": 40.0, "Tool wear [min]": 55},
    ),
    (
        "Overheating Risk (L-type, low Temp_diff + low RPM)",
        {"Type": "L", "Air temperature [K]": 302.8, "Process temperature [K]": 310.5,
         "Rotational speed [rpm]": 1320, "Torque [Nm]": 52.0, "Tool wear [min]": 95},
    ),
    (
        "Overstrain Risk (L-type, high wear + high torque)",
        {"Type": "L", "Air temperature [K]": 299.0, "Process temperature [K]": 309.5,
         "Rotational speed [rpm]": 1340, "Torque [Nm]": 62.0, "Tool wear [min]": 215},
    ),
    (
        "Power Spike Risk (H-type, extreme torque x RPM)",
        {"Type": "H", "Air temperature [K]": 300.0, "Process temperature [K]": 310.2,
         "Rotational speed [rpm]": 2400, "Torque [Nm]": 58.0, "Tool wear [min]": 80},
    ),
]


def predict_machine(sample: dict, detector, diagnoser, threshold: float) -> None:
    row = pd.DataFrame([sample])
    fail_prob = float(detector.predict_proba(row)[0, 1])
    alert = fail_prob >= threshold

    status = "ALERT: MAINTENANCE REQUIRED" if alert else "OK: NORMAL OPERATION"
    print(f"  Status        : {status}")
    print(f"  Failure Risk  : {fail_prob * 100:.1f}% (cost-optimal cutoff: {threshold * 100:.1f}%)")

    if alert:
        mode_probas = diagnoser.predict_proba(row)
        risks = {
            mode: float(mode_probas[i][0, 1]) for i, mode in enumerate(FAILURE_MODES)
        }
        ranked = sorted(risks.items(), key=lambda kv: kv[1], reverse=True)
        print("  Root-Cause Breakdown:")
        for mode, p in ranked:
            if p >= 0.10 or (mode == "TWF" and sample["Tool wear [min]"] >= 200):
                print(f"    - {mode} ({p * 100:5.1f}%): {MODE_ACTIONS[mode]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage Predictive Maintenance CLI")
    parser.add_argument("--interactive", action="store_true", help="Enter custom telemetry values")
    args = parser.parse_args()

    detector_path = MODELS_DIR / "failure_detector.joblib"
    diagnoser_path = MODELS_DIR / "failure_diagnoser.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"

    if not detector_path.exists() or not diagnoser_path.exists():
        raise FileNotFoundError(
            "Trained models not found. Run `python src/step5_tune_and_evaluate.py` "
            "and `python src/step6_failure_diagnosis.py` first."
        )

    detector = joblib.load(detector_path)
    diagnoser = joblib.load(diagnoser_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    threshold = float(metadata["best_cost_threshold"])

    if args.interactive:
        print("=== Enter Machine Sensor Telemetry ===")
        sample = {
            "Type": input("Product Quality Type (L / M / H) [L]: ").strip().upper() or "L",
            "Air temperature [K]": float(input("Air temperature [K] [300.0]: ") or 300.0),
            "Process temperature [K]": float(input("Process temperature [K] [310.0]: ") or 310.0),
            "Rotational speed [rpm]": int(input("Rotational speed [rpm] [1500]: ") or 1500),
            "Torque [Nm]": float(input("Torque [Nm] [40.0]: ") or 40.0),
            "Tool wear [min]": int(input("Tool wear [min] [100]: ") or 100),
        }
        print("\n=== Prediction ===")
        predict_machine(sample, detector, diagnoser, threshold)
    else:
        print("=== Predictive Maintenance Two-Stage Demo ===")
        for title, sample in DEMO_MACHINES:
            print(f"\n[{title}]")
            predict_machine(sample, detector, diagnoser, threshold)


if __name__ == "__main__":
    main()
