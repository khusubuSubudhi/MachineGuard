
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from ml.src.preprocessing import (
    standardize_sampling_rate,
    segment_signal,
    TARGET_FS,
)

from ml.src.feature_extraction import extract_features
from ml.src.predict import predict_from_features


WINDOW_SIZE = 2048
OVERLAP = 0.5


def load_vibration_csv(csv_path):
    """Load and validate a CSV containing time and vibration columns."""

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = ["time", "vibration"]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {missing}"
        )

    df = df[required_columns].copy()

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["vibration"] = pd.to_numeric(
        df["vibration"], errors="coerce"
    )

    if df.isnull().any().any():
        raise ValueError(
            "CSV contains missing or non-numeric values."
        )

    time = df["time"].to_numpy(dtype=float)
    signal = df["vibration"].to_numpy(dtype=float)

    if len(signal) < 2:
        raise ValueError(
            "At least two samples are required to estimate the sampling rate."
        )

    if not np.all(np.isfinite(time)) or not np.all(
        np.isfinite(signal)
    ):
        raise ValueError("CSV contains invalid numerical values.")

    return time, signal


def detect_sampling_rate(time):
    """Estimate sampling rate from timestamp differences."""

    differences = np.diff(time)

    if len(differences) == 0:
        raise ValueError("Not enough timestamps.")

    if np.any(differences <= 0):
        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    median_interval = np.median(differences)

    if median_interval <= 0:
        raise ValueError("Invalid timestamp interval.")

    # Check whether sampling intervals are reasonably uniform.
    deviation = np.abs(differences - median_interval)
    relative_deviation = np.max(deviation) / median_interval

    if relative_deviation > 0.05:
        raise ValueError(
            "Sampling intervals are not sufficiently uniform."
        )

    sampling_rate = 1.0 / median_interval
    sampling_rate = int(round(sampling_rate))

    if sampling_rate not in (12000, 48000):
        raise ValueError(
            f"Unsupported sampling rate: {sampling_rate} Hz. "
            "Currently supported: 12000 Hz and 48000 Hz."
        )

    return sampling_rate


def aggregate_predictions(window_predictions):
    """Aggregate individual window predictions."""

    if not window_predictions:
        raise ValueError("No window predictions available.")

    fault_counts = Counter(
        result["predicted_fault"]
        for result in window_predictions
    )

    total_windows = len(window_predictions)

    highest_count = max(fault_counts.values())

    winners = [
        fault for fault, count in fault_counts.items()
        if count == highest_count
    ]

    if len(winners) == 1:
        final_fault = winners[0]

        dominant_results = [
            result for result in window_predictions
            if result["predicted_fault"] == final_fault
        ]

        average_confidence = float(np.mean([
            result["confidence"]
            for result in dominant_results
        ]))

        recommendation = dominant_results[0][
            "maintenance_recommendation"
        ]

    else:
        final_fault = "uncertain"
        average_confidence = None

        recommendation = {
            "fault_type": "uncertain",
            "severity": "Unknown",
            "action": (
                "Window-level predictions are tied; no single fault class "
                "was selected. Review the signal and have a qualified "
                "technician assess the machine."
            ),
            "checks": [
                "Review the per-window predictions and vibration signal quality.",
                "Verify the sensor setup, sampling frequency, and operating conditions.",
                "Do not make a maintenance decision from this model output alone.",
            ],
        }

    anomaly_count = sum(
        result["anomaly_status"] == "anomaly"
        for result in window_predictions
    )

    anomaly_rate = anomaly_count / total_windows

    average_anomaly_score = float(np.mean([
        result["anomaly_score"]
        for result in window_predictions
    ]))

    fault_distribution = {
        fault: round(count / total_windows * 100, 2)
        for fault, count in fault_counts.items()
    }

    return {
        "predicted_fault": final_fault,
        "confidence": average_confidence,
        "fault_distribution": fault_distribution,
        "total_windows": total_windows,
        "anomaly_count": anomaly_count,
        "anomaly_rate": round(anomaly_rate * 100, 2),
        "average_anomaly_score": average_anomaly_score,
        "maintenance_recommendation": recommendation,
        "top_features": window_predictions[0].get("top_features", []),
        "window_predictions": window_predictions,
        "disclaimer": (
            "Fault classification is a model output, not a confirmed diagnosis. "
            "The classifier confidence score is uncalibrated and is not a "
            "failure probability. Isolation Forest output is experimental "
            "and should not be used alone to trigger maintenance."
        ),
    }


def predict_csv(csv_path):
    """
    Complete CSV-to-ML prediction pipeline.

    Expected CSV columns:
        time, vibration
    """

    # 1. Load CSV
    time, signal = load_vibration_csv(csv_path)

    # 2. Detect sampling rate
    original_fs = detect_sampling_rate(time)

    # 3. Remove DC offset
    signal = signal - np.mean(signal)

    # 4. Convert signal to 12 kHz if necessary
    signal = standardize_sampling_rate(
        signal,
        original_fs
    )

    # 5. Require one complete model window after resampling.
    if signal.size < WINDOW_SIZE:
        required_duration = WINDOW_SIZE / TARGET_FS
        raise ValueError(
            f"Signal is too short after resampling: {signal.size} samples at "
            f"{TARGET_FS} Hz. At least {WINDOW_SIZE} samples "
            f"({required_duration:.4f} seconds) are required."
        )

    # 6. Divide signal into windows
    windows = segment_signal(signal)

    if len(windows) == 0:
        raise ValueError(
            "Signal is too short to generate a complete window."
        )

    # 6. Extract features and predict each window
    window_predictions = []

    for index, window in enumerate(windows):

        features = extract_features(
            window,
            TARGET_FS
        )

        prediction = predict_from_features(features)

        prediction["window_number"] = index + 1

        window_predictions.append(prediction)

    # 7. Aggregate all window predictions
    result = aggregate_predictions(window_predictions)

    result["original_sampling_rate"] = original_fs
    result["model_sampling_rate"] = TARGET_FS
    result["window_size"] = WINDOW_SIZE
    result["overlap"] = OVERLAP

    return result


if __name__ == "__main__":

    print("MachinaGuard CSV Inference Module")
    print("Import this module and call predict_csv(csv_path).")
