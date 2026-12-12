from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


FEATURE_FILE = Path("ml/results/bearing_features.csv")
OUTPUT_FILE = Path("ml/results/anomaly_holdout_recordings.csv")

# Representative features chosen to avoid including several near-duplicates
# of amplitude/energy features in the same baseline model.
FEATURES = [
    "rms",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
]

NORMAL_LABEL = "normal"
CALIBRATION_QUANTILE = 0.95
RANDOM_STATE = 42


def main() -> None:
    df = pd.read_csv(FEATURE_FILE)

    required = {
        "filename",
        "fault_type",
        "motor_load_hp",
        *FEATURES,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Feature CSV is missing columns: {missing}")

    df["filename"] = df["filename"].astype(str)
    df["fault_type"] = df["fault_type"].astype(str)
    df["motor_load_hp"] = pd.to_numeric(
        df["motor_load_hp"], errors="coerce"
    )

    if df["motor_load_hp"].isna().any():
        raise ValueError("Some recordings have missing motor-load metadata.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Selected signal features contain missing values.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Selected signal features contain infinite values.")
    df[FEATURES] = X

    # Verify that each original recording has one consistent label and load.
    recording_metadata = (
        df[["filename", "fault_type", "motor_load_hp"]]
        .drop_duplicates()
    )
    if recording_metadata["filename"].duplicated().any():
        raise ValueError(
            "A recording has inconsistent fault labels or motor-load metadata."
        )

    normal_files = sorted(
        recording_metadata.loc[
            recording_metadata["fault_type"] == NORMAL_LABEL,
            "filename",
        ].tolist()
    )
    fault_files = sorted(
        recording_metadata.loc[
            recording_metadata["fault_type"] != NORMAL_LABEL,
            "filename",
        ].tolist()
    )

    if len(normal_files) != 4:
        raise ValueError(
            f"Expected 4 normal recordings for this validation design; "
            f"found {len(normal_files)}: {normal_files}"
        )
    if not fault_files:
        raise ValueError("No faulty recordings found.")

    print("Normal recordings:", normal_files)
    print("Faulty recordings:", fault_files)
    print("Features:", FEATURES)
    print(
        "\nEach split uses two normal recordings for fitting, "
        "one for threshold calibration, and a different one for testing."
    )

    results = []
    fold_number = 0

    # Rotate the calibration and test recordings. The other two healthy
    # recordings are used to fit the scaler and Isolation Forest.
    for test_normal_file in normal_files:
        for calibration_file in normal_files:
            if calibration_file == test_normal_file:
                continue

            fold_number += 1
            train_normal_files = [
                name for name in normal_files
                if name not in {test_normal_file, calibration_file}
            ]

            train_df = df[
                (df["fault_type"] == NORMAL_LABEL)
                & df["filename"].isin(train_normal_files)
            ]
            calibration_df = df[
                df["filename"] == calibration_file
            ]

            if train_df.empty or calibration_df.empty:
                raise ValueError("Training or calibration data is empty.")

            # Fit transformations only on the training normal recordings.
            scaler = StandardScaler()
            X_train = scaler.fit_transform(
                train_df[FEATURES].to_numpy(dtype=float)
            )

            # Use a separate calibrated score threshold below, rather than
            # Isolation Forest's contamination-based prediction cutoff.
            model = IsolationForest(
                n_estimators=300,
                contamination="auto",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            model.fit(X_train)

            X_calibration = scaler.transform(
                calibration_df[FEATURES].to_numpy(dtype=float)
            )
            calibration_scores = -model.decision_function(X_calibration)

            # Higher anomaly scores mean more unusual windows.
            # The 95th percentile sets a nominal 5% alert-window rate on this
            # separate healthy calibration recording.
            threshold = float(
                np.quantile(calibration_scores, CALIBRATION_QUANTILE)
            )
            calibration_alert_fraction = float(
                np.mean(calibration_scores > threshold)
            )

            print(
                f"Fold {fold_number:02d}: "
                f"train={train_normal_files}, "
                f"calibrate={calibration_file}, "
                f"test normal={test_normal_file}"
            )

            test_files = [test_normal_file, *fault_files]

            for filename in test_files:
                recording_df = df[df["filename"] == filename]
                labels = recording_df["fault_type"].unique()
                loads = recording_df["motor_load_hp"].unique()

                if len(recording_df) == 0:
                    raise ValueError(f"No feature rows for {filename}")
                if len(labels) != 1 or len(loads) != 1:
                    raise ValueError(f"Inconsistent metadata for {filename}")

                X_test = scaler.transform(
                    recording_df[FEATURES].to_numpy(dtype=float)
                )
                anomaly_scores = -model.decision_function(X_test)
                flagged = anomaly_scores > threshold

                results.append({
                    "fold": fold_number,
                    "train_normal_files": "|".join(train_normal_files),
                    "calibration_file": calibration_file,
                    "test_normal_file": test_normal_file,
                    "filename": filename,
                    "fault_type": labels[0],
                    "condition": (
                        "normal"
                        if labels[0] == NORMAL_LABEL
                        else "fault"
                    ),
                    "motor_load_hp": int(loads[0]),
                    "window_count": len(recording_df),
                    "threshold": threshold,
                    "calibration_alert_window_fraction":
                        calibration_alert_fraction,
                    "anomaly_window_fraction": float(np.mean(flagged)),
                    "median_anomaly_score": float(
                        np.median(anomaly_scores)
                    ),
                })

    results_df = pd.DataFrame(results)

    # Summarize normal recordings equally, rather than treating correlated
    # overlapping windows as independent recordings.
    normal_results = results_df[
        results_df["condition"] == "normal"
    ]
    normal_summary = (
        normal_results.groupby("filename")["anomaly_window_fraction"]
        .agg(["count", "mean", "min", "max"])
        .round(4)
    )

    # Each faulty recording is scored under multiple normal-only fits.
    # Average within each source recording before summarizing across files.
    fault_results = results_df[
        results_df["condition"] == "fault"
    ]
    fault_summary = (
        fault_results.groupby(
            ["filename", "fault_type", "motor_load_hp"]
        )["anomaly_window_fraction"]
        .agg(["count", "mean", "min", "max"])
        .round(4)
    )

    print("\nHeld-out healthy recordings")
    print("Rows are alert-window fractions, not failure probabilities:")
    print(normal_summary.to_string())
    print(
        "\nMean held-out-normal alert-window fraction "
        "(equal weight per recording): "
        f"{normal_summary['mean'].mean():.4f}"
    )

    print("\nFault recordings")
    print("Rows are detected-window fractions, not failure probabilities:")
    print(fault_summary.to_string())
    print(
        "\nMean fault alert-window fraction "
        "(equal weight per recording): "
        f"{fault_summary['mean'].mean():.4f}"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved per-split results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
