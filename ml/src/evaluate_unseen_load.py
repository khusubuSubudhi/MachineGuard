from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import LeaveOneGroupOut


FEATURE_FILE = Path("ml/results/bearing_features.csv")
OUTPUT_FILE = Path("ml/results/unseen_load_predictions.csv")

FEATURES = [
    "mean", "std", "variance", "rms", "skewness", "kurtosis",
    "peak", "peak_to_peak", "crest_factor", "dominant_frequency",
    "spectral_centroid", "spectral_energy",
]
CLASSES = ["normal", "inner_race", "ball", "outer_race"]


def main():
    df = pd.read_csv(FEATURE_FILE).reset_index(drop=True)

    required = {"filename", "fault_type", "motor_load_hp", *FEATURES}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Feature file is missing columns: {missing}")

    df["motor_load_hp"] = pd.to_numeric(df["motor_load_hp"], errors="coerce")
    if df["motor_load_hp"].isna().any():
        raise ValueError("Motor load is missing for some windows.")

    # Confirm every recording has one label and one load.
    recordings = df[["filename", "fault_type", "motor_load_hp"]].drop_duplicates()
    if recordings["filename"].duplicated().any():
        raise ValueError("A recording has inconsistent label or load metadata.")

    # Each held-out load should contain one recording from every class.
    load_check = recordings.groupby("motor_load_hp").agg(
        recordings=("filename", "nunique"),
        classes=("fault_type", "nunique"),
    )
    print("Recordings/classes per load:")
    print(load_check.to_string())

    if not (load_check["recordings"] == 4).all():
        raise ValueError("Expected four recordings at each load.")
    if not (load_check["classes"] == 4).all():
        raise ValueError("Expected all four classes at each load.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any() or not np.isfinite(X.to_numpy()).all():
        raise ValueError("Signal features contain missing or infinite values.")

    y = df["fault_type"].to_numpy(dtype=str)
    groups = df["motor_load_hp"].to_numpy(dtype=int)
    group_splitter = LeaveOneGroupOut()
    class_index = {label: i for i, label in enumerate(CLASSES)}

    all_results = []

    for model_name, feature_names in [
        ("std_only", ["std"]),
        ("all_12_features", FEATURES),
    ]:
        scores = np.full((len(df), len(CLASSES)), np.nan)

        for fold, (train_idx, test_idx) in enumerate(
            group_splitter.split(X[feature_names], y, groups=groups),
            start=1,
        ):
            held_loads = np.unique(groups[test_idx])
            if len(held_loads) != 1:
                raise RuntimeError("A fold did not hold out exactly one load.")

            model = RandomForestClassifier(
                n_estimators=300,
                max_depth=18,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X.iloc[train_idx][feature_names], y[train_idx])

            if set(model.classes_) != set(CLASSES):
                raise RuntimeError(
                    f"Training fold is missing a class: {model.classes_}"
                )

            fold_scores = model.predict_proba(X.iloc[test_idx][feature_names])
            for model_column, label in enumerate(model.classes_):
                scores[test_idx, class_index[label]] = fold_scores[:, model_column]

            print(f"{model_name}: fold {fold}, held out load {held_loads[0]} HP")

        if not np.isfinite(scores).all():
            raise RuntimeError("Some windows did not receive held-out predictions.")

        window_predictions = np.asarray(CLASSES)[scores.argmax(axis=1)]

        print(f"\n=== {model_name}: window-level ===")
        print(f"Accuracy: {accuracy_score(y, window_predictions):.4f}")
        print(f"Balanced accuracy: {balanced_accuracy_score(y, window_predictions):.4f}")
        print(classification_report(
            y, window_predictions, labels=CLASSES,
            target_names=CLASSES, zero_division=0, digits=3,
        ))
        print(pd.DataFrame(
            confusion_matrix(y, window_predictions, labels=CLASSES),
            index=CLASSES, columns=CLASSES,
        ).to_string())

        # Give every original recording equal weight in the main summary.
        recording_rows = []
        for filename, positions in df.groupby("filename", sort=True).indices.items():
            positions = np.asarray(positions, dtype=int)
            true_labels = np.unique(y[positions])
            loads = np.unique(groups[positions])

            if len(true_labels) != 1 or len(loads) != 1:
                raise ValueError(f"Inconsistent metadata for {filename}")

            recording_prediction = CLASSES[
                int(scores[positions].mean(axis=0).argmax())
            ]
            recording_rows.append({
                "model": model_name,
                "filename": filename,
                "load_hp": int(loads[0]),
                "true_label": true_labels[0],
                "predicted_label": recording_prediction,
                "correct": recording_prediction == true_labels[0],
            })

        recording_results = pd.DataFrame(recording_rows)
        true_recording = recording_results["true_label"]
        predicted_recording = recording_results["predicted_label"]

        print(f"\n=== {model_name}: recording-level ===")
        print(f"Accuracy: {accuracy_score(true_recording, predicted_recording):.4f}")
        print(
            "Balanced accuracy: "
            f"{balanced_accuracy_score(true_recording, predicted_recording):.4f}"
        )
        print(classification_report(
            true_recording, predicted_recording, labels=CLASSES,
            target_names=CLASSES, zero_division=0, digits=3,
        ))
        print("Held-out recording predictions:")
        print(recording_results.to_string(index=False))
        all_results.append(recording_results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(all_results, ignore_index=True).to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved predictions to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
