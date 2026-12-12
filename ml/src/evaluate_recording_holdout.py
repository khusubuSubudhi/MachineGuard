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
OUTPUT_FILE = Path("ml/results/recording_holdout_predictions.csv")

FEATURES = [
    "mean",
    "std",
    "variance",
    "rms",
    "skewness",
    "kurtosis",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_energy",
]

CLASSES = ["normal", "inner_race", "ball", "outer_race"]


def evaluate_feature_set(
    df: pd.DataFrame,
    feature_names: list[str],
    model_name: str,
) -> pd.DataFrame:
    """Generate out-of-fold predictions while holding out whole recordings."""
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df["fault_type"].to_numpy(dtype=str)
    groups = df["filename"].to_numpy(dtype=str)

    predictions = np.empty(len(df), dtype=object)
    vote_scores = np.full((len(df), len(CLASSES)), np.nan)
    class_to_column = {label: i for i, label in enumerate(CLASSES)}

    splitter = LeaveOneGroupOut()

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups),
        start=1,
    ):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        if train_groups & test_groups:
            raise RuntimeError("Recording leakage detected between train and test.")

        if len(test_groups) != 1:
            raise RuntimeError(
                f"Expected one held-out recording in fold {fold}; "
                f"got {test_groups}"
            )

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X[train_idx], y[train_idx])

        fold_predictions = model.predict(X[test_idx])
        fold_scores = model.predict_proba(X[test_idx])

        if set(model.classes_) != set(CLASSES):
            raise RuntimeError(
                f"Fold {fold} is missing a training class: {model.classes_}"
            )

        predictions[test_idx] = fold_predictions

        # Store model vote scores in a consistent class order.
        # These are classifier scores, not probabilities of machine failure.
        for model_column, label in enumerate(model.classes_):
            vote_scores[test_idx, class_to_column[label]] = fold_scores[
                :, model_column
            ]

        held_out = next(iter(test_groups))
        print(f"{model_name}: fold {fold:02d}, held out {held_out}")

    if pd.isna(predictions).any():
        raise RuntimeError("Some windows did not receive an out-of-fold prediction.")
    if not np.isfinite(vote_scores).all():
        raise RuntimeError("Some windows did not receive finite model scores.")

    print(f"\n=== {model_name}: window-level summary ===")
    print(f"Windows: {len(y)}")
    print(f"Accuracy: {accuracy_score(y, predictions):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y, predictions):.4f}")
    print(
        classification_report(
            y,
            predictions,
            labels=CLASSES,
            target_names=CLASSES,
            zero_division=0,
            digits=3,
        )
    )

    window_cm = confusion_matrix(y, predictions, labels=CLASSES)
    print("Window-level confusion matrix (rows=true, columns=predicted):")
    print(pd.DataFrame(window_cm, index=CLASSES, columns=CLASSES).to_string())

    # Aggregate each held-out recording's window scores into one recording prediction.
    recording_rows = []
    for filename, positions in df.groupby("filename", sort=True).indices.items():
        positions = np.asarray(positions, dtype=int)
        true_labels = np.unique(y[positions])

        if len(true_labels) != 1:
            raise ValueError(f"{filename} has multiple fault labels: {true_labels}")

        mean_scores = vote_scores[positions].mean(axis=0)
        predicted_label = CLASSES[int(np.argmax(mean_scores))]

        recording_rows.append(
            {
                "model": model_name,
                "filename": filename,
                "true_label": true_labels[0],
                "predicted_label": predicted_label,
                "correct": predicted_label == true_labels[0],
            }
        )

    recording_results = pd.DataFrame(recording_rows)
    record_y = recording_results["true_label"].to_numpy(dtype=str)
    record_predictions = recording_results["predicted_label"].to_numpy(dtype=str)

    print(f"\n=== {model_name}: recording-level summary ===")
    print(f"Independent source recordings: {len(recording_results)}")
    print(f"Accuracy: {accuracy_score(record_y, record_predictions):.4f}")
    print(
        "Balanced accuracy: "
        f"{balanced_accuracy_score(record_y, record_predictions):.4f}"
    )
    print(
        classification_report(
            record_y,
            record_predictions,
            labels=CLASSES,
            target_names=CLASSES,
            zero_division=0,
            digits=3,
        )
    )

    record_cm = confusion_matrix(record_y, record_predictions, labels=CLASSES)
    print("Recording-level confusion matrix (rows=true, columns=predicted):")
    print(pd.DataFrame(record_cm, index=CLASSES, columns=CLASSES).to_string())

    print("\nHeld-out recording predictions:")
    print(recording_results.to_string(index=False))

    return recording_results


def main() -> None:
    df = pd.read_csv(FEATURE_FILE).reset_index(drop=True)

    required_columns = {"filename", "fault_type", *FEATURES}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Feature CSV is missing columns: {missing_columns}")

    if df["filename"].nunique() != 16:
        raise ValueError(
            f"Expected 16 source recordings; found {df['filename'].nunique()}"
        )

    recording_label_counts = df.groupby("filename")["fault_type"].nunique()
    if not (recording_label_counts == 1).all():
        raise ValueError("At least one recording has multiple fault labels.")

    class_recording_counts = (
        df[["filename", "fault_type"]]
        .drop_duplicates()
        .groupby("fault_type")["filename"]
        .nunique()
    )
    print("Source recordings per class:")
    print(class_recording_counts.to_string())

    if set(class_recording_counts.index) != set(CLASSES):
        raise ValueError(
            f"Expected classes {CLASSES}; found {class_recording_counts.index.tolist()}"
        )
    if (class_recording_counts < 2).any():
        raise ValueError("Each class needs multiple source recordings.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Signal features contain missing or non-numeric values.")
    if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
        raise ValueError("Signal features contain infinite values.")

    # Do not use filename, fault label, window index, RPM, load, or fault size as
    # model inputs. Random Forest does not require feature scaling.
    results = []
    results.append(evaluate_feature_set(df, ["std"], "std_only"))
    results.append(evaluate_feature_set(df, FEATURES, "all_12_features"))

    output = pd.concat(results, ignore_index=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved recording-level predictions to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
