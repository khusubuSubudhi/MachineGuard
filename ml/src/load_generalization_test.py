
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

DATA_FILE = Path("ml/results/bearing_features.csv")
RESULTS_DIR = Path("ml/results")

FEATURE_COLUMNS = [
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

TARGET = "fault_type"
GROUP = "motor_load_hp"

FAULT_CLASSES = [
    "normal",
    "inner_race",
    "ball",
    "outer_race",
]


def build_classifier():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def main():

    print("Loading feature dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required = FEATURE_COLUMNS + [TARGET, GROUP, "filename"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isnull().any().any():
        raise ValueError("Required columns contain missing values.")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET]
    loads = sorted(df[GROUP].unique())

    print("\nLeave-One-Load-Out Evaluation")
    print("--------------------------------")
    print("Loads:", loads)
    print("Total windows:", len(df))
    print("Total recordings:", df["filename"].nunique())

    oof = np.empty(len(df), dtype=object)
    fold_results = []

    for load in loads:

        train_mask = df[GROUP] != load
        test_mask = df[GROUP] == load

        train_idx = np.flatnonzero(train_mask.to_numpy())
        test_idx = np.flatnonzero(test_mask.to_numpy())

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_classes = set(y_train.unique())
        test_classes = set(y_test.unique())

        if train_classes != set(FAULT_CLASSES):
            raise ValueError(
                f"Training fold for {load} HP does not contain "
                "all four classes."
            )

        model = build_classifier()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        oof[test_idx] = predictions

        accuracy = accuracy_score(y_test, predictions)
        balanced = balanced_accuracy_score(
            y_test, predictions
        )

        fold_results.append({
            "held_out_load_hp": load,
            "test_windows": len(test_idx),
            "test_recordings": df.loc[
                test_mask, "filename"
            ].nunique(),
            "test_classes": ", ".join(sorted(test_classes)),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
        })

        print(f"\nHeld-out load: {load} HP")
        print("Test windows:", len(test_idx))
        print("Test classes:", sorted(test_classes))
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced:.4f}")

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                labels=FAULT_CLASSES,
                zero_division=0,
            )
        )

    if any(pd.isna(oof)):
        raise RuntimeError(
            "Some windows did not receive predictions."
        )

    # Overall out-of-fold evaluation
    print("\n====================================")
    print("OVERALL LEAVE-ONE-LOAD-OUT RESULTS")
    print("====================================")

    overall_accuracy = accuracy_score(y, oof)
    overall_balanced = balanced_accuracy_score(y, oof)

    print(f"Accuracy: {overall_accuracy:.4f}")
    print(f"Balanced accuracy: {overall_balanced:.4f}")

    print("\nOverall classification report:")
    print(
        classification_report(
            y,
            oof,
            labels=FAULT_CLASSES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y,
        oof,
        labels=FAULT_CLASSES,
    )

    print("\nConfusion matrix:")
    print(matrix)

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(
        RESULTS_DIR / "load_generalization_results.csv",
        index=False,
    )

    oof_df = df[
        ["filename", TARGET, GROUP]
    ].copy()

    oof_df["predicted_fault"] = oof
    oof_df["correct"] = oof_df[TARGET] == oof

    oof_df.to_csv(
        RESULTS_DIR / "load_generalization_oof.csv",
        index=False,
    )

    pd.DataFrame(
        matrix,
        index=FAULT_CLASSES,
        columns=FAULT_CLASSES,
    ).to_csv(
        RESULTS_DIR / "load_generalization_confusion.csv"
    )

    print("\nSaved:")
    print("ml/results/load_generalization_results.csv")
    print("ml/results/load_generalization_oof.csv")
    print("ml/results/load_generalization_confusion.csv")

    print("\nEvaluation complete.")
    print("The production model was not modified.")


if __name__ == "__main__":
    main()
