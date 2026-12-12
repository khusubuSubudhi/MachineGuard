
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
)
from sklearn.model_selection import GroupKFold


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_FILE = Path("ml/results/bearing_features.csv")

MODEL_DIR = Path("ml/models")
RESULTS_DIR = Path("ml/results")

MODEL_FILE = MODEL_DIR / "fault_classifier.joblib"
OOF_FILE = RESULTS_DIR / "fault_classification_oof.csv"
CONFUSION_FILE = RESULTS_DIR / "fault_confusion_matrix.csv"

RANDOM_STATE = 42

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

TARGET_COLUMN = "fault_type"
GROUP_COLUMN = "filename"


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = (
        FEATURE_COLUMNS
        + [TARGET_COLUMN, GROUP_COLUMN, "window_index"]
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Validate feature values.
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature data contains NaN or infinite values."
        )

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError("Fault labels contain missing values.")

    if df[GROUP_COLUMN].isnull().any():
        raise ValueError("Recording filenames contain missing values.")

    return df


# --------------------------------------------------
# BUILD RANDOM FOREST CLASSIFIER
# --------------------------------------------------

def build_classifier():

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return model


# --------------------------------------------------
# LEAVE-ONE-RECORDING-OUT CROSS-VALIDATION
# --------------------------------------------------

def evaluate_classifier(df):

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    groups = df[GROUP_COLUMN]

    unique_recordings = groups.nunique()

    print("\nCross-validation configuration")
    print("-----------------------------------")
    print("Validation method: GroupKFold")
    print("Number of folds:", unique_recordings)
    print("Grouping variable:", GROUP_COLUMN)

    splitter = GroupKFold(
        n_splits=unique_recordings
    )

    # Store one prediction for every original window.
    oof_predictions = np.empty(
        len(df),
        dtype=object
    )

    # Each recording is held out once.
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(
            X,
            y,
            groups=groups,
        ),
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]

        test_recording = groups.iloc[
            test_idx
        ].unique()

        train_recordings = set(
            groups.iloc[train_idx].unique()
        )

        # Leakage protection.
        if set(test_recording) & train_recordings:
            raise RuntimeError(
                "Data leakage detected between train and test."
            )

        fold_model = build_classifier()

        fold_model.fit(
            X_train,
            y_train,
        )

        predictions = fold_model.predict(X_test)

        oof_predictions[test_idx] = predictions

        print(
            f"Fold {fold:02d}/{unique_recordings}: "
            f"Held-out recording = {test_recording[0]}, "
            f"Test windows = {len(test_idx)}"
        )

    # Check that every window received a prediction.
    if any(pd.isna(oof_predictions)):
        raise RuntimeError(
            "Some windows did not receive predictions."
        )

    # --------------------------------------------------
    # OVERALL EVALUATION
    # --------------------------------------------------

    class_labels = sorted(y.unique())

    print("\n===================================")
    print("WINDOW-LEVEL OOF EVALUATION RESULTS")
    print("===================================")

    accuracy = accuracy_score(
        y,
        oof_predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        oof_predictions,
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            oof_predictions,
            labels=class_labels,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y,
        oof_predictions,
        labels=class_labels,
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # --------------------------------------------------
    # SAVE EVALUATION RESULTS
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    evaluation_results = df[
        [
            GROUP_COLUMN,
            TARGET_COLUMN,
            "window_index",
        ]
    ].copy()

    evaluation_results["predicted_fault"] = (
        oof_predictions
    )

    evaluation_results["correct_prediction"] = (
        evaluation_results[TARGET_COLUMN]
        == evaluation_results["predicted_fault"]
    )

    evaluation_results.to_csv(
        OOF_FILE,
        index=False,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=class_labels,
        columns=class_labels,
    )

    confusion_df.index.name = "Actual"

    confusion_df.to_csv(
        CONFUSION_FILE
    )

    print("\nEvaluation files saved:")
    print(OOF_FILE)
    print(CONFUSION_FILE)

    return evaluation_results


# --------------------------------------------------
# TRAIN FINAL MODEL ON ALL RECORDINGS
# --------------------------------------------------

def train_final_model(df):

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    final_model = build_classifier()

    final_model.fit(
        X,
        y,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved_model = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "classes": final_model.classes_,
    }

    joblib.dump(
        saved_model,
        MODEL_FILE,
    )

    print("\n===================================")
    print("FINAL DEVELOPMENT MODEL")
    print("===================================")

    print("Training windows:", len(df))
    print("Training recordings:", df[GROUP_COLUMN].nunique())
    print("Classes:", list(final_model.classes_))

    print("\nModel saved:")
    print(MODEL_FILE)

    print(
        "\nNote: This final model uses all available "
        "recordings for development and backend integration."
    )

    return final_model


# --------------------------------------------------
# PREDICT FAULTS
# --------------------------------------------------

def predict_faults(feature_df):

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Model not found. Train the classifier first."
        )

    saved = joblib.load(MODEL_FILE)

    model = saved["model"]
    features = saved["feature_columns"]

    missing = [
        col for col in features
        if col not in feature_df.columns
    ]

    if missing:
        raise ValueError(
            f"Prediction input is missing features: {missing}"
        )

    X = feature_df[features].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Prediction features contain NaN or infinite values."
        )

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    output = pd.DataFrame({
        "predicted_fault": predictions,
        "confidence": probabilities.max(axis=1),
    })

    return output


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nLoading feature dataset...")

    df = load_data()

    print("\nDataset distribution")
    print("-----------------------------------")
    print("Total windows:", len(df))
    print("Unique recordings:", df[GROUP_COLUMN].nunique())

    print("\nFault classes:")
    print(df[TARGET_COLUMN].value_counts())

    print("\nRecordings per fault:")
    print(
        df.groupby(TARGET_COLUMN)[GROUP_COLUMN]
        .nunique()
    )

    # First evaluate using unseen recordings.
    evaluate_classifier(df)

    # Then train the final model on all available data.
    train_final_model(df)

    print("\n===================================")
    print("FAULT CLASSIFICATION PIPELINE COMPLETE")
    print("===================================")


if __name__ == "__main__":
    main()
