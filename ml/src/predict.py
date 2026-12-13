
"""
MachinaGuard Unified ML Prediction Interface

Combines:
1. Random Forest fault classification
2. Isolation Forest anomaly detection
3. SHAP global feature importance
4. Maintenance recommendations
5. Testing across all four fault classes

Optimized with model and SHAP caching.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Support both package imports and direct script execution.
try:
    from .maintenance_recommendations import (
        get_maintenance_recommendation
    )
except ImportError:
    from maintenance_recommendations import (
        get_maintenance_recommendation
    )


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "ml" / "models"
RESULTS_DIR = ROOT / "ml" / "results"

DATASET_FILE = RESULTS_DIR / "bearing_features.csv"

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

FAULT_CLASSES = [
    "normal",
    "inner_race",
    "ball",
    "outer_race"
]


# --------------------------------------------------
# CACHING CONFIGURATION
# --------------------------------------------------

_MODEL_CACHE = None
_TOP_FEATURES_CACHE = None


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

def load_models():
    """Load trained Random Forest and Isolation Forest models."""

    classifier_path = MODEL_DIR / "fault_classifier.joblib"
    anomaly_path = MODEL_DIR / "isolation_forest.joblib"
    scaler_path = MODEL_DIR / "anomaly_scaler.joblib"

    for path in [
        classifier_path,
        anomaly_path,
        scaler_path
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

    classifier_data = joblib.load(classifier_path)

    classifier = classifier_data["model"]
    saved_features = classifier_data["feature_columns"]

    if list(saved_features) != FEATURE_COLUMNS:
        raise ValueError(
            "Classifier feature order does not match."
        )

    anomaly_model = joblib.load(anomaly_path)
    anomaly_scaler = joblib.load(scaler_path)

    return classifier, anomaly_model, anomaly_scaler


def get_cached_models():
    """
    Load models once and reuse them for subsequent predictions.
    """

    global _MODEL_CACHE

    if _MODEL_CACHE is None:
        print("Loading ML models into memory...")

        _MODEL_CACHE = load_models()

        print("ML models loaded successfully.")

    return _MODEL_CACHE


# --------------------------------------------------
# LOAD GLOBAL SHAP FEATURE IMPORTANCE
# --------------------------------------------------

def get_top_features():
    """Return the five most important global SHAP features."""

    shap_file = RESULTS_DIR / "shap_feature_importance.csv"

    if not shap_file.exists():
        return []

    shap_df = pd.read_csv(shap_file)

    required = [
        "feature",
        "mean_absolute_shap"
    ]

    if not all(column in shap_df.columns for column in required):
        raise ValueError(
            "SHAP importance CSV has an unexpected format."
        )

    shap_df = shap_df.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    return [
        {
            "feature": row["feature"],
            "importance": float(row["mean_absolute_shap"])
        }
        for _, row in shap_df.head(5).iterrows()
    ]


def get_cached_top_features():
    """Load SHAP feature rankings once and reuse them."""

    global _TOP_FEATURES_CACHE

    if _TOP_FEATURES_CACHE is None:
        _TOP_FEATURES_CACHE = get_top_features()

    return _TOP_FEATURES_CACHE


# --------------------------------------------------
# UNIFIED PREDICTION FUNCTION
# --------------------------------------------------

def predict_from_features(features):
    """
    Predict bearing condition from 12 extracted vibration features.

    Parameters:
        features: Dictionary containing all 12 feature values.

    Returns:
        Dictionary containing fault, confidence, anomaly,
        SHAP global feature rankings and recommendation.
    """

    if not isinstance(features, dict):
        raise TypeError(
            "Input must be a dictionary of vibration features."
        )

    missing = [
        feature for feature in FEATURE_COLUMNS
        if feature not in features
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    input_df = pd.DataFrame(
        [[features[name] for name in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    values = input_df.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Input contains NaN or infinite values."
        )

    # Load cached models.
    classifier, anomaly_model, anomaly_scaler = (
        get_cached_models()
    )

    # ----------------------------------------------
    # 1. RANDOM FOREST FAULT CLASSIFICATION
    # ----------------------------------------------

    predicted_fault = classifier.predict(input_df)[0]

    probabilities = classifier.predict_proba(input_df)[0]

    confidence = float(np.max(probabilities))

    # ----------------------------------------------
    # 2. ISOLATION FOREST ANOMALY DETECTION
    # ----------------------------------------------

    scaled_input = anomaly_scaler.transform(
        input_df.to_numpy(dtype=float)
    )

    anomaly_prediction = anomaly_model.predict(
        scaled_input
    )[0]

    decision_score = anomaly_model.decision_function(
        scaled_input
    )[0]

    anomaly_label = (
        "anomaly"
        if anomaly_prediction == -1
        else "normal"
    )

    # Higher score means more anomalous.
    anomaly_score = float(-decision_score)

    # ----------------------------------------------
    # 3. MAINTENANCE RECOMMENDATION
    # ----------------------------------------------

    recommendation = get_maintenance_recommendation(
        predicted_fault
    )

    # ----------------------------------------------
    # 4. GLOBAL SHAP FEATURE IMPORTANCE
    # ----------------------------------------------

    top_features = get_cached_top_features()

    # ----------------------------------------------
    # 5. FINAL RESPONSE
    # ----------------------------------------------

    return {
        "predicted_fault": str(predicted_fault),

        "confidence": round(confidence, 4),

        "anomaly_status": anomaly_label,

        "anomaly_score": round(anomaly_score, 6),

        "top_features": top_features,

        "maintenance_recommendation": recommendation,

        "disclaimer": (
            "Model confidence is not a calibrated failure probability. "
            "Anomaly score is not a probability. "
            "Predictions require engineering verification."
        )
    }


# --------------------------------------------------
# TEST ALL FOUR FAULT CLASSES
# --------------------------------------------------

def test_all_fault_classes():

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    print("Loading feature dataset...")

    dataset = pd.read_csv(DATASET_FILE)

    print("Total windows:", len(dataset))

    missing_columns = [
        column for column in FEATURE_COLUMNS + ["fault_type"]
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset missing columns: {missing_columns}"
        )

    print("\nTESTING ALL FOUR FAULT CLASSES")
    print("=" * 60)

    test_results = []

    for fault in FAULT_CLASSES:

        class_data = dataset[
            dataset["fault_type"] == fault
        ]

        if class_data.empty:
            print(f"\nSkipping {fault}: no samples found.")
            continue

        # Select one real feature window from this class.
        sample = class_data.iloc[0]

        sample_features = {
            feature: float(sample[feature])
            for feature in FEATURE_COLUMNS
        }

        result = predict_from_features(sample_features)

        actual_fault = fault
        predicted_fault = result["predicted_fault"]

        is_correct = actual_fault == predicted_fault

        test_results.append({
            "actual_fault": actual_fault,
            "predicted_fault": predicted_fault,
            "confidence": result["confidence"],
            "anomaly_status": result["anomaly_status"],
            "correct": is_correct
        })

        print(f"\nActual fault       : {actual_fault}")
        print(f"Predicted fault    : {predicted_fault}")
        print(f"Confidence         : {result['confidence']}")
        print(f"Anomaly status     : {result['anomaly_status']}")

        print(
            "Maintenance severity:",
            result["maintenance_recommendation"]["severity"]
        )

        print(
            "Recommendation:",
            result["maintenance_recommendation"]["action"]
        )

        print(
            "Test result:",
            "PASS" if is_correct else "MISMATCH"
        )

        print("-" * 60)

    # ----------------------------------------------
    # TEST SUMMARY
    # ----------------------------------------------

    if not test_results:
        raise RuntimeError(
            "No fault classes were available for testing."
        )

    results_df = pd.DataFrame(test_results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "prediction_smoke_test.csv"

    results_df.to_csv(output_file, index=False)

    correct_count = int(results_df["correct"].sum())
    total_count = len(results_df)

    print("\nTEST SUMMARY")
    print("=" * 60)

    print(f"Classes tested : {total_count}")
    print(f"Correct results: {correct_count}")
    print(f"Mismatches     : {total_count - correct_count}")

    print(
        "Smoke test agreement:",
        f"{correct_count}/{total_count}"
    )

    print("\nResults saved:", output_file)

    print("\nALL CLASS TESTS COMPLETED")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    test_all_fault_classes()
