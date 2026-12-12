
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

DATA_FILE = Path("ml/results/bearing_features.csv")
MODEL_DIR = Path("ml/models")
RESULTS_DIR = Path("ml/results")

MODEL_FILE = MODEL_DIR / "isolation_forest.joblib"
SCALER_FILE = MODEL_DIR / "anomaly_scaler.joblib"

RANDOM_STATE = 42
CONTAMINATION = 0.05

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


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = FEATURE_COLUMNS + [
        "filename",
        "fault_type",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError(
            "Signal features contain missing values."
        )

    if not np.isfinite(
        df[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Signal features contain infinite values."
        )

    return df


# --------------------------------------------------
# TRAIN ANOMALY DETECTION MODEL
# --------------------------------------------------

def train_anomaly_detector():

    df = load_data()

    # Use only healthy recordings for training.
    normal_df = df[df["fault_type"] == "normal"].copy()

    if normal_df.empty:
        raise ValueError(
            "No normal recordings available for training."
        )

    print("\nDataset summary")
    print("------------------------------")
    print("Total windows:", len(df))
    print("Normal windows:", len(normal_df))
    print(
        "Normal recordings:",
        normal_df["filename"].nunique()
    )

    # Extract healthy vibration features.
    X_normal = normal_df[FEATURE_COLUMNS].to_numpy(
        dtype=float
    )

    # Standardize features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_normal)

    # Train Isolation Forest.
    model = IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_scaled)

    # Save model and scaler.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

    print("\nTraining completed.")
    print("------------------------------")
    print("Model saved:", MODEL_FILE)
    print("Scaler saved:", SCALER_FILE)

    return model, scaler


# --------------------------------------------------
# PREDICT ANOMALIES
# --------------------------------------------------

def predict_anomalies(df):

    if not MODEL_FILE.exists() or not SCALER_FILE.exists():
        raise FileNotFoundError(
            "Train the anomaly detector before prediction."
        )

    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_scaled = scaler.transform(X)

    # Isolation Forest: 1 = inlier, -1 = outlier.
    predictions = model.predict(X_scaled)

    # Higher decision scores indicate more normal samples.
    decision_scores = model.decision_function(X_scaled)

    results = df[
        ["filename", "fault_type", "window_index"]
    ].copy()

    results["anomaly_prediction"] = np.where(
        predictions == -1,
        "anomaly",
        "normal",
    )

    results["anomaly_score"] = -decision_scores

    return results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train_anomaly_detector()

    dataset = load_data()
    predictions = predict_anomalies(dataset)

    output_file = RESULTS_DIR / "anomaly_predictions.csv"
    predictions.to_csv(output_file, index=False)

    print("\nPrediction summary")
    print("------------------------------")
    print(
        predictions["anomaly_prediction"].value_counts()
    )

    print("\nPredictions saved:", output_file)
