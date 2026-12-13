
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq
from scipy.signal import windows

# Directories
PROCESSED_DIR = Path("ml/data/processed")
RESULTS_DIR = Path("ml/results")

# ============================================================
# 1. FEATURE EXTRACTION
# ============================================================

def extract_features(signal, sampling_rate):

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError(
            "Signal must be a 1D array with at least 2 samples."
        )

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            "Signal contains NaN or infinite values."
        )

    # ---------------- TIME-DOMAIN FEATURES ----------------

    mean_value = np.mean(signal)
    std_value = np.std(signal)
    variance = np.var(signal)
    rms = np.sqrt(np.mean(signal ** 2))

    peak = np.max(np.abs(signal))
    peak_to_peak = np.ptp(signal)

    crest_factor = peak / (rms + 1e-12)

    skewness = skew(signal)
    kurt = kurtosis(signal, fisher=True)

    # ---------------- FREQUENCY-DOMAIN FEATURES ----------------

    hann_window = windows.hann(len(signal))

    spectrum = np.abs(
        rfft(signal * hann_window)
    )

    frequencies = rfftfreq(
        len(signal),
        d=1 / sampling_rate
    )

    # Ignore DC component
    spectrum[0] = 0

    dominant_index = np.argmax(spectrum)

    dominant_frequency = frequencies[dominant_index]

    spectral_centroid = (
        np.sum(frequencies * spectrum) /
        (np.sum(spectrum) + 1e-12)
    )

    spectral_energy = np.sum(spectrum ** 2)

    return {
        "mean": mean_value,
        "std": std_value,
        "variance": variance,
        "rms": rms,
        "skewness": skewness,
        "kurtosis": kurt,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "spectral_energy": spectral_energy
    }

# ============================================================
# 2. BUILD FEATURE DATASET
# ============================================================

def build_feature_dataset():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_features = []

    files = sorted(
        PROCESSED_DIR.glob("*_windows.npz")
    )

    if not files:
        raise FileNotFoundError(
            "No processed window files found."
        )

    # Process each recording
    for filepath in files:

        print(f"\nExtracting features: {filepath.name}")

        with np.load(filepath) as data:

            signal_windows = data["windows"]

            fault_type = str(
                data["fault_type"].item()
            )

            original_filename = str(
                data["filename"].item()
            )

            sampling_rate = int(
                data["sampling_rate"].item()
            )

            rpm = float(
                data["rpm"].item()
            )

            signal_variable = str(
                data["signal_variable"].item()
            )

            motor_load_hp = int(
                data["motor_load_hp"].item()
            )

            fault_diameter_in = float(
                data["fault_diameter_in"].item()
            )

            # Extract features from each window
            for index, signal in enumerate(signal_windows):

                features = extract_features(
                    signal,
                    sampling_rate
                )

                # Recording-level metadata
                features["filename"] = original_filename
                features["signal_variable"] = signal_variable
                features["fault_type"] = fault_type
                features["window_index"] = index
                features["sampling_rate_hz"] = sampling_rate
                features["rpm"] = rpm
                features["motor_load_hp"] = motor_load_hp
                features["fault_diameter_in"] = fault_diameter_in

                all_features.append(features)

        print(
            f"Windows processed: {len(signal_windows)}"
        )

    # Convert extracted features into DataFrame
    feature_df = pd.DataFrame(all_features)

    # ========================================================
    # 3. FEATURE VALIDATION
    # ========================================================

    numeric_columns = feature_df.select_dtypes(
        include=[np.number]
    ).columns

    # Check missing values
    missing_counts = feature_df[numeric_columns].isna().sum()

    print("\nMissing numerical values:")

    print(
        missing_counts[missing_counts > 0]
    )

    # Check actual infinite values
    infinite_counts = np.isinf(
        feature_df[numeric_columns].to_numpy()
    ).sum(axis=0)

    infinite_report = pd.Series(
        infinite_counts,
        index=numeric_columns
    )

    print("\nInfinite numerical values:")

    print(
        infinite_report[infinite_report > 0]
    )

    if infinite_report.sum() > 0:

        raise ValueError(
            "Actual infinite values detected in feature dataset."
        )

    # Missing RPM is allowed because it is metadata.
    # Signal features must not contain missing values.

    feature_columns = [
        col for col in numeric_columns
        if col != "rpm"
    ]

    if feature_df[feature_columns].isna().any().any():

        raise ValueError(
            "Missing values detected in signal features. "
            "Investigate before training."
        )

    # ========================================================
    # 4. SAVE FEATURE DATASET
    # ========================================================

    output_path = (
        RESULTS_DIR / "bearing_features.csv"
    )

    feature_df.to_csv(
        output_path,
        index=False
    )

    # ========================================================
    # 5. DISPLAY RESULTS
    # ========================================================

    print(
        "\n========== FEATURE EXTRACTION COMPLETE =========="
    )

    print(
        f"Total windows: {len(feature_df)}"
    )

    print(
        "Signal features: 12"
    )

    print(
        f"Total columns: {len(feature_df.columns)}"
    )

    print(
        f"Output saved: {output_path}"
    )

    print("\nClass distribution:")

    print(
        feature_df["fault_type"].value_counts()
    )

    print("\nRecording distribution:")

    print(
        feature_df.groupby(
            ["filename", "fault_type"]
        ).size()
    )

    print("\nFeature dataset shape:")

    print(
        feature_df.shape
    )

# ============================================================
# 6. MAIN
# ============================================================

if __name__ == "__main__":

    build_feature_dataset()