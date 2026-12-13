
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import resample_poly


RAW_DIR = Path("ml/data/raw")
PROCESSED_DIR = Path("ml/data/processed")
METADATA_FILE = Path("ml/data/dataset_metadata.csv")

TARGET_FS = 12000
WINDOW_SIZE = 2048
OVERLAP = 0.5


def load_de_signal(filepath, signal_variable):

    data = loadmat(filepath)

    if signal_variable not in data:
        raise KeyError(
            f"{signal_variable} not found in {filepath}"
        )

    signal = np.asarray(
        data[signal_variable]
    ).flatten().astype(np.float64)

    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError(f"Invalid signal: {filepath}")

    return signal


def standardize_sampling_rate(signal, original_fs):

    if original_fs == TARGET_FS:
        return signal

    if original_fs == 48000:
        return resample_poly(signal, up=1, down=4)

    raise ValueError(
        f"Unsupported sampling rate: {original_fs}"
    )


def segment_signal(signal):

    step = int(WINDOW_SIZE * (1 - OVERLAP))

    segments = []

    for start in range(
        0,
        len(signal) - WINDOW_SIZE + 1,
        step
    ):
        segments.append(
            signal[start:start + WINDOW_SIZE]
        )

    if not segments:
        return np.empty(
            (0, WINDOW_SIZE),
            dtype=np.float64
        )

    return np.asarray(segments, dtype=np.float64)


def preprocess_dataset():

    metadata = pd.read_csv(METADATA_FILE)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for _, row in metadata.iterrows():

        filename = row["filename"]
        filepath = RAW_DIR / filename

        original_fs = int(row["sampling_rate_hz"])

        print(f"\nProcessing: {filename}")

        if not filepath.exists():
            raise FileNotFoundError(filepath)

        # Load exact signal
        signal = load_de_signal(
            filepath,
            row["signal_variable"]
        )

        original_samples = len(signal)

        # Remove DC offset
        signal = signal - np.mean(signal)

        # Standardize sampling rate
        signal = standardize_sampling_rate(
            signal,
            original_fs
        )

        # Segment standardized signal
        segments = segment_signal(signal)

        if len(segments) == 0:
            raise ValueError(
                f"No windows generated for {filename}"
            )

        rpm = (
            float(row["rpm"])
            if pd.notna(row["rpm"])
            else np.nan
        )

        output_file = (
            PROCESSED_DIR /
            f"{Path(filename).stem}_windows.npz"
        )

        np.savez_compressed(
            output_file,
            windows=segments,
            fault_type=str(row["fault_type"]),
            filename=filename,
            original_sampling_rate=original_fs,
            sampling_rate=TARGET_FS,
            rpm=rpm,
            window_size=WINDOW_SIZE,
            overlap=OVERLAP,
            signal_variable=str(row["signal_variable"]),
            fault_diameter_in=float(row["fault_diameter_in"]),
            motor_load_hp=int(row["motor_load_hp"])
        )

        print(f"Signal variable: {row['signal_variable']}")
        print(f"Original sampling rate: {original_fs} Hz")
        print(f"Target sampling rate: {TARGET_FS} Hz")
        print(f"Original samples: {original_samples}")
        print(f"Resampled samples: {len(signal)}")
        print(f"Window size: {WINDOW_SIZE}")
        print(f"Generated windows: {len(segments)}")
        print(f"Saved: {output_file}")


if __name__ == "__main__":
    preprocess_dataset()
