
from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path("ml/results/bearing_features.csv")

df = pd.read_csv(FILE)

metadata_columns = [
    "filename",
    "fault_type",
    "window_index"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

print("\n========== DATASET VALIDATION ==========")

print("\nDataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nInfinite values:")
print(
    np.isinf(df[feature_columns].to_numpy()).sum()
)

print("\nFeature statistics:")
print(df[feature_columns].describe().round(4))

print("\nClass distribution:")
print(df["fault_type"].value_counts())

print("\nRecording distribution:")
print(df.groupby(
    ["filename", "fault_type"]
).size())

print("\nDuplicate rows:", df.duplicated().sum())

print("\n========== VALIDATION COMPLETE ==========")
