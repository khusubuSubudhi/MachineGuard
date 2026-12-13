
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

INPUT = Path("ml/results/bearing_features.csv")
OUTPUT = Path("ml/results")

df = pd.read_csv(INPUT)

metadata = [
    "filename",
    "fault_type",
    "window_index"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata
]

# Calculate feature correlations
correlation = df[feature_columns].corr()

# Save correlation matrix
correlation.to_csv(
    OUTPUT / "feature_correlation.csv"
)

# Visualize correlation matrix
plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True
)

plt.title("MachinaGuard - Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT / "feature_correlation.png",
    dpi=150
)

plt.close()

print("Correlation analysis completed!")
print("\nCorrelation matrix:")
print(correlation.round(2))

print("\nSaved:")
print(OUTPUT / "feature_correlation.png")
print(OUTPUT / "feature_correlation.csv")
