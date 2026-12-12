
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_FILE = Path("ml/results/bearing_features.csv")
OUTPUT_DIR = Path("ml/results")

df = pd.read_csv(INPUT_FILE)

features = [
    "rms",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid"
]

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(3, 2, figsize=(14, 14))
axes = axes.flatten()

for i, feature in enumerate(features):
    sns.boxplot(
        data=df,
        x="fault_type",
        y=feature,
        ax=axes[i]
    )

    axes[i].set_title(f"{feature} by Fault Class")
    axes[i].set_xlabel("Fault class")
    axes[i].set_ylabel(feature.replace("_", " ").title())
    axes[i].tick_params(axis="x", rotation=15)

axes[-1].axis("off")

plt.tight_layout()

output = OUTPUT_DIR / "feature_comparison.png"
plt.savefig(output, dpi=150)
plt.close()

print("Feature visualization completed!")
print(f"Saved to: {output}")
