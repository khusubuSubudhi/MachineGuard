
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score

DATA_FILE = Path("ml/results/bearing_features.csv")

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

def main():

    df = pd.read_csv(DATA_FILE)

    y = df["fault_type"]
    groups = df["filename"]

    splitter = GroupKFold(
        n_splits=groups.nunique()
    )

    results = []

    print("SINGLE FEATURE EVALUATION")
    print("=" * 60)

    for feature in FEATURES:

        X = df[[feature]]
        predictions = pd.Series(
            index=df.index,
            dtype=object
        )

        for train_idx, test_idx in splitter.split(
            X, y, groups
        ):

            model = RandomForestClassifier(
                n_estimators=300,
                max_depth=18,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )

            model.fit(
                X.iloc[train_idx],
                y.iloc[train_idx]
            )

            predictions.iloc[test_idx] = model.predict(
                X.iloc[test_idx]
            )

        accuracy = accuracy_score(y, predictions)
        balanced = balanced_accuracy_score(y, predictions)

        results.append({
            "feature": feature,
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
        })

        print(
            f"{feature:25s} "
            f"Accuracy: {accuracy:.4f} "
            f"Balanced: {balanced:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        "accuracy",
        ascending=False
    )

    output = Path(
        "ml/results/single_feature_results.csv"
    )

    results_df.to_csv(output, index=False)

    print("\nFINAL RANKING")
    print(results_df.to_string(index=False))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
