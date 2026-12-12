
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score


DATA_FILE = Path("ml/results/bearing_features.csv")
OUTPUT_FILE = Path("ml/results/feature_ablation_results.csv")

TARGET = "fault_type"
GROUP = "filename"

FEATURE_SETS = {
    "all_12_features": [
        "mean", "std", "variance", "rms",
        "skewness", "kurtosis", "peak",
        "peak_to_peak", "crest_factor",
        "dominant_frequency", "spectral_centroid",
        "spectral_energy",
    ],

    "amplitude_features": [
        "std", "variance", "rms",
        "peak", "peak_to_peak", "crest_factor",
    ],

    "frequency_features": [
        "dominant_frequency",
        "spectral_centroid",
        "spectral_energy",
    ],

    "statistical_features": [
        "mean", "skewness", "kurtosis",
    ],
}


def build_model():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def main():

    df = pd.read_csv(DATA_FILE)

    results = []

    groups = df[GROUP]
    y = df[TARGET]

    splitter = GroupKFold(
        n_splits=groups.nunique()
    )

    print("FEATURE ABLATION EXPERIMENT")
    print("=" * 60)

    for set_name, features in FEATURE_SETS.items():

        X = df[features]

        predictions = pd.Series(
            index=df.index,
            dtype=object
        )

        print(f"\nTesting: {set_name}")

        for train_idx, test_idx in splitter.split(
            X, y, groups
        ):

            model = build_model()

            model.fit(
                X.iloc[train_idx],
                y.iloc[train_idx]
            )

            fold_predictions = model.predict(
                X.iloc[test_idx]
            )

            predictions.iloc[test_idx] = fold_predictions

        accuracy = accuracy_score(
            y,
            predictions
        )

        balanced = balanced_accuracy_score(
            y,
            predictions
        )

        print("Features:", len(features))
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced:.4f}")

        results.append({
            "feature_set": set_name,
            "number_of_features": len(features),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
        })

    results_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFINAL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
