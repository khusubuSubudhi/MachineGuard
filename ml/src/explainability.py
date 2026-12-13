
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_FILE = Path("ml/results/bearing_features.csv")
MODEL_FILE = Path("ml/models/fault_classifier.joblib")

RESULTS_DIR = Path("ml/results")

SHAP_CSV = RESULTS_DIR / "shap_feature_importance.csv"
SHAP_PLOT = RESULTS_DIR / "shap_feature_importance.png"

SAMPLE_SIZE = 100
RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

def load_inputs():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    df = pd.read_csv(DATA_FILE)

    saved = joblib.load(MODEL_FILE)

    model = saved["model"]
    features = saved["feature_columns"]

    X = df[features].copy()

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Features contain invalid values.")

    return df, model, features, X


# --------------------------------------------------
# GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

def calculate_feature_importance(model, features):

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    return importance_df


# --------------------------------------------------
# SHAP EXPLANATION
# --------------------------------------------------

def calculate_shap_values(model, X, features):

    print("\nCalculating SHAP values...")

    sample = X.sample(
        n=min(SAMPLE_SIZE, len(X)),
        random_state=RANDOM_STATE
    )

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(sample)

    # Handle multiclass SHAP output formats.
    if isinstance(shap_values, list):

        values = np.stack(
            shap_values,
            axis=-1
        )

    else:
        values = np.asarray(shap_values)

    # Expected shape:
    # samples x features x classes
    if values.ndim == 3:

        mean_importance = np.abs(values).mean(
            axis=(0, 2)
        )

    elif values.ndim == 2:

        mean_importance = np.abs(values).mean(axis=0)

    else:
        raise ValueError(
            f"Unexpected SHAP array shape: {values.shape}"
        )

    shap_df = pd.DataFrame({
        "feature": features,
        "mean_absolute_shap": mean_importance
    })

    shap_df = shap_df.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    return shap_df, sample, values


# --------------------------------------------------
# SAVE VISUALIZATIONS
# --------------------------------------------------

def save_visualizations(importance_df, shap_df):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Random Forest feature importance.
    plt.figure(figsize=(10, 6))

    plt.barh(
        importance_df["feature"][::-1],
        importance_df["importance"][::-1]
    )

    plt.xlabel("Random Forest Importance")
    plt.title("MachinaGuard - Feature Importance")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "random_forest_feature_importance.png",
        dpi=300
    )

    plt.close()

    # SHAP feature importance.
    plt.figure(figsize=(10, 6))

    plt.barh(
        shap_df["feature"][::-1],
        shap_df["mean_absolute_shap"][::-1]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title("MachinaGuard - SHAP Feature Importance")
    plt.tight_layout()

    plt.savefig(
        SHAP_PLOT,
        dpi=300
    )

    plt.close()

    importance_df.to_csv(
        RESULTS_DIR / "random_forest_feature_importance.csv",
        index=False
    )

    shap_df.to_csv(
        SHAP_CSV,
        index=False
    )

    print("\nVisualizations and reports saved.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading model and dataset...")

    df, model, features, X = load_inputs()

    print("Dataset windows:", len(X))
    print("Features:", len(features))

    importance_df = calculate_feature_importance(
        model,
        features
    )

    shap_df, sample, shap_values = calculate_shap_values(
        model,
        X,
        features
    )

    print("\nRANDOM FOREST FEATURE IMPORTANCE")
    print(importance_df.to_string(index=False))

    print("\nSHAP GLOBAL FEATURE IMPORTANCE")
    print(shap_df.to_string(index=False))

    save_visualizations(
        importance_df,
        shap_df
    )

    print("\n================================")
    print("EXPLAINABILITY COMPLETE")
    print("================================")


if __name__ == "__main__":
    main()
