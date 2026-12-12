
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score

df = pd.read_csv("ml/results/bearing_features.csv")

# Motor load is recording-level metadata, not a vibration feature.
X = df[["motor_load_hp"]]
y = df["fault_type"]
groups = df["filename"]

cv = GroupKFold(n_splits=groups.nunique())

predictions = [None] * len(df)

for train_idx, test_idx in cv.split(X, y, groups):

    model = DecisionTreeClassifier(random_state=42)

    model.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]
    )

    fold_predictions = model.predict(
        X.iloc[test_idx]
    )

    for idx, prediction in zip(test_idx, fold_predictions):
        predictions[idx] = prediction

print("MOTOR-LOAD-ONLY DIAGNOSTIC")
print("--------------------------------")

print(
    "Accuracy:",
    round(accuracy_score(y, predictions) * 100, 2),
    "%"
)

print("\nConfusion matrix:")
print(pd.crosstab(
    y,
    pd.Series(predictions, name="predicted")
))
