# Dataset and Methodology

## 1. Data source

Vibration recordings come from the Case Western Reserve University (CWRU)
Bearing Data Center. Only **Drive-End (DE) accelerometer** signals are used.

## 2. Curated recording selection (16 recordings)

| Class | Files | Condition | Loads | Source sampling rate |
|---|---|---|---|---|
| Normal | 97–100.mat | Normal baseline | 0–3 HP | 48 kHz |
| Inner race | 105–108.mat | 0.007-inch fault | 0–3 HP | 12 kHz |
| Ball | 118–121.mat | 0.007-inch fault | 0–3 HP | 12 kHz |
| Outer race | 130–133.mat | 0.007-inch fault, @6 position | 0–3 HP | 12 kHz |

- Four recordings per class, one per motor load.
- MATLAB signal-variable names per file are in `ml/data/dataset_metadata.csv`.
- `146.mat` is **excluded**: its condition has not been verified as part of the
  selected @6 series.
- Only one fault size (0.007 inch) is used, so the classifier is not evaluated
  on other fault severities.
- The normal recordings were captured at 48 kHz and the fault recordings at
  12 kHz, so the sampling rate differs by class in the source data. Both are
  brought to 12 kHz in preprocessing.

## 3. Preprocessing

1. Remove the DC offset.
2. Resample 48 kHz recordings to 12 kHz with `scipy.signal.resample_poly`.
3. Segment into **2,048-sample windows with 50% overlap**.

| Class | Windows |
|---|---|
| Normal | 409 |
| Inner race | 472 |
| Ball | 469 |
| Outer race | 471 |
| **Total** | **1,821** |

Windows with 50% overlap share samples, so neighbouring windows are
**correlated observations, not independent samples**.

Raw `.mat` files and processed `.npz` windows are kept separate and are
git-ignored.

## 4. Features

Each window is summarised by **12 signal features**.
<!-- VERIFY: list the 12 feature names and formulas from the feature-extraction code. -->

| # | Feature | Domain |
|---|---|---|
| 1–12 | VERIFY | VERIFY |

## 5. Models

- **Fault classifier:** Random Forest on the 12 features, predicting one of
  four classes per window. <!-- VERIFY hyperparameters -->
- **Anomaly detector (supplementary, experimental):** Isolation Forest.
  It is not a reliable standalone alarm.
- **Recording-level result from windows:** window predictions are combined by
  voting. A tied vote can produce `"uncertain"`. <!-- VERIFY exact aggregation rule -->

### Global feature ranking

`ml/results/shap_feature_importance.csv` holds **global, model-level** feature
rankings. These describe the trained model overall. They are **not** an
explanation of any single uploaded signal. In the API output, `top_features`
carries these global rankings.

## 6. Evaluation strategy

### Why splits are grouped by recording

Windows from one recording overlap and share the same machine state, load and
noise. If windows are split randomly, near-duplicates of a test window sit in
the training set, so scores are inflated and say nothing about generalisation.
Evaluation splits are therefore **grouped by source recording**, and no
recording contributes windows to both training and test data.
<!-- VERIFY the exact scheme (e.g. leave-one-recording-out, grouped k-fold) and where it is implemented. -->

**Do not report random window splits as evidence of generalisation.**

### Window-level vs recording-level

- **Window-level metrics** score each 2,048-sample window. Windows are
  correlated, so the effective sample size is closer to the number of
  recordings than the number of windows.
- **Recording-level results** score one decision per recording.

### Exploratory result

Some recording-aware scripts reported **16/16 recordings classified
correctly** on this curated set. This is an **exploratory result on 16
recordings**, not a performance guarantee. It does not show that the model works
on other machines, fault sizes, loads, noise conditions or real-world data.
<!-- VERIFY: name the script(s) that produced this; do not add numbers that are not in script output. -->

### Smoke-test fixture

`105_csv_inference_smoke_test.csv` checks that the **software pipeline** runs
(upload, inference, storage, history). It comes from a recording used during
model development, so it is **not independent accuracy evidence**.

## 7. Reproducing the pipeline

<!-- VERIFY: only include commands confirmed by running them or reading the code. -->
```bash
# data preparation: VERIFY
# training: VERIFY
# evaluation: VERIFY
```