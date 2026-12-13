# Dataset and Methodology

## 1. Data source

Recordings come from the Case Western Reserve University (CWRU) Bearing Data Center. Only
**drive-end (DE) accelerometer** signals are used. The pipeline applies no unit conversion.

## 2. Curated recording selection (16 recordings)

| Class | Files | Condition | Loads | Source sampling rate |
|---|---|---|---|---|
| Normal | 97–100.mat | Normal baseline | 0–3 HP | 48 kHz |
| Inner race | 105–108.mat | 0.007-inch fault | 0–3 HP | 12 kHz |
| Ball | 118–121.mat | 0.007-inch fault | 0–3 HP | 12 kHz |
| Outer race | 130–133.mat | 0.007-inch fault, @6 position | 0–3 HP | 12 kHz |

- Four recordings per class, one per motor load.
- The MATLAB signal-variable name for each file is in `ml/data/dataset_metadata.csv`.
- `146.mat` is excluded because its condition has not been verified as part of the selected @6 series.
- Only one fault size (0.007 inch) is used, so other fault severities are not represented.
- Normal recordings are 48 kHz and fault recordings are 12 kHz, so sampling rate differs by class in the source data.

## 3. Preprocessing (`ml/src/preprocessing.py`)

For each recording in the metadata file:

1. Load the drive-end signal using the variable name from the metadata.
2. Remove the DC offset (subtract the mean of the whole recording).
3. If the source rate is 48 kHz, resample to 12 kHz with `scipy.signal.resample_poly(up=1, down=4)`.
   Other rates are rejected.
4. Cut into **2,048-sample windows with a 1,024-sample hop** (50% overlap). Incomplete
   trailing windows are dropped.
5. Save windows and recording metadata (class, load, RPM, fault diameter, source file) as
   compressed `.npz` files in `ml/data/processed/`.

| Class | Windows |
|---|---|
| Normal | 409 |
| Inner race | 472 |
| Ball | 469 |
| Outer race | 471 |
| **Total** | **1,821** |

Overlapping windows share samples, so they are **correlated observations, not independent samples**.
Only the normal recordings go through the resampling step. Whether this lets a model separate
normal from fault by resampling traces has not been tested.

## 4. Features (`ml/src/feature_extraction.py`)

Each window yields 12 features:

| Group | Features |
|---|---|
| Time domain | `mean`, `std`, `variance`, `rms`, `skewness`, `kurtosis` (Fisher, i.e. excess), `peak` (maximum absolute value), `peak_to_peak`, `crest_factor` (peak / RMS) |
| Frequency domain | `dominant_frequency`, `spectral_centroid`, `spectral_energy`, from the magnitude spectrum of the Hann-windowed window with the DC bin set to zero |

Several features (`peak`, `variance`, `std`, `rms`, `peak_to_peak`, `spectral_energy`) depend on
absolute signal amplitude. Recording metadata (filename, label, window index, RPM, load, fault
size) is stored next to the features but is **not** a model input.

## 5. Models

### Fault classifier (`ml/src/fault_classifier.py`)

- Random Forest on all 12 features, with no feature scaling.
- 300 trees, maximum depth 18, minimum leaf size 2, balanced class weights, random seed 42.
- Output per window: a predicted class and the highest class probability, reported as `confidence`.
- The shipped model (`ml/models/fault_classifier.joblib`) is trained on **all 1,821 windows from all 16
  recordings**. The script describes it as a development model for backend integration.

### Anomaly detector (`ml/src/anomaly_detection.py`) — supplementary, experimental

- `StandardScaler` plus Isolation Forest on the same 12 features, fitted **only on the 409 normal
  windows** (4 recordings). It has 300 trees, `contamination=0.05` and seed 42.
- A window is flagged as an anomaly when Isolation Forest labels it an outlier.
- The anomaly score is the negative of scikit-learn's `decision_function`, so higher means more
  anomalous, and a score above 0 corresponds to a flagged window.
- `contamination=0.05` is a model setting. It is not a measured false-alarm rate.
- It is not a reliable standalone alarm.

### Combining windows into one result (`ml/src/csv_inference.py`)

- `predicted_fault` is the class with the most window predictions (majority vote).
  If two or more classes tie, the result is `uncertain` and no confidence is reported.
- `average_confidence` is the mean confidence of the windows that voted for the winning class.
- `fault_distribution` is the percentage of windows assigned to each class.
- `anomaly_rate` is the percentage of windows flagged. `mean_anomaly_score` is the mean score.

### Global feature ranking

`ml/results/shap_feature_importance.csv` holds a **global, model-level** ranking: one row per feature,
with a `mean_absolute_shap` value. The API returns the top five as `top_features`. The ranking is the
same for every upload and does **not** explain any individual uploaded signal.

### Maintenance recommendations

Each predicted class maps to a fixed recommendation (`fault_type`, `severity`, `action`, `checks`) from
`ml/src/maintenance_recommendations.py`. These are inspection suggestions, not confirmed diagnoses.

## 6. Evaluation

### Why splits are grouped by recording

Windows cut from one recording overlap and share the same machine state, load and noise. A random
window split puts near-duplicates of test windows into training, inflating scores and saying nothing
about generalisation. All evaluation scripts therefore split by source recording.
**Random window splits must not be reported as evidence of generalisation.**

### Protocols in `ml/src/`

| Script | Protocol |
|---|---|
| `fault_classifier.py` | `GroupKFold` with one fold per recording (16 folds, grouped by `filename`), i.e. leave-one-recording-out. Prints **window-level** results only. Stops if a recording appears in both train and test. |
| `evaluate_recording_holdout.py` | `LeaveOneGroupOut` by recording. Prints window-level and recording-level results. |
| `evaluate_unseen_load.py` | `LeaveOneGroupOut` by motor load. All four recordings at one load are held out and the model trains on the other three loads. Prints window-level and recording-level results. |
| `load_leakage_check.py` | Diagnostic: a decision tree given only `motor_load_hp`, grouped by recording, to test whether load metadata alone predicts the class. |

The two `evaluate_*` scripts compare all 12 features against a `std`-only baseline, using the same Random
Forest settings as the shipped classifier. Other scripts in `ml/src/` (anomaly hold-out, feature
ablation, single-feature test, correlation and frequency analyses) are exploratory.

### Window-level and recording-level results

- **Window-level** metrics score each 2,048-sample window. Windows are correlated, so the effective
  sample size is closer to 16 recordings than 1,821 windows.
- **Recording-level** results give one decision per recording. In the `evaluate_*` scripts this is the
  class with the highest mean Random Forest class score across the recording's windows. The application
  uses a **majority vote** instead, with ties reported as `uncertain`. The two rules can disagree, so
  recording-level evaluation results do not describe the application's exact decision rule.

### Reported result

Team members reported that the recording-aware scripts classified 16 of 16 recordings correctly.
Treat this as an **exploratory result on 16 recordings from one test rig and one fault size**. It is
not a performance guarantee and says nothing about other machines, sensors, fault sizes, noise
conditions or real-world data. The scripts print their results to the console, and this document does
not reproduce numbers that are not stored in the repository.

### What the evaluation does not cover

- In leave-one-recording-out, each held-out recording has three same-class recordings at other loads in
  training. It does not test unseen machines, sensors or fault sizes.
- The shipped classifier and anomaly detector were trained on all recordings, so no recording in this
  dataset is an independent test of the shipped models.
- `predict.py` contains a smoke test that predicts the first window of each class from the training
  features. It checks that the code runs and is not accuracy evidence.
- `105_csv_inference_smoke_test.csv` is useful for testing the software pipeline, but it comes from a
  recording used during model development, so it is not independent accuracy evidence.

## 7. Reproducing the pipeline

Run from the repository root, because the scripts use paths relative to it. Raw `.mat` files must be in
`ml/data/raw/`, named as in `ml/data/dataset_metadata.csv`. Install `ml/requirements.txt` first.
Retraining overwrites the tracked files in `ml/models/`.

```bash
python ml/src/preprocessing.py            # raw .mat -> ml/data/processed/*_windows.npz
python ml/src/feature_extraction.py       