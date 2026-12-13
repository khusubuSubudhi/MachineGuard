# API and CSV Reference

Local base URL: `http://127.0.0.1:8000`. The frontend dev server proxies `/api` to this address
(`frontend/vite.config.js`).

## Workflow

1. `POST /api/upload` validates and stores the CSV and returns a generated storage name.
2. `POST /api/analyze` runs inference on that stored file and saves the result.
3. `GET /api/history` lists saved analyses.

## CSV input requirements

- `.csv` file, not empty, at most **10 MB**.
- A header row with columns named exactly **`time`** and **`vibration`** (case-sensitive). Other columns are ignored.
- Both columns fully numeric, with no missing values.
- `time` in **seconds**, strictly increasing, with uniform spacing (every interval within 5% of the median).
- Sampling rate, computed as `round(1 / median interval)`, of exactly **12,000 Hz or 48,000 Hz**.
  It is read from the `time` column and is not entered separately.
- At least **2,048 samples after resampling**: 2,048 rows at 12 kHz, 8,192 rows at 48 kHz.
- Analysis removes the DC offset, resamples 48 kHz data to 12 kHz, and uses 2,048-sample windows with a
  1,024-sample hop.
- Values should be on the same scale as the CWRU drive-end recordings (see LIMITATIONS.md).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service message |
| GET | `/api/health` | Health check |
| POST | `/api/upload` | Upload and validate a CSV (multipart field `file`) |
| POST | `/api/analyze` | Analyze a stored CSV |
| GET | `/api/history` | List analyses (`machine_id` optional, `limit` 1–100, default 50) |
| GET | `/api/history/{analysis_id}` | One analysis |
| DELETE | `/api/history/{analysis_id}` | Delete one analysis |

### POST /api/upload

Response: `message`, `filename`, `file_size`, `validation` (`columns`, `row_count`, `column_count`),
and `storage` (the generated name to pass to `/api/analyze`).
Errors: `400` (not `.csv`, empty file, or failed validation), `413` (over 10 MB).

### POST /api/analyze

JSON body: `machine_id` (string) and `stored_filename` (the `storage` value from the upload).
Errors: `400` invalid filename, `404` stored file not found, `422` input rejected by the ML code (for
example too short or an unsupported sampling rate), `503` ML model files unavailable, `500` unexpected error.

## Analysis output fields

| Field | Meaning |
|---|---|
| `analysis_id` | Database id of the saved result |
| `machine_id`, `filename` | The submitted machine id and the stored file name |
| `status` | Processing status (`completed`), not machine health |
| `predicted_fault` | Class with the most window votes: `normal`, `inner_race`, `ball` or `outer_race`. `uncertain` if classes tie |
| `fault_distribution` | Percentage of windows assigned to each class (sums to 100) |
| `average_confidence` | Mean top-class probability of the Random Forest over only the windows that voted for the winning class (0–1); `null` when `uncertain`. **Uncalibrated. Not a probability of correctness or failure.** |
| `anomaly_rate` | Percentage (0–100) of windows flagged by the experimental Isolation Forest |
| `mean_anomaly_score` | Mean Isolation Forest score (higher is more anomalous; above 0 corresponds to a flagged window). **Not a probability.** Experimental |
| `windows_analyzed` | Number of 2,048-sample windows used |
| `top_features` | The top five **global** features by mean absolute SHAP value, as `{feature, importance}`. Identical for every upload. **Not an explanation of the uploaded signal** |
| `maintenance_recommendation` | Object with `fault_type`, `severity`, `action` and `checks` (a list). Inspection suggestions, not a confirmed diagnosis |
| `disclaimer` | Text supplied by the ML code |

History endpoints return the same fields except `top_features` and `disclaimer`, plus `id` and `created_at`.

## Example (software pipeline test only)

Input: a synthetic 12,000-row Gaussian-noise CSV at 12 kHz (`time,vibration`). It verifies that upload,
inference and storage work. It is **not** a bearing signal, and the predicted class carries no meaning.

Upload response:
```json
{"message":"File uploaded and validated successfully","filename":"synthetic_test.csv",
 "file_size":420019,"validation":{"columns":["time","vibration"],"row_count":12000,
 "column_count":2},"storage":"<generated name>.csv"}
```

Analyze response (abridged):
```json
{"analysis_id":1,"machine_id":"DOC-TEST","status":"completed",
 