# CSV Input and Output Reference

## CSV input requirements

- Numeric **time** column and numeric **vibration** column. <!-- VERIFY accepted column names/detection rule in predict_csv -->
- **Uniform sampling** at **12 kHz or 48 kHz**.
- 48 kHz input is resampled to 12 kHz.
- Minimum length after resampling is **2,048 samples**:
  - 12 kHz file: at least **2,048** rows
  - 48 kHz file: at least **8,192** rows
- Analysis uses 2,048-sample windows with 50% overlap.

## Endpoints

<!-- VERIFY against routes found in facts.txt -->
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/analyze` | Upload a CSV and get an analysis |
| GET | VERIFY | History |

## Output fields

<!-- VERIFY: replace names and types with the real JSON from /docs or an actual response. -->

| Field | Meaning |
|---|---|
| predicted class / fault class | Majority-vote class over analysed windows. May be `uncertain` on tied votes. |
| confidence | **Uncalibrated** model score. Not a probability of correctness or failure. |
| anomaly score | Isolation Forest output. **Not a probability.** Experimental. |
| anomaly rate | Percentage of windows flagged anomalous. |
| windows analysed | Number of 2,048-sample windows used. |
| top_features | **Global** model-level feature rankings. Same for every upload; not an explanation of this signal. |
| recommendations | Inspection suggestions, not confirmed diagnoses. |

## Example response

```json
// VERIFY: paste a real response from the smoke-test upload here, with any
// development-data caveat noted.
```