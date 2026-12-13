# MachinaGuard

MachinaGuard is a **vibration-signal fault-classification prototype**. It uses bearing
recordings from the Case Western Reserve University (CWRU) Bearing Data Center to classify
four known conditions: **normal, inner-race fault, ball fault and outer-race fault**.

## Scope

- Classifies 2,048-sample windows of a vibration signal into one of the four CWRU conditions
  with a Random Forest, and combines the windows into one result per uploaded file.
- Includes a supplementary, **experimental** anomaly detector (Isolation Forest).
- Provides a web workflow: upload a CSV, view the analysis, browse saved history.

## What this project is not

- Not a remaining-useful-life (RUL) predictor.
- Not a production-validated alarm or an early-failure detection system.
- Not validated on physical hardware, or on any machine other than the CWRU test rig.
- Confidence values and anomaly scores are **not probabilities of failure**.

Details are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Dataset, preprocessing, features, models, evaluation |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Caveats and claims the project does not support |
| [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) | CSV input requirements, endpoints, output fields |

## Repository layout

- `ml/`: preprocessing, feature extraction, models, evaluation scripts, CSV inference (`ml/src/`),
  curated dataset metadata (`ml/data/dataset_metadata.csv`), trained models (`ml/models/`)
- `backend/`: FastAPI service (`backend/app/`) that calls `ml.src.csv_inference.predict_csv`
  and stores results in SQLite; tests in `backend/tests/`
- `frontend/`: React + TypeScript + Vite user interface
- `docs/`: project documentation

Note: until the `ml-development`, `backend-development` and `frontend-development` branches
are merged, these parts live on separate branches.

## Running the application locally

Start the backend (port 8000), from the `backend/` directory:

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Start the frontend in a second terminal. Vite proxies `/api` requests to `127.0.0.1:8000`:

```bash
cd frontend
npm install
npm run dev
```

Open the URL that Vite prints. Backend tests, from `backend/`:

```bash
python -m pytest
```

The trained models (`ml/models/*.joblib`) and the global feature-ranking file
(`ml/results/shap_feature_importance.csv`) are tracked in Git, so the application runs without
downloading data or retraining. Use the package versions pinned in `backend/requirements.txt`,
because the model files are scikit-learn pickles.

## Data

Raw CWRU `.mat` recordings, processed `.npz` windows and generated results are **not stored in
Git**. To rebuild the models, download the 16 recordings listed in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) from the
[CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) and place them in
`ml/data/raw/`, using the file names in `ml/data/dataset_metadata.csv`. The pipeline commands are in
section 7 of the methodology document. Retraining overwrites the tracked model files.

## Data source

CWRU Bearing Data Center, Case Western Reserve University. Cite the source when using the data.
The project license is in [LICENSE](LICENSE).