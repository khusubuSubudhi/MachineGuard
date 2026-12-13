# MachinaGuard

MachinaGuard is a **vibration-signal fault-classification prototype**. It uses
bearing recordings from the CWRU Bearing Data Center to classify four known
conditions: **normal, inner-race fault, ball fault, and outer-race fault**.

## Scope

- Classifies windows of a vibration signal into one of four known CWRU conditions.
- Includes a supplementary, **experimental** anomaly detector (Isolation Forest).
- Provides a CSV upload workflow with analysis results and history.

## What this project is not

- Not a remaining-useful-life (RUL) predictor.
- Not a production-validated alarm or early-failure detection system.
- Not validated on physical hardware or on machines other than the CWRU test rig.
- Confidence values and anomaly scores are **not probabilities of failure**.

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for details.

## Documentation

| Document | Contents |
|---|---|
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Dataset, preprocessing, features, models, evaluation |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Caveats and unsupported claims |
| [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) | CSV input requirements and output fields |

## Repository layout

<!-- VERIFY against `git ls-files` on the merged/main branch. -->
- `frontend/`: React + TypeScript UI (upload, results, history)
- `backend/`: FastAPI service that calls the ML code and stores history in SQLite
- `ml/`: preprocessing, features, models, inference, metadata
- `docs/`: project documentation

## Setup and usage

<!-- VERIFY: replace each block with the exact commands confirmed in facts.txt / by running them. -->

**Backend**
```bash
# VERIFY
```

**Frontend**
```bash
# VERIFY
```

**Tests**
```bash
# VERIFY (Person 2 reports 32 backend tests; confirm the command and the count)
```

## Data

Raw CWRU `.mat` recordings, processed `.npz` windows and generated results are
**not stored in Git**. Download the recordings listed in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) from the
[CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
and place them where the ML code expects them. <!-- VERIFY expected path -->

## Branch status

<!-- Update after the team merges. Do not cite commit hashes that have not been confirmed. -->

## Data source and license

CWRU bearing data: Case Western Reserve University Bearing Data Center. Cite
the source when using the data. License: see [LICENSE](LICENSE) if present.