# BankPredict — Bank Marketing Subscription Prediction

Full-stack academic Machine Learning application on the UCI **Bank Marketing** dataset:
predict whether a customer will subscribe to a term deposit (`yes` / `no`) **before** the call.

- **Frontend** — React + Vite + Tailwind CSS + React Router + Recharts + Axios
- **Backend** — Python + FastAPI
- **ML** — scikit-learn, the saved preprocessing pipeline, joblib artifacts
- **History** — SQLite

---

## 1. Project layout

```
bank_marketing_ml/
├── data/                          # UCI data + prepared splits (existing)
├── src/                           # data pipeline: cleaning, EDA, split, preprocessing
├── modeling/                      # ALL model code (read modeling/README.md)
│   ├── README.md                  # reading order and role of each file
│   ├── common.py                  # repeated steps: paths, loading, metrics, JSON
│   ├── models.py                  # every model definition and tuning setting
│   ├── compare_models.py          # trains and compares the 8 initial models
│   ├── tune_model.py              # pass 1: grid search + final evaluation
│   ├── improve_model.py           # pass 2: refine + decision threshold
│   ├── train_model_suite.py       # trains the 4 models exposed by the API
│   └── export_model.py            # OPTIONAL helper to produce an untuned artifact
├── models/
│   ├── preprocessor.joblib        # existing saved preprocessor (used by the API)
│   ├── best_model.joblib          # tuned Random Forest produced by the script below
│   ├── best_model_metadata.json   # name, version, hyperparameters, test metrics
│   ├── logistic_regression.joblib # supervised model (train_model_suite.py)
│   ├── svm_binary.joblib          # supervised SVM, RBF (train_model_suite.py)
│   └── svm_oneclass.joblib        # One-Class SVM trained on the NO class only
├── reports/
│   └── model_comparison.csv       # test-set metrics read by /api/model-performance
├── backend/
│   ├── main.py                    # FastAPI app + all endpoints
│   ├── config.py                  # every path / setting, env-overridable
│   ├── schemas.py                 # Pydantic request & response contracts
│   ├── requirements.txt
│   ├── .env.example
│   ├── evaluation/
│   │   └── model_evaluation.json  # status (initial/final), CV, confusion matrix
│   ├── services/
│   │   ├── model_service.py       # loads artifacts once at startup
│   │   ├── prediction_service.py  # DataFrame -> preprocessor -> classifier
│   │   ├── analytics_service.py   # dataset stats + performance from real files
│   │   └── history_service.py     # SQLite persistence
│   └── storage/
│       └── predictions.db         # created at first start
└── frontend/
    ├── .env.example
    └── src/
        ├── services/api.js        # centralized Axios client
        ├── components/            # layout + UI primitives
        ├── context/               # backend health polling
        ├── hooks/                 # data-fetching hook
        ├── lib/                   # formatting + form options/validation
        └── pages/                 # Dashboard, Predict, Performance, History
```

The existing pipeline (`src/`, `data/`) was **not modified**: the preprocessing artifact is
reused as-is (only `.transform()` is ever called on it). Tuning writes new artifacts into
`models/` and refreshed metrics into `reports/` and `backend/evaluation/`.

## 2. Prerequisites

- Python 3.10+ (tested with 3.14)
- Node.js 18+ (tested with 24)

## 3. Run the application

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

- API: <http://localhost:8000>
- Swagger docs: <http://localhost:8000/docs>
- CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` by default.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

- App: <http://localhost:5173>

Copy `frontend/.env.example` to `frontend/.env` to point the UI at another API URL
(`VITE_API_BASE_URL`). Copy `backend/.env.example` to `backend/.env` to override paths.

## 4. Model artifact (read this first)

The repository ships a **tuned classifier**: `models/best_model.joblib` (Random Forest,
selected by out-of-fold F1 at a tuned decision cut-off, saved with real probability support)
plus `models/best_model_metadata.json`. The pickle is joblib-compressed (≈2 s to load once at
startup). `GET /api/health` therefore returns `"status": "ok"` and `POST /api/predict` scores
real requests. See §7 for the measured results.

The metadata carries the operating point used for predictions:

```json
{ "decision_threshold": 0.2207 }
```

A customer is flagged as a potential subscriber when `probability >= decision_threshold`,
which is the cut-off that maximised F1 on out-of-fold predictions of the training split (the
test set was never used to pick it). The threshold only changes **how** the decision is taken:
the probability returned by the API is always the model's `predict_proba`. Without the key the
API falls back to the sklearn default (0.5).

If the artifact is ever removed or `BANK_MODEL_PATH` points to a missing file, the API falls
back to an explicit **not ready** state — `model_loaded: false` and **503** — and the UI disables
the Predict button:

```json
{
  "detail": {
    "code": "model_not_ready",
    "message": "Trained classifier not found at .../models/best_model.joblib ...",
    "model_loaded": false,
    "preprocessor_loaded": true
  }
}
```

### Replacing the saved artifact

Re-run the tuning script whenever the data or the search space changes (it refuses to overwrite
existing artifacts unless `--force` is passed):

```bash
python modeling/tune_model.py --force      # first pass: pick the best family
python modeling/improve_model.py --force   # second pass: refine + tune the cut-off
```

Or plug in your own estimator:

1. Save the final estimator with joblib **exactly as trained on the processed matrices**:

   ```python
   import joblib
   joblib.dump(final_model, "models/best_model.joblib")
   ```

   The estimator must accept the output of `models/preprocessor.joblib`
   (sparse is converted to dense automatically for estimators that need it).

2. (Recommended) add a sidecar so the UI can display a name and version:

   ```json
   { "name": "SVM", "version": "1.3.0", "trained_at": "2026-12-10T10:00:00Z" }
   ```

   Save it as `models/best_model_metadata.json`. Without it, the API reports the
   estimator class name and `model_version: null`.

3. Or point the API at another file without moving anything:

   ```
   BANK_MODEL_PATH=C:/path/to/tuned_model.joblib
   BANK_MODEL_NAME=SVM
   ```

4. Restart `uvicorn`. `GET /api/health` then returns `{"status": "ok", "model_loaded": true, ...}`.

### Optional: temporary artifact for a demo

`modeling/export_model.py` fits one of the **initial, untuned** configurations from
`modeling/models.py` (`EXPORT_BUILDERS`) on the existing processed matrices and saves it plus
metrics. It is opt-in, never runs automatically, and refuses to overwrite an existing file
unless `--force` is given:

```bash
python modeling/export_model.py --model logistic_regression
# or: --model svm --with-probability
```

### How the shipped model was produced

`modeling/tune_model.py` (the only script that wrote files in `models/` and `reports/`):

1. loads the processed matrices and labels produced by the existing pipeline
   (`data/processed/*.joblib`) — the saved preprocessor is reused, never refitted;
2. runs `GridSearchCV` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`,
   scoring **F1** (the target class is ~11%), over Logistic Regression, Random Forest,
   Histogram Gradient Boosting and KNN; SVM(`rbf`) is tuned on a 12,000-row stratified
   subsample because its fit cost is quadratic, then refitted on the full training split;
3. refits the winner on the whole training split and evaluates **every** model once on the
   held-out test set (the test set is never used for selection);
4. writes `models/best_model.joblib` + metadata, `reports/model_comparison.csv` and
   `backend/evaluation/model_evaluation.json` (`status: "final"`, tuning grid, CV block and
   confusion matrices).

A second pass, `modeling/improve_model.py`, then squeezed the result further without
touching the pipeline:

1. re-searches a neighbourhood of the four best families (Random Forest, Extra Trees,
   Histogram Gradient Boosting, Logistic Regression), scoring each candidate by the best F1
   **reachable on its precision/recall curve** — the cut-off is a free parameter, so a model
   that ranks customers better is no longer punished for being poorly calibrated at 0.5;
2. computes out-of-fold probabilities for the best configuration of every family (5 folds,
   same seed) and picks the cut-off maximising F1 on those out-of-fold predictions;
3. refits the winner on the whole training split, evaluates the test set once at that cut-off,
   and rewrites the model, its metadata (`decision_threshold`), the comparison CSV (with a
   `Threshold` column) and the evaluation JSON.

Configuration of the saved model:

```python
RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=6,
    max_features="sqrt",
    class_weight=None,          # probabilities stay near the 11% base rate
    random_state=42,
    n_jobs=1,
)  # predictions: probability >= 0.2207
```

Runtime is about 6 minutes for the first pass and 7 minutes for the second, on a laptop CPU.

### Probabilities

`probability` is returned **only** when the loaded estimator genuinely implements
`predict_proba`. An `SVC(probability=False)` returns `null`; `decision_function` scores are
never reported as probabilities. `GET /api/model-info` exposes `supports_probability`,
`probability_method` and `calibrated_probabilities`.

The shipped Random Forest exposes `predict_proba` natively, e.g.:

```json
{ "prediction": 1, "predicted_label": "yes", "model_name": "Random Forest", "probability": 0.707690 }
```

## 5. API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API availability **and** model readiness (`ok` / `degraded`) |
| GET | `/api/models` | The four models: key, label, kind, readiness, probability support |
| GET | `/api/model-info` | Model name/version, artifact paths, features, probability support (`?model=`) |
| POST | `/api/predict` | Score the 19 features with the saved pipeline (503 without a model) |
| GET | `/api/analytics/overview` | Live Pandas statistics from `data/bank_marketing_clean.csv` (`?refresh=true` bypasses the cache) |
| GET | `/api/model-performance` | Real metrics from `reports/model_comparison.csv` + evaluation JSON |
| GET | `/api/predictions` | History (`limit`, `offset`, `label`, `model`, `search`) |
| GET | `/api/predictions/{id}` | One stored prediction, with the customer input |
| DELETE | `/api/predictions/{id}` | Delete one record |
| DELETE | `/api/predictions` | Clear the history |

### Choosing the model

`POST /api/predict` accepts an optional `model` key. The four keys are:

| Key | Model | Trained on | Output |
|---|---|---|---|
| `random_forest` (default) | Random Forest | NO + YES | probability |
| `logistic_regression` | Logistic Regression | NO + YES | probability |
| `svm_binary` | SVM (RBF) | NO + YES | decision score |
| `svm_oneclass` | SVM One-Class | **NO only** | decision score |

The Predict page shows one card per model and sends the chosen key with the payload.
`svm_oneclass` follows the One-Class rule: `+1` = normal (NO), `-1` = anomaly (YES).
An unknown key returns **400** with `code: "unknown_model"`.

### Prediction payload

Exactly the 19 features consumed by the saved preprocessor:

```json
{
  "age": 41,
  "job": "management",
  "marital": "married",
  "education": "university.degree",
  "default": "no",
  "housing": "yes",
  "loan": "no",
  "contact": "cellular",
  "month": "may",
  "day_of_week": "mon",
  "pdays": null,
  "previous": 0,
  "poutcome": "nonexistent",
  "emp.var.rate": 1.1,
  "cons.price.idx": 93.994,
  "cons.conf.idx": -36.4,
  "euribor3m": 4.857,
  "nr.employed": 5191.0,
  "previously_contacted": 0
}
```

Response:

```json
{ "prediction": 1, "predicted_label": "yes", "model_name": "SVM", "probability": null }
```

Rules enforced by validation:

- `duration` and `campaign` are rejected (`extra="forbid"`) — leakage / unknown before the call.
- Original UCI category values only (e.g. `admin.`, `university.degree`, `nonexistent`).
- `previously_contacted = 0` ⇒ `pdays` **must** be `null`; `previously_contacted = 1` ⇒ `pdays`
  required and `< 999` (999 is the dataset's “never contacted” sentinel).
- Numeric ranges are validated (age 17–100, `previous` ≥ 0, economic indicator bounds).
- `pdays = null` is imputed by the **saved** pipeline (median), exactly as during training.

## 6. Data integrity rules

- The API never fits or re-fits a preprocessor; it only calls `.transform()` on the artifact
  saved by `src/preprocessing.py`, after checking its feature names against the request schema
  (a mismatch is reported in `/api/model-info`).
- The classifier is loaded once at startup, not per request.
- Analytics and metrics are computed from files on every request (with a TTL cache for the
  overview) — no statistic is hardcoded in Python or in React.
- A prediction is written to SQLite only after a successful model response; failures, validation
  errors and 503s never create a record.
- The frontend never invents a result: it displays the API response verbatim.

## 7. Updating the evaluation after tuning

Two files hold the reported metrics:

1. `reports/model_comparison.csv` — the test-set table
   (model × accuracy/precision/recall/F1, plus `CV-F1` and `Threshold` columns). It is read at
   request time, so re-running the tuning scripts updates the UI.
2. `backend/evaluation/model_evaluation.json` — evaluation **status** (`initial` / `final`),
   optional `evaluated_at`, the 5-fold cross-validation block, confusion matrices and the
   probability note. Set `"status": "final"` (and the final numbers) once tuning is complete;
   the Model Performance page then switches from the amber "initial" banner to "final".

Current state of this repository (**final**, produced by `modeling/train_model_suite.py`).
The API exposes exactly four models. Each row is measured on the same 8,236-row test set:

| Model | Accuracy | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| **Random Forest** (default) | **88.00%** | **47.42%** | **59.48%** | **52.77%** | 0.221 |
| SVM (binary, RBF) | 85.77% | 41.42% | 63.47% | 50.13% | sign |
| Logistic Regression | 83.07% | 36.00% | 64.55% | 46.22% | 0.500 |
| SVM One-Class (trained on NO) | 77.38% | 26.57% | 57.11% | 36.26% | sign |

Saved model: `RandomForestClassifier(n_estimators=400, min_samples_leaf=6, max_features="sqrt",
class_weight=None)`, 5-fold out-of-fold F1 = 50.36% at cut-off 0.2207, confusion matrix on the
test set `tn=6696, fp=612, fn=376, tp=552`. The One-Class SVM uses `nu = 0.21` and is fitted on
the 29,229 NO rows of the training split only.

Progress of the three runs, best model each time: untuned SVM F1 **49.98%** → first tuning pass
Random Forest F1 **51.19%** (accuracy 87.54%) → second pass **52.77%** (accuracy 88.00%,
precision 47.42%, recall 59.48%). The last two columns are worth noting: the model now reaches
the majority-class accuracy (88.73%) while still catching ~60% of the real subscribers, which
the baseline cannot do at all. With `duration` and `campaign` excluded (they are only known
after the call), F1 in the 0.50–0.53 range is the realistic ceiling for this dataset, which is
why F1 — not accuracy — drives the selection.

## 8. Notes and limitations

- `preprocessor.joblib` was pickled with scikit-learn **1.9.0**; this environment has 1.9.1.
  joblib loads it and emits an `InconsistentVersionWarning`. Install the exact version used for
  training (`pip install scikit-learn==1.9.0`) if you need bit-identical preprocessed outputs.
  The API surfaces this as an informational message in `/api/model-info`.
- No authentication: this is an academic demo (`DELETE` endpoints are open by design).
- The SQLite file (`backend/storage/predictions.db`) is created automatically and holds only
  prediction history.
