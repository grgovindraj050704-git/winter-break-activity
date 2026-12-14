# AgriSense Cloud — Smart Agriculture Monitoring & Prediction

A runnable, classroom-scale prototype for sensor telemetry, irrigation decision support, and model evaluation. The Streamlit application runs locally as a cloud-style dashboard; its in-memory simulation does **not** represent a deployed cloud service or live farm hardware.

## Quick start

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app starts with a deterministic, clearly marked synthetic dataset so the demo works offline. Use **Load external CSV** to train/evaluate on a labeled dataset. A public option is [Kaggle: Predicting Irrigation Need](https://www.kaggle.com/competitions/playground-series-s6e4/data). Download `train.csv` from Kaggle, then convert it to the app schema with `python scripts/prepare_public_dataset.py path\to\train.csv`; this makes `data/kaggle_irrigation_upload.csv`. The converter maps Low to 0 and Medium/High to 1 and samples up to 20,000 rows by default. Kaggle describes its competition dataset as model-generated, so it is not independent field validation. Do not use the demo model to control real pumps.

## Contents

- `app.py` — dashboard, telemetry simulator, CSV upload, model selection and results.
- `src/modeling.py` — preprocessing, stratified split, baseline comparison and metrics.
- `data/demo_sensor_readings.csv` — synthetic demo data; do not cite as observed farm data.
- `notebooks/01_dataset_eda.ipynb` — EDA notebook for the prepared Kaggle sample.
- `artifacts/eda/` — EDA tables and plots; `artifacts/advanced/` — tuned evaluation, confusion matrices, ROC and feature-importance plots.
- `docs/research_paper.md` — review/research-paper draft with ten recent sources.
- `docs/literature_review.md` and `docs/problem_statement.md` — stand-alone review and problem statement.
- `docs/project_report.md` — methodology and execution documentation.
- `docs/presentation.html` — standalone slide deck (open in a browser; arrow keys navigate).

## Data contract for external CSVs

Provide numeric columns `soil_moisture`, `temperature`, `humidity`, and `rainfall`, plus binary target `irrigation_need` (0/1). The app accepts the Kaggle data's original feature names through normalization where possible; check and rename the target to `irrigation_need` if needed. Never include personally identifying farm/operator information.

## Evaluation note

The top-level `artifacts/model_metrics.csv` is from the synthetic demo data. The tuned results from the Kaggle-derived sample are in `artifacts/advanced/`; the EDA figures are in `artifacts/eda/`. Kaggle describes its competition data as model-generated, so neither set establishes field generalization, water savings, yield improvement, or superiority over field systems. For a valid study, obtain permissioned sensor data, split by farm/time, compare against local scheduling, report uncertainty, and evaluate on an untouched farm/season.
