# Project Report and Execution Guide

## Project overview

AgriSense Cloud is a local, cloud-style smart-agriculture monitoring dashboard and irrigation-need prediction pipeline. The software demonstrates input validation, trend visualization, model benchmarking, and CSV export. It is an educational prototype; it does not connect to sensors, a hosted cloud, or a pump.

## Functional modules

1. **Data ingestion:** bundled demonstration CSV or uploaded labeled CSV.
2. **Validation:** required features, numeric conversion, binary target validation.
3. **Preprocessing:** median imputation and standardization in a pipeline.
4. **Prediction experiment:** majority baseline plus tuned logistic regression, random forest, extra trees, and histogram gradient boosting.
5. **Dashboard:** latest-row summary, sensor trend, recent records, metric table, confusion matrix, downloadable metrics.

## Hardware and cloud extension plan

For a physical demonstration, use an ESP32, calibrated capacitive soil-moisture probe, temperature/humidity sensor, and rain gauge. Send timestamped sensor readings through authenticated HTTPS or MQTT to a cloud endpoint, validate ranges and sensor identity, store time-series records, and render them in the dashboard. A pump/relay must include independent electrical and hydraulic protections, manual override, watchdog, and local fail-safe logic. Those physical/cloud components are proposals only; do not wire a real pump to this software without a separate safety and agronomic validation process.

## Dataset and reproducibility

`data/demo_sensor_readings.csv` is a deterministic synthetic demonstration. The evaluated file `data/kaggle_irrigation_upload.csv` is derived from the downloaded Kaggle `train.csv`: Low is mapped to 0, Medium/High to 1, the four numerical columns used by this project are retained, and 20,000 rows are sampled stratified with seed 42 to preserve class prevalence. Kaggle describes the competition dataset as model-generated, not independent field data. Its Rainfall_mm range in the prepared sample is unusually broad (up to about 2,500); do not interpret it as calibrated sensor readings without verifying the source units. Keep the original file for provenance and rerun `python scripts/prepare_public_dataset.py data/train.csv` to reproduce the prepared subset.

## Run instructions (Windows PowerShell)

```powershell
cd C:\Users\srushti\OneDrive\Documents\inhouse_project
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit. The upload format is a CSV with `soil_moisture`, `temperature`, `humidity`, `rainfall`, and `irrigation_need` columns. Target values must be 0 or 1. Common alternatives such as `soil moisture` and `rain` are normalized. The application uses a stratified random 75/25 split and seed 42.

Regenerate the example data and experiment artifacts:

```powershell
python scripts/generate_demo_data.py
python scripts/run_experiment.py
```

Generate Kaggle-derived EDA and tuned model results:

```powershell
python scripts/run_eda.py
python scripts/run_advanced_experiment.py
```

Open `notebooks/01_dataset_eda.ipynb` in VS Code with the Jupyter extension and select the project's Python environment. The notebook contains cells for data quality, class balance, distributions, class-wise plots, and correlations.

## Results interpretation

The original demonstration metrics at `artifacts/model_metrics.csv` are from the small rule-generated dataset and only verify the app pipeline. The tuned evaluation for the downloaded dataset is in `artifacts/advanced/` and should be used for the current project results. Accuracy can mislead when classes are imbalanced; inspect recall, precision, F1, ROC-AUC, and confusion counts. In irrigation applications, false negatives can mean water stress and false positives can waste water; choose metrics with local agronomists and evaluate real costs.

The completed tuned evaluation on the prepared 20,000-row Kaggle-derived sample is in `artifacts/advanced/`. It compares a majority baseline with four tuned model families. Random forest achieved holdout F1 0.734; histogram gradient boosting achieved ROC-AUC 0.853. The 5,000-row holdout was stratified and held out before tuning. These figures describe this competition-derived sample only; the source is generated data, and the four-feature reduction excludes crop, soil type, season, and other columns. EDA reports 0 missing feature values, 0 duplicate rows, 58.7% class 0 and 41.3% class 1. Permutation importance ranked soil moisture highest. See `artifacts/eda/` for the EDA figures.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.587 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.719 | 0.641 | 0.724 | 0.680 | 0.787 |
| Random forest | 0.790 | 0.770 | 0.702 | 0.734 | 0.847 |
| Extra trees | 0.780 | 0.760 | 0.685 | 0.720 | 0.837 |
| Histogram gradient boosting | 0.798 | 0.821 | 0.653 | 0.727 | 0.853 |

The holdout contained 2,936 class-0 and 2,064 class-1 records. Random forest confusion counts were TN=2,503, FP=433, FN=616, TP=1,448. Histogram gradient boosting attained the highest ROC-AUC (0.853), while random forest had the highest F1 (0.734). These are exploratory results on model-generated competition data, not field results.

## Study limitations and next evaluation

- Random row splitting can leak temporal/site patterns; split by farm and future season.
- The demo labels are rule-generated, and the Kaggle competition data is model-generated; neither is independent field ground truth.
- No independent farm measurements, uncertainty intervals, water-volume outcomes, or crop-yield endpoints are included.
- The demonstration action tile is a simple threshold cue, not model inference.
- Real deployment needs calibration, access control, encrypted transport, audit logs, cloud availability, and fail-safe device behavior.

For a defensible comparison, collect multi-site labeled sensor sequences; preserve site, timestamp, crop, and growth stage; tune on training farms only; test on an unseen farm/season; compare with a local threshold and scheduling baseline; report confidence intervals, per-class metrics, water applied, and missed stress events.

## Deliverables

- Source: `app.py`, `src/modeling.py`, `scripts/`.
- Data: `data/demo_sensor_readings.csv` (synthetic).
- Paper: `docs/research_paper.md`.
- Literature review: `docs/literature_review.md`.
- One-paragraph problem statement: `docs/problem_statement.md`.
- EDA notebook: `notebooks/01_dataset_eda.ipynb`.
- Presentation: `docs/presentation.html`.
- Experimental outputs: `artifacts/`.
