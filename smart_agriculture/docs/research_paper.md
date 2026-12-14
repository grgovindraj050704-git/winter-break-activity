# AgriSense Cloud: A Cloud-Ready Smart Agriculture Monitoring and Irrigation Prediction Prototype

**Review and prototype study · October 2026**

## Abstract

Smart agriculture can combine field sensing, network connectivity, cloud data services, and predictive models to support irrigation decisions. This paper reviews ten recent studies spanning cloud-enabled farm platforms, AIoT architectures, crop selection, and irrigation prediction, then specifies and implements AgriSense Cloud, a small, reproducible decision-support prototype. Its dashboard visualizes soil moisture, temperature, humidity, and rainfall and compares a majority-class baseline, logistic regression, random forest, and histogram gradient boosting for binary irrigation-need classification. Because no permissioned field dataset was available in the project environment, the runnable demonstration uses 2,400 explicitly simulated, rule-labeled records. Metrics generated from this data are pipeline demonstrations only: the labels encode a threshold rule, so these values cannot establish field generalization or operational benefit. The application also supports user-supplied labeled CSV data. A defensible next evaluation should use time- and farm-separated observations and compare the learned predictor with local agronomic scheduling and threshold rules.

**Keywords:** Smart agriculture; IoT; cloud computing; irrigation; machine learning; decision support.

## 1. Introduction

Farm decisions depend on interacting soil and weather conditions that vary by location, crop, growth stage, and time. Low-cost sensors and connected platforms can make observations available remotely, while machine learning can identify patterns in labeled data. Yet a classifier trained on a convenient dataset can fail when sensors, climate, crop, or management practices change. Data provenance and evaluation design are therefore central to a credible smart-agriculture prototype.

This work has two aims: (1) synthesize recent research relevant to cloud-connected smart agriculture and predictive irrigation; and (2) implement a transparent, locally runnable prototype that shows the telemetry-to-dashboard-to-model workflow. The contribution is an end-to-end educational artifact with explicit boundaries, not a validated irrigation controller.

**Problem statement.** Farmers need timely decisions from changing soil and weather conditions, but sensor values are difficult to interpret consistently and fixed schedules may ignore current conditions. This project investigates whether four available environmental features can distinguish low irrigation need from medium/high need in a public competition dataset, and packages the analysis in an accessible dashboard. The dataset is model-generated and the selected four-feature subset omits crop, soil, region, and management variables; therefore the experiment evaluates a reproducible prototype, not farm efficacy.

## 2. Literature review

The ten papers below are selected for relevance to cloud/edge architecture, IoT monitoring, ML crop decisions, and irrigation. Collectively they show a shift from sensor acquisition toward integrated decision support, while exposing recurring gaps around local validation, data quality, and reproducibility.

| # | Study | Approach and relevance | Limitation / design implication |
|---|---|---|---|
| 1 | Gómez et al. (2022), FARMIT [1] | Continuous crop-quality assessment using ML/DL with IoT smart-farming measurements. Supports combining repeated sensing with analytics. | Crop-quality task and its sensing context differ from irrigation need; transfer should not be assumed. |
| 2 | Vashisht et al. (2022), IoT framework for precision agriculture [2] | IoT measurement architecture and crop prediction using environmental/soil inputs. Motivates a modular sensor-to-backend pipeline. | Classifier results depend on the source dataset and should be independently reproduced. |
| 3 | “Towards making the fields talks” (2023) [3] | Real-time cloud-enabled IoT crop-management platform, including deployment and comparisons with related systems. Highlights cloud access and integrated field management. | A platform demonstration does not alone establish long-term agronomic impact. |
| 4 | Rani et al. (2023) [4] | ML-based crop selection from weather and soil conditions. Illustrates structured environmental features and crop decision support. | Crop suitability is not the same target as irrigation scheduling; labels and use cases must remain distinct. |
| 5 | Islam et al. (2023) [5] | Ensemble ML for suitable agricultural crop cultivation. Shows value of benchmarking multiple classifiers. | Regional dataset context limits direct portability. |
| 6 | Kaur, Bhatt & Raja (2024) [6] | Hybrid IoT irrigation prototype in Rajasthan; measures soil/weather signals and evaluates common ML models. Directly motivates sensing fields and baseline comparisons. | Reported accuracy is dataset- and deployment-specific; its values are not comparable to our synthetic demonstration. |
| 7 | Sharma & Rathore (2024) [7] | Cloud-based crop-yield prediction using a CNN/RNN hybrid over sensor and crop-growth inputs. Motivates cloud-hosted temporal prediction as a future extension. | Yield regression and our binary irrigation task have different targets and evaluation metrics. |
| 8 | Kaur et al. (2024), water management system [8] | Cloud and IoT irrigation management with a real-world deployment; emphasizes linking sensing, storage, and control. | Local operating conditions and deployment scale govern transferability. |
| 9 | AIoT for smart agriculture review (2024) [9] | Reviews AIoT architectures and applications including yield, water/soil management, and federated learning. Supports separating edge acquisition from cloud analytics. | A broad review identifies opportunities but does not validate this prototype's model. |
| 10 | Leo et al. (2024), ML for smart irrigation review [10] | Reviews ML-based irrigation and soil-moisture prediction, including the challenge of sparse/heterogeneous sensor observations. | The evidence base is heterogeneous; data splits and metrics need task-specific interpretation. |

### Synthesis and gap

Recent work supports a layered design: sensors/edge devices acquire and validate measurements; a network carries telemetry; a cloud or server stores and analyzes it; and a dashboard returns decisions to people. Crop recommendation, crop-yield estimation, plant health, and irrigation need are distinct prediction problems. Reported performance from one task cannot be compared numerically with another. Many papers describe systems with promising accuracy or resource benefits, but differences in datasets, labels, geography, and experimental design make those headline figures non-transferable. AgriSense therefore includes a simple majority baseline and frames external studies as context rather than as a directly comparable leaderboard.

## 3. Proposed methodology

### 3.1 Research question

Can a small cloud-ready monitoring application ingest sensor-like observations, visualize their recent history, and reproducibly compare common binary classifiers for irrigation-need decision support?

### 3.2 Dataset selection and provenance

The application ships with `data/demo_sensor_readings.csv`, generated by `scripts/generate_demo_data.py`. It has 2,400 rows and four numerical inputs plus rule-generated binary labels. These are **simulated observations**, not field data. A second evaluation dataset was downloaded from Kaggle's *Predicting Irrigation Need* competition [11]. The original `train.csv` contains 630,000 rows and a 3-class `Irrigation_Need` label (`Low`, `Medium`, `High`). The preparation script maps `Low→0` and `Medium/High→1`, selects soil moisture, temperature, humidity, and rainfall, and draws a stratified 20,000-row sample with seed 42 to preserve class prevalence. Kaggle states the competition data were generated from a deep-learning model; they are not independent field observations. In this dataset, the rainfall feature ranges up to about 2,500 in its source units, so numeric values should not be interpreted as calibrated local measurements without source-specific validation.

For external evaluation, the selected accessible candidate is Kaggle's *Predicting Irrigation Need* dataset (CC BY 4.0 as presented on the competition page) [11]. Its competition description states that the data are generated from a deep learning model trained on an irrigation prediction dataset. Thus it offers a public exercise dataset but not independent field ground truth. Download `train.csv` after accepting Kaggle terms, inspect feature/label definitions, normalize to the app's schema, and document the original citation/version. For a publishable/field study, prefer permissioned sensor logs with crop, site, timestamp, sensor calibration, intervention, and outcome metadata; collect labels from agronomic protocol rather than model-generated values.

### 3.3 Preparation and model evaluation

Required fields are checked and coerced to numeric values; missing feature values are median-imputed within a scikit-learn pipeline. The prepared Kaggle-derived sample is split once into 75% training and 25% holdout (seed 42), stratified by target. Hyperparameters are selected using two-fold stratified cross-validation within the training partition, optimizing F1. Four tuned model families are evaluated against a majority-class baseline: logistic regression, random forest, extra trees, and histogram gradient boosting. The final test partition is not used for tuning. Metrics are accuracy, precision, recall, F1, ROC-AUC, and confusion matrix. Permutation importance measures the change in F1 after shuffling each feature. Because the dataset is model-generated and lacks site/time groups, this random split is exploratory; a field study should hold out future periods and farms.

### 3.4 Decision support

The dashboard's action tile uses a visible, illustrative condition (`soil moisture < 30%` and `rainfall < 4 mm`) on the most recent row. It is deliberately distinct from the trained model output. The Kaggle-derived competition fields may have synthetic ranges, so this cue must not be interpreted as operational advice. No pump control is connected.

## 4. System architecture

```mermaid
flowchart LR
  A[Field sensors / CSV] --> B[Device or data gateway]
  B --> C[Transport: HTTPS or MQTT, future adapter]
  C --> D[Cloud API and time-series storage, future deployment]
  D --> E[Validation and preprocessing]
  E --> F[Model service: baseline comparison]
  D --> G[AgriSense dashboard]
  F --> G
  G --> H[Farmer / agronomist reviews recommendation]
```

Implemented components are CSV ingestion, local synthetic telemetry, preprocessing, classifier evaluation, plots, and dashboard. Gateway, MQTT/HTTPS endpoint, persistent cloud database, authentication, live devices, and actuator are architecture extension points and are not represented as implemented services.

## 5. Implementation

The prototype is written in Python with Streamlit, pandas, matplotlib, and scikit-learn. `src/modeling.py` normalizes supported column names, validates binary labels, imputes missing feature values, trains four candidates, and returns holdout metrics. `app.py` renders summary cards, a recent moisture chart, tabular observations, metrics, and confusion matrix. A user can upload an external CSV to rerun the evaluation. The deterministic synthetic data generator supports offline demonstration. The interface explicitly indicates the data source and warns that the rule-based demo cannot substantiate field performance.

## 6. Results

EDA covered missingness, duplicates, class balance, feature distributions, class-wise boxplots, and correlations. The prepared sample has 20,000 rows, no missing values or duplicate rows among the retained columns, and class fractions 58.7% Low/no need and 41.3% Medium/High. Rainfall has a broad and unusual source range (min 2.18; max 2499.69), reinforcing the need to validate units. The EDA notebook is `notebooks/01_dataset_eda.ipynb`; rendered tables and plots are under `artifacts/eda/`.

| Evaluation component | Demo setup |
|---|---|
| Dataset | 20,000-row stratified sample from Kaggle competition training set; 4 numeric features |
| Target | Low=0; Medium/High=1 (ordinal severity collapsed to binary) |
| Holdout / tuning | Stratified 75/25 split; 2-fold CV on training partition; seed 42 |
| Models | Majority baseline; tuned logistic regression, random forest, extra trees, histogram gradient boosting |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix; permutation importance |
| Interpretation | Competition data are model-generated; no independent farm-performance claim |

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.587 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.719 | 0.641 | 0.724 | 0.680 | 0.787 |
| Random forest | 0.790 | 0.770 | 0.702 | 0.734 | 0.847 |
| Extra trees | 0.780 | 0.760 | 0.685 | 0.720 | 0.837 |
| Histogram gradient boosting | 0.798 | 0.821 | 0.653 | 0.727 | 0.853 |

The 5,000-record holdout contained 2,936 class-0 and 2,064 class-1 examples. Random forest had the strongest F1 (0.734); histogram gradient boosting had the highest ROC-AUC (0.853) and accuracy (0.798). The random forest confusion matrix was TN=2,503, FP=433, FN=616, TP=1,448. Two-fold training CV F1 was 0.677 for logistic regression, 0.715 for random forest, 0.707 for extra trees, and 0.718 for histogram gradient boosting. Permutation importance ranked soil moisture highest (mean F1 decrease 0.271), followed by temperature (0.036), rainfall (0.028), and humidity (0.015). These are results on model-generated data and four selected features, not estimates of real-world performance. See `artifacts/advanced/model_comparison.png`, `confusion_matrix_best.png`, `roc_curves.png`, and `permutation_importance.png`.

The in-project comparison is against a majority baseline under a shared split and metric protocol. No numerical comparison is made against papers [6]–[8], because their targets, datasets, farms, and evaluation procedures differ. Grad-CAM is not applicable to tabular sensor classification (it is intended for convolutional image models). SHAP was not installed in the execution environment; permutation importance supplies model-agnostic feature ranking. The experiment script generates a SHAP summary if the optional `shap` package is installed. A next study should compare on held-out farm-season data and measure false-negative rate, water applied, missed stress events, and labor cost.

## 7. Conclusion

AgriSense Cloud demonstrates an end-to-end monitoring and prediction workflow with transparent data provenance and baselines. The literature supports layered IoT/cloud architectures and use of ML for agricultural decision support, while emphasizing the need for task-specific data and local evaluation. The prototype is runnable offline and accepts an external CSV. Its synthetic demonstration data, model-generated competition sample, and illustrative threshold are not suitable for real control. The most important next step is acquiring representative, consented field data and evaluating with site/time separation and agronomic outcomes.

## References

1. Gómez, Á. L. P., López-de-Teruel, P. E., Ruiz, A., & García-Mateos, G. (2022). FARMIT: Continuous assessment of crop quality using machine learning and deep learning techniques for IoT-based smart farming. *Cluster Computing, 25*, 2163–2178. https://doi.org/10.1007/s10586-021-03489-9
2. Vashisht, V., et al. (2022). IoT framework for measurement and precision agriculture: Predicting the crop using machine learning algorithms. *Technologies, 10*(1), 13. https://doi.org/10.3390/technologies10010013
3. “Towards making the fields talks: A real-time cloud enabled IoT crop management platform for smart agriculture.” (2023). *Frontiers in Plant Science, 13*, 1030168. https://doi.org/10.3389/fpls.2022.1030168
4. Rani, S., et al. (2023). Machine learning-based optimal crop selection system in smart agriculture. *Scientific Reports, 13*, 15997. https://doi.org/10.1038/s41598-023-42356-y
5. Islam, M. A., et al. (2023). Ensemble machine learning-based recommendation system for effective prediction of suitable agricultural crop cultivation. *Frontiers in Plant Science, 14*, 1234555. https://doi.org/10.3389/fpls.2023.1234555
6. Kaur, A., Bhatt, D. P., & Raja, L. (2024). Developing a hybrid irrigation system for smart agriculture using IoT sensors and machine learning in Sri Ganganagar, Rajasthan. *Journal of Sensors*, 2024, 6676907. https://doi.org/10.1155/2024/6676907
7. Sharma, A. K., & Rathore, A. S. (2024). Design and implementation of a cloud-based smart agriculture system for crop yield prediction using a hybrid deep learning algorithm. *Current Agriculture Research Journal, 12*(2). https://doi.org/10.12944/CARJ.12.2.17
8. “Enhancing water management in smart agriculture: A cloud and IoT-based smart irrigation system.” (2024). *Results in Engineering*. https://doi.org/10.1016/j.rineng.2024.102283
9. “Artificial intelligence of things (AIoT) for smart agriculture: A review of architectures, technologies and solutions.” (2024). *Journal of Network and Computer Applications*. https://doi.org/10.1016/j.jnca.2024.103905
10. Leo, M., et al. (2024). Machine learning for smart irrigation in agriculture: How far along are we? *Agricultural Water Management* (review). https://purecircles.uni-hohenheim.de/fileadmin/einrichtungen/purecircles/Dateien/Marco_leo-2024-Machine_Learning_for_Smart_Irrigation_in_Agriculture.pdf
11. Kaggle. (2026). *Predicting Irrigation Need: Playground Series Season 6, Episode 4* [Dataset]. https://www.kaggle.com/competitions/playground-series-s6e4/data
