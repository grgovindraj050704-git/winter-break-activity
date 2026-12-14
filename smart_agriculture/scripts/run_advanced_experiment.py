"""Tune and evaluate five irrigation classifiers on the prepared Kaggle sample."""
from __future__ import annotations
from pathlib import Path
import json
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling import FEATURES, TARGET, normalize_columns

DATA = ROOT / "data" / "kaggle_irrigation_upload.csv"
OUT = ROOT / "artifacts" / "advanced"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

df = normalize_columns(pd.read_csv(DATA))
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.25, random_state=SEED, stratify=y)
prep = ColumnTransformer([("numeric", Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())]), FEATURES)])

specs = {
    "Logistic regression": (LogisticRegression(max_iter=1200, class_weight="balanced", random_state=SEED),
        {"model__C": [.1, 1.0, 10.0]}),
    "Random forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
        {"model__n_estimators": [80], "model__max_depth": [None, 14], "model__min_samples_leaf": [2]}),
    "Extra trees": (ExtraTreesClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
        {"model__n_estimators": [80], "model__max_depth": [None, 14], "model__min_samples_leaf": [2]}),
    "Histogram gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
        {"model__learning_rate": [.05, .1], "model__max_leaf_nodes": [15, 31], "model__max_iter": [100, 180]}),
}
cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
models = {"Majority baseline": Pipeline([("prep", prep), ("model", DummyClassifier(strategy="most_frequent"))])}
best_params, cv_best_f1, rows = {"Majority baseline": {}}, {"Majority baseline": np.nan}, []
for name, (estimator, grid) in specs.items():
    pipe = Pipeline([("prep", prep), ("model", estimator)])
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=1, refit=True,
                          return_train_score=False, verbose=0)
    search.fit(X_train, y_train)
    models[name] = search.best_estimator_
    best_params[name] = search.best_params_
    cv_best_f1[name] = search.best_score_
    print(f"{name}: CV F1={search.best_score_:.4f}; params={search.best_params_}")
models["Majority baseline"].fit(X_train, y_train)

cms = {}
for name, model in models.items():
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "CV F1": cv_best_f1[name],
        "Best parameters": json.dumps(best_params[name], sort_keys=True)})
    cms[name] = confusion_matrix(y_test, pred, labels=[0, 1])
metrics = pd.DataFrame(rows).sort_values("F1", ascending=False)
metrics.to_csv(OUT / "model_metrics.csv", index=False)
pd.DataFrame([{"Model": n, "TN": int(cm[0,0]), "FP": int(cm[0,1]),
               "FN": int(cm[1,0]), "TP": int(cm[1,1])} for n, cm in cms.items()]).to_csv(OUT / "confusion_matrices.csv", index=False)
(OUT / "best_parameters.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(9, 5))
metrics.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(kind="bar", ylim=(0,1), ax=ax)
ax.set_title("Tuned model comparison — Kaggle-derived sample holdout"); ax.set_ylabel("Score"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=18); fig.tight_layout()
fig.savefig(OUT / "model_comparison.png", dpi=180); plt.close(fig)

winner = metrics.iloc[0]["Model"]
fig, ax = plt.subplots(figsize=(4.8,4.3))
ConfusionMatrixDisplay(cms[winner], display_labels=["Low", "Medium/High"]).plot(ax=ax, cmap="Greens", colorbar=False)
ax.set_title(f"{winner} · untouched 25% holdout"); fig.tight_layout(); fig.savefig(OUT / "confusion_matrix_best.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(6,5))
for name, model in models.items():
    if name != "Majority baseline": RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0,1],[0,1],"k--",alpha=.5); ax.set_title("ROC curves · holdout"); fig.tight_layout(); fig.savefig(OUT / "roc_curves.png", dpi=180); plt.close(fig)

winner_model = models[winner]
small_n = min(3000, len(X_test))
perm = permutation_importance(winner_model, X_test.iloc[:small_n], y_test.iloc[:small_n],
    scoring="f1", n_repeats=8, random_state=SEED, n_jobs=1)
importance = pd.DataFrame({"Feature": FEATURES, "Mean F1 decrease": perm.importances_mean,
    "Std": perm.importances_std}).sort_values("Mean F1 decrease", ascending=True)
importance.to_csv(OUT / "permutation_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(7,4.5)); ax.barh(importance["Feature"], importance["Mean F1 decrease"],
    xerr=importance["Std"], color="#438c67", alpha=.9); ax.set_xlabel("Decrease in holdout F1 after shuffling");
ax.set_title(f"Permutation importance · {winner}"); fig.tight_layout(); fig.savefig(OUT / "permutation_importance.png", dpi=180); plt.close(fig)

# SHAP is optional. If installed, build an explainability plot on 100 holdout rows.
try:
    import shap
    sample = X_test.sample(n=min(100, len(X_test)), random_state=SEED)
    explainer = shap.Explainer(winner_model.predict_proba, X_train.sample(n=min(100, len(X_train)), random_state=SEED))
    shap_values = explainer(sample)
    vals = shap_values[..., 1] if len(shap_values.shape) == 3 else shap_values
    plt.figure(); shap.plots.beeswarm(vals, max_display=len(FEATURES), show=False)
    plt.tight_layout(); plt.savefig(OUT / "shap_summary.png", dpi=180, bbox_inches="tight"); plt.close()
    (OUT / "explainability.txt").write_text("SHAP permutation explainer run for top model; see shap_summary.png.\n", encoding="utf-8")
except ImportError:
    (OUT / "explainability.txt").write_text(
        "SHAP is optional and was not installed in this environment. Model-agnostic permutation importance was computed instead.\n"
        "Grad-CAM is designed for convolutional image models; this project uses tabular sensor features, so it is not applicable.\n", encoding="utf-8")

print("\nHoldout results (25%, seed 42):")
print(metrics.drop(columns="Best parameters").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\nBest F1 model: {winner}; outputs: {OUT}")
