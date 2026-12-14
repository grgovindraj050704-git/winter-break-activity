"""Reproducible baseline models for irrigation-need classification."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

FEATURES = ["soil_moisture", "temperature", "humidity", "rainfall"]
TARGET = "irrigation_need"

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common names to the documented schema and validate fields."""
    aliases = {
        "soil_moisture": ["soil_moisture", "soil moisture", "soil_moisture_%", "moisture"],
        "temperature": ["temperature", "temperature_c", "air_temperature", "temp"],
        "humidity": ["humidity", "relative_humidity"],
        "rainfall": ["rainfall", "rainfall_mm", "rain", "precipitation"],
        "irrigation_need": ["irrigation_need", "irrigation need", "label", "target"],
    }
    reverse = {alias.lower(): key for key, names in aliases.items() for alias in names}
    df = df.copy()
    df.columns = [reverse.get(str(c).strip().lower(), str(c).strip().lower().replace(" ", "_")) for c in df.columns]
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Public Kaggle source labels irrigation need as Low / Medium / High.
    # Collapse that ordinal target to the app's binary decision: Low=0, Medium/High=1.
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        labels = df[TARGET].astype(str).str.strip().str.lower()
        mapping = {"low": 0, "medium": 1, "high": 1, "no": 0, "yes": 1,
                   "false": 0, "true": 1, "0": 0, "1": 1, "2": 1}
        df[TARGET] = labels.map(mapping)
    else:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        vals = set(df[TARGET].dropna().unique())
        if vals.issubset({0, 1, 2}):
            df[TARGET] = (df[TARGET] > 0).astype(int)
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("irrigation_need must contain only 0/1 labels")
    if df[TARGET].nunique() < 2:
        raise ValueError("Dataset needs examples of both classes")
    return df

def compare_models(raw: pd.DataFrame, test_size: float = .25, seed: int = 42):
    df = normalize_columns(raw)
    X, y = df[FEATURES], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prep = ColumnTransformer([("numeric", numeric, FEATURES)])
    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, random_state=seed),
    }
    results, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        prob = pipe.predict_proba(Xte)[:, 1] if hasattr(pipe, "predict_proba") else pred
        results.append({"Model": name, "Accuracy": accuracy_score(yte, pred),
                        "Precision": precision_score(yte, pred, zero_division=0),
                        "Recall": recall_score(yte, pred, zero_division=0),
                        "F1": f1_score(yte, pred, zero_division=0),
                        "ROC-AUC": roc_auc_score(yte, prob) if yte.nunique() == 2 else float("nan")})
        fitted[name] = (pipe, confusion_matrix(yte, pred, labels=[0, 1]))
    return pd.DataFrame(results).sort_values("F1", ascending=False), fitted, (Xtr, Xte, ytr, yte), df
