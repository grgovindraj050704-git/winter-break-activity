"""Prepare Kaggle Predicting Irrigation Need train.csv for the app's schema.

The Kaggle target is ordinal (Low / Medium / High). This script collapses it to
binary: Low=0, Medium/High=1, then writes the four numeric app features only.
"""
from pathlib import Path
import argparse
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling import FEATURES, TARGET, normalize_columns

parser = argparse.ArgumentParser()
parser.add_argument("input_csv", help="Path to the downloaded Kaggle train.csv")
parser.add_argument("--output", default=str(ROOT / "data" / "kaggle_irrigation_upload.csv"))
parser.add_argument("--max-rows", type=int, default=20000, help="Stratified sample size; use 0 for all rows")
args = parser.parse_args()
df = normalize_columns(pd.read_csv(args.input_csv))
if args.max_rows and len(df) > args.max_rows:
    df, _ = train_test_split(df, train_size=args.max_rows, stratify=df[TARGET], random_state=42)
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
df[FEATURES + [TARGET]].to_csv(args.output, index=False)
print(f"Prepared {len(df):,} rows at {args.output}")
print("Binary label mapping: Low=0; Medium/High=1 (class proportions preserved)")
print(df[TARGET].value_counts(normalize=True).sort_index().rename("fraction"))
