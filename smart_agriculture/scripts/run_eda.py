"""Generate EDA tables and figures for the prepared irrigation sample."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling import FEATURES, TARGET, normalize_columns

df = normalize_columns(pd.read_csv(ROOT / "data" / "kaggle_irrigation_upload.csv"))
out = ROOT / "artifacts" / "eda"; out.mkdir(parents=True, exist_ok=True)
df[FEATURES].describe().T.to_csv(out / "feature_summary.csv")
quality = pd.DataFrame({"missing": df.isna().sum(), "missing_pct": df.isna().mean()*100,
                        "unique": df.nunique()})
quality.to_csv(out / "data_quality.csv")
df[TARGET].value_counts().sort_index().rename(index={0:"Low",1:"Medium/High"}).to_csv(out / "class_counts.csv", header=["count"])

fig, ax = plt.subplots(figsize=(6,4))
df[TARGET].value_counts().sort_index().rename(index={0:"Low",1:"Medium / High"}).plot(kind="bar", ax=ax, color=["#86a873","#e5a84b"])
ax.set_title("Irrigation target distribution (prepared sample)"); ax.set_ylabel("Rows"); ax.set_xlabel("Binary class"); ax.tick_params(axis="x", rotation=0); fig.tight_layout()
fig.savefig(out / "target_distribution.png", dpi=180); plt.close(fig)

fig, axes = plt.subplots(2,2,figsize=(11,7))
for col, ax in zip(FEATURES, axes.ravel()):
    ax.hist(df[col].dropna(), bins=35, color="#438c67", alpha=.88)
    ax.set_title(col.replace("_"," ").title()); ax.set_ylabel("Count")
fig.suptitle("Feature distributions — prepared Kaggle-derived data"); fig.tight_layout()
fig.savefig(out / "feature_distributions.png", dpi=180); plt.close(fig)

fig, axes = plt.subplots(2,2,figsize=(11,7))
for col, ax in zip(FEATURES, axes.ravel()):
    groups=[df.loc[df[TARGET]==k,col].dropna() for k in (0,1)]
    ax.boxplot(groups, tick_labels=["Low","Medium/High"])
    ax.set_title(col.replace("_"," ").title()); ax.tick_params(axis="x",rotation=10)
fig.suptitle("Sensor features by target class"); fig.tight_layout()
fig.savefig(out / "features_by_class.png", dpi=180); plt.close(fig)

corr=df[FEATURES+[TARGET]].corr(numeric_only=True)
fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(corr,cmap="RdYlBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=35,ha="right"); ax.set_yticks(range(len(corr.columns)),corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=9)
fig.colorbar(im,ax=ax,label="Pearson correlation"); ax.set_title("Numeric feature correlation"); fig.tight_layout()
fig.savefig(out / "correlation_heatmap.png",dpi=180); plt.close(fig)

print(f"Rows: {len(df):,}; missing feature values: {int(df[FEATURES].isna().sum().sum())}; duplicates: {int(df.duplicated().sum())}")
print("Class fractions:", df[TARGET].value_counts(normalize=True).sort_index().round(4).to_dict())
print(df[FEATURES].describe().round(2).to_string())
print(f"EDA tables and figures written to {out}")
