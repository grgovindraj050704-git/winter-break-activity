from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling import compare_models

df = pd.read_csv(ROOT / "data" / "demo_sensor_readings.csv")
metrics, fitted, _, cleaned = compare_models(df)
out = ROOT / "artifacts"; out.mkdir(exist_ok=True)
metrics.to_csv(out / "model_metrics.csv", index=False)
rows = []
for name, (_, cm) in fitted.items():
    rows.append({"Model": name, "TN": int(cm[0,0]), "FP": int(cm[0,1]), "FN": int(cm[1,0]), "TP": int(cm[1,1])})
pd.DataFrame(rows).to_csv(out / "confusion_matrices.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
plot = metrics.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
plot.plot(kind="bar", ax=ax, ylim=(0,1), color=["#8ab17d", "#e9c46a", "#2a9d8f", "#457b9d", "#bc6c25"])
ax.set_ylabel("Score"); ax.set_title("Synthetic demo holdout metrics (not field results)"); ax.tick_params(axis="x", rotation=20); ax.legend(loc="lower right", ncol=2); fig.tight_layout()
fig.savefig(out / "model_comparison.png", dpi=170); plt.close(fig)
best = metrics.iloc[0]["Model"]
fig, ax = plt.subplots(figsize=(4,4)); ConfusionMatrixDisplay(fitted[best][1], display_labels=["No", "Yes"]).plot(ax=ax, cmap="Greens", colorbar=False); ax.set_title(f"{best} · synthetic holdout"); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=170); plt.close(fig)
print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"Saved metrics and figures to {out}")
