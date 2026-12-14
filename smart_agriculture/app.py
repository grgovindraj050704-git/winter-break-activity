from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.modeling import FEATURES, compare_models, normalize_columns

ROOT = Path(__file__).parent
st.set_page_config(page_title="AgriSense Cloud", page_icon="🌱", layout="wide")
st.title("🌱 AgriSense Cloud")
st.caption("Smart agriculture monitoring and irrigation decision support · prototype")
with st.sidebar:
    st.header("Data source")
    st.info("Demo mode uses simulated sensor readings. It is not live farm telemetry.")
    file = st.file_uploader("Load labeled CSV", type="csv", help="Required: soil_moisture, temperature, humidity, rainfall, irrigation_need")
    st.divider()
    st.caption("Research evaluation: holdout split, fixed random seed (42). Replace with farm/time grouped evaluation before field use.")

try:
    raw = pd.read_csv(file) if file else pd.read_csv(ROOT / "data" / "demo_sensor_readings.csv")
    df = normalize_columns(raw)
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

source = "Uploaded labeled dataset" if file else "Synthetic demonstration dataset"
st.warning(f"**{source}** — {len(df):,} rows. {('This dataset is simulated and rule-labeled.' if not file else 'Review source provenance and label meaning before interpreting metrics.')}")
latest = df.iloc[-1]
need = latest["soil_moisture"] < 30 and latest["rainfall"] < 4
cols = st.columns(4)
for col, name, unit in zip(cols, FEATURES, ["%", "°C", "%", "mm"]):
    col.metric(name.replace("_", " ").title(), f"{latest[name]:.1f} {unit}")
st.subheader("Current decision support")
st.metric("Suggested action for last row", "Irrigation may be needed" if need else "No irrigation indicated", delta="Rule-of-thumb view; verify locally" if need else "Check crop and soil conditions")
st.caption("The current-action tile is a simple transparent threshold cue, not the trained model output or an actuator command.")

left, right = st.columns([1.25, 1])
with left:
    st.subheader("Sensor history")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(df.index[-150:], df["soil_moisture"].tail(150), color="#287a4b", label="Soil moisture")
    ax.axhline(30, linestyle="--", color="#c37d21", label="Illustrative 30% cue")
    ax.set_ylabel("Moisture (%)"); ax.set_xlabel("Record"); ax.legend(frameon=False); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
with right:
    st.subheader("Recent records")
    st.dataframe(df[FEATURES + ["irrigation_need"]].tail(8), use_container_width=True, hide_index=True)

st.subheader("Model comparison")
try:
    results, fitted, splits, cleaned = compare_models(df)
    st.dataframe(results.style.format({c: "{:.3f}" for c in results.columns if c != "Model"}), use_container_width=True, hide_index=True)
    selected = st.selectbox("Confusion matrix model", list(fitted))
    _, cm = fitted[selected]
    fig, ax = plt.subplots(figsize=(4.2, 3.3)); im = ax.imshow(cm, cmap="Greens")
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], xlabel="Predicted", ylabel="Actual", title=selected)
    for i in range(2):
        for j in range(2): ax.text(j, i, str(cm[i,j]), ha="center", va="center", color="black")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.download_button("Download metrics CSV", results.to_csv(index=False), "model_metrics.csv", "text/csv")
except Exception as exc:
    st.error(f"Model evaluation failed: {exc}")

st.caption("Prototype only. Confirm sensor calibration, crop-specific thresholds, local agronomy, water availability, and fail-safe controls before operational use.")
