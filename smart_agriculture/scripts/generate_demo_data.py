from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261011)
n = 2400
moisture = rng.uniform(8, 75, n)
temp = rng.normal(27, 6, n).clip(8, 45)
humidity = rng.uniform(20, 95, n)
rainfall = rng.exponential(2.5, n).clip(0, 35)
# Explicit rule-based labels for UI/pipeline smoke demonstration, not observed labels.
score = (moisture < (31 + .22 * (temp - 25) - .07 * (humidity - 60))) & (rainfall < 4.5)
noise = rng.random(n) < .045
need = np.logical_xor(score, noise).astype(int)
df = pd.DataFrame({"soil_moisture": moisture.round(2), "temperature": temp.round(2),
                   "humidity": humidity.round(2), "rainfall": rainfall.round(2), "irrigation_need": need})
(ROOT / "data").mkdir(exist_ok=True)
df.to_csv(ROOT / "data" / "demo_sensor_readings.csv", index=False)
print(f"Wrote {len(df)} synthetic demonstration records; positive class={need.mean():.3f}")
