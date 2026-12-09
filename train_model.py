import json
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --- Preprocessing (sama persis dengan notebook) ---
df = pd.read_csv("Cleaned-2_Final_Rumah.csv").drop_duplicates()
df = df[
    df["Harga"].between(100_000_000, 30_000_000_000)
    & df["Luas Tanah"].between(20, 2000)
    & df["Luas Bangunan"].between(20, 2000)
    & df["Kamar Tidur"].between(1, 10)
    & df["Kamar Mandi"].between(1, 10)
    & df["Garasi"].between(0, 5)
].reset_index(drop=True)

X, y = df.drop(columns="Harga"), df["Harga"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Model dan parameter terbaik hasil tuning ---
if os.path.exists("best_params.json"):
    with open("best_params.json") as f:
        cfg = json.load(f)
else:
    cfg = {"model": "random_forest", "params": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2}}
# Batasi jumlah pohon agar file .pkl kecil (< 25 MB, muat di upload web GitHub).
# Pada tes, 100 pohon memberi akurasi hampir sama dengan 200 pohon.
MAX_POHON = 100
if cfg["model"] == "random_forest":
    cfg["params"]["n_estimators"] = min(cfg["params"].get("n_estimators", MAX_POHON), MAX_POHON)
print("Model:", cfg["model"], "| params:", cfg["params"])

if cfg["model"] == "ridge":
    estimator, scale = Ridge(**cfg["params"]), True
elif cfg["model"] == "gradient_boosting":
    estimator, scale = HistGradientBoostingRegressor(random_state=42, **cfg["params"]), False
else:
    estimator, scale = RandomForestRegressor(random_state=42, n_jobs=-1, **cfg["params"]), False

pre = ColumnTransformer([
    ("num", StandardScaler() if scale else "passthrough",
     ["Kamar Tidur", "Kamar Mandi", "Garasi", "Luas Tanah", "Luas Bangunan"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["Kecamatan"]),
])
model = TransformedTargetRegressor(
    regressor=Pipeline([("prep", pre), ("model", estimator)]),
    func=np.log1p, inverse_func=np.expm1,
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"MAE: Rp {mean_absolute_error(y_test, pred):,.0f}")
print(f"R2 (log): {r2_score(np.log1p(y_test), np.log1p(pred)):.3f}")
print(f"Median % error: {np.median(np.abs(y_test - pred) / y_test) * 100:.1f}%")

joblib.dump(model, "model_harga_rumah.pkl", compress=3)  
ukuran = os.path.getsize("model_harga_rumah.pkl") / 1e6
print(f"Tersimpan: model_harga_rumah.pkl ({ukuran:.1f} MB, scikit-learn {sklearn.__version__})")
