"""Latih ulang model di komputer lokal supaya versi scikit-learn pasti cocok dengan app.py.
Taruh Cleaned-2_Final_Rumah.csv di folder yang sama, lalu jalankan: python train_model.py
"""
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("Cleaned-2_Final_Rumah.csv").drop_duplicates()
df = df[
    df["Harga"].between(100_000_000, 30_000_000_000)
    & df["Luas Tanah"].between(20, 2000)
    & df["Luas Bangunan"].between(20, 2000)
    & (df["Kamar Tidur"] <= 10)
    & (df["Kamar Mandi"] <= 10)
    & (df["Garasi"] <= 5)
].reset_index(drop=True)

X, y = df.drop(columns="Harga"), df["Harga"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pre = ColumnTransformer([
    ("num", "passthrough", ["Kamar Tidur", "Kamar Mandi", "Garasi", "Luas Tanah", "Luas Bangunan"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["Kecamatan"]),
])
model = TransformedTargetRegressor(
    regressor=Pipeline([("prep", pre),
                        ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))]),
    func=np.log1p, inverse_func=np.expm1,
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"MAE: Rp {mean_absolute_error(y_test, pred):,.0f}")
print(f"R2 (log): {r2_score(np.log1p(y_test), np.log1p(pred)):.3f}")
print(f"Median % error: {np.median(np.abs(y_test - pred) / y_test) * 100:.1f}%")

joblib.dump(model, "model_harga_rumah.pkl")
print("Tersimpan: model_harga_rumah.pkl (scikit-learn", sklearn.__version__ + ")")
