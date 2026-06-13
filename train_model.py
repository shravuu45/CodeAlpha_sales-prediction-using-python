"""
Trains the regression pipeline (same logic as main_analysis.py) and saves
the fitted pipeline + cleaned dataset so the Streamlit dashboard can load
them quickly without retraining every time.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sales_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

spend_cols = ["TV_Spend", "Radio_Spend", "Social_Media_Spend"]

# ---------------- Cleaning (same as main_analysis.py) ----------------
df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.drop_duplicates()
df["Platform"] = df["Platform"].str.strip().str.title()
df["Target_Segment"] = df["Target_Segment"].str.strip().str.title()

for col in spend_cols:
    df[col] = df[col].fillna(df[col].median())

Q1, Q3 = df["Sales"].quantile(0.25), df["Sales"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
df["Sales"] = df["Sales"].clip(lower=lower, upper=upper)
df = df.sort_values("Date").reset_index(drop=True)

# ---------------- Feature engineering ----------------
df["Total_Ad_Spend"] = df[spend_cols].sum(axis=1)
df["TV_Share"] = df["TV_Spend"] / df["Total_Ad_Spend"].replace(0, np.nan)
df["Radio_Share"] = df["Radio_Spend"] / df["Total_Ad_Spend"].replace(0, np.nan)
df["Social_Share"] = df["Social_Media_Spend"] / df["Total_Ad_Spend"].replace(0, np.nan)
df[["TV_Share", "Radio_Share", "Social_Share"]] = df[
    ["TV_Share", "Radio_Share", "Social_Share"]
].fillna(0)

df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)
df["Sales_per_AdDollar"] = (df["Sales"] / df["Total_Ad_Spend"].replace(0, np.nan)).fillna(0)

# ---------------- Train/test split ----------------
feature_cols = [
    "TV_Spend", "Radio_Spend", "Social_Media_Spend",
    "Total_Ad_Spend", "TV_Share", "Radio_Share", "Social_Share",
    "Platform", "Target_Segment", "Month", "DayOfWeek", "IsWeekend"
]
X = df[feature_cols]
y = df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

numeric_features = [
    "TV_Spend", "Radio_Spend", "Social_Media_Spend", "Total_Ad_Spend",
    "TV_Share", "Radio_Share", "Social_Share", "Month", "DayOfWeek", "IsWeekend"
]
categorical_features = ["Platform", "Target_Segment"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
])

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

best_pipe, best_name, best_r2 = None, None, -np.inf
metrics = {}
for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    metrics[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    if r2 > best_r2:
        best_pipe, best_name, best_r2 = pipe, name, r2

print("Model metrics:", metrics)
print(f"Best model: {best_name} (R2={best_r2:.3f})")

# ---------------- Save everything ----------------
joblib.dump(best_pipe, os.path.join(MODEL_DIR, "best_model.pkl"))
joblib.dump({"name": best_name, "metrics": metrics}, os.path.join(MODEL_DIR, "model_meta.pkl"))
df.to_csv(os.path.join(BASE_DIR, "outputs", "cleaned_sales_data.csv"), index=False)

print("Saved model to models/best_model.pkl")
