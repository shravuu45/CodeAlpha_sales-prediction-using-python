"""
SALES PREDICTION PROJECT
========================
Steps:
1. Load & clean data
2. Exploratory Data Analysis (EDA)
3. Feature engineering & selection
4. Train regression models (Linear Regression, Random Forest)
5. Evaluate models
6. Analyze impact of advertising spend on sales
7. Generate actionable business insights
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sales_data.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------
# 1. LOAD & CLEAN DATA
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 1: DATA LOADING & CLEANING")
print("=" * 60)

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
print(f"Raw data shape: {df.shape}")
print(f"Missing values:\n{df.isnull().sum()}\n")

# Remove duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows.")

# Standardize categorical text (fix inconsistent casing)
df["Platform"] = df["Platform"].str.strip().str.title()
df["Target_Segment"] = df["Target_Segment"].str.strip().str.title()

# Handle missing values in spend columns -> impute with median
spend_cols = ["TV_Spend", "Radio_Spend", "Social_Media_Spend"]
for col in spend_cols:
    median_val = df[col].median()
    n_missing = df[col].isnull().sum()
    df[col] = df[col].fillna(median_val)
    print(f"Filled {n_missing} missing values in '{col}' with median = {median_val:.2f}")

# Handle outliers in Sales using the IQR method (cap rather than drop, to preserve data)
Q1 = df["Sales"].quantile(0.25)
Q3 = df["Sales"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
n_outliers = ((df["Sales"] < lower_bound) | (df["Sales"] > upper_bound)).sum()
print(f"Capping {n_outliers} outlier(s) in 'Sales' to [{lower_bound:.2f}, {upper_bound:.2f}]")
df["Sales"] = df["Sales"].clip(lower=lower_bound, upper=upper_bound)

df = df.sort_values("Date").reset_index(drop=True)
print(f"Cleaned data shape: {df.shape}\n")

# ---------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 2: FEATURE ENGINEERING")
print("=" * 60)

# Total advertising spend & channel mix ratios
df["Total_Ad_Spend"] = df[spend_cols].sum(axis=1)
df["TV_Share"] = df["TV_Spend"] / df["Total_Ad_Spend"].replace(0, np.nan)
df["Radio_Share"] = df["Radio_Spend"] / df["Total_Ad_Spend"].replace(0, np.nan)
df["Social_Share"] = df["Social_Media_Spend"] / df["Total_Ad_Spend"].replace(0, np.nan)
df[["TV_Share", "Radio_Share", "Social_Share"]] = df[
    ["TV_Share", "Radio_Share", "Social_Share"]
].fillna(0)

# Time-based features (for time-series aspects)
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)

# Sales per dollar of total ad spend (efficiency metric)
df["Sales_per_AdDollar"] = df["Sales"] / df["Total_Ad_Spend"].replace(0, np.nan)
df["Sales_per_AdDollar"] = df["Sales_per_AdDollar"].fillna(0)

print("New features created: Total_Ad_Spend, TV_Share, Radio_Share, Social_Share,")
print("                       Month, DayOfWeek, IsWeekend, Sales_per_AdDollar\n")

# ---------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 3: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print(df.describe(include="all").T, "\n")

# Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_cols = ["TV_Spend", "Radio_Spend", "Social_Media_Spend", "Total_Ad_Spend", "Sales"]
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap: Ad Spend vs Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "01_correlation_heatmap.png"), dpi=120)
plt.close()

# Sales over time
plt.figure(figsize=(10, 5))
daily = df.groupby("Date")["Sales"].sum()
daily.rolling(7).mean().plot()
plt.title("Sales Trend Over Time (7-day Rolling Average)")
plt.ylabel("Sales ($)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "02_sales_trend.png"), dpi=120)
plt.close()

# Sales by platform & segment
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x="Platform", y="Sales", ax=axes[0])
axes[0].set_title("Sales Distribution by Platform")
sns.boxplot(data=df, x="Target_Segment", y="Sales", ax=axes[1])
axes[1].set_title("Sales Distribution by Target Segment")
axes[1].tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "03_sales_by_category.png"), dpi=120)
plt.close()

# Scatter: ad spend vs sales
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, spend_cols):
    sns.regplot(data=df, x=col, y="Sales", ax=ax, scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
    ax.set_title(f"{col} vs Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "04_adspend_vs_sales.png"), dpi=120)
plt.close()

print("EDA plots saved to outputs/ (heatmap, trend, category comparisons, scatter plots)\n")

# ---------------------------------------------------------------
# 4. FEATURE SELECTION & MODEL PREP
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 4: FEATURE SELECTION & TRAIN/TEST SPLIT")
print("=" * 60)

feature_cols = [
    "TV_Spend", "Radio_Spend", "Social_Media_Spend",
    "Total_Ad_Spend", "TV_Share", "Radio_Share", "Social_Share",
    "Platform", "Target_Segment", "Month", "DayOfWeek", "IsWeekend"
]
target_col = "Sales"

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows\n")

numeric_features = [
    "TV_Spend", "Radio_Spend", "Social_Media_Spend", "Total_Ad_Spend",
    "TV_Share", "Radio_Share", "Social_Share", "Month", "DayOfWeek", "IsWeekend"
]
categorical_features = ["Platform", "Target_Segment"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
])

# ---------------------------------------------------------------
# 5. MODEL TRAINING & EVALUATION
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 5: MODEL TRAINING & EVALUATION")
print("=" * 60)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

results = {}
for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"pipeline": pipe, "MAE": mae, "RMSE": rmse, "R2": r2, "preds": preds}
    print(f"{name}:")
    print(f"  MAE  = {mae:.2f}")
    print(f"  RMSE = {rmse:.2f}")
    print(f"  R2   = {r2:.3f}\n")

best_model_name = max(results, key=lambda k: results[k]["R2"])
best_pipe = results[best_model_name]["pipeline"]
print(f"Best performing model: {best_model_name} (R2 = {results[best_model_name]['R2']:.3f})\n")

# Actual vs predicted plot for the best model
plt.figure(figsize=(7, 6))
plt.scatter(y_test, results[best_model_name]["preds"], alpha=0.4)
lims = [min(y_test.min(), results[best_model_name]["preds"].min()),
        max(y_test.max(), results[best_model_name]["preds"].max())]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted Sales ({best_model_name})")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "05_actual_vs_predicted.png"), dpi=120)
plt.close()

# ---------------------------------------------------------------
# 6. FEATURE IMPORTANCE / AD-SPEND IMPACT ANALYSIS
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 6: ADVERTISING IMPACT ANALYSIS")
print("=" * 60)

rf_pipe = results["Random Forest"]["pipeline"]
ohe = rf_pipe.named_steps["preprocessor"].named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out(categorical_features)
all_feature_names = numeric_features + list(cat_feature_names)

importances = rf_pipe.named_steps["model"].feature_importances_
fi_df = pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
fi_df = fi_df.sort_values("Importance", ascending=False)

plt.figure(figsize=(8, 6))
sns.barplot(data=fi_df.head(10), x="Importance", y="Feature", palette="viridis")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "06_feature_importance.png"), dpi=120)
plt.close()

print(fi_df.head(10).to_string(index=False), "\n")

# Simulate increasing each ad channel by 20% and measure predicted sales impact
print("Simulating a +20% increase in each ad channel (holding others constant):\n")
sim_results = {}
baseline_pred = best_pipe.predict(X_test).mean()

for col in spend_cols:
    X_sim = X_test.copy()
    X_sim[col] = X_sim[col] * 1.20
    # recompute dependent engineered features
    X_sim["Total_Ad_Spend"] = X_sim[spend_cols].sum(axis=1)
    for share_col, src_col in zip(["TV_Share", "Radio_Share", "Social_Share"], spend_cols):
        X_sim[share_col] = X_sim[src_col] / X_sim["Total_Ad_Spend"].replace(0, np.nan)
    X_sim[["TV_Share", "Radio_Share", "Social_Share"]] = X_sim[
        ["TV_Share", "Radio_Share", "Social_Share"]
    ].fillna(0)

    sim_pred = best_pipe.predict(X_sim).mean()
    pct_change = (sim_pred - baseline_pred) / baseline_pred * 100
    sim_results[col] = pct_change
    print(f"  +20% {col:<20} -> predicted avg sales change: {pct_change:+.2f}%")

print()

# ---------------------------------------------------------------
# 7. SAVE PROCESSED DATA & SUMMARY OUTPUTS
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 7: SAVING OUTPUTS")
print("=" * 60)

df.to_csv(os.path.join(OUT_DIR, "cleaned_sales_data.csv"), index=False)
fi_df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)

results_summary = pd.DataFrame({
    name: {"MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"]}
    for name, r in results.items()
}).T
results_summary.to_csv(os.path.join(OUT_DIR, "model_results.csv"))

sim_df = pd.DataFrame.from_dict(sim_results, orient="index", columns=["Predicted_Sales_%Change_for_+20%_Spend"])
sim_df.to_csv(os.path.join(OUT_DIR, "ad_spend_impact_simulation.csv"))

print("All outputs saved to:", OUT_DIR)
print("\nDONE.")
