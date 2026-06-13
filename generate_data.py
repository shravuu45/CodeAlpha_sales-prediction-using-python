"""
Generate a synthetic but realistic sales dataset for the
Sales Prediction project.

Columns:
- Date              : daily date stamp (for time-series component)
- TV_Spend          : advertising spend on TV ($)
- Radio_Spend       : advertising spend on Radio ($)
- Social_Media_Spend: advertising spend on Social Media ($)
- Platform          : primary sales platform (Online / Retail / Both)
- Target_Segment    : customer segment targeted (Young Adults / Families / Seniors / Professionals)
- Sales             : resulting sales ($) - the target variable
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1000
start_date = pd.to_datetime("2023-01-01")
dates = pd.date_range(start_date, periods=N, freq="D")

platforms = np.random.choice(["Online", "Retail", "Both"], size=N, p=[0.45, 0.30, 0.25])
segments = np.random.choice(
    ["Young Adults", "Families", "Seniors", "Professionals"],
    size=N, p=[0.30, 0.30, 0.15, 0.25]
)

# Ad spend - simulate realistic ranges with some zero-spend days
tv_spend = np.round(np.random.gamma(shape=2.0, scale=80, size=N), 2)
radio_spend = np.round(np.random.gamma(shape=1.5, scale=40, size=N), 2)
social_spend = np.round(np.random.gamma(shape=2.5, scale=60, size=N), 2)

# Platform multiplier (Online responds more to social media, Retail more to TV)
platform_mult = pd.Series(platforms).map({"Online": 1.15, "Retail": 0.95, "Both": 1.05}).values

# Segment multiplier (different segments respond differently to marketing)
segment_mult = pd.Series(segments).map(
    {"Young Adults": 1.20, "Families": 1.05, "Seniors": 0.85, "Professionals": 1.00}
).values

# Seasonality: weekly pattern + slow upward trend over the year
day_of_week_effect = pd.Series(dates.dayofweek).map(
    {0: 0.95, 1: 0.97, 2: 1.0, 3: 1.02, 4: 1.10, 5: 1.20, 6: 1.05}
).values
trend = np.linspace(0, 1, N) * 50  # gradual growth over the year

# Base sales formula combining ad channels with diminishing returns (sqrt) + noise
base_sales = (
    20
    + 3.2 * np.sqrt(tv_spend) * platform_mult
    + 2.1 * np.sqrt(radio_spend) * segment_mult
    + 2.8 * np.sqrt(social_spend) * platform_mult * segment_mult
    + trend
)

sales = base_sales * day_of_week_effect + np.random.normal(0, 8, N)
sales = np.round(np.clip(sales, 5, None), 2)

df = pd.DataFrame({
    "Date": dates,
    "TV_Spend": tv_spend,
    "Radio_Spend": radio_spend,
    "Social_Media_Spend": social_spend,
    "Platform": platforms,
    "Target_Segment": segments,
    "Sales": sales,
})

# Introduce some realistic messiness for the "data cleaning" step
# 1) A few missing values
for col in ["TV_Spend", "Radio_Spend", "Social_Media_Spend"]:
    idx = np.random.choice(df.index, size=8, replace=False)
    df.loc[idx, col] = np.nan

# 2) A few duplicate rows
dupes = df.sample(5, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# 3) Inconsistent category labels
df.loc[df.sample(10, random_state=2).index, "Platform"] = df["Platform"].str.lower()
df.loc[df.sample(10, random_state=3).index, "Target_Segment"] = (
    df["Target_Segment"].str.upper()
)

# 4) A couple of obvious outliers
out_idx = np.random.choice(df.index, size=3, replace=False)
df.loc[out_idx, "Sales"] = df.loc[out_idx, "Sales"] * 5

df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("/home/claude/sales_prediction_project/data/sales_data.csv", index=False)
print("Saved dataset with shape:", df.shape)
print(df.head())
