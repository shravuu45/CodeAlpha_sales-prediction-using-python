# Sales Prediction Using Python — Data Science Project

## Overview
This project predicts future sales based on advertising spend (TV, Radio,
Social Media), target customer segment, and sales platform. It covers the
full data science workflow: data cleaning, feature engineering/selection,
regression modeling, advertising-impact analysis, and business
recommendations.

## Folder Structure
```
sales_prediction_project/
├── data/
│   └── sales_data.csv              # Raw dataset (synthetic sample - replace with your own)
├── scripts/
│   ├── generate_data.py            # Generates the sample dataset (optional)
│   ├── main_analysis.py            # Full pipeline: cleaning -> EDA -> modeling -> insights
│   └── train_model.py              # Trains & saves the model pipeline for the dashboard
├── models/
│   ├── best_model.pkl              # Saved best model pipeline (created by train_model.py)
│   └── model_meta.pkl              # Model name + metrics (created by train_model.py)
├── app.py                          # Streamlit interactive dashboard
├── requirements.txt
├── outputs/
│   ├── cleaned_sales_data.csv      # Cleaned & feature-engineered dataset
│   ├── model_results.csv           # MAE / RMSE / R2 for each model
│   ├── feature_importance.csv      # Random Forest feature importances
│   ├── ad_spend_impact_simulation.csv  # +20% spend simulation results
│   ├── insights_report.md          # Full business insights & recommendations
│   ├── 01_correlation_heatmap.png
│   ├── 02_sales_trend.png
│   ├── 03_sales_by_category.png
│   ├── 04_adspend_vs_sales.png
│   ├── 05_actual_vs_predicted.png
│   └── 06_feature_importance.png
└── README.md
```

## How to Run
1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. (Optional) Regenerate the sample dataset:
   ```
   python scripts/generate_data.py
   ```
3. **To use your own dataset**, replace `data/sales_data.csv` with your file.
   It should contain (at minimum) the following columns — rename your columns
   to match, or edit `main_analysis.py`:
   - `Date` (optional, for time-series features)
   - `TV_Spend`, `Radio_Spend`, `Social_Media_Spend` (advertising spend columns)
   - `Platform` (categorical)
   - `Target_Segment` (categorical)
   - `Sales` (target variable)
4. Run the full analysis pipeline:
   ```
   python scripts/main_analysis.py
   ```
   This will print step-by-step progress to the console and save all charts,
   cleaned data, and model results to `outputs/`.
5. Train & save the model for the dashboard:
   ```
   python scripts/train_model.py
   ```
   This saves the best-performing pipeline to `models/best_model.pkl`.

## Interactive Dashboard (Streamlit)
After steps 4 and 5 above, launch the dashboard:
```
streamlit run app.py
```
This opens a browser-based dashboard with 4 tabs:
- **Overview & EDA** — filterable charts (sales trend, by platform/segment,
  ad spend vs sales, correlation heatmap)
- **Predict Sales** — enter TV/Radio/Social spend, platform, segment, month,
  and day of week to get an instant sales prediction
- **Ad Spend Impact** — slider to simulate +/-% change in ad spend per
  channel and see the predicted impact on sales
- **Insights** — full business insights & recommendations report

## Pipeline Summary
1. **Data Cleaning** — handles duplicates, inconsistent category labels,
   missing values (median imputation), and outliers (IQR capping).
2. **Feature Engineering** — total ad spend, channel-mix ratios, time-based
   features (month, day of week, weekend flag), and a sales-per-ad-dollar
   efficiency metric.
3. **EDA** — correlation heatmap, sales trend over time, distributions by
   platform/segment, and ad-spend vs. sales scatter plots.
4. **Modeling** — Linear Regression and Random Forest Regressor, evaluated
   with MAE, RMSE, and R².
5. **Advertising Impact Analysis** — feature importance ranking plus a
   simulation of a +20% spend increase per channel to estimate marginal
   impact on sales.
6. **Insights** — see `outputs/insights_report.md` for full business
   recommendations.

## Notes
- The included `data/sales_data.csv` is a **synthetic sample dataset**
  generated to resemble realistic advertising/sales data (with built-in
  messiness — missing values, duplicates, inconsistent labels, and outliers —
  so the cleaning steps have something to do). Replace it with your real
  dataset for production use; the pipeline is designed to be reusable.
