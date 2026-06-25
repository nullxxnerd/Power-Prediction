# Predict-Power Project: User-Level Electricity Consumption Forecasting

Welcome to the **Predict-Power** project workspace. This project is built around the core objective of analyzing and predicting the electricity consumption of individual users over time. 
 do not run python commands that load the fulll database since the database is big and cause ram issue
> **هدف کلی پروژه:** پیش‌بینی مصرف برق هر کاربر (ارزیابی رفتار مصرفی و تخمین تقاضای آینده)

---

## 📂 Project Navigation & Structure

The codebase is organized as a clean, modular structure. Below is the folder layout for documentation, scripts, and assets:

```text
Predict-Power/
├── agent.md                  # Main agent file (this document)
└── Docs/                     # Documentation folder
    ├── data_analysis.md      # Comprehensive data analysis report
    ├── generate_charts.py    # Python script to generate analytical plots from raw data
    └── assets/               # Generated visualization plots
        ├── seasonality.png
        ├── zero_inflation.png
        └── tariff_distribution.png
```

---

## ⚡ Main Objective & Modeling Approach

### 1. Goal Definition
The primary focus of this project is to model the sequence of past electricity readings for each unique customer code (`customer_id`) and forecast their future consumption rate (`target_consumption_rate`).
- Since electricity readings in this dataset are taken at irregular intervals, the modeling framework embeds both the **consumption value** and the **time elapsed** between readings (`dt`).
- The predicted consumption rate can be multiplied by the next billing cycle length (`target_dt`) to estimate the actual total usage in kWh.

### 2. Zero-Inflated Negative Binomial (ZINB) Distribution
Electricity consumption data exhibits a high percentage of zero-readings (e.g. inactive accounts, empty properties, or seasonal shut-downs). Standard MSE or Poisson loss functions fail under these conditions.
To handle this zero-heavy count data, we use a **Zero-Inflated Negative Binomial (ZINB)** output layer:
- **`mu` (Mean)**: Expected consumption rate when active.
- **`theta` (Dispersion)**: Represents the variance/spread of the usage.
- **`pi` (Zero Inflation Probability)**: Probability that the user's consumption is exactly 0.

By outputting these three parameters, the deep learning model (GRU or Transformer) defines a full probability distribution for each prediction, allowing us to estimate uncertainty.

---

## 📊 Quick Start: Generating Visualizations

To analyze the dataset and generate the behavioral plots inside the documentation folder, run the following command in your terminal:

```bash
# Activate your pyenv environment and run:
python Predict-Power/Docs/generate_charts.py
```

This script will process the raw `data.xlsx` file and output charts to `Predict-Power/Docs/assets/` representing:
1. **Seasonal Trend**: Monthly average usage showing the summer peaks.
2. **Zero Inflation Rate**: Percentage of zero-usage events in the billing history.
3. **Tariff Distribution**: Frequency of unique customers across different tariff classes (Residential, Commercial, etc.).

For the complete findings, column descriptions, and data behavior report, proceed to the **[data_analysis.md](file:///home/nullnerd/Documents/Sara%20Project/Predict-Power/Docs/data_analysis.md)** document.
