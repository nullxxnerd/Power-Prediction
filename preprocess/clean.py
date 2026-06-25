import pandas as pd
import numpy as np
import logging
from typing import Tuple

def clean_data_and_extract_rates(
    df: pd.DataFrame, 
    logger: logging.Logger
) -> pd.DataFrame:
    """
    Cleans interval durations (dt), calculates consumption rates, 
    clips outliers at 99.9th percentile, and adds cyclical seasonal month features.
    """
    logger.info("Cleaning interval durations (dt) and filling missing fields...")

    # Calculate dt dynamically from read dates if missing or zero
    calc_dt = (df["curr_reading_date"] - df["prev_reading_date"]).dt.days
    df["dt"] = df["dt"].fillna(calc_dt)

    # Invalidate negative cycle lengths or cycles longer than 1 year
    df.loc[df["dt"] <= 0, "dt"] = np.nan
    df.loc[df["dt"] > 365, "dt"] = np.nan

    # Fill NaNs with safe defaults
    df["consumption"] = df["consumption"].fillna(0.0)
    df["dt"] = df["dt"].fillna(0.0)
    df["amount"] = df["amount"].fillna(0.0)

    # Compute daily consumption rate
    logger.info("Computing daily consumption rates (consumption / dt)...")
    df["consumption_rate"] = 0.0
    valid_dt_mask = df["dt"] > 0
    df.loc[valid_dt_mask, "consumption_rate"] = df.loc[valid_dt_mask, "consumption"] / df.loc[valid_dt_mask, "dt"]

    # Clip extreme rates at 99.9th percentile to optimize neural network stability
    upper_threshold = df["consumption_rate"].quantile(0.999)
    logger.info(f"Clipping consumption_rate outliers at 99.9th percentile: {upper_threshold:.4f} kWh/day")
    df["consumption_rate_clipped"] = np.clip(df["consumption_rate"], 0.0, upper_threshold)

    # Zero target indicator flag
    df["is_zero"] = (df["consumption"] == 0).astype(np.uint8)

    # Reconstruct months for seasonal analysis
    logger.info("Adding cyclical seasonal calendar features...")
    
    # Extract month from Jalali reading dates. 
    # Dates in the dataset are Jalali datetimes parsed into Pandas datetime columns.
    df["month"] = df["curr_reading_date"].dt.month
    df["month"] = df["month"].fillna(0).astype(np.uint8)
    df["year"] = df["curr_reading_date"].dt.year
    df["year"] = df["year"].fillna(0).astype(np.uint16)

    # Binary mask of valid reading date
    df["date_mask"] = 1
    df.loc[df["curr_reading_date"].isna(), "date_mask"] = 0

    # Project month into cyclical space
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0) * df["date_mask"]
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0) * df["date_mask"]

    # Engineered Feature: Summer month indicator (Jalali months 4, 5, 6: Tir, Mordad, Shahrivar)
    df["is_summer"] = df["month"].isin([4, 5, 6]).astype(np.uint8)

    # Scale values down to kWh / day scales to help SGD optimizer convergence
    # (Dividing raw values by 1000 is a standard scaling step in energy datasets)
    df["consumption_rate"] = df["consumption_rate"] / 1000.0
    df["consumption"] = df["consumption"] / 1000.0

    return df
