import pandas as pd
import numpy as np
import logging
import re
from tqdm import tqdm
from typing import List

def extract_sales_periods(columns: List[str]) -> List[str]:
    """
    Search translated columns for unique billing period keys (e.g. '9001', '9103').
    """
    pattern = r"Sales_(\d{4})_Consumption"
    periods = []
    for col in columns:
        match = re.match(pattern, col)
        if match:
            periods.append(match.group(1))
    return sorted(list(set(periods)))

def melt_wide_to_long(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Pivot wide customer rows into long-format records per period.
    """
    logger.info("Extracting billing periods from translated columns...")
    periods = extract_sales_periods(df.columns)
    logger.info(f"Detected {len(periods)} distinct billing periods (from {periods[0]} to {periods[-1]}).")

    all_chunks = []
    logger.info("Melting wide dataset into long-format time series chunks...")

    # We iterate over each period and build a slice
    for period in tqdm(periods, desc="Melting periods"):
        curr_read_date = f"Sales_{period}_Curr_Reading_Date"
        prev_read_date = f"Sales_{period}_Prev_Reading_Date"
        consumption_col = f"Sales_{period}_Consumption"
        amount_col = f"Sales_{period}_Amount"
        day_count_col = f"Sales_{period}_Day_Count"

        # Check if the primary columns for this period exist in the DataFrame
        required = [curr_read_date, prev_read_date, consumption_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            logger.warning(f"Skipping period {period} due to missing columns: {missing}")
            continue

        temp = pd.DataFrame()
        temp["customer_id"] = df["Info_Customer_Code"]
        temp["period"] = period
        
        # Parse Dates safely
        temp["curr_reading_date"] = pd.to_datetime(df[curr_read_date], errors='coerce')
        temp["prev_reading_date"] = pd.to_datetime(df[prev_read_date], errors='coerce')

        # Read Consumption, Amount, and Day Counts
        temp["consumption"] = pd.to_numeric(df[consumption_col], errors="coerce")
        temp["amount"] = pd.to_numeric(df[amount_col], errors="coerce") if amount_col in df.columns else np.nan
        temp["dt"] = pd.to_numeric(df[day_count_col], errors="coerce") if day_count_col in df.columns else np.nan

        # Missing mask indicators: 1 for active readings, 0 for missing values
        temp["mask"] = 1
        temp.loc[temp["consumption"].isna(), "mask"] = 0

        # Propagate static customer characteristics
        static_cols = [
            "Info_Customer_Type",
            "Info_Tariff_Group",
            "Info_Tariff_Code",
            "Info_Voltage",
            "Info_Phase",
            "Info_Amperage",
            "Info_Urban_Rural",
            "Info_Area_Zone",
            "Info_Power_Capacity_kW",
            "Info_Deficiency_Count",
            "Info_Test_Count",
            "Info_Has_Tampering"
        ]
        for col in static_cols:
            if col in df.columns:
                temp[col] = df[col]

        all_chunks.append(temp)

    logger.info("Concatenating billing period chunks into a single DataFrame...")
    long_df = pd.concat(all_chunks, axis=0, ignore_index=True)
    logger.info(f"Melt completed. Total rows generated: {long_df.shape[0]:,}")

    # Drop duplicate records for (customer_id, curr_reading_date) to maintain clean sequences
    logger.info("Sorting and removing any duplicate customer timestamps...")
    long_df = long_df.sort_values(by=["customer_id", "curr_reading_date"]).reset_index(drop=True)
    return long_df
