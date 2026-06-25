import pandas as pd
import numpy as np
import os
import logging
from tqdm import tqdm
from typing import Dict, List, Any

def build_customer_sequences(
    customer_df: pd.DataFrame,
    min_len: int,
    max_len: int,
    stride: int,
    customer_idx: int
) -> List[Dict[str, Any]]:
    """
    Build sliding-window sequence segments for a single customer.
    """
    sequences = []
    
    # Sort strictly by date to preserve temporal causality
    customer_df = customer_df.sort_values(by="curr_reading_date").reset_index(drop=True)
    n = len(customer_df)

    # Need at least (min_len + 1) readings to build a sequence and target step
    if n < (min_len + 1):
        return sequences

    # Pre-extract arrays as numpy arrays to achieve huge speed improvement over pandas indexing
    consumption_rate_arr = customer_df["consumption_rate"].values.astype(np.float32)
    raw_consumption_arr = customer_df["consumption"].values.astype(np.float32)
    dt_arr = customer_df["dt"].values.astype(np.float32)
    mask_arr = customer_df["mask"].values.astype(np.uint8)
    date_mask_arr = customer_df["date_mask"].values.astype(np.uint8)
    month_sin_arr = customer_df["month_sin"].values.astype(np.float32)
    month_cos_arr = customer_df["month_cos"].values.astype(np.float32)
    is_summer_arr = customer_df["is_summer"].values.astype(np.uint8)

    customer_id = customer_df["customer_id"].iloc[0]

    # Map static characteristics
    static_columns = [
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
    static_values = {}
    for col in static_columns:
        if col in customer_df.columns:
            val = customer_df[col].iloc[0]
            # Convert numpy types to native types for serialization
            if hasattr(val, "item"):
                val = val.item()
            static_values[f"static_{col}"] = val

    # Autoregressive generation
    for target_idx in range(min_len, n, stride):
        input_len = min(target_idx, max_len)
        start_idx = target_idx - input_len

        sequence = {
            "customer_id": int(customer_id),
            "customer_idx": int(customer_idx),
            "sequence_length": int(input_len),
            **static_values,

            # ------------------------------------------------
            # INPUTS (Sequential Lags)
            # ------------------------------------------------
            "input_consumption": consumption_rate_arr[start_idx:target_idx].tolist(),
            "input_dt": dt_arr[start_idx:target_idx].tolist(),
            "input_mask": mask_arr[start_idx:target_idx].tolist(),
            "input_date_mask": date_mask_arr[start_idx:target_idx].tolist(),
            "input_month_sin": month_sin_arr[start_idx:target_idx].tolist(),
            "input_month_cos": month_cos_arr[start_idx:target_idx].tolist(),
            "input_is_summer": is_summer_arr[start_idx:target_idx].tolist(),

            # ------------------------------------------------
            # TARGETS (Next Step Scalars)
            # ------------------------------------------------
            "target_consumption_rate": float(consumption_rate_arr[target_idx]),
            "target_consumption": float(raw_consumption_arr[target_idx]),
            "target_dt": float(dt_arr[target_idx]),
            # Target step is valid if both the reading and the date are valid
            "target_mask": int(mask_arr[target_idx] * date_mask_arr[target_idx])
        }
        sequences.append(sequence)

    return sequences

import pyarrow as pa
import pyarrow.parquet as pq

def get_sequence_schema() -> pa.Schema:
    """
    Returns the strict PyArrow schema for sequences to prevent schema mismatch across batches.
    """
    return pa.schema([
        ("customer_id", pa.int64()),
        ("customer_idx", pa.int64()),
        ("sequence_length", pa.int64()),
        ("static_Info_Customer_Type", pa.string()),
        ("static_Info_Tariff_Group", pa.string()),
        ("static_Info_Tariff_Code", pa.float64()),
        ("static_Info_Voltage", pa.string()),
        ("static_Info_Phase", pa.float64()),
        ("static_Info_Amperage", pa.float64()),
        ("static_Info_Urban_Rural", pa.string()),
        ("static_Info_Area_Zone", pa.string()),
        ("static_Info_Power_Capacity_kW", pa.float32()),
        ("static_Info_Deficiency_Count", pa.int64()),
        ("static_Info_Test_Count", pa.int64()),
        ("static_Info_Has_Tampering", pa.int64()),
        ("input_consumption", pa.list_(pa.float32())),
        ("input_dt", pa.list_(pa.float32())),
        ("input_mask", pa.list_(pa.int64())),
        ("input_date_mask", pa.list_(pa.int64())),
        ("input_month_sin", pa.list_(pa.float32())),
        ("input_month_cos", pa.list_(pa.float32())),
        ("input_is_summer", pa.list_(pa.int64())),
        ("target_consumption_rate", pa.float32()),
        ("target_consumption", pa.float32()),
        ("target_dt", pa.float32()),
        ("target_mask", pa.int64())
    ])

def generate_and_write_batch_sequences(
    df: pd.DataFrame,
    customer_ids: List[int],
    cust_to_idx: Dict[pa.int64, int],
    split_name: str,
    min_len: int,
    max_len: int,
    stride: int,
    writer: pq.ParquetWriter,
    logger: logging.Logger
) -> int:
    """
    Build sequence segments for a batch of customer IDs and write them to the open ParquetWriter.
    Returns the number of sequences written in this batch.
    """
    split_df = df[df["customer_id"].isin(customer_ids)]
    if len(split_df) == 0:
        return 0

    grouped = split_df.groupby("customer_id", sort=False)
    all_sequences = []
    
    for customer_id, customer_df in grouped:
        c_idx = cust_to_idx.get(customer_id, 0)
        customer_seqs = build_customer_sequences(
            customer_df=customer_df,
            min_len=min_len,
            max_len=max_len,
            stride=stride,
            customer_idx=c_idx
        )
        all_sequences.extend(customer_seqs)

    if len(all_sequences) == 0:
        return 0

    # Convert to DataFrame
    seq_df = pd.DataFrame(all_sequences)

    # Clean missing static/numeric columns and match PyArrow schema types
    schema = get_sequence_schema()
    for col in schema.names:
        if col not in seq_df.columns:
            seq_df[col] = None
        else:
            # Cast scalar columns to clean types for Arrow serialization
            if col == "static_Info_Phase" or col == "static_Info_Amperage" or col == "static_Info_Tariff_Code":
                seq_df[col] = pd.to_numeric(seq_df[col], errors="coerce")
            elif col in ["static_Info_Deficiency_Count", "static_Info_Test_Count", "static_Info_Has_Tampering", "target_mask"]:
                seq_df[col] = pd.to_numeric(seq_df[col], errors="coerce").fillna(0).astype(np.int64)
            elif col in ["static_Info_Customer_Type", "static_Info_Tariff_Group", "static_Info_Voltage", "static_Info_Urban_Rural", "static_Info_Area_Zone"]:
                seq_df[col] = seq_df[col].astype(str).replace("nan", "")

    # Reorder columns to match Schema exactly
    seq_df = seq_df[schema.names]

    # Convert to Table using Schema
    table = pa.Table.from_pandas(seq_df, schema=schema, preserve_index=False)
    
    # Write directly to disk
    writer.write_table(table)
    return len(all_sequences)
