import openpyxl
import re
import pandas as pd
import numpy as np
import logging
from tqdm import tqdm
from typing import Tuple, List, Dict, Any, Optional

# Translation dictionary mapping Persian columns to English
TRANSLATION_DICT = {
    'اطلاعات مشترک_رمز': 'Info_Customer_Code',
    'اطلاعات مشترک_اشتراک': 'Info_Subscription_ID',
    'اطلاعات مشترک_شناسایی': 'Info_Identification_ID',
    'اطلاعات مشترک_امور': 'Info_Admin_District',
    'اطلاعات مشترک_بخش': 'Info_Admin_Sector',
    'اطلاعات مشترک_نام روستا': 'Info_Village_Name',
    'اطلاعات مشترک_شناسه قبض': 'Info_Bill_ID',
    'اطلاعات مشترک_نام': 'Info_First_Name',
    'اطلاعات مشترک_نام خانوادگی': 'Info_Last_Name',
    'اطلاعات مشترک_نوع مشترک': 'Info_Customer_Type',
    'اطلاعات مشترک_گردش کار': 'Info_Workflow_State',
    'اطلاعات مشترک_وضعیت مشترک': 'Info_Customer_Status',
    'اطلاعات مشترک_سرتعرفه': 'Info_Tariff_Group',
    'اطلاعات مشترک_کد تعرفه': 'Info_Tariff_Code',
    'اطلاعات مشترک_عنوان تعرفه': 'Info_Tariff_Title',
    'اطلاعات مشترک_نوع تعرفه': 'Info_Tariff_Type',
    'اطلاعات مشترک_ولتاژ': 'Info_Voltage',
    'اطلاعات مشترک_فاز': 'Info_Phase',
    'اطلاعات مشترک_آمپر': 'Info_Amperage',
    'اطلاعات مشترک_قدرت قراردادی': 'Info_Contracted_Power_kW',
    'اطلاعات مشترک_قدرت مجاز': 'Info_Allowed_Power_kW',
    'اطلاعات مشترک_کد موسسه': 'Info_Institution_Code',
    'اطلاعات مشترک_تاریخ ایجاد اشتراک': 'Info_Subscription_Date',
    'اطلاعات مشترک_سازنده کنتور': 'Info_Meter_Manufacturer',
    'اطلاعات مشترک_شهری/روستایی': 'Info_Urban_Rural',
    'اطلاعات مشترک_محدوده': 'Info_Area_Zone',

    # Test columns
    'تست اول_تاریخ تست': 'Test_1_Date',
    'تست اول_نوع دستکاری': 'Test_1_Tampering_Type',
    'تست دوم_تاریخ تست': 'Test_2_Date',
    'تست دوم_نوع دستکاری': 'Test_2_Tampering_Type',
    'تست سوم_تاریخ تست': 'Test_3_Date',
    'تست سوم_نوع دستکاری': 'Test_3_Tampering_Type',
    'تست چهارم_تاریخ تست': 'Test_4_Date',
    'تست چهارم_نوع دستکاری': 'Test_4_Tampering_Type',
    'تست پنجم_تاریخ تست': 'Test_5_Date',
    'تست پنجم_نوع دستکاری': 'Test_5_Tampering_Type',
    'تست ششم_تاریخ تست': 'Test_6_Date',
    'تست ششم_نوع دستکاری': 'Test_6_Tampering_Type',

    # Deficiency columns
    'اطلاعات نقصان اول_نوع نقصان': 'Deficiency_1_Type',
    'اطلاعات نقصان اول_علت نقصان': 'Deficiency_1_Reason',
    'اطلاعات نقصان دوم_نوع نقصان': 'Deficiency_2_Type',
    'اطلاعات نقصان دوم_علت نقصان': 'Deficiency_2_Reason',
    'اطلاعات نقصان سوم_نوع نقصان': 'Deficiency_3_Type',
    'اطلاعات نقصان سوم_علت نقصان': 'Deficiency_3_Reason',
    'اطلاعات نقصان چهارم_نوع نقصان': 'Deficiency_4_Type',
    'اطلاعات نقصان چهارم_علت نقصان': 'Deficiency_4_Reason'
}

def reduce_memory_usage(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Downcast numeric data types to optimize memory usage in Pandas.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    logger.info(f"Initial dataframe memory footprint: {start_mem:.2f} MB")

    for col in df.columns:
        col_type = df[col].dtypes
        
        try:
            if pd.api.types.is_integer_dtype(col_type):
                c_min = df[col].min()
                c_max = df[col].max()
                if c_min >= 0:
                    if c_max < 255:
                        df[col] = df[col].astype(np.uint8)
                    elif c_max < 65535:
                        df[col] = df[col].astype(np.uint16)
                    elif c_max < 4294967295:
                        df[col] = df[col].astype(np.uint32)
                    else:
                        df[col] = df[col].astype(np.uint64)
                else:
                    if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                        df[col] = df[col].astype(np.int8)
                    elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                        df[col] = df[col].astype(np.int32)
                    else:
                        df[col] = df[col].astype(np.int64)
            elif pd.api.types.is_float_dtype(col_type):
                df[col] = pd.to_numeric(df[col], downcast="float")
            elif col_type == "object":
                # Convert categorical low-cardinality strings to category type
                num_unique = df[col].nunique(dropna=True)
                num_total = len(df[col])
                if num_total > 0 and (num_unique / num_total < 0.5):
                    df[col] = df[col].astype("category")
        except Exception as e:
            logger.warning(f"Failed to downcast column {col}: {e}")

    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    logger.info(f"Optimized dataframe memory footprint: {end_mem:.2f} MB")
    logger.info(f"Memory footprint reduction: {(100 * (start_mem - end_mem) / start_mem):.1f}%")
    return df

def load_and_translate_data(
    xlsx_path: str, 
    logger: logging.Logger, 
    start_row: int = 3,
    num_rows: Optional[int] = None
) -> Tuple[pd.DataFrame, int]:
    """
    Ingest Excel batch using low-level streaming, map headers with forward-fill,
    translate columns to English, and return a Pandas DataFrame and total data rows.
    """
    logger.info(f"Opening Excel workbook in read-only mode from: {xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = wb.active

    logger.info("Reading column headers (rows 1 and 2)...")
    header1 = None
    header2 = None
    for idx, row in enumerate(sheet.iter_rows(max_row=2, values_only=True)):
        if idx == 0:
            header1 = row
        elif idx == 1:
            header2 = row

    # Forward-fill merged cells in the top header
    cols = []
    current_h1 = ""
    for h1, h2 in zip(header1, header2):
        h1_str = str(h1 or "").strip()
        h2_str = str(h2 or "").strip()
        
        if h1_str and "Unnamed" not in h1_str:
            current_h1 = h1_str
            
        if current_h1:
            cols.append(f"{current_h1}_{h2_str}")
        else:
            cols.append(h2_str)

    # Translate column names to English
    translated_cols = []
    for col in cols:
        matched = False
        for k, v in TRANSLATION_DICT.items():
            if col == k:
                translated_cols.append(v)
                matched = True
                break
        if not matched:
            # Map sales fields: e.g. فروش 9001_مصرف -> Sales_9001_Consumption
            sales_match = re.match(r"فروش\s*(\d{4})_(.*)", col)
            if sales_match:
                period = sales_match.group(1)
                subcol = sales_match.group(2)
                subcol_map = {
                    'مصرف': 'Consumption',
                    'تعداد روز': 'Day_Count',
                    'تاریخ قرائت فعلی': 'Curr_Reading_Date',
                    'تاریخ قرائت پیشین': 'Prev_Reading_Date',
                    'مبلغ': 'Amount',
                    'تاریخ فروش': 'Sale_Date'
                }
                mapped_subcol = subcol_map.get(subcol, subcol)
                translated_cols.append(f"Sales_{period}_{mapped_subcol}")
            else:
                translated_cols.append(col)

    logger.info(f"Identified {len(translated_cols)} total columns.")

    # Stream the data rows
    data_rows = []
    # Dynamically find max row from openpyxl sheet
    total_data_rows = sheet.max_row - 2 if sheet.max_row else 192473
    
    min_row_param = start_row
    max_row_param = (start_row + num_rows - 1) if num_rows is not None else None
    
    if num_rows is not None:
        total_to_stream = min(num_rows, max(0, total_data_rows - (start_row - 3)))
    else:
        total_to_stream = max(0, total_data_rows - (start_row - 3))

    logger.info(f"Streaming rows {min_row_param} to {max_row_param or 'end'} (batch size: {total_to_stream:,})...")

    with tqdm(total=total_to_stream, desc=f"Streaming Batch (Start: {start_row})", unit="rows") as pbar:
        for row in sheet.iter_rows(min_row=min_row_param, max_row=max_row_param, values_only=True):
            data_rows.append(row)
            pbar.update(1)

    wb.close()
    logger.info(f"Loaded {len(data_rows):,} rows. Creating Pandas DataFrame...")

    df = pd.DataFrame(data_rows, columns=translated_cols)
    
    # Run memory downcasting
    df = reduce_memory_usage(df, logger)

    # Run feature engineering on the wide customer data
    df = engineer_static_features(df, logger)
    return df, total_data_rows

def engineer_static_features(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Computes exactly 4 high-signal static customer features and cleans raw test/deficiency fields.
    """
    logger.info("Starting advanced static customer feature engineering...")

    # 1. Info_Power_Capacity_kW
    phase = pd.to_numeric(df["Info_Phase"], errors="coerce").fillna(1.0)
    amperage = pd.to_numeric(df["Info_Amperage"], errors="coerce").fillna(25.0)
    df["Info_Power_Capacity_kW"] = (phase * amperage * 220.0 / 1000.0).astype(np.float32)

    # Helper function to check if cell is valid (not empty/None/NULL string)
    def is_valid_series(series):
        s_str = series.astype(str).str.strip().str.upper()
        return (~series.isna()) & (s_str != "") & (s_str != "NULL") & (s_str != "NAN") & (s_str != "NONE")

    # 2. Info_Deficiency_Count
    deficiency_cols = ["Deficiency_1_Type", "Deficiency_2_Type", "Deficiency_3_Type", "Deficiency_4_Type"]
    def_count = pd.Series([0] * len(df), dtype=np.int32)
    for col in deficiency_cols:
        if col in df.columns:
            def_count += is_valid_series(df[col]).astype(np.int32)
    df["Info_Deficiency_Count"] = def_count.astype(np.uint8)

    # 3. Info_Test_Count
    test_cols = ["Test_1_Date", "Test_2_Date", "Test_3_Date", "Test_4_Date", "Test_5_Date", "Test_6_Date"]
    test_count = pd.Series([0] * len(df), dtype=np.int32)
    for col in test_cols:
        if col in df.columns:
            test_count += is_valid_series(df[col]).astype(np.int32)
    df["Info_Test_Count"] = test_count.astype(np.uint8)

    # 4. Info_Has_Tampering
    # Check test tampering columns for any valid value that is not healthy (not containing "سالم")
    has_tamper = pd.Series([False] * len(df))
    tamper_cols = ["Test_1_Tampering_Type", "Test_2_Tampering_Type", "Test_3_Tampering_Type", 
                   "Test_4_Tampering_Type", "Test_5_Tampering_Type", "Test_6_Tampering_Type"]
    for col in tamper_cols:
        if col in df.columns:
            valid_mask = is_valid_series(df[col])
            val_str = df[col].astype(str).str.strip()
            not_healthy = valid_mask & (~val_str.str.contains("سالم"))
            has_tamper = has_tamper | not_healthy

    # Check deficiency reason/type columns for tampering keywords
    deficiency_reason_cols = ["Deficiency_1_Reason", "Deficiency_2_Reason", "Deficiency_3_Reason", "Deficiency_4_Reason",
                              "Deficiency_1_Type", "Deficiency_2_Type", "Deficiency_3_Type", "Deficiency_4_Type"]
    for col in deficiency_reason_cols:
        if col in df.columns:
            valid_mask = is_valid_series(df[col])
            val_str = df[col].astype(str).str.strip()
            contains_tampering = valid_mask & (
                val_str.str.contains("دستکاری") | 
                val_str.str.contains("برق مستقیم") | 
                val_str.str.contains("سیم رابط") |
                val_str.str.contains("پیچ تانسیون")
            )
            has_tamper = has_tamper | contains_tampering

    df["Info_Has_Tampering"] = has_tamper.astype(np.uint8)

    # Clean intermediate test and deficiency raw columns to prevent dataframe bloat
    cols_to_drop = [c for c in deficiency_cols + test_cols + tamper_cols + deficiency_reason_cols if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    logger.info("Successfully engineered capacity, deficiency/test counts, and tampering status.")
    logger.info(f"Engineered Features Statistics:")
    logger.info(f"  - Info_Power_Capacity_kW: mean={df['Info_Power_Capacity_kW'].mean():.4f} kW")
    logger.info(f"  - Info_Deficiency_Count: mean={df['Info_Deficiency_Count'].mean():.4f}")
    logger.info(f"  - Info_Test_Count: mean={df['Info_Test_Count'].mean():.4f}")
    logger.info(f"  - Info_Has_Tampering: sum={df['Info_Has_Tampering'].sum()} / {len(df)} ({df['Info_Has_Tampering'].mean()*100:.2f}%)")
    
    return df
