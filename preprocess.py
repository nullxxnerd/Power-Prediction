import os
import yaml
import time
import logging
import gc
from typing import Dict, Any
import pyarrow as pa
import pyarrow.parquet as pq

# Import modular preprocessing pipeline sub-modules
from preprocess.translate import load_and_translate_data
from preprocess.melt import melt_wide_to_long
from preprocess.clean import clean_data_and_extract_rates
from preprocess.split import partition_customers
from preprocess.sequence import generate_and_write_batch_sequences, get_sequence_schema

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def setup_logger(log_dir: str) -> logging.Logger:
    """
    Configure log formatting to console and log file.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "preprocessing.log")

    logger = logging.getLogger("PredictPower")
    logger.setLevel(logging.INFO)

    # Prevent duplicating logs if handler is already initialized
    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # File Handler
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        # Console Stream Handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    logger.info(f"Logger initialized. File logs are saved to: {log_file}")
    return logger

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "configs/base.yaml")
    
    # Load parameters
    config = load_config(config_path)
    
    # Paths setup
    output_dir = os.path.abspath(os.path.join(script_dir, config["paths"]["output_dir"]))
    raw_data_path = os.path.abspath(os.path.join(script_dir, config["paths"]["raw_data_path"]))
    
    # Initialize Logger
    logger = setup_logger(output_dir)
    logger.info("============================================================")
    logger.info("    BATCH-BASED PREDICT-POWER DATA PREPROCESSING PIPELINE    ")
    logger.info("============================================================")

    pipeline_start = time.time()

    # Create PyArrow Parquet writers
    os.makedirs(output_dir, exist_ok=True)
    schema = get_sequence_schema()
    
    train_writer = pq.ParquetWriter(os.path.join(output_dir, config["paths"]["train_sequences"]), schema, compression="snappy")
    valid_writer = pq.ParquetWriter(os.path.join(output_dir, config["paths"]["valid_sequences"]), schema, compression="snappy")
    test_writer = pq.ParquetWriter(os.path.join(output_dir, config["paths"]["test_sequences"]), schema, compression="snappy")

    # Batch parameters
    batch_size = 50000  # Process 50,000 customers per batch (highly RAM efficient)
    start_row = 3
    batch_idx = 0
    
    global_customer_counter = 0
    total_train_seqs = 0
    total_valid_seqs = 0
    total_test_seqs = 0
    
    # Run a quick check to get total rows first, then loop
    logger.info("Detecting total rows in Excel workbook...")
    _, total_rows = load_and_translate_data(raw_data_path, logger, start_row=3, num_rows=1)
    logger.info(f"Detected total of {total_rows:,} customer rows to preprocess.")

    while True:
        batch_idx += 1
        logger.info(f"\n=== Processing Batch #{batch_idx} (Rows {start_row} to {start_row + batch_size - 1}) ===")
        
        step_start = time.time()
        # Step 1: Load batch
        df_raw, _ = load_and_translate_data(
            xlsx_path=raw_data_path,
            logger=logger,
            start_row=start_row,
            num_rows=batch_size
        )
        
        # If the batch returned empty, we are done
        if len(df_raw) == 0:
            logger.info("No more rows to read. Reached end of Excel sheet.")
            break
            
        logger.info(f"Loaded {len(df_raw):,} wide customer rows in this batch.")
        
        # Step 2: Melt
        df_long = melt_wide_to_long(df_raw, logger)
        del df_raw
        
        # Step 3: Clean
        df_clean = clean_data_and_extract_rates(df_long, logger)
        del df_long
        
        # Step 4: Partition cohort
        train_ids, val_ids, test_ids = partition_customers(
            df=df_clean,
            valid_ratio=config["dataset"]["valid_ratio"],
            test_ratio=config["dataset"]["test_ratio"],
            seed=config["random_seed"] + batch_idx,
            logger=logger
        )
        
        # Setup global customer index mappings
        unique_cids = sorted(df_clean["customer_id"].unique().tolist())
        cust_to_idx = {cid: global_customer_counter + idx for idx, cid in enumerate(unique_cids)}
        global_customer_counter += len(unique_cids)

        # Step 5: Build and save sequences batch-wise
        min_len = config["sequences"]["min_input_length"]
        max_len = config["sequences"]["max_input_length"]
        stride = config["sequences"]["sequence_stride"]

        # 5.1 Train Sequences
        train_count = generate_and_write_batch_sequences(
            df=df_clean,
            customer_ids=train_ids,
            cust_to_idx=cust_to_idx,
            split_name="train",
            min_len=min_len,
            max_len=max_len,
            stride=stride,
            writer=train_writer,
            logger=logger
        )
        total_train_seqs += train_count

        # 5.2 Valid Sequences
        valid_count = generate_and_write_batch_sequences(
            df=df_clean,
            customer_ids=val_ids,
            cust_to_idx=cust_to_idx,
            split_name="valid",
            min_len=min_len,
            max_len=max_len,
            stride=stride,
            writer=valid_writer,
            logger=logger
        )
        total_valid_seqs += valid_count

        # 5.3 Test Sequences
        test_count = generate_and_write_batch_sequences(
            df=df_clean,
            customer_ids=test_ids,
            cust_to_idx=cust_to_idx,
            split_name="test",
            min_len=min_len,
            max_len=max_len,
            stride=stride,
            writer=test_writer,
            logger=logger
        )
        total_test_seqs += test_count

        logger.info(f"Batch #{batch_idx} processed in {time.time() - step_start:.2f} seconds. (Train: {train_count:,}, Valid: {valid_count:,}, Test: {test_count:,} sequences written)")

        # Clear memory
        del df_clean
        gc.collect()

        # Update start row for next batch
        start_row += batch_size
        if start_row > total_rows + 2:
            logger.info("All rows processed.")
            break

    # Close PyArrow writers
    logger.info("\nFinalizing Parquet files...")
    train_writer.close()
    valid_writer.close()
    test_writer.close()

    total_duration = time.time() - pipeline_start
    logger.info("============================================================")
    logger.info("PREPROCESSING COMPLETED SUCCESSFULLY IN BATCHES!")
    logger.info(f"Total Pipeline execution duration: {total_duration:.2f} seconds.")
    logger.info(f"Total customers processed: {global_customer_counter:,}")
    logger.info(f"Total sequences saved: Train={total_train_seqs:,}, Valid={total_valid_seqs:,}, Test={total_test_seqs:,}")
    logger.info(f"Final output folder containing Parquet files: {output_dir}")
    logger.info("============================================================")

if __name__ == "__main__":
    main()
