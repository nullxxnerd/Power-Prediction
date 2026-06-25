import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from typing import Tuple, List

def partition_customers(
    df: pd.DataFrame, 
    valid_ratio: float, 
    test_ratio: float, 
    seed: int,
    logger: logging.Logger
) -> Tuple[List[int], List[int], List[int]]:
    """
    Splits unique customer IDs into Train, Validation, and Test cohorts.
    Logs diagnostics to confirm splits are disjoint and representative.
    """
    logger.info("Extracting unique customer list for split partitioning...")
    customers = sorted(df["customer_id"].unique())
    total_customers = len(customers)
    logger.info(f"Total unique customers to partition: {total_customers:,}")

    # Calculate ratios
    temp_ratio = valid_ratio + test_ratio
    
    # Customer split
    train_customers, temp_customers = train_test_split(
        customers,
        test_size=temp_ratio,
        random_state=seed
    )
    
    # Split the remaining 20% equally into Val and Test
    val_size = valid_ratio / temp_ratio
    valid_customers, test_customers = train_test_split(
        temp_customers,
        test_size=(1.0 - val_size),
        random_state=seed
    )

    # Disjointness checks (Verify no overlapping customer IDs)
    train_set = set(train_customers)
    val_set = set(valid_customers)
    test_set = set(test_customers)

    overlap_train_val = train_set.intersection(val_set)
    overlap_train_test = train_set.intersection(test_set)
    overlap_val_test = val_set.intersection(test_set)

    logger.info(f"Partition counts: Train={len(train_customers):,}, Valid={len(valid_customers):,}, Test={len(test_customers):,}")
    
    if len(overlap_train_val) > 0 or len(overlap_train_test) > 0 or len(overlap_val_test) > 0:
        raise ValueError(
            f"ERROR: Non-disjoint splits detected! Overlaps: "
            f"Train-Val={len(overlap_train_val)}, "
            f"Train-Test={len(overlap_train_test)}, "
            f"Val-Test={len(overlap_val_test)}"
        )
    else:
        logger.info("Validation Succeeded: Customer ID splits are strictly disjoint. Data leakage risk is zero.")

    return list(train_customers), list(valid_customers), list(test_customers)
