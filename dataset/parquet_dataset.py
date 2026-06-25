import os
import gc
import json
import logging
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Any

logger = logging.getLogger("PredictPower")

class ParquetDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for Predict-Power sequences.
    Loads data from Parquet files, manages categorical embeddings mapping,
    performs numerical scaling, and pads temporal sequences to a fixed length.
    """
    def __init__(
        self,
        parquet_path: str,
        mapping_path: str,
        categorical_cols: List[str],
        numerical_cols: List[str],
        temporal_cols: List[str],
        max_len: int = 60,
        is_train: bool = True,
        device: str = "cpu"
    ):
        super().__init__()
        self.parquet_path = parquet_path
        self.mapping_path = mapping_path
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        # Ensure that input_mask is always loaded as it is required for sequence padding masks in models
        if "input_mask" not in temporal_cols:
            temporal_cols = list(temporal_cols) + ["input_mask"]
        self.temporal_cols = temporal_cols
        self.max_len = max_len
        self.is_train = is_train
        self.device = torch.device(device)

        logger.info(f"Initializing ParquetDataset for {'train' if is_train else 'validation/test'} split from {parquet_path}")

        # 1. Read metadata and count total rows
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(f"Parquet file not found at: {parquet_path}")
            
        pf = pq.ParquetFile(parquet_path)
        self.num_samples = pf.metadata.num_rows
        logger.info(f"Dataset contains {self.num_samples:,} records.")

        # 2. Build or load categorical mappings and numerical statistics
        self.mappings = {}
        self.stats = {}
        
        if self.is_train:
            self._build_mappings_and_stats()
        else:
            self._load_mappings_and_stats()

        # 3. Load entire dataset into compact NumPy arrays (RAM efficient)
        self._load_data()

    def _build_mappings_and_stats(self):
        """
        Builds dictionary mappings for categorical features and calculates mean/std
        for numerical features from the training set, then saves them to mapping_path.
        """
        logger.info("Scanning dataset to construct categorical maps and numerical statistics...")
        
        # Read only required static columns to save memory
        static_cols = self.categorical_cols + self.numerical_cols
        table = pq.read_table(self.parquet_path, columns=static_cols)
        
        # Build categorical maps
        for col in self.categorical_cols:
            series = table.column(col).to_pandas().fillna("<missing>").astype(str)
            unique_vals = sorted(series.unique().tolist())
            # 0 is reserved for padding / unknown categories
            mapping = {"<unknown>": 0}
            for idx, val in enumerate(unique_vals):
                mapping[val] = idx + 1
            self.mappings[col] = mapping

        # Build numerical stats (mean, std)
        for col in self.numerical_cols:
            series = table.column(col).to_pandas().astype(np.float32)
            mean = float(series.mean())
            std = float(series.std())
            if std == 0:
                std = 1.0
            self.stats[col] = {"mean": mean, "std": std}

        logger.info(f"Built vocabularies for {len(self.categorical_cols)} categorical features and calculated stats for {len(self.numerical_cols)} numerical features.")

        # Save to disk
        os.makedirs(os.path.dirname(self.mapping_path), exist_ok=True)
        with open(self.mapping_path, "w", encoding="utf-8") as f:
            json.dump({"mappings": self.mappings, "stats": self.stats}, f, indent=4)
        logger.info(f"Saved vocabulary and scaling statistics to: {self.mapping_path}")
        
        del table
        gc.collect()

    def _load_mappings_and_stats(self):
        """Loads vocabularies and scaling constants from disk."""
        if not os.path.exists(self.mapping_path):
            raise FileNotFoundError(
                f"Mapping file not found at: {self.mapping_path}. "
                "You must initialize the training dataset (is_train=True) first to generate it."
            )
        with open(self.mapping_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.mappings = data["mappings"]
            self.stats = data["stats"]
        logger.info(f"Loaded mappings and statistics from: {self.mapping_path}")

    def _load_data(self):
        """
        Memory-efficiently loads and pads data column-by-column to keep peak RAM minimal.
        """
        logger.info("Loading Parquet data into compact NumPy arrays (RAM optimized)...")
        
        # 1. Load targets and sequence lengths
        table = pq.read_table(
            self.parquet_path, 
            columns=["target_consumption_rate", "target_consumption", "target_dt", "target_mask", "sequence_length"]
        )
        self.sequence_lengths = table.column("sequence_length").to_numpy().astype(np.int32)
        self.target_consumption_rate = table.column("target_consumption_rate").to_numpy().astype(np.float32)
        self.target_consumption = table.column("target_consumption").to_numpy().astype(np.float32)
        self.target_dt = table.column("target_dt").to_numpy().astype(np.float32)
        self.target_mask = table.column("target_mask").to_numpy().astype(np.uint8)  # Space optimization
        del table
        gc.collect()

        # 2. Load and scale static numerical columns
        table = pq.read_table(self.parquet_path, columns=self.numerical_cols)
        self.static_nums = np.zeros((self.num_samples, len(self.numerical_cols)), dtype=np.float32)
        for idx, col in enumerate(self.numerical_cols):
            raw_vals = table.column(col).to_numpy().astype(np.float32)
            mean = self.stats[col]["mean"]
            std = self.stats[col]["std"]
            self.static_nums[:, idx] = (raw_vals - mean) / std
        del table
        gc.collect()

        # 3. Load static categorical columns (encoded as int16)
        table = pq.read_table(self.parquet_path, columns=self.categorical_cols)
        self.static_cats = {}
        for col in self.categorical_cols:
            series = table.column(col).to_pandas().fillna("<missing>").astype(str)
            mapping_dict = self.mappings[col]
            unknown_idx = mapping_dict["<unknown>"]
            self.static_cats[col] = series.map(mapping_dict).fillna(unknown_idx).to_numpy(dtype=np.int16)
        del table
        gc.collect()

        # 4. Load temporal sequence columns column-by-column in chunks to keep peak memory minimal
        self.temporal_data = {}
        temp_dtypes = {
            "input_consumption": np.float32,
            "input_dt": np.float32,
            "input_mask": np.uint8,       # 1 byte instead of 8 bytes
            "input_date_mask": np.uint8,  # 1 byte instead of 8 bytes
            "input_month_sin": np.float32,
            "input_month_cos": np.float32,
            "input_is_summer": np.uint8   # 1 byte instead of 8 bytes
        }
        
        # Pre-allocate arrays
        for col in self.temporal_cols:
            dtype = temp_dtypes.get(col, np.float32)
            self.temporal_data[col] = np.zeros((self.num_samples, self.max_len), dtype=dtype)

        # Load and pad each temporal column individually
        chunk_size = 1000000  # 1 million rows per chunk
        for col in self.temporal_cols:
            dtype = temp_dtypes.get(col, np.float32)
            target_array = self.temporal_data[col]
            
            # Read single column from Parquet file (very low RAM overhead)
            col_table = pq.read_table(self.parquet_path, columns=[col])
            
            for start_idx in range(0, self.num_samples, chunk_size):
                end_idx = min(start_idx + chunk_size, self.num_samples)
                
                # Convert slice of the column to Python lists for padding
                chunk_list = col_table.column(0).slice(start_idx, end_idx - start_idx).to_pandas().tolist()
                
                for i, seq in enumerate(chunk_list):
                    seq_len = len(seq)
                    if seq_len == 0:
                        continue
                    if seq_len > self.max_len:
                        seq = seq[-self.max_len:]
                        seq_len = self.max_len
                    target_array[start_idx + i, :seq_len] = seq
                    
            del col_table
            gc.collect()

        logger.info(f"Successfully loaded {self.num_samples:,} records into memory.")
        
        # Convert all loaded arrays to PyTorch Tensors on target device
        logger.info(f"Converting dataset arrays to PyTorch Tensors on device: {self.device}")
        
        # Optimize float precision on GPU (use float16 to save ~1.65 GB VRAM)
        temporal_float_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        
        self.sequence_lengths = torch.from_numpy(self.sequence_lengths).to(self.device)
        self.target_consumption_rate = torch.from_numpy(self.target_consumption_rate).to(self.device)
        self.target_consumption = torch.from_numpy(self.target_consumption).to(self.device)
        self.target_dt = torch.from_numpy(self.target_dt).to(self.device)
        self.target_mask = torch.from_numpy(self.target_mask).to(self.device)
        
        self.static_nums = torch.from_numpy(self.static_nums).to(self.device)
        
        for col in self.categorical_cols:
            self.static_cats[col] = torch.from_numpy(self.static_cats[col]).to(self.device)
            
        for col in self.temporal_cols:
            tensor = torch.from_numpy(self.temporal_data[col]).to(self.device)
            if tensor.is_floating_point():
                tensor = tensor.to(dtype=temporal_float_dtype)
            self.temporal_data[col] = tensor
            
        gc.collect()

    def get_categorical_cardinalities(self) -> Dict[str, int]:
        """Returns vocabulary size for each categorical feature."""
        return {col: len(mapping) for col, mapping in self.mappings.items()}

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Gather static categoricals
        cats = {col: self.static_cats[col][idx] for col in self.categorical_cols}
        
        # Gather static numericals
        nums = self.static_nums[idx]
        
        # Gather temporal inputs
        temporal = {col: self.temporal_data[col][idx] for col in self.temporal_cols}
        
        # Gather targets
        targets = {
            "target_consumption_rate": self.target_consumption_rate[idx],
            "target_consumption": self.target_consumption[idx],
            "target_dt": self.target_dt[idx],
            "target_mask": self.target_mask[idx]
        }
        
        return {
            "static_cats": cats,
            "static_nums": nums,
            "temporal_feats": temporal,
            "targets": targets,
            "sequence_length": self.sequence_lengths[idx]
        }
