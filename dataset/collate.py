import torch
import numpy as np
from typing import List, Dict, Any

def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collates a list of sample dictionaries from ParquetDataset into a PyTorch batched dictionary.
    Handles both CPU/NumPy types and PyTorch Tensors (potentially on CUDA).
    """
    first_item = batch[0]
    is_tensor = isinstance(first_item["static_nums"], torch.Tensor)
    
    # 1. Batch static categorical features
    static_cats = {}
    cat_keys = first_item["static_cats"].keys()
    for col in cat_keys:
        if is_tensor:
            # Stack scalar / 0-d tensors along batch dimension
            static_cats[col] = torch.stack([item["static_cats"][col] for item in batch]).long()
        else:
            static_cats[col] = torch.tensor(
                [item["static_cats"][col] for item in batch], 
                dtype=torch.long
            )
        
    # 2. Batch static numerical features
    if is_tensor:
        static_nums = torch.stack([item["static_nums"] for item in batch])
    else:
        static_nums = torch.from_numpy(np.stack([item["static_nums"] for item in batch])).float()
    
    # 3. Batch temporal sequence features
    temporal_feats = {}
    temp_keys = first_item["temporal_feats"].keys()
    for col in temp_keys:
        if is_tensor:
            stacked = torch.stack([item["temporal_feats"][col] for item in batch])
            if stacked.is_floating_point():
                temporal_feats[col] = stacked.float()
            else:
                temporal_feats[col] = stacked.long()
        else:
            sample_val = first_item["temporal_feats"][col]
            stacked = np.stack([item["temporal_feats"][col] for item in batch])
            tensor = torch.from_numpy(stacked)
            if np.issubdtype(sample_val.dtype, np.integer):
                temporal_feats[col] = tensor.long()
            else:
                temporal_feats[col] = tensor.float()
            
    # 4. Batch targets
    targets = {}
    target_keys = first_item["targets"].keys()
    for col in target_keys:
        if is_tensor:
            stacked = torch.stack([item["targets"][col] for item in batch])
            if col == "target_mask":
                targets[col] = stacked.long()
            else:
                targets[col] = stacked.float()
        else:
            vals = np.array([item["targets"][col] for item in batch])
            if col == "target_mask":
                targets[col] = torch.from_numpy(vals).long()
            else:
                targets[col] = torch.from_numpy(vals).float()
        
    # 5. Batch sequence lengths
    if is_tensor:
        seq_lens = torch.stack([item["sequence_length"] for item in batch]).long()
    else:
        seq_lens = torch.tensor(
            [item["sequence_length"] for item in batch],
            dtype=torch.long
        )
        
    return {
        "static_cats": static_cats,
        "static_nums": static_nums,
        "temporal_feats": temporal_feats,
        "targets": targets,
        "sequence_lengths": seq_lens
    }
