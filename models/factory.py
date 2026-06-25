from typing import Dict, List
import torch.nn as nn
from models.tfh_model import TemporalFusionHybridModel
from models.rnn_model import GRUConsumptionModel
from models.transformer_model import TransformerConsumptionModel

def get_model(
    model_type: str,
    cat_dims: Dict[str, int],
    num_static_features_list: List[str],
    hidden_dim: int = 128,
    time_dim: int = 16,
    num_layers: int = 2,
    num_heads: int = 4,
    dropout: float = 0.1
) -> nn.Module:
    """
    Model factory. Instantiates and returns the desired neural network architecture.
    
    Args:
        model_type: One of 'tfh', 'gru', 'transformer'
        cat_dims: Dictionary mapping static categorical feature names to their cardinality
        num_static_features_list: List of static numeric feature names
        hidden_dim: Hidden representation dimension
        time_dim: Dimension for Time2Vec embeddings
        num_layers: Number of encoder/recurrent layers
        num_heads: Number of attention heads (for transformer & tfh attention layers)
        dropout: Dropout rate
    """
    model_type = model_type.lower()
    
    if model_type == "tfh":
        return TemporalFusionHybridModel(
            cat_dims=cat_dims,
            num_static_features_list=num_static_features_list,
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )
    elif model_type == "gru":
        return GRUConsumptionModel(
            cat_dims=cat_dims,
            num_static_features=len(num_static_features_list),
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            num_layers=num_layers,
            dropout=dropout
        )
    elif model_type == "transformer":
        return TransformerConsumptionModel(
            cat_dims=cat_dims,
            num_static_features=len(num_static_features_list),
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )
    else:
        raise ValueError(
            f"Unsupported model_type: '{model_type}'. Choose from 'tfh', 'gru', or 'transformer'."
        )
