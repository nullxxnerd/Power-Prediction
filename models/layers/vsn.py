import torch
import torch.nn as nn
from typing import List, Union, Tuple
from models.layers.grn import GatedResidualNetwork

class VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network (VSN) layer.
    Allows the model to dynamically select the most relevant features (either static context
    or sequential inputs) at each step. Also provides explainable feature importances.
    """
    def __init__(
        self,
        num_features: int,
        feature_dim: int,
        hidden_dim: int,
        context_dim: int = None,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_features = num_features
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # Dedicated GRN for each input feature
        self.feature_grns = nn.ModuleList([
            GatedResidualNetwork(feature_dim, hidden_dim, feature_dim, dropout=dropout)
            for _ in range(num_features)
        ])
        
        # Dense GRN over the concatenated features to compute selection weights
        self.select_grn = GatedResidualNetwork(
            input_dim=num_features * feature_dim,
            hidden_dim=hidden_dim,
            output_dim=num_features,
            context_dim=context_dim,
            dropout=dropout
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        features: Union[List[torch.Tensor], torch.Tensor],
        c: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        features: Either a List of N tensors of shape [batch_size, ..., feature_dim]
                  or a single stacked Tensor of shape [batch_size, ..., N, feature_dim]
        c: [batch_size, ..., context_dim] (optional context vector)
        
        Returns:
            out: [batch_size, ..., feature_dim] - fused selected features representation
            weights: [batch_size, ..., N] - dynamic feature selection weights
        """
        if isinstance(features, list):
            stacked = torch.stack(features, dim=-2)  # [batch_size, ..., N, feature_dim]
        else:
            stacked = features
            
        # 1. Process each feature independently through its feature-specific GRN
        processed = []
        for i in range(self.num_features):
            feat_i = stacked[..., i, :]  # [batch_size, ..., feature_dim]
            processed.append(self.feature_grns[i](feat_i))
            
        processed = torch.stack(processed, dim=-2)  # [batch_size, ..., N, feature_dim]
        
        # 2. Concatenate raw features along the feature dimension
        flat_shape = list(stacked.shape[:-2]) + [self.num_features * self.feature_dim]
        flat_stacked = stacked.view(*flat_shape)
        
        # 3. Compute selection scores and apply Softmax weights
        selection_scores = self.select_grn(flat_stacked, c)  # [batch_size, ..., N]
        weights = self.softmax(selection_scores)  # [batch_size, ..., N]
        
        # 4. Perform weighted sum of processed features
        out = (processed * weights.unsqueeze(-1)).sum(dim=-2)  # [batch_size, ..., feature_dim]
        return out, weights
