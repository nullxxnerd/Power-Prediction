import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from models.layers.time_embedding import Time2Vec

class TransformerConsumptionModel(nn.Module):
    """
    Standard Transformer Encoder Baseline Model.
    - Processes static features via embedding layers and fuses numerical metadata.
    - Projects dt sequence via Time2Vec and adds it as continuous positional encoding.
    - Uses PyTorch TransformerEncoder to process temporal sequence.
    - Uses src_key_padding_mask derived from input_mask to ignore padded elements.
    - Concatenates final sequence token representation with static representation to predict ZINB parameters.
    """
    def __init__(
        self,
        cat_dims: Dict[str, int],
        num_static_features: int,
        hidden_dim: int = 128,
        time_dim: int = 16,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 1. Embeddings for static categorical features
        self.embeddings = nn.ModuleDict()
        total_embed_dim = 0
        for col, cardinality in cat_dims.items():
            emb_dim = min(32, (cardinality + 1) // 2)
            emb_dim = max(2, emb_dim)
            self.embeddings[col] = nn.Embedding(cardinality, emb_dim)
            total_embed_dim += emb_dim
            
        # 2. Static Context Projection Layer
        static_input_dim = total_embed_dim + num_static_features
        self.static_proj = nn.Sequential(
            nn.Linear(static_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 3. Continuous Time Embedding for dt
        self.time_embedding = Time2Vec(input_dim=1, embed_dim=time_dim)
        
        # 4. Temporal Input projection
        # temporal features = consumption (1) + time_emb (time_dim) + month_sin (1) + month_cos (1) + is_summer (1) = 4 + time_dim
        temporal_dim = 4 + time_dim
        self.temporal_proj = nn.Linear(temporal_dim, hidden_dim)
        
        # 5. Position embedding projection (maps Time2Vec to hidden_dim)
        self.pos_proj = nn.Linear(time_dim, hidden_dim)
        
        # 6. Transformer Encoder Layer and Stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )
        
        # 7. Output projection heads (projects final hidden state + static representation)
        self.fc_fused = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Separate output heads for ZINB parameters
        self.head_pi = nn.Linear(hidden_dim, 1)      # Zero inflation probability
        self.head_mu = nn.Linear(hidden_dim, 1)      # Mean active rate
        self.head_theta = nn.Linear(hidden_dim, 1)   # Dispersion parameter

    def forward(
        self,
        static_cats: Dict[str, torch.Tensor],
        static_nums: torch.Tensor,
        temporal_feats: Dict[str, torch.Tensor],
        sequence_lengths: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        static_cats: Dict of [batch_size] categorical index tensors
        static_nums: [batch_size, num_static_features]
        temporal_feats: Dict of sequential tensors of shape [batch_size, seq_len]
        sequence_lengths: [batch_size] - sequence lengths for sequence end gathering
        
        Returns:
            pi: [batch_size] - zero-inflation probability
            mu: [batch_size] - mean active rate
            theta: [batch_size] - dispersion parameter
        """
        batch_size = static_nums.shape[0]
        
        # 1. Process static categorical embeddings
        embedded = []
        for col, emb_layer in self.embeddings.items():
            cat_tensor = static_cats[col]
            embedded.append(emb_layer(cat_tensor))
            
        # Concatenate categorical and numerical static features
        static_fused = torch.cat(embedded + [static_nums], dim=-1)  # [batch_size, total_static_dim]
        static_rep = self.static_proj(static_fused)                 # [batch_size, hidden_dim]
        
        # 2. Process temporal sequence features
        con = temporal_feats["input_consumption"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        dt = temporal_feats["input_dt"].unsqueeze(-1)            # [batch_size, seq_len, 1]
        m_sin = temporal_feats["input_month_sin"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        m_cos = temporal_feats["input_month_cos"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        summer = temporal_feats["input_is_summer"].unsqueeze(-1).float() # [batch_size, seq_len, 1]
        
        # Time embedding for dt (serves as continuous positional encoding)
        dt_emb = self.time_embedding(dt)  # [batch_size, seq_len, time_dim]
        
        # Concatenate temporal features and project
        seq_input = torch.cat([con, dt_emb, m_sin, m_cos, summer], dim=-1)  # [batch_size, seq_len, temporal_dim]
        seq_proj = self.temporal_proj(seq_input)                            # [batch_size, seq_len, hidden_dim]
        
        # Add continuous positional encodings (Time2Vec projection)
        pos_enc = self.pos_proj(dt_emb)                                     # [batch_size, seq_len, hidden_dim]
        seq_proj = seq_proj + pos_enc
        
        # 3. Handle attention masking for padded elements
        # input_mask has 1 for real elements, 0 for padded ones.
        # PyTorch src_key_padding_mask needs True for elements to ignore (padded), False for valid.
        input_mask = temporal_feats["input_mask"]
        src_key_padding_mask = (input_mask == 0)                            # [batch_size, seq_len]
        all_steps_masked = src_key_padding_mask.all(dim=1)
        if all_steps_masked.any():
            # Transformer attention produces NaNs when every source token is
            # masked. These rows have target_mask=0 and are ignored by loss.
            src_key_padding_mask = src_key_padding_mask.clone()
            src_key_padding_mask[all_steps_masked] = False
        
        # 4. Transformer Encoder Forward Pass
        trans_out = self.transformer_encoder(
            src=seq_proj,
            src_key_padding_mask=src_key_padding_mask
        )  # [batch_size, seq_len, hidden_dim]
        
        # Gather representation at last valid step
        if sequence_lengths is not None:
            idx = (sequence_lengths - 1).view(-1, 1, 1).expand(-1, 1, trans_out.shape[-1])
            final_temporal_rep = trans_out.gather(1, idx).squeeze(1)  # [batch_size, hidden_dim]
        else:
            final_temporal_rep = trans_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # 5. Fuse final temporal representation with static representation
        fused = torch.cat([final_temporal_rep, static_rep], dim=-1)  # [batch_size, hidden_dim * 2]
        fused_out = self.fc_fused(fused)                            # [batch_size, hidden_dim]
        
        # 6. Project to ZINB outputs with appropriate activations
        pi = torch.sigmoid(self.head_pi(fused_out)).squeeze(-1)
        mu = torch.functional.F.softplus(self.head_mu(fused_out)).squeeze(-1)
        theta = torch.functional.F.softplus(self.head_theta(fused_out)).squeeze(-1)
        
        return pi, mu, theta
