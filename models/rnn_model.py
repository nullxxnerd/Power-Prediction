import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from models.layers.time_embedding import Time2Vec

class GRUConsumptionModel(nn.Module):
    """
    Standard Gated Recurrent Unit (GRU) Baseline Model.
    - Processes static categories via individual trainable embedding layers.
    - Fuses numerical static metadata.
    - Initializes GRU hidden states using projected static representations.
    - Projects dt sequence via Time2Vec and concatenates it with temporal inputs.
    - Processes sequential features through a multi-layer GRU.
    - Maps final hidden state + static representation to ZINB parameters (pi, mu, theta).
    """
    def __init__(
        self,
        cat_dims: Dict[str, int],
        num_static_features: int,
        hidden_dim: int = 128,
        time_dim: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 1. Embeddings for static categorical features
        self.embeddings = nn.ModuleDict()
        total_embed_dim = 0
        for col, cardinality in cat_dims.items():
            # Rule of thumb for embedding dimension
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
        
        # 3. Project static context to match the total GRU initial hidden state size
        # Shape needed: [num_layers, batch_size, hidden_dim]
        self.h0_proj = nn.Linear(hidden_dim, num_layers * hidden_dim)
        
        # 4. Continuous Time Embedding for dt
        self.time_embedding = Time2Vec(input_dim=1, embed_dim=time_dim)
        
        # 5. Temporal Input projection
        # temporal features = consumption (1) + time_emb (time_dim) + month_sin (1) + month_cos (1) + is_summer (1) = 4 + time_dim
        temporal_dim = 4 + time_dim
        self.temporal_proj = nn.Linear(temporal_dim, hidden_dim)
        
        # 6. Recurrent core
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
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
        sequence_lengths: [batch_size] - sequence lengths for packed sequence processing
        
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
        
        # 2. Project static representation to initialize GRU hidden state h0
        # h0 shape: [num_layers, batch_size, hidden_dim]
        h0 = self.h0_proj(static_rep)  # [batch_size, num_layers * hidden_dim]
        h0 = h0.view(batch_size, self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()
        
        # 3. Process temporal sequence features
        # Extract temporal tensors
        con = temporal_feats["input_consumption"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        dt = temporal_feats["input_dt"].unsqueeze(-1)            # [batch_size, seq_len, 1]
        m_sin = temporal_feats["input_month_sin"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        m_cos = temporal_feats["input_month_cos"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        summer = temporal_feats["input_is_summer"].unsqueeze(-1).float() # [batch_size, seq_len, 1]
        
        # Time embedding for dt
        dt_emb = self.time_embedding(dt)  # [batch_size, seq_len, time_dim]
        
        # Concatenate temporal features
        seq_input = torch.cat([con, dt_emb, m_sin, m_cos, summer], dim=-1)  # [batch_size, seq_len, temporal_dim]
        seq_proj = self.temporal_proj(seq_input)                            # [batch_size, seq_len, hidden_dim]
        
        # 4. GRU Forward Pass (using packing if sequence_lengths is provided)
        if sequence_lengths is not None:
            # Move lengths to CPU for packing operation
            lengths_cpu = sequence_lengths.cpu()
            packed_input = nn.utils.rnn.pack_padded_sequence(
                seq_proj, 
                lengths=lengths_cpu, 
                batch_first=True, 
                enforce_sorted=False
            )
            packed_output, _ = self.gru(packed_input, h0)
            gru_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output, 
                batch_first=True, 
                total_length=seq_proj.shape[1]
            )
            
            # Gather final valid hidden representation
            idx = (sequence_lengths - 1).view(-1, 1, 1).expand(-1, 1, gru_out.shape[-1])
            final_temporal_rep = gru_out.gather(1, idx).squeeze(1)  # [batch_size, hidden_dim]
        else:
            gru_out, _ = self.gru(seq_proj, h0)
            final_temporal_rep = gru_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # 5. Fuse final temporal hidden state with static representation
        fused = torch.cat([final_temporal_rep, static_rep], dim=-1)  # [batch_size, hidden_dim * 2]
        fused_out = self.fc_fused(fused)                            # [batch_size, hidden_dim]
        
        # 6. Project to ZINB outputs with appropriate activations
        # pi -> sigmoid (0 to 1)
        pi = torch.sigmoid(self.head_pi(fused_out)).squeeze(-1)
        # mu -> softplus (must be > 0)
        mu = torch.functional.F.softplus(self.head_mu(fused_out)).squeeze(-1)
        # theta -> softplus (must be > 0)
        theta = torch.functional.F.softplus(self.head_theta(fused_out)).squeeze(-1)
        
        return pi, mu, theta
