import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from models.layers.grn import GatedResidualNetwork
from models.layers.vsn import VariableSelectionNetwork
from models.layers.time_embedding import Time2Vec

class TemporalFusionHybridModel(nn.Module):
    """
    Temporal Fusion Hybrid (TFH) Model.
    Integrates static variable selection, temporal variable selection, continuous Time2Vec
    embeddings, a GRU local processor, a Multi-Head Self-Attention global processor, and
    contextual enrichment. Outputs ZINB parameters.
    """
    def __init__(
        self,
        cat_dims: Dict[str, int],
        num_static_features_list: List[str],
        hidden_dim: int = 128,
        time_dim: int = 16,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_static_features_list = num_static_features_list
        self.num_static = len(cat_dims) + len(num_static_features_list)
        
        # 1. Embeddings for static categorical features
        self.cat_embeddings = nn.ModuleDict()
        self.cat_projs = nn.ModuleDict()
        for col, cardinality in cat_dims.items():
            emb_dim = min(32, (cardinality + 1) // 2)
            emb_dim = max(2, emb_dim)
            self.cat_embeddings[col] = nn.Embedding(cardinality, emb_dim)
            self.cat_projs[col] = nn.Linear(emb_dim, hidden_dim)
            
        # 2. Projections for numeric static features
        self.num_projs = nn.ModuleDict()
        for col in num_static_features_list:
            self.num_projs[col] = nn.Linear(1, hidden_dim)
            
        # 3. Static Variable Selection Network
        # Fuses static categorical and numerical features into a single context vector
        self.static_vsn = VariableSelectionNetwork(
            num_features=self.num_static,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            context_dim=None,
            dropout=dropout
        )
        
        # 4. Continuous Time Embedding for dt
        self.time_embedding = Time2Vec(input_dim=1, embed_dim=time_dim)
        
        # 5. Projections for temporal inputs
        # Temporal inputs are: consumption, dt_emb, month_sin, month_cos, is_summer
        self.temp_proj_con = nn.Linear(1, hidden_dim)
        self.temp_proj_dt = nn.Linear(time_dim, hidden_dim)
        self.temp_proj_m_sin = nn.Linear(1, hidden_dim)
        self.temp_proj_m_cos = nn.Linear(1, hidden_dim)
        self.temp_proj_summer = nn.Linear(1, hidden_dim)
        
        # 6. Temporal Variable Selection Network
        # Modulated by the static context vector c from the static VSN
        self.temporal_vsn = VariableSelectionNetwork(
            num_features=5,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            context_dim=hidden_dim,
            dropout=dropout
        )
        
        # 7. Local sequence processing (GRU)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # 8. Global sequence processing (Multi-Head Attention)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        
        # 9. Contextual enrichment (fuses static context back into temporal representations)
        self.temporal_enrichment = GatedResidualNetwork(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            context_dim=hidden_dim,
            dropout=dropout
        )
        
        # 10. ZINB Prediction Heads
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
        sequence_lengths: [batch_size] - sequence lengths for GRU packing & sequence end gathering
        
        Returns:
            pi: [batch_size] - zero-inflation probability
            mu: [batch_size] - mean active rate
            theta: [batch_size] - dispersion parameter
        """
        batch_size = static_nums.shape[0]
        
        # 1. Process static categorical embeddings and project
        static_features = []
        for col, emb_layer in self.cat_embeddings.items():
            cat_tensor = static_cats[col]
            emb = emb_layer(cat_tensor)
            proj = self.cat_projs[col](emb)
            static_features.append(proj)
            
        # Process static numerical projections
        for i, col in enumerate(self.num_static_features_list):
            num_tensor = static_nums[:, i:i+1]
            proj = self.num_projs[col](num_tensor)
            static_features.append(proj)
            
        # Stack static features: [batch_size, num_static, hidden_dim]
        stacked_static = torch.stack(static_features, dim=-2)
        
        # 2. Run Static VSN to get a single unified context vector c
        # c: [batch_size, hidden_dim]
        c, _ = self.static_vsn(stacked_static)
        
        # 3. Process temporal sequence features
        con = temporal_feats["input_consumption"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        dt = temporal_feats["input_dt"].unsqueeze(-1)            # [batch_size, seq_len, 1]
        m_sin = temporal_feats["input_month_sin"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        m_cos = temporal_feats["input_month_cos"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        summer = temporal_feats["input_is_summer"].unsqueeze(-1).float() # [batch_size, seq_len, 1]
        
        # Time embedding for dt
        dt_emb = self.time_embedding(dt)  # [batch_size, seq_len, time_dim]
        
        # Project each temporal feature individually to hidden_dim
        proj_con = self.temp_proj_con(con)              # [batch_size, seq_len, hidden_dim]
        proj_dt = self.temp_proj_dt(dt_emb)             # [batch_size, seq_len, hidden_dim]
        proj_m_sin = self.temp_proj_m_sin(m_sin)        # [batch_size, seq_len, hidden_dim]
        proj_m_cos = self.temp_proj_m_cos(m_cos)        # [batch_size, seq_len, hidden_dim]
        proj_summer = self.temp_proj_summer(summer)     # [batch_size, seq_len, hidden_dim]
        
        # Stack temporal features: [batch_size, seq_len, 5, hidden_dim]
        stacked_temporal = torch.stack([proj_con, proj_dt, proj_m_sin, proj_m_cos, proj_summer], dim=-2)
        
        # 4. Run Temporal VSN modulated by static context c
        # vsn_temp_out: [batch_size, seq_len, hidden_dim]
        # We need to expand c's shape to match sequence dimensions for context integration
        c_expanded = c.unsqueeze(1).expand(-1, con.shape[1], -1)  # [batch_size, seq_len, hidden_dim]
        vsn_temp_out, _ = self.temporal_vsn(stacked_temporal, c_expanded)
        
        # 5. Local modeling via GRU (using packing if sequence_lengths is provided)
        if sequence_lengths is not None:
            lengths_cpu = sequence_lengths.cpu()
            packed_input = nn.utils.rnn.pack_padded_sequence(
                vsn_temp_out, 
                lengths=lengths_cpu, 
                batch_first=True, 
                enforce_sorted=False
            )
            packed_output, _ = self.gru(packed_input)
            gru_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output, 
                batch_first=True, 
                total_length=vsn_temp_out.shape[1]
            )
        else:
            gru_out, _ = self.gru(vsn_temp_out)             # [batch_size, seq_len, hidden_dim]
        
        # 6. Global modeling via Multi-Head Self-Attention
        # Prepare padding mask: PyTorch needs True for padded tokens
        input_mask = temporal_feats["input_mask"]
        src_key_padding_mask = (input_mask == 0)        # [batch_size, seq_len]
        all_steps_masked = src_key_padding_mask.all(dim=1)
        if all_steps_masked.any():
            # PyTorch attention returns NaNs when every key is masked for a row.
            # These rows have target_mask=0, so keep the forward pass finite and
            # let the masked loss/metrics ignore their predictions.
            src_key_padding_mask = src_key_padding_mask.clone()
            src_key_padding_mask[all_steps_masked] = False
        
        attn_out, _ = self.attention(
            query=gru_out,
            key=gru_out,
            value=gru_out,
            key_padding_mask=src_key_padding_mask
        )  # [batch_size, seq_len, hidden_dim]
        
        # Add residual connection and layer normalization
        gru_attn_out = self.attn_norm(gru_out + self.attn_dropout(attn_out))  # [batch_size, seq_len, hidden_dim]
        
        # 7. Static context enrichment over sequence
        fused_seq = self.temporal_enrichment(gru_attn_out, c_expanded)  # [batch_size, seq_len, hidden_dim]
        
        # 8. Extract representation at last valid step
        if sequence_lengths is not None:
            idx = (sequence_lengths - 1).view(-1, 1, 1).expand(-1, 1, fused_seq.shape[-1])
            final_rep = fused_seq.gather(1, idx).squeeze(1)  # [batch_size, hidden_dim]
        else:
            final_rep = fused_seq[:, -1, :]  # [batch_size, hidden_dim]
        
        # 9. Project to ZINB outputs with appropriate activations
        pi = torch.sigmoid(self.head_pi(final_rep)).squeeze(-1)
        mu = torch.functional.F.softplus(self.head_mu(final_rep)).squeeze(-1)
        theta = torch.functional.F.softplus(self.head_theta(final_rep)).squeeze(-1)
        
        return pi, mu, theta
