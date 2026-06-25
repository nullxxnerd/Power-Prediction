import torch
import torch.nn as nn

class Time2Vec(nn.Module):
    """
    Time2Vec continuous time embedding module.
    Transforms scalar time inputs (like dt or cumulative time) into vector embeddings:
    T2V(t)[0] = w_0 * t + b_0  (captures linear trends)
    T2V(t)[i] = sin(w_i * t + b_i) for i > 0 (captures periodic patterns)
    """
    def __init__(self, input_dim: int = 1, embed_dim: int = 16):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_dim = input_dim
        
        # Parameters for the linear component
        self.w0 = nn.Parameter(torch.randn(input_dim, 1))
        self.b0 = nn.Parameter(torch.randn(1))
        
        # Parameters for the periodic component (sine activations)
        self.wi = nn.Parameter(torch.randn(input_dim, embed_dim - 1))
        self.bi = nn.Parameter(torch.randn(embed_dim - 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: [batch_size, seq_len] or [batch_size, seq_len, input_dim]
        """
        if len(t.shape) == 2:
            t = t.unsqueeze(-1)  # [batch_size, seq_len, 1]
            
        # 1. Compute the linear component (captures non-periodic trends)
        linear = torch.matmul(t, self.w0) + self.b0  # [batch_size, seq_len, 1]
        
        # 2. Compute the periodic component (captures cycles)
        periodic = torch.sin(torch.matmul(t, self.wi) + self.bi)  # [batch_size, seq_len, embed_dim - 1]
        
        # 3. Concatenate to form the final embedding
        return torch.cat([linear, periodic], dim=-1)  # [batch_size, seq_len, embed_dim]
