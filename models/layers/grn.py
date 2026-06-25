import torch
import torch.nn as nn

class GLU(nn.Module):
    """
    Gated Linear Unit (GLU) activation layer.
    Outputs the product of a linear projection and a sigmoid-gated linear projection:
    GLU(x) = (W_1 * x + b_1) * sigmoid(W_2 * x + b_2)
    """
    def __init__(self, dim: int):
        super().__init__()
        self.linear_val = nn.Linear(dim, dim)
        self.linear_gate = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val = self.linear_val(x)
        gate = torch.sigmoid(self.linear_gate(x))
        return val * gate

class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network (GRN) layer.
    Allows features to undergo complex non-linear combinations or to bypass elements
    completely if they are not relevant. Often used as the basic dense building block.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        context_dim: int = None,
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.context_dim = context_dim

        # First dense layer mapping input_dim -> hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        
        # Optional context projection mapping context_dim -> hidden_dim
        if context_dim is not None:
            self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False)
        
        self.elu = nn.ELU()
        
        # Second dense layer mapping hidden_dim -> output_dim
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Gating module
        self.glu = GLU(output_dim)
        
        # Projection layer if dimensions do not match for skip connection
        if input_dim != output_dim:
            self.skip_proj = nn.Linear(input_dim, output_dim)
        else:
            self.skip_proj = nn.Identity()
            
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor = None) -> torch.Tensor:
        """
        x: [batch_size, input_dim] or [batch_size, seq_len, input_dim]
        c: [batch_size, context_dim] or [batch_size, seq_len, context_dim] (optional context)
        """
        # First layer + optional context fusion
        h = self.fc1(x)
        if c is not None and self.context_dim is not None:
            h = h + self.context_fc(c)
        h = self.elu(h)
        
        # Second layer with dropout
        h = self.fc2(h)
        h = self.dropout(h)
        
        # Apply Gated Linear Unit gating
        h = self.glu(h)
        
        # Add skip connection and normalize
        skip = self.skip_proj(x)
        return self.layer_norm(h + skip)
