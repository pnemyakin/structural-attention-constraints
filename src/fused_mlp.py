"""Fused MLP architecture combining base and attention signals."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FusedMLP(nn.Module):
    """Dual-path MLP combining LayerNorm(x) and attention output.
    
    Architecture:
        hidden = GELU(LayerNorm(x) @ W_base + attn_z @ W_attn)
        out = hidden @ W_out + b_out
        
    The attention signal bypasses LayerNorm for direct coupling.
    """
    
    def __init__(self, n_layers=12, d_model=768, d_mlp=2048, device="cuda"):
        """Initialize fused MLP layers.
        
        Args:
            n_layers: Number of transformer layers
            d_model: Model dimension
            d_mlp: MLP hidden dimension
            device: Device for tensors
        """
        super().__init__()
        self.n_layers = n_layers
        self.d_mlp = d_mlp
        
        self.ln = nn.ModuleList()
        self.W_base = nn.ParameterList()
        self.W_attn = nn.ParameterList()
        self.W_out = nn.ParameterList()
        self.b_out = nn.ParameterList()

        for l in range(n_layers):
            self.ln.append(nn.LayerNorm(d_model, device=device))
            
            wb = nn.Parameter(torch.empty(d_model, d_mlp, device=device))
            wa = nn.Parameter(torch.empty(d_model, d_mlp, device=device))
            wo = nn.Parameter(torch.empty(d_mlp, d_model, device=device))
            bo = nn.Parameter(torch.zeros(d_model, device=device))
            
            nn.init.normal_(wb, std=0.02)
            nn.init.normal_(wa, std=0.02)
            nn.init.normal_(wo, std=0.02 / math.sqrt(2 * n_layers))
            
            self.W_base.append(wb)
            self.W_attn.append(wa)
            self.W_out.append(wo)
            self.b_out.append(bo)

    def forward(self, layer, x_pre, attn_z_flat):
        """Forward pass for a single layer.
        
        Args:
            layer: Layer index
            x_pre: Pre-attention residual stream, shape (B, T, d_model)
            attn_z_flat: Flattened attention output, shape (B, T, d_model)
            
        Returns:
            MLP output, shape (B, T, d_model)
        """
        x_normed = self.ln[layer](x_pre)
        pre_act = x_normed @ self.W_base[layer] + attn_z_flat @ self.W_attn[layer]
        hidden = F.gelu(pre_act)
        return hidden @ self.W_out[layer] + self.b_out[layer]

    def total_params(self):
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())
