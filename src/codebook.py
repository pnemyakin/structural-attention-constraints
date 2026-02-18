"""Vector quantization codebooks for key clustering."""

import torch
import torch.nn.functional as F


class VQCodebooks:
    """Standalone VQ codebooks with EMA updates.
    
    Not a nn.Module to avoid adding codebook parameters to model.parameters().
    """
    
    def __init__(self, heads, n_codes=64, code_dim=64, 
                 ema_decay=0.99, device="cuda"):
        """Initialize codebooks for specified heads.
        
        Args:
            heads: List of (layer, head) tuples
            n_codes: Number of codes per codebook
            code_dim: Dimension of each code (d_head)
            ema_decay: EMA decay rate for updates
            device: Device for tensors
        """
        self.heads = heads
        self.n_codes = n_codes
        self.code_dim = code_dim
        self.ema_decay = ema_decay
        self.device = device
        self._training = True

        self.codebooks = {}
        self.ema_count = {}
        self.ema_sum = {}
        self.usage_count = {}
        self._commit_loss = {}

        for (l, h) in heads:
            cb = torch.randn(n_codes, code_dim, device=device) * 0.02
            self.codebooks[(l, h)] = cb
            self.ema_count[(l, h)] = torch.ones(n_codes, device=device)
            self.ema_sum[(l, h)] = cb.clone()
            self.usage_count[(l, h)] = torch.zeros(n_codes, device=device)

    def train(self):
        self._training = True
        
    def eval(self):
        self._training = False

    def quantize(self, keys, layer, head):
        """Quantize key vectors to nearest codebook entries.
        
        Args:
            keys: Input keys, shape (batch*seq_len, code_dim)
            layer: Layer index
            head: Head index
            
        Returns:
            Quantized keys with straight-through estimator
        """
        cb = self.codebooks[(layer, head)]
        dists = torch.cdist(keys.float(), cb.float())
        indices = dists.argmin(dim=-1)
        quantized = cb[indices]
        
        # Straight-through estimator: forward uses quantized, backward uses original
        k_ste = keys + (quantized - keys).detach()

        if self._training:
            self._commit_loss[(layer, head)] = F.mse_loss(
                keys.float(), quantized.detach().float()
            )
            
            # EMA update
            with torch.no_grad():
                oh = F.one_hot(indices, self.n_codes).float()
                batch_count = oh.sum(0)
                batch_sum = oh.T @ keys.view(-1, self.code_dim).float()

                self.usage_count[(layer, head)] = (
                    self.ema_decay * self.usage_count[(layer, head)] + 
                    (1 - self.ema_decay) * batch_count
                )
                self.ema_count[(layer, head)] = (
                    self.ema_decay * self.ema_count[(layer, head)] + 
                    (1 - self.ema_decay) * batch_count
                )
                self.ema_sum[(layer, head)] = (
                    self.ema_decay * self.ema_sum[(layer, head)] + 
                    (1 - self.ema_decay) * batch_sum
                )
                
                n = self.ema_count[(layer, head)].clamp(min=1.0)
                self.codebooks[(layer, head)] = self.ema_sum[(layer, head)] / n.unsqueeze(1)

        return k_ste

    def get_commit_loss(self):
        """Get commitment loss across all codebooks."""
        if not self._commit_loss:
            return 0.0
        return sum(self._commit_loss.values()) / len(self._commit_loss)

    def reset_commit_loss(self):
        """Reset commitment loss tracking."""
        self._commit_loss = {}
