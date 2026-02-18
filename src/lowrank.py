"""Low-rank QK projectors with batched operations."""

import torch
import torch.nn as nn
from collections import defaultdict


class LowRankProjectors(nn.Module):
    """Learnable orthogonal projectors for low-rank attention heads."""
    
    def __init__(self, heads, rank, d_head=64, device="cuda"):
        """Initialize projectors for specified heads.
        
        Args:
            heads: List of (layer, head) tuples
            rank: Target rank for projection
            d_head: Dimension of head (64 for GPT-2)
            device: Device for tensors
        """
        super().__init__()
        self.heads = heads
        self.rank = rank
        self.d_head = d_head
        self.projectors = nn.ParameterDict()

        for (l, h) in heads:
            P = torch.empty(d_head, rank, device=device)
            nn.init.orthogonal_(P)
            self.projectors[f"{l}_{h}"] = nn.Parameter(P)

        # Build per-layer index for batched projection
        self._layer_heads = defaultdict(list)
        self._layer_keys = defaultdict(list)
        for (l, h) in heads:
            self._layer_heads[l].append(h)
            self._layer_keys[l].append(f"{l}_{h}")

    def project(self, x, layer, head):
        """Project single head: x @ P @ P.T"""
        P = self.projectors[f"{layer}_{head}"]
        return x @ P @ P.T

    def project_batched(self, x, layer):
        """Project all heads in a layer simultaneously.
        
        Args:
            x: Shape (B, T, n_heads, d_head)
            
        Returns:
            Modified x with projected heads
        """
        heads = self._layer_heads.get(layer)
        if not heads:
            return x
            
        keys = self._layer_keys[layer]
        P_stack = torch.stack([self.projectors[k] for k in keys])
        x_heads = x[:, :, heads, :]
        B, T, nh, d = x_heads.shape
        
        x_flat = x_heads.reshape(B * T, nh, d)
        projected = torch.einsum('bnd,ndr->bnr', x_flat, P_stack)
        result = torch.einsum('bnr,ndr->bnd', projected, P_stack)
        
        out = x.clone()
        out[:, :, heads, :] = result.reshape(B, T, nh, d)
        return out

    def reorthogonalize(self):
        """Reorthogonalize projectors via SVD."""
        with torch.no_grad():
            for key, P in self.projectors.items():
                U, S, Vh = torch.linalg.svd(P, full_matrices=False)
                P.copy_(U @ Vh)

    def get_conditioning(self):
        """Get condition numbers of all projectors."""
        stats = {}
        for key, P in self.projectors.items():
            s = torch.linalg.svdvals(P)
            cond = (s[0] / s[-1]).item() if s[-1] > 1e-10 else float('inf')
            stats[key] = cond
        return stats


class MultiTierProjectors(nn.Module):
    """Multi-tier low-rank projectors (Tier1: r=4, Tier2: r=8, Tier3: r=16)."""
    
    def __init__(self, tier1_heads, tier2_heads, tier3_heads,
                 tier1_rank=4, tier2_rank=8, tier3_rank=16,
                 d_head=64, device="cuda"):
        """Initialize multi-tier projectors.
        
        Args:
            tier1_heads: List of (layer, head) for rank-4
            tier2_heads: List of (layer, head) for rank-8
            tier3_heads: List of (layer, head) for rank-16
            tier1_rank: Rank for tier 1
            tier2_rank: Rank for tier 2
            tier3_rank: Rank for tier 3
            d_head: Head dimension
            device: Device
        """
        super().__init__()
        self.t1 = LowRankProjectors(tier1_heads, tier1_rank, d_head, device)
        self.t2 = LowRankProjectors(tier2_heads, tier2_rank, d_head, device)
        self.t3 = LowRankProjectors(tier3_heads, tier3_rank, d_head, device)
        
        self._all_heads = set(tier1_heads + tier2_heads + tier3_heads)
        self._tier_map = {}
        for h in tier1_heads:
            self._tier_map[h] = self.t1
        for h in tier2_heads:
            self._tier_map[h] = self.t2
        for h in tier3_heads:
            self._tier_map[h] = self.t3
        self._tiers = [self.t1, self.t2, self.t3]

    def project(self, x, layer, head):
        """Project single head."""
        return self._tier_map[(layer, head)].project(x, layer, head)

    def project_batched(self, x, layer):
        """Apply all tier projections for a layer.
        
        Args:
            x: Shape (B, T, n_heads, d_head)
            
        Returns:
            Modified x with all constrained heads projected
        """
        out = None
        for tier in self._tiers:
            if layer in tier._layer_heads:
                if out is None:
                    out = x.clone()
                heads = tier._layer_heads[layer]
                keys = tier._layer_keys[layer]
                P_stack = torch.stack([tier.projectors[k] for k in keys])
                x_heads = x[:, :, heads, :]
                B, T, nh, d = x_heads.shape
                x_flat = x_heads.reshape(B * T, nh, d)
                projected = torch.einsum('bnd,ndr->bnr', x_flat, P_stack)
                result = torch.einsum('bnr,ndr->bnd', projected, P_stack)
                out[:, :, heads, :] = result.reshape(B, T, nh, d)
        return out if out is not None else x

    def reorthogonalize(self):
        """Reorthogonalize all tiers."""
        self.t1.reorthogonalize()
        self.t2.reorthogonalize()
        self.t3.reorthogonalize()

    def get_tier_summary(self):
        """Get summary statistics for all tiers."""
        summary = {}
        for name, proj in [("T1", self.t1), ("T2", self.t2), ("T3", self.t3)]:
            conds = proj.get_conditioning()
            vals = list(conds.values())
            summary[name] = {
                "rank": proj.rank,
                "n_heads": len(proj.heads),
                "cond_mean": round(sum(vals) / len(vals), 4) if vals else 0,
                "cond_max": round(max(vals), 4) if vals else 0,
            }
        return summary
