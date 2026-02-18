"""Analytical attention pattern computation."""

import torch
import math


def compute_analytical_patterns(n_ctx, device="cuda"):
    """Compute fixed positional attention patterns for analytical heads.
    
    All patterns are functions of position only (no token dependence).
    Selected as "variant D" from exp36i formula comparison, where these
    outperformed exact copies of pretrained attention patterns.
    
    Returns:
        prev_pat: Softened previous-token (0.9 on i-1, 0.1 spread uniformly)
        pos_pat: Gaussian positional decay (sigma=10, row-normalized)
        uni_pat: Uniform causal attention (1/(i+1) over all prior positions)
    """
    prev_pat = torch.zeros(n_ctx, n_ctx, device=device)
    for i in range(1, n_ctx):
        prev_pat[i, i - 1] = 0.9
        for j in range(i - 1):
            prev_pat[i, j] = 0.1 / max(i - 1, 1)

    pos_pat = torch.zeros(n_ctx, n_ctx, device=device)
    sigma = 10.0
    for i in range(n_ctx):
        for j in range(i + 1):
            pos_pat[i, j] = math.exp(-0.5 * ((i - j) / sigma) ** 2)
        row_sum = pos_pat[i, :i + 1].sum()
        if row_sum > 0:
            pos_pat[i, :i + 1] /= row_sum

    uni_pat = torch.zeros(n_ctx, n_ctx, device=device)
    for i in range(n_ctx):
        uni_pat[i, :i + 1] = 1.0 / (i + 1)

    return prev_pat, pos_pat, uni_pat
