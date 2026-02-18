# Experiment Summary

This document summarizes the key experiments from the paper.

## Main Results

### Experiment 36c: Hardcoded Training (GPT-2)
- Replaced 27 analytical heads with exact formulas
- Result: -2.18% validation loss improvement
- Conclusion: Analytical heads can be hardcoded without loss

### Experiment 36l: Codebook Training  
- Added 40 heads with discrete codebooks (27 analytical + 13 VQ)
- Result: -3.82% validation loss improvement
- Conclusion: Discrete key structure improves training

### Experiment 36p: Low-Rank Training
- Added low-rank constraints to 16 T2 heads (rank 4)
- Result: -3.87% validation loss (42.4% constrained)
- Conclusion: Low-rank projectors are "free" (no performance cost)

### Experiment 36r: Multi-Tier Training
- Full multi-tier: 27 analytical + 18 VQ + 63 low-rank (3 tiers)
- Result: -3.83% validation loss (75% constrained)
- Conclusion: All constraint tiers scale together without interference

### Experiment 36z: Fused MLP
- Dual-path MLP combining base + attention signals
- Result: -1.47% iso-parameter (better than dual-stream)
- Full pipeline: -4.98% validation loss

### Statistical Validation (exp36_val)
- 10-seed validation of main results
- Result: -5.31% mean improvement (p < 10^-15, Cohen's d = 40.1)
- Bootstrap 95% CI: [-5.38%, -5.23%]

## Constraint Mechanisms

### Analytical Patterns
- **Previous token** (16 heads): Attend to position i-1
- **Positional** (7 heads): Gaussian window (sigma ~10)
- **Induction** (2 heads): Copy mechanism
- **Duplicate** (2 heads): Attend to same tokens

### VQ Codebooks
- 64 discrete codes per head
- EMA updates during training
- Encodes POS-tag-like syntactic categories

### Low-Rank Projectors (T2-T4)
- **T2** (16 heads): rank 4 orthogonal projection
- **T3** (23 heads): rank 8 orthogonal projection  
- **T4** (24 heads): rank 16 orthogonal projection
- Reorthogonalized after each gradient step

### Fused MLP
- Combines LayerNorm(x) @ W_base + attn_z @ W_attn
- Attention signal bypasses LayerNorm
- Non-linear combination before GELU

## Scaling Results

### GPT-2 Medium (exp36x)
- 68.0% heads constrained (261/384)
- Result: -3.67% validation loss (3-seed, p=0.005)
- Conclusion: Constraints scale to 345M parameters

### Context Scaling (exp36_val)
- n_ctx = 1024 (2x standard)
- Result: B=-6.90%, C=-4.80% (3-seed, p<0.001)
- Conclusion: Benefits increase with longer context

## Key Findings

1. **Attention routing is partially structural**: 75% of heads can be constrained
2. **Training improves with constraints**: Not just equivalence, actual improvement
3. **MLP is different**: Cannot be replaced with analytical methods
4. **Scales across model sizes**: Works for 124M and 345M parameters
5. **Not just regularization**: Outperforms dropout/weight decay by 4.89%
