# Paper Results Summary

Quick reference for key results from the paper.

## Table 1: Main Results (5 seeds, WikiText-2, n_ctx=512)

| Config | Val Loss | Std | Delta | p-value | Description |
|--------|----------|-----|-------|---------|-------------|
| A (Vanilla) | 5.6525 | 0.0058 | - | - | Baseline GPT-2 small |
| B (75% constrained) | 5.3525 | 0.0074 | **-5.31%** | <0.001 | 27 analytical + 18 VQ + 63 low-rank |
| C (Fused MLP) | 5.3957 | 0.0127 | **-4.54%** | <0.001 | B + fused MLP architecture |

Effective batch size: 8, Max steps: 5000, Seeds: [42, 137, 256, 1337, 2024]

## Table 2: Tier Ablation (3 seeds, matched batch)

| Configuration | Heads | % Constr. | Val Loss | Delta vs Vanilla | Marginal |
|---------------|-------|-----------|----------|------------------|----------|
| Base: Vanilla | 0 | 0.0% | 5.6513 | - | - |
| **+T0: Analytical** | **27** | **18.8%** | **5.3294** | **-5.70%** | **-5.70%** |
| +T1: VQ | 45 | 31.2% | 5.3538 | -5.27% | +0.43% |
| +T2: LR (r=4) | 61 | 42.4% | 5.3469 | -5.39% | -0.12% |
| +T3: LR (r=8) | 84 | 58.3% | 5.3483 | -5.36% | +0.02% |
| +T4: LR (r=16) | 108 | 75.0% | 5.3476 | -5.37% | -0.01% |

Conclusion: Analytical heads (T0) provide the dominant improvement; subsequent tiers
are approximately neutral.

## Regularization Comparison (3 seeds)

| Method | Val Loss | Delta vs Vanilla | Description |
|--------|----------|------------------|-------------|
| Vanilla | 5.6513 | - | Standard training |
| Dropout 0.1 | 5.8086 | **+2.78%** | Worse than baseline |
| Weight Decay 0.3 | 5.6244 | -0.48% | Minimal benefit |
| Dropout + WD | 5.7866 | **+2.39%** | Worse than baseline |
| **B (Constraints)** | **5.3491** | **-5.35%** | **Beats all by 4.89%** |

Conclusion: Constraints ≠ regularization. Structured patterns are essential.

## Iso-Parameter Control (3 seeds)

| Condition | Heads Fixed | Val Loss (± Std) | Delta vs Vanilla | p (vs Vanilla) |
|-----------|-------------|------------------|------------------|----------------|
| Base: Vanilla | 0 | 5.651 ± 0.008 | - | - |
| G: Random patterns | 27 | 5.664 ± 0.011 | +0.23% | 0.17 |
| G2: Uniform patterns | 27 | 5.657 ± 0.007 | +0.10% | 0.41 |
| **T0: Analytical** | **27** | **5.329 ± 0.010** | **-5.70%** | **< 0.001** |

Conclusion: Random/uniform patterns are indistinguishable from vanilla (p > 0.1).
Only the correct analytical patterns help. Benefit comes from specifying the right
patterns, not from freezing QK parameters.

## Scaling Studies

### Context Length (3 seeds, n_ctx=1024)

| Config | Val Loss | Delta |
|--------|----------|-------|
| Vanilla | 5.8559 | - |
| B (75% heads) | 5.4520 | **-6.90%** |
| C (Fused) | 5.5747 | **-4.80%** |

Conclusion: Benefits increase with longer context.

### Model Size (GPT-2 Medium, 345M params, 3 seeds)

| Config | Val Loss | Delta | Constrained % |
|--------|----------|-------|---------------|
| Vanilla | 5.676 ± 0.067 | - | 0% |
| Constrained | 5.468 ± 0.079 | **-3.67%** | **68.0% (261/384 heads)** |

Conclusion: Scales to larger models.

## Key Takeaways

1. **75% of attention routing can be constrained** without performance loss
2. **Training improves by 5.31%** with constraints (not just maintains)
3. **Analytical heads provide most benefit** (5.70% alone)
4. **Not regularization** - beats dropout/WD by large margin
5. **Structured patterns essential** - random patterns fail
6. **Scales across:**
   - Context length (stronger at n_ctx=1024)
   - Model size (works on 345M params)
   - Datasets (WikiText-2, OpenWebText)

## Reproducing These Results

See `docs/reproduction_guide.md` for step-by-step instructions.

Quick verification:
```bash
python scripts/verify_results.py --summary
```

Full reproduction (~1.5 hours per config):
```bash
python train.py --config configs/main_results/constrained_75pct.yaml \
    --seeds 42,137,256
```
