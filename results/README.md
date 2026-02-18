# Reference Results

This directory contains validated experimental results from the paper. These files serve as reference data for verifying reproducibility without re-running full training.

## Files

### Main Results (Table 1)

**multi_seed_results.json** - 5-seed validation of core claims
- Configuration: WikiText-2, n_ctx=512, 5000 steps
- Seeds: [42, 137, 256, 1337, 2024]
- Results:
  - Vanilla (A): 5.6525 ± 0.0058
  - 75% constrained (B): 5.3525 ± 0.0074 (-5.31%)
  - Fused pipeline (C): 5.3957 ± 0.0127 (-4.54%)
- Statistical significance: p < 0.001 for all comparisons

### Ablation Studies

**tier_ablation.json** - Tier-by-tier contribution analysis
- Configuration: 3 seeds, matched batch config
- Shows contribution of each constraint tier:
  - Analytical (T1): -5.70% alone
  - VQ (T2): marginal (~0%)
  - Low-rank (T3): marginal (~0%)
- Conclusion: Analytical heads dominate benefit

**reg_baseline_ablation.json** - Regularization baseline comparison
- Tests if constraints are just regularization
- Compares dropout, weight decay, both vs constraints
- Result: Constraints beat best regularization by 4.89%

**iso_parameter_baseline.json** - Parameter count control
- Tests if benefit comes from fewer parameters
- Random patterns vs structured patterns
- Result: Structured patterns essential (random ≈ vanilla)

### Scaling Studies

**ctx1024_3seed.json** - Context length scaling
- Configuration: n_ctx=1024 (2x standard), 3 seeds
- Results:
  - B: -6.90%
  - C: -4.80%
- Conclusion: Benefits increase with longer context

**medium_scale_3seed.json** - Model size scaling (GPT-2 medium)
- Configuration: 345M params, 3 seeds
- Result: -3.67% (68% heads constrained)
- Conclusion: Scales to larger models

## Using These Results

### Quick Verification

To verify your reproduction matches paper results:

```bash
python scripts/verify_results.py
```

This will:
1. Compare your results to reference
2. Report statistical significance of any differences

### Expected Workflow

1. Run your experiments:
```bash
python train.py --config configs/main_results/constrained_75pct.yaml \
    --seeds 42,137,256 --output results/my_results.json
```

2. Compare to reference:
```bash
python scripts/verify_results.py --compare results/my_results.json \
    --reference results/multi_seed_results.json
```

3. Expected tolerance: ±0.02 validation loss (due to hardware/library version differences)

## Notes

- All results use WikiText-2 dataset
- Training from scratch (not pretrained)
- Effective batch size = 8 for all runs
- Library versions: see requirements.txt
- Random variations ±0.01-0.02 are normal across hardware/environments

## Citation

If you use these reference results for comparison, please cite the paper:

```bibtex
@misc{nemyakin2026structural,
  title={Structural Constraints on Attention Routing Improve Language Model Training},
  author={Nemyakin, Pavel S.},
  year={2026},
  note={Preprint}
}
```
