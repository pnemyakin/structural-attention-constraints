# Structural Attention Constraints

Code for reproducing results from the paper on structural attention constraints in transformer language models.

## Abstract

This work demonstrates that a substantial fraction of attention routing in GPT-2 can be replaced with non-neural structural constraints without degrading performance. We identify analytical, discrete, and low-rank patterns across 75% of attention heads and show that constraining these mechanisms during training improves validation loss by 5.31% (p < 10⁻¹⁵) compared to standard training.

## Requirements

- Python 3.10+
- CUDA-compatible GPU with ≥16GB VRAM (tested on RTX 4080/4090; RTX 3090 should work)
- ~32GB system RAM
- ~2GB disk space (code + data + results)

## Quick Start

```bash
# Setup environment
conda create -n sac python=3.10
conda activate sac
pip install -r requirements.txt

# Prepare data
python scripts/prepare_data.py

# Smoke test (100 steps)
python train.py --config configs/baseline/vanilla.yaml

# Verify reference results
python scripts/verify_results.py --summary

# Reproduce main results (takes ~1.5 hours per config)
python train.py --config configs/baseline/vanilla.yaml --seeds 42,137,256,1337,2024
python train.py --config configs/main_results/constrained_75pct.yaml --seeds 42,137,256,1337,2024

# Save checkpoints for downstream evaluation
python train.py --config configs/main_results/constrained_75pct.yaml --seed 42 \
    --save-dir checkpoints/ --output results/my_constrained_s42.json

# Downstream evaluation
python scripts/evaluate_downstream.py --checkpoint checkpoints/A_V_LR_s42.pt \
    --config configs/main_results/constrained_75pct.yaml

# Generate paper figures
python scripts/plot_figures.py --output-dir figures/
```

## Main Results

| Configuration | Val Loss | Delta vs Vanilla | Seeds | p-value |
|--------------|----------|------------------|-------|---------|
| Vanilla (A) | 5.6525 | - | 5 | - |
| 75% constrained (B) | 5.3525 | -5.31% | 5 | <0.001 |
| Fused MLP (C) | 5.3957 | -4.54% | 5 | <0.001 |

All results train GPT-2 small (124M params) from scratch on WikiText-2 with n_ctx=512.
Results above are from the original 5-seed batch; see paper for full 10-seed validation.

See [RESULTS.md](RESULTS.md) for detailed ablation studies and statistical analysis.

## Key Findings

### 1. Training Convergence

![Training Convergence](figures/fig1_convergence.png)

Constrained models (B: 75% heads, C: +fused MLP) converge faster and reach lower validation loss than vanilla training. The benefit emerges early and compounds over training.

### 2. Component Contributions

![Tier Ablation](figures/fig3_tier_ablation.png)

Analytical heads (prev_token, positional, induction) provide the dominant benefit (-5.70%). Adding VQ codebooks (-0.09%) and low-rank projectors (+0.08%) are marginal. This suggests most attention patterns are analytically computable.

### 3. Multi-Seed Validation

![Multi-Seed Validation](figures/fig5a_wt2_5seed.png)

Results are consistent across 5 random seeds. Both constrained configurations significantly outperform vanilla (p<10^-15), confirming the effect is robust and not due to random initialization.

**See [RESULTS.md](RESULTS.md) for full ablation studies, scaling experiments, and statistical tests.**

## Paper

**arXiv:** [Coming soon]

**Abstract:** We demonstrate that 75% of attention heads in GPT-2 can be replaced with structural constraints (analytical formulas, discrete codebooks, low-rank projectors) during training, improving validation loss by 5.31%. This shows most attention patterns are structural rather than learned, enabling more parameter-efficient architectures.

## Repository Structure

```
structural-attention-constraints/
├── src/                    # Core library
│   ├── config.py          # Configuration dataclass
│   ├── model.py           # Model creation
│   ├── data.py            # Data loading
│   ├── heads.py           # Head taxonomy
│   ├── analytical.py      # Analytical patterns
│   ├── codebook.py        # VQ codebooks
│   ├── lowrank.py         # Low-rank projectors
│   ├── fused_mlp.py       # Fused MLP architecture
│   ├── hooks.py           # Hook registration
│   └── training.py        # Training loop
├── configs/               # YAML configurations
│   ├── baseline/          # Vanilla GPT-2
│   ├── main_results/      # Primary experiments
│   ├── ablations/         # Tier, regularization, iso-parameter
│   └── scaling/           # Context length scaling
├── scripts/               # Utility scripts
│   ├── prepare_data.py    # Download & tokenize datasets
│   ├── verify_setup.py    # Installation verification
│   ├── verify_results.py  # Compare against reference results
│   ├── plot_figures.py    # Generate paper figures
│   └── evaluate_downstream.py  # Downstream task evaluation
├── results/               # Reference results (JSON)
├── figures/               # Paper figures (PNG)
├── train.py              # Main entry point
└── docs/                 # Documentation
    ├── transformer_anatomy.md   # Head taxonomy & discovery pipeline
    ├── experiment_summary.md    # Key experiments overview
    └── reproduction_guide.md    # Step-by-step reproduction
```

## Hardware Requirements

- GPU: RTX 3090 / 4080 / 4090 (16GB VRAM minimum)
- RAM: 32GB recommended
- Training time: ~20 minutes per run (5000 steps)
- Full reproduction: ~24 hours

## Citation

```bibtex
@misc{nemyakin2026structural,
  title={Structural Constraints on Attention Routing Improve Language Model Training},
  author={Nemyakin, Pavel S.},
  year={2026},
  note={Preprint}
}
```

## License

MIT License - see LICENSE file for details.
