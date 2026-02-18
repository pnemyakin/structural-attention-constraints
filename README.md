# Structural Attention Constraints

**75% of GPT-2 attention heads can be replaced with simple structural constraints during training — and it improves loss by 3-5%.**

I ran SVD analysis on every attention head in pretrained GPT-2, classified them by QK rank structure, and found that most heads do surprisingly simple things: copy from previous token, attend to fixed positions, or route through a small number of discrete key clusters. When you fix these patterns during training from scratch (instead of letting the model re-learn them), the model trains better, not worse.

## What's here

This repo contains everything needed to reproduce the experiments. Train GPT-2 Small from scratch with structural constraints on 108/144 heads, compare against vanilla training. All configs, scripts, and reference results included.

## Main results

| Configuration | Val Loss | vs Vanilla | Seeds | p-value |
|---|---|---|---|---|
| A: Vanilla GPT-2 | 5.6547 | — | 10 | — |
| B: 75% constrained | 5.3543 | **-5.31%** | 10 | < 10⁻¹⁵ |
| C: + Fused MLP (exploratory) | 5.3957 | -4.54% | 5 | < 10⁻⁶ |

GPT-2 Small (124M params), trained from scratch on WikiText-2, n_ctx=512.
Also validated on OpenWebText (-2.8% to -3.6%) and GPT-2 Medium 345M (-3.67%).

The primary claim is A vs B. Condition C is exploratory (works on WT2 but breaks on OpenWebText).

Full ablation studies and statistics in [RESULTS.md](RESULTS.md).

## What the constraints look like

I classify heads into four tiers by SVD effective rank:

- **Analytical (27 heads):** previous-token, positional, induction patterns. Fixed to known formulas, zero QK parameters. These account for basically all the improvement (-5.70%).
- **VQ / discrete (18 heads):** key space clusters into ~52 prototypes. Replaced with 64-entry codebook.
- **Low-rank (63 heads):** QK effective rank 4-16, replaced with factored projections.
- **Full-rank (36 heads, 25%):** left unconstrained, normal training.

The surprising part: adding VQ and low-rank constraints on top of analytical ones doesn't help more, but it doesn't hurt either. 75% of heads tolerate drastic QK simplification with no loss.

## Key findings

### Training convergence

![Training Convergence](figures/fig1_convergence.png)

Constrained model converges faster early on. Over 20K steps, vanilla overfits to 8.55 val loss while constrained saturates at 7.68. The gap keeps growing.

### Tier ablation

![Tier Ablation](figures/fig3_tier_ablation.png)

Analytical heads alone give -5.70%. Everything else is roughly neutral. The model benefits from having 27 heads fixed to their correct patterns — the rest just tolerates constraint.

### Multi-seed validation

![Multi-Seed Validation](figures/fig5a_wt2_5seed.png)

10 seeds, zero overlap between conditions. Every constrained run beats every vanilla run.

### Not just regularization

Compared against dropout, heavy weight decay, and combinations — structural constraints beat the best regularizer by 4.89% (p < 0.001). Also ran an iso-parameter control: randomly fixing 27 heads (same parameter reduction) gives +0.23% (no benefit). Only the *correct* patterns help.

## Quick start

```bash
conda create -n sac python=3.10
conda activate sac
pip install -r requirements.txt

python scripts/prepare_data.py

# Smoke test
python train.py --config configs/baseline/vanilla.yaml

# Full reproduction (~1.5 hours per config on RTX 4080)
python train.py --config configs/baseline/vanilla.yaml --seeds 42,137,256,1337,2024
python train.py --config configs/main_results/constrained_75pct.yaml --seeds 42,137,256,1337,2024

# Check against reference results
python scripts/verify_results.py --summary

# Downstream evaluation
python train.py --config configs/main_results/constrained_75pct.yaml --seed 42 \
    --save-dir checkpoints/ --output results/my_constrained_s42.json
python scripts/evaluate_downstream.py --checkpoint checkpoints/A_V_LR_s42.pt \
    --config configs/main_results/constrained_75pct.yaml

# Figures
python scripts/plot_figures.py --output-dir figures/
```

## Requirements

- Python 3.10+
- GPU with 16GB+ VRAM (tested on RTX 4080 and 4090)
- ~32GB RAM
- Training time: ~20 min per run (5K steps), ~24 hours for full reproduction

## Repo structure

```
structural-attention-constraints/
├── src/                    # Core library
│   ├── config.py          # Configuration
│   ├── model.py           # Model creation
│   ├── data.py            # Data loading
│   ├── heads.py           # Head taxonomy
│   ├── analytical.py      # Analytical patterns
│   ├── codebook.py        # VQ codebooks
│   ├── lowrank.py         # Low-rank projectors
│   ├── fused_mlp.py       # Fused MLP (exploratory)
│   ├── hooks.py           # Hook registration
│   └── training.py        # Training loop
├── configs/               # YAML configs for all experiments
├── scripts/               # Data prep, verification, plotting
├── results/               # Reference results (JSON)
├── figures/               # Plots
├── docs/                  # Detailed documentation
│   ├── transformer_anatomy.md   # Full head map (all 144 heads)
│   ├── experiment_summary.md    # Experiment index
│   └── reproduction_guide.md    # Step-by-step guide
└── train.py              # Main entry point
```