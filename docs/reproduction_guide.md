# Reproduction Guide

This guide provides step-by-step instructions to reproduce all paper results.

## Environment Setup

```bash
# Create conda environment
conda create -n sac python=3.10
conda activate sac

# Install dependencies
cd structural-attention-constraints
pip install -r requirements.txt
```

## Data Preparation

```bash
# Download and process WikiText-2 (required)
python scripts/prepare_data.py

# Optional: Download OpenWebText (for cross-dataset validation)
python scripts/prepare_data.py --dataset openwebtext
```

This will create:
- `data/wikitext2_processed.npz` (train and validation tokens)
- `data/openwebtext_tokens.npz` (optional)

## Quick Smoke Test

Verify installation with a short training run:

```bash
python train.py --config configs/baseline/vanilla.yaml --seed 42 \
    --output results/smoke_test.json
```

This should complete in ~2 minutes and produce a validation loss around 9-10 (undertrained).

## Main Results (Table 1)

### Single Seed

```bash
# A: Vanilla baseline
python train.py --config configs/baseline/vanilla.yaml \
    --seed 42 --output results/vanilla_s42.json

# B: 75% constrained heads
python train.py --config configs/main_results/constrained_75pct.yaml \
    --seed 42 --output results/constrained_75pct_s42.json

# C: Full pipeline (75% heads + Fused MLP)
python train.py --config configs/main_results/constrained_fused.yaml \
    --seed 42 --output results/constrained_fused_s42.json
```

Expected results (approximate, single seed):
- A: 5.45 validation loss
- B: 5.16-5.17 validation loss (-5.3%)
- C: 5.18-5.19 validation loss (-4.9%)

### Multi-Seed (Statistical Validation)

For robust results with confidence intervals:

```bash
# Run with 5 seeds (recommended minimum)
python train.py --config configs/baseline/vanilla.yaml \
    --seeds 42,137,256,1337,2024 --output results/vanilla_5seed.json

python train.py --config configs/main_results/constrained_75pct.yaml \
    --seeds 42,137,256,1337,2024 --output results/constrained_75pct_5seed.json

python train.py --config configs/main_results/constrained_fused.yaml \
    --seeds 42,137,256,1337,2024 --output results/constrained_fused_5seed.json
```

Runtime: ~1.5 hours per configuration (5 seeds x ~18 minutes)

## Ablation Studies

### Tier Ablation (Figure 3)

Test contribution of each constraint tier:

```bash
# T1: Analytical only (27 heads)
python train.py --config configs/ablations/tier_analytical.yaml \
    --seeds 42,137,256 --output results/tier_analytical.json

# T1+T2: Analytical + VQ (45 heads)
python train.py --config configs/ablations/tier_analytical_vq.yaml \
    --seeds 42,137,256 --output results/tier_analytical_vq.json

# All: 75% (main result)
python train.py --config configs/main_results/constrained_75pct.yaml \
    --seeds 42,137,256 --output results/tier_all.json
```

Expected trend: Analytical provides most benefit, VQ/LR provide additional gains

### Regularization Baseline (Table 4)

Test whether constraints are just regularization:

```bash
# Vanilla (WD=0.1 by default)
python train.py --config configs/baseline/vanilla.yaml \
    --seeds 42,137,256 --output results/vanilla_3seed.json

# Dropout 0.1
python train.py --config configs/ablations/reg_dropout.yaml \
    --seeds 42,137,256 --output results/reg_dropout.json

# Heavy weight decay (0.3)
python train.py --config configs/ablations/reg_heavy_wd.yaml \
    --seeds 42,137,256 --output results/reg_heavy_wd.json

# Dropout + heavy WD
python train.py --config configs/ablations/reg_dropout_wd.yaml \
    --seeds 42,137,256 --output results/reg_dropout_wd.json

# 75% constrained (for comparison)
python train.py --config configs/main_results/constrained_75pct.yaml \
    --seeds 42,137,256 --output results/constrained_3seed.json
```

Expected: Constraints beat best regularizer by ~4.89%.

### Iso-Parameter Control (Table 5)

Test whether benefit comes from correct patterns vs parameter reduction:

```bash
# Random fixed patterns (same 27 heads frozen, but random patterns)
python train.py --config configs/ablations/iso_random.yaml \
    --seeds 42,137,256 --output results/iso_random.json

# Uniform fixed patterns (all 27 heads get uniform attention)
python train.py --config configs/ablations/iso_uniform.yaml \
    --seeds 42,137,256 --output results/iso_uniform.json
```

Expected: Random/uniform ~ vanilla. Only correct analytical patterns help.

### Context Length Scaling (Table 7)

Test effect across context lengths:

```bash
# n_ctx=256
python train.py --config configs/scaling/vanilla_ctx256.yaml \
    --seeds 42,137,256 --output results/vanilla_ctx256.json
python train.py --config configs/scaling/ctx256.yaml \
    --seeds 42,137,256 --output results/constrained_ctx256.json

# n_ctx=1024 (may need 1 batch + 8 accum on 16GB GPU)
python train.py --config configs/scaling/vanilla_ctx1024.yaml \
    --seeds 42,137,256 --output results/vanilla_ctx1024.json
python train.py --config configs/scaling/ctx1024.yaml \
    --seeds 42,137,256 --output results/constrained_ctx1024.json
```

Expected: Benefit increases with context length (-3.45% → -4.96% → -6.90%).

### Downstream Evaluation

```bash
# Train and save checkpoints
python train.py --config configs/baseline/vanilla.yaml \
    --seeds 42,137,256 --save-dir checkpoints/vanilla/
python train.py --config configs/main_results/constrained_75pct.yaml \
    --seeds 42,137,256 --save-dir checkpoints/constrained/

# Evaluate each checkpoint
python scripts/evaluate_downstream.py \
    --checkpoint checkpoints/constrained/A_V_LR_s42.pt \
    --config configs/main_results/constrained_75pct.yaml \
    --output results/downstream_constrained_s42.json

# Or train + evaluate in one step
python scripts/evaluate_downstream.py \
    --config configs/baseline/vanilla.yaml \
    --seed 42 --train-first
```

### Generating Figures

```bash
# All figures (PNG)
python scripts/plot_figures.py

# PDF for paper
python scripts/plot_figures.py --format pdf --output-dir paper/

# Single figure
python scripts/plot_figures.py --figure 3
```

## Hardware Notes

### Minimum Requirements
- GPU: RTX 3090 / 4080 / 4090 (16GB VRAM)
- RAM: 32GB
- Storage: 10GB for data + checkpoints

### Performance
- Single run (5000 steps): ~18-20 minutes on RTX 4080
- GPU memory: ~12GB peak with n_ctx=512, batch_size=2
- Multi-seed (5 runs): ~1.5 hours per configuration

### Memory Optimization

If you encounter OOM errors:

1. Reduce batch size (edit config YAML):
```yaml
training:
  batch_size: 1      # was 2
  grad_accum: 8      # was 4 (keep effective batch = 8)
```

2. Reduce context length:
```yaml
model:
  n_ctx: 256         # was 512
```

## Troubleshooting

### Import Errors

```bash
# Verify environment
python -c "import torch; print(torch.__version__)"
python -c "import transformer_lens; print('OK')"
```

### Data Not Found

```bash
# Re-run data preparation
python scripts/prepare_data.py --dataset wikitext2
```

### CUDA Out of Memory

Reduce batch_size to 1 and increase grad_accum to 8 in config file.

### Results Don't Match Paper

- Check seed: Results are reproducible but seed-dependent
- Check n_ctx: Should be 512 for main results
- Check effective batch size: Should be 8 (batch_size x grad_accum)
- Verify data: Run `md5sum data/wikitext2_processed.npz`

## Expected Runtime Summary

| Task | Runtime (RTX 4080) | Output |
|------|-------------------|---------|
| Smoke test | 2 min | Verify setup |
| Single config, 1 seed | 18 min | Quick result |
| Single config, 5 seeds | 1.5 hours | Statistical |
| Table 1 (3 configs x 5 seeds) | 4.5 hours | Main results |
| All ablations | 8 hours | Full reproduction |

## Verifying Correctness

After running experiments, check:

1. Validation loss is finite (not NaN)
2. Loss decreases over training (check history)
3. Final loss is in expected range (5-6 for main results)
4. GPU memory usage < 14GB (should fit on 16GB cards)
5. Results are consistent across seeds (std < 0.1)

### GPT-2 Medium

The head taxonomy for GPT-2 Medium (345M) is different from Small.
Medium results reported in the paper used the same analysis pipeline
but applied to GPT-2 Medium's 384 heads (24 layers × 16 heads).
Reproducing Medium results requires:
1. A pretrained GPT-2 Medium model for head taxonomy analysis
2. Running the SVD/clustering pipeline to assign tiers
3. Training with the derived constraints

The Medium head taxonomy is not included in this repository because
it requires intermediate analysis not packaged here. See the paper's
Appendix B for tier distributions.
