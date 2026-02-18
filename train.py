"""Main training script for structural attention constraints.

Usage:
    python train.py --config configs/baseline/vanilla.yaml
    python train.py --config configs/main_results/constrained_75pct.yaml --seed 137
    python train.py --config configs/main_results/constrained_fused.yaml --seeds 42,137,256
"""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import json
import sys

from src.config import ExperimentConfig
from src.model import create_model
from src.data import load_data
from src.heads import ANALYTICAL_HEADS, VQ_HEADS, LOWRANK_TIER1, LOWRANK_TIER2, LOWRANK_TIER3
from src.analytical import compute_analytical_patterns
from src.codebook import VQCodebooks
from src.lowrank import MultiTierProjectors
from src.fused_mlp import FusedMLP
from src.hooks import (register_analytical_hooks, register_codebook_hooks,
                       register_lowrank_hooks, freeze_mlp_layers,
                       register_fused_mlp_hooks, register_dropout_hooks,
                       register_random_pattern_hooks,
                       register_uniform_pattern_hooks)
from src.training import train_model


def load_config(config_path):
    """Load YAML config and convert to ExperimentConfig."""
    with open(config_path) as f:
        yaml_cfg = yaml.safe_load(f)
    
    # Flatten nested config
    cfg_dict = {}
    for section, values in yaml_cfg.items():
        if isinstance(values, dict):
            cfg_dict.update(values)
        else:
            cfg_dict[section] = values
    
    return ExperimentConfig(**cfg_dict)


def setup_constraints(model, cfg):
    """Setup attention constraints based on config.
    
    Returns:
        vq: VQCodebooks or None
        multi_proj: MultiTierProjectors or None
        fused_mlp: FusedMLP or None
        n_constrained: Total constrained heads
    """
    vq = None
    multi_proj = None
    fused_mlp = None
    n_constrained = 0
    
    # Analytical patterns (or iso-parameter controls)
    if cfg.use_random_patterns:
        n_r = register_random_pattern_hooks(
            model, ANALYTICAL_HEADS, cfg.n_ctx, cfg.device
        )
        n_constrained += n_r
        print(f"  Random patterns (iso-param control): {n_r} heads")
    elif cfg.use_uniform_patterns:
        n_u = register_uniform_pattern_hooks(
            model, ANALYTICAL_HEADS, cfg.n_ctx, cfg.device
        )
        n_constrained += n_u
        print(f"  Uniform patterns (iso-param control): {n_u} heads")
    elif cfg.use_analytical:
        prev_pat, pos_pat, uni_pat = compute_analytical_patterns(
            cfg.n_ctx, cfg.device
        )
        n_a = register_analytical_hooks(model, ANALYTICAL_HEADS, 
                                        prev_pat, pos_pat, uni_pat)
        n_constrained += n_a
        print(f"  Analytical: {n_a} heads")
    
    # VQ codebooks
    if cfg.use_vq:
        vq = VQCodebooks(VQ_HEADS, n_codes=cfg.vq_n_codes,
                        code_dim=cfg.d_head, ema_decay=cfg.vq_ema_decay,
                        device=cfg.device)
        n_v = register_codebook_hooks(model, VQ_HEADS, vq, cfg.d_head)
        n_constrained += n_v
        print(f"  VQ codebook: {n_v} heads")
    
    # Low-rank projectors
    if cfg.use_lowrank:
        multi_proj = MultiTierProjectors(
            LOWRANK_TIER1, LOWRANK_TIER2, LOWRANK_TIER3,
            cfg.tier1_rank, cfg.tier2_rank, cfg.tier3_rank,
            cfg.d_head, cfg.device
        )
        all_lr_heads = set(LOWRANK_TIER1 + LOWRANK_TIER2 + LOWRANK_TIER3)
        n_lr = register_lowrank_hooks(model, multi_proj, all_lr_heads)
        n_constrained += n_lr
        print(f"  Low-rank: {n_lr} heads (T1={len(LOWRANK_TIER1)}, "
              f"T2={len(LOWRANK_TIER2)}, T3={len(LOWRANK_TIER3)})")
    
    # Fused MLP
    if cfg.use_fused_mlp:
        freeze_mlp_layers(model, cfg.n_layers)
        fused_mlp = FusedMLP(cfg.n_layers, cfg.d_model, 
                            cfg.fused_mlp_d_mlp, cfg.device)
        fused_mlp = fused_mlp.to(cfg.device)
        register_fused_mlp_hooks(model, fused_mlp, cfg.n_layers)
        print(f"  Fused MLP: d_mlp={cfg.fused_mlp_d_mlp}")
    
    total_heads = cfg.n_layers * cfg.n_heads
    pct = 100.0 * n_constrained / total_heads
    print(f"  Total constrained: {n_constrained}/{total_heads} ({pct:.1f}%)")
    
    # Attention dropout (for regularization baseline experiments)
    if cfg.attn_dropout > 0:
        register_dropout_hooks(model, cfg.attn_dropout, cfg.n_layers)
        print(f"  Attention dropout: {cfg.attn_dropout}")
    
    return vq, multi_proj, fused_mlp, n_constrained


def run_single_seed(cfg, seed, train_chunks, val_chunks):
    """Train model with one seed."""
    print(f"\nSeed {seed}")
    print("=" * 60)
    
    # Update seed in config
    cfg.seed = seed
    
    # Create model
    print("Creating model...")
    model = create_model(cfg)
    
    # Setup constraints
    print("Setting up constraints...")
    vq, multi_proj, fused_mlp, n_constrained = setup_constraints(model, cfg)
    
    # Generate run name
    parts = []
    if cfg.use_analytical:
        parts.append("A")
    if cfg.use_vq:
        parts.append("V")
    if cfg.use_lowrank:
        parts.append("LR")
    if cfg.use_fused_mlp:
        parts.append("FM")
    
    if parts:
        run_name = f"{'_'.join(parts)}_s{seed}"
    else:
        run_name = f"vanilla_s{seed}"
    
    # Train
    print(f"\nTraining {run_name}...")
    final_val, elapsed, history = train_model(
        model, train_chunks, val_chunks, cfg, run_name,
        vq=vq, multi_proj=multi_proj, fused_mlp=fused_mlp
    )
    
    # Save checkpoint
    if cfg.save_dir:
        ckpt_dir = Path(cfg.save_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{run_name}.pt"
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'seed': seed,
            'val_loss': final_val,
            'n_constrained': n_constrained,
        }
        if multi_proj is not None:
            checkpoint['multi_proj_state_dict'] = multi_proj.state_dict()
        if fused_mlp is not None:
            checkpoint['fused_mlp_state_dict'] = fused_mlp.state_dict()
        if vq is not None:
            checkpoint['vq_codebooks'] = {
                f"{l}_{h}": cb.cpu()
                for (l, h), cb in vq.codebooks.items()
            }
        torch.save(checkpoint, ckpt_path)
        print(f"    Checkpoint saved to {ckpt_path}")
    
    # Cleanup
    del model
    if vq:
        del vq
    if multi_proj:
        del multi_proj
    if fused_mlp:
        del fused_mlp
    torch.cuda.empty_cache()
    
    return {
        "seed": seed,
        "val_loss": final_val,
        "elapsed": elapsed,
        "history": history,
        "n_constrained": n_constrained,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Train transformer with structural constraints'
    )
    parser.add_argument('--config', required=True,
                        help='Path to YAML config file')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (overrides config)')
    parser.add_argument('--seeds', type=str, default=None,
                        help='Comma-separated seeds for multi-seed run')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file for results')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Directory to save model checkpoints')
    
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Override save_dir from command line
    if args.save_dir:
        cfg.save_dir = args.save_dir
    
    # Determine seeds
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(',')]
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [cfg.seed]
    
    print("Configuration")
    print("=" * 60)
    print(f"Config file: {args.config}")
    print(f"Dataset: {cfg.dataset}")
    print(f"Context length: {cfg.n_ctx}")
    print(f"Effective batch size: {cfg.effective_batch_size}")
    print(f"Max steps: {cfg.max_steps}")
    print(f"Seeds: {seeds}")
    
    # Load data
    print("\nLoading data...")
    train_chunks, val_chunks = load_data(cfg)
    print(f"  Train: {len(train_chunks):,} chunks")
    print(f"  Val:   {len(val_chunks):,} chunks")
    
    # Run all seeds
    results = []
    for seed in seeds:
        result = run_single_seed(cfg, seed, train_chunks, val_chunks)
        results.append(result)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    val_losses = [r["val_loss"] for r in results]
    mean_val = np.mean(val_losses)
    std_val = np.std(val_losses, ddof=1) if len(val_losses) > 1 else 0.0
    
    for r in results:
        print(f"  Seed {r['seed']}: val_loss={r['val_loss']:.4f} "
              f"({r['elapsed']:.0f}s)")
    
    if len(results) > 1:
        print(f"\n  Mean: {mean_val:.4f} +/- {std_val:.4f}")
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump({
                "config": args.config,
                "seeds": seeds,
                "results": results,
                "summary": {
                    "mean_val_loss": float(mean_val),
                    "std_val_loss": float(std_val),
                    "n_seeds": len(seeds),
                }
            }, f, indent=2)
        
        print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
