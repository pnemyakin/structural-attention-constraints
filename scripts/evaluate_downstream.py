"""Evaluate trained models on downstream tasks.

Runs evaluation on:
1. WikiText-2 test set (NLL)
2. LAMBADA next-word prediction accuracy
3. Punctuation prediction accuracy
4. Content-word prediction accuracy

Usage:
    # Evaluate after training (provide checkpoint):
    python scripts/evaluate_downstream.py \
        --checkpoint checkpoints/A_V_LR_s42.pt \
        --config configs/main_results/constrained_75pct.yaml

    # Quick evaluation with fresh model (for testing):
    python scripts/evaluate_downstream.py \
        --config configs/baseline/vanilla.yaml \
        --seed 42 --train-first --max-steps 100
"""

import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
import numpy as np


def load_model_from_checkpoint(ckpt_path, cfg):
    """Load model and constraints from checkpoint."""
    from src.model import create_model
    from src.heads import ANALYTICAL_HEADS, VQ_HEADS, LOWRANK_TIER1, LOWRANK_TIER2, LOWRANK_TIER3
    from src.analytical import compute_analytical_patterns
    from src.codebook import VQCodebooks
    from src.lowrank import MultiTierProjectors
    from src.fused_mlp import FusedMLP
    from src.hooks import (register_analytical_hooks, register_codebook_hooks,
                           register_lowrank_hooks, freeze_mlp_layers,
                           register_fused_mlp_hooks)

    model = create_model(cfg)

    # Setup constraint hooks (same as train.py setup_constraints)
    vq = None
    multi_proj = None
    fused_mlp = None

    if cfg.use_analytical:
        prev_pat, pos_pat, uni_pat = compute_analytical_patterns(
            cfg.n_ctx, cfg.device)
        register_analytical_hooks(model, ANALYTICAL_HEADS,
                                  prev_pat, pos_pat, uni_pat)

    if cfg.use_vq:
        vq = VQCodebooks(VQ_HEADS, n_codes=cfg.vq_n_codes,
                         code_dim=cfg.d_head, ema_decay=cfg.vq_ema_decay,
                         device=cfg.device)

        register_codebook_hooks(model, VQ_HEADS, vq, cfg.d_head)

    if cfg.use_lowrank:
        multi_proj = MultiTierProjectors(
            LOWRANK_TIER1, LOWRANK_TIER2, LOWRANK_TIER3,
            cfg.tier1_rank, cfg.tier2_rank, cfg.tier3_rank,
            cfg.d_head, cfg.device)
        all_lr_heads = set(LOWRANK_TIER1 + LOWRANK_TIER2 + LOWRANK_TIER3)
        register_lowrank_hooks(model, multi_proj, all_lr_heads)

    if cfg.use_fused_mlp:
        freeze_mlp_layers(model, cfg.n_layers)
        fused_mlp = FusedMLP(cfg.n_layers, cfg.d_model,
                             cfg.fused_mlp_d_mlp, cfg.device)
        fused_mlp = fused_mlp.to(cfg.device)
        register_fused_mlp_hooks(model, fused_mlp, cfg.n_layers)

    # Load state dict
    checkpoint = torch.load(ckpt_path, map_location=cfg.device,
                            weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    if multi_proj is not None and 'multi_proj_state_dict' in checkpoint:
        multi_proj.load_state_dict(checkpoint['multi_proj_state_dict'])
    if fused_mlp is not None and 'fused_mlp_state_dict' in checkpoint:
        fused_mlp.load_state_dict(checkpoint['fused_mlp_state_dict'])
    if vq is not None and 'vq_codebooks' in checkpoint:
        for key, cb in checkpoint['vq_codebooks'].items():
            l, h = int(key.split('_')[0]), int(key.split('_')[1])
            vq.codebooks[(l, h)] = cb.to(cfg.device)

    print(f"Loaded checkpoint from {ckpt_path}")
    print(f"  Seed: {checkpoint.get('seed', 'unknown')}")
    print(f"  Val loss: {checkpoint.get('val_loss', 'unknown'):.4f}")

    return model, vq


@torch.no_grad()
def evaluate_test_nll(model, test_chunks, cfg):
    """Evaluate NLL on WikiText-2 test set."""
    model.eval()
    total_loss = 0.0

    for i in range(len(test_chunks)):
        tokens = torch.tensor(test_chunks[i:i + 1], dtype=torch.long,
                              device=cfg.device)
        logits = model(tokens)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.d_vocab),
                               tokens[:, 1:].reshape(-1))
        total_loss += loss.item()

    return total_loss / len(test_chunks)


@torch.no_grad()
def evaluate_lambada(model, cfg, max_examples=500):
    """Evaluate on LAMBADA next-word prediction."""
    try:
        from datasets import load_dataset
        from transformers import GPT2TokenizerFast
    except ImportError:
        print("  Skipping LAMBADA (datasets/transformers not available)")
        return None

    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    model.eval()

    try:
        dataset = load_dataset('lambada', split='test')
    except Exception as e:
        print(f"  Skipping LAMBADA (could not load dataset: {e})")
        return None

    correct = 0
    total = 0

    for i, item in enumerate(dataset):
        if i >= max_examples:
            break

        text = item['text']
        tokens = tokenizer.encode(text)

        if len(tokens) < 2 or len(tokens) > cfg.n_ctx:
            continue

        input_ids = torch.tensor([tokens], dtype=torch.long, device=cfg.device)
        logits = model(input_ids)

        # Check if last token is predicted correctly
        pred = logits[0, -2].argmax().item()
        target = tokens[-1]

        if pred == target:
            correct += 1
        total += 1

    accuracy = correct / max(total, 1)
    return accuracy


@torch.no_grad()
def evaluate_token_type_accuracy(model, val_chunks, cfg):
    """Evaluate accuracy on punctuation vs content-word tokens."""
    try:
        from transformers import GPT2TokenizerFast
    except ImportError:
        return None, None

    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    model.eval()

    # Build punctuation token set
    punct_chars = set('.,;:!?()[]{}"\'-/\\@#$%^&*_+=<>~`')
    punct_tokens = set()
    content_tokens = set()

    for token_id in range(cfg.d_vocab):
        try:
            decoded = tokenizer.decode([token_id]).strip()
            if decoded and all(c in punct_chars or c.isspace() for c in decoded):
                punct_tokens.add(token_id)
            elif decoded and any(c.isalpha() for c in decoded) and len(decoded) > 2:
                content_tokens.add(token_id)
        except Exception:
            continue

    punct_correct, punct_total = 0, 0
    content_correct, content_total = 0, 0

    n_eval = min(200, len(val_chunks))
    for i in range(n_eval):
        tokens = torch.tensor(val_chunks[i:i + 1], dtype=torch.long,
                              device=cfg.device)
        logits = model(tokens)
        preds = logits[0, :-1].argmax(dim=-1)
        targets = tokens[0, 1:]

        for j in range(len(targets)):
            target_id = targets[j].item()
            pred_correct = (preds[j].item() == target_id)

            if target_id in punct_tokens:
                punct_total += 1
                if pred_correct:
                    punct_correct += 1
            elif target_id in content_tokens:
                content_total += 1
                if pred_correct:
                    content_correct += 1

    punct_acc = punct_correct / max(punct_total, 1)
    content_acc = content_correct / max(content_total, 1)
    return punct_acc, content_acc


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate trained models on downstream tasks'
    )
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (.pt file)')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML config file')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--train-first', action='store_true',
                        help='Train model before evaluation (if no checkpoint)')
    parser.add_argument('--max-steps', type=int, default=None,
                        help='Override max_steps (for quick testing)')
    parser.add_argument('--lambada-examples', type=int, default=500,
                        help='Max LAMBADA examples to evaluate')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file for results')

    args = parser.parse_args()

    # Add project root to path
    import yaml
    from src.config import ExperimentConfig
    from src.data import load_data

    # Load config
    with open(args.config) as f:
        yaml_cfg = yaml.safe_load(f)
    cfg_dict = {}
    for section, values in yaml_cfg.items():
        if isinstance(values, dict):
            cfg_dict.update(values)
        else:
            cfg_dict[section] = values
    cfg = ExperimentConfig(**cfg_dict)
    cfg.seed = args.seed

    if args.max_steps:
        cfg.max_steps = args.max_steps

    # Load data
    print("Loading data...")
    train_chunks, val_chunks = load_data(cfg)

    # Load or train model
    if args.checkpoint:
        model, vq = load_model_from_checkpoint(args.checkpoint, cfg)
    elif args.train_first:
        print("\nTraining model first...")
        # Import training components

        # Use train.py's setup
        from src.model import create_model
        from train import setup_constraints

        model = create_model(cfg)
        vq, multi_proj, fused_mlp, n = setup_constraints(model, cfg)

        from src.training import train_model
        final_val, elapsed, history = train_model(
            model, train_chunks, val_chunks, cfg,
            f"eval_s{args.seed}", vq=vq, multi_proj=multi_proj,
            fused_mlp=fused_mlp)
        print(f"Training done: val_loss={final_val:.4f} in {elapsed:.0f}s")
    else:
        print("Error: Provide --checkpoint or use --train-first")
        sys.exit(1)

    model.eval()

    # Run evaluations
    print("\n" + "=" * 60)
    print("DOWNSTREAM EVALUATION")
    print("=" * 60)

    results = {'config': args.config, 'seed': args.seed}

    # 1. Test set NLL
    print("\n1. WikiText-2 Test NLL...")
    # Load test set
    data = np.load('data/wikitext2_processed.npz')
    if 'test' in data:
        test_tok = data['test']
        n = len(test_tok) // cfg.n_ctx
        test_chunks = test_tok[:n * cfg.n_ctx].reshape(n, cfg.n_ctx)
        test_nll = evaluate_test_nll(model, test_chunks, cfg)
    else:
        # If no test split, use validation
        test_nll = evaluate_test_nll(model, val_chunks, cfg)
    print(f"   Test NLL: {test_nll:.4f}")
    results['test_nll'] = test_nll

    # 2. LAMBADA
    print("\n2. LAMBADA next-word prediction...")
    lambada_acc = evaluate_lambada(model, cfg,
                                   max_examples=args.lambada_examples)
    if lambada_acc is not None:
        print(f"   LAMBADA accuracy: {lambada_acc:.1%}")
        results['lambada_accuracy'] = lambada_acc

    # 3. Token-type accuracy
    print("\n3. Token-type accuracy (punctuation vs content)...")
    punct_acc, content_acc = evaluate_token_type_accuracy(
        model, val_chunks, cfg)
    if punct_acc is not None:
        print(f"   Punctuation accuracy: {punct_acc:.1%}")
        print(f"   Content word accuracy: {content_acc:.1%}")
        results['punctuation_accuracy'] = punct_acc
        results['content_word_accuracy'] = content_acc

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # Save
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
