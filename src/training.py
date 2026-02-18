"""Training loop and evaluation."""

import torch
import torch.nn.functional as F
import numpy as np
import math
import time


def get_lr_schedule(opt_step, lr, warmup_steps, max_steps):
    """Cosine learning rate schedule with warmup.
    
    Args:
        opt_step: Current optimizer step
        lr: Base learning rate
        warmup_steps: Number of warmup steps
        max_steps: Total optimizer steps
        
    Returns:
        Learning rate for this step
    """
    if opt_step < warmup_steps:
        return lr * opt_step / max(warmup_steps, 1)
    progress = (opt_step - warmup_steps) / (max_steps - warmup_steps)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, val_chunks, cfg, vq=None):
    """Evaluate model on validation set.
    
    Args:
        model: HookedTransformer model
        val_chunks: Validation data chunks
        cfg: ExperimentConfig
        vq: Optional VQCodebooks instance
        
    Returns:
        Average validation loss
    """
    model.eval()
    if vq:
        vq.eval()
        
    total = 0.0
    n = len(val_chunks)
    
    for i in range(n):
        tokens = torch.tensor(val_chunks[i:i + 1], dtype=torch.long,
                              device=cfg.device)
        logits = model(tokens)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.d_vocab),
                               tokens[:, 1:].reshape(-1))
        total += loss.item()
        
    model.train()
    if vq:
        vq.train()
        
    return total / n


def train_model(model, train_chunks, val_chunks, cfg, run_name,
                vq=None, multi_proj=None, fused_mlp=None):
    """Train model with specified constraints.
    
    Args:
        model: HookedTransformer model
        train_chunks: Training data chunks
        val_chunks: Validation data chunks
        cfg: ExperimentConfig
        run_name: Name for logging
        vq: Optional VQCodebooks
        multi_proj: Optional MultiTierProjectors
        fused_mlp: Optional FusedMLP
        
    Returns:
        final_val: Final validation loss
        elapsed: Training time in seconds
        history: Dict with training history
    """
    model.train()
    if vq:
        vq.train()

    # Build parameter groups
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad]}]
    
    if multi_proj is not None:
        param_groups.append({
            "params": multi_proj.parameters(),
            "weight_decay": 0.0,
        })
        
    if fused_mlp is not None:
        param_groups.append({
            "params": fused_mlp.parameters(),
        })

    optimizer = torch.optim.AdamW(
        param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )

    rng = np.random.default_rng(cfg.seed)
    running_loss, n_samples = 0.0, 0
    optimizer.zero_grad()
    t0 = time.time()

    # Initial validation
    val0 = evaluate(model, val_chunks, cfg, vq)
    print(f"    [{run_name}] step 0 | val_loss={val0:.4f}")

    best_val = val0
    history = {"val_loss": [], "val_steps": []}
    history["val_loss"].append(val0)
    history["val_steps"].append(0)

    for step in range(1, cfg.max_steps + 1):
        batch_idx = rng.integers(0, len(train_chunks), size=cfg.batch_size)
        tokens = torch.tensor(train_chunks[batch_idx], dtype=torch.long,
                              device=cfg.device)
        logits = model(tokens)
        ce_loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.d_vocab),
                                  tokens[:, 1:].reshape(-1))
        
        if vq is not None:
            commit_loss = vq.get_commit_loss()
            total_loss = ce_loss + cfg.vq_beta * commit_loss
        else:
            total_loss = ce_loss
            
        (total_loss / cfg.grad_accum).backward()
        running_loss += ce_loss.item()
        n_samples += 1

        if step % cfg.grad_accum == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 
                cfg.max_grad_norm
            )
            if multi_proj is not None:
                torch.nn.utils.clip_grad_norm_(
                    multi_proj.parameters(), cfg.max_grad_norm
                )
            if fused_mlp is not None:
                torch.nn.utils.clip_grad_norm_(
                    fused_mlp.parameters(), cfg.max_grad_norm
                )
                
            # Update learning rate
            opt_step = step // cfg.grad_accum
            lr = get_lr_schedule(opt_step, cfg.lr, cfg.warmup_steps,
                                cfg.max_steps // cfg.grad_accum)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
                
            optimizer.step()
            optimizer.zero_grad()
            
            # Reorthogonalize projectors
            if multi_proj is not None:
                multi_proj.reorthogonalize()

        if step % cfg.log_every == 0:
            avg_loss = running_loss / max(n_samples, 1)
            elapsed = time.time() - t0
            opt_step = step // cfg.grad_accum
            lr = get_lr_schedule(opt_step, cfg.lr, cfg.warmup_steps,
                                cfg.max_steps // cfg.grad_accum)
            print(f"    [{run_name}] step {step}/{cfg.max_steps} | "
                  f"loss={avg_loss:.4f} | lr={lr:.2e} | {elapsed:.0f}s")
            running_loss, n_samples = 0.0, 0

        if step % cfg.eval_every == 0:
            val = evaluate(model, val_chunks, cfg, vq)
            elapsed = time.time() - t0
            print(f"    [{run_name}] step {step} | VAL_LOSS={val:.4f} | {elapsed:.0f}s")
            history["val_loss"].append(val)
            history["val_steps"].append(step)
            if val < best_val:
                best_val = val

    # Final validation
    final_val = evaluate(model, val_chunks, cfg, vq)
    elapsed = time.time() - t0
    print(f"    [{run_name}] DONE: val_loss={final_val:.4f} in {elapsed:.0f}s")

    if cfg.device == "cuda":
        mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"    [{run_name}] GPU peak: {mem:.1f} GB")

    return final_val, elapsed, history
