"""Data loading utilities."""

import numpy as np
import os
import sys


def load_data(cfg):
    """Load and chunk training/validation data.
    
    Args:
        cfg: ExperimentConfig instance
        
    Returns:
        train_chunks: numpy array of shape (n_train, n_ctx)
        val_chunks: numpy array of shape (n_val, n_ctx)
    """
    def chunk(t, s):
        n = len(t) // s
        return t[:n * s].reshape(n, s)

    if cfg.dataset == "openwebtext":
        npz_path = 'data/openwebtext_tokens.npz'
        if not os.path.exists(npz_path):
            print(f"Error: {npz_path} not found.")
            print("Run: python scripts/prepare_data.py --dataset openwebtext")
            sys.exit(1)
            
        data = np.load(npz_path)
        all_tok = data['tokens']
        split = int(len(all_tok) * 0.9)
        train_tok = all_tok[:split]
        val_tok = all_tok[split:]
        return chunk(train_tok, cfg.n_ctx), chunk(val_tok, cfg.n_ctx)
        
    else:
        npz_path = 'data/wikitext2_processed.npz'
        if not os.path.exists(npz_path):
            print(f"Error: {npz_path} not found.")
            print("Run: python scripts/prepare_data.py")
            sys.exit(1)
            
        data = np.load(npz_path)
        train_tok = data['train']
        val_tok = data['val']
        
        return chunk(train_tok, cfg.n_ctx), chunk(val_tok, cfg.n_ctx)
