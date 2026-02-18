"""Model creation utilities."""

from transformer_lens import HookedTransformer, HookedTransformerConfig
import torch
import numpy as np


def create_model(cfg):
    """Create GPT-2 small model from scratch.
    
    Args:
        cfg: ExperimentConfig instance
        
    Returns:
        HookedTransformer model
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    
    model_cfg = HookedTransformerConfig(
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_head=cfg.d_head,
        d_mlp=cfg.d_mlp,
        d_vocab=cfg.d_vocab,
        n_ctx=cfg.n_ctx,
        act_fn="gelu_new",
        normalization_type="LN",
        tokenizer_name="gpt2",
        init_weights=True,
        seed=cfg.seed,
    )
    
    model = HookedTransformer(model_cfg)
    return model.to(cfg.device)
