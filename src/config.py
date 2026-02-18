"""Configuration dataclass for experiments."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentConfig:
    """Configuration for attention constraint experiments."""
    
    # Model architecture
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768
    d_head: int = 64
    d_mlp: int = 3072
    d_vocab: int = 50257
    n_ctx: int = 512
    
    # Training
    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 6e-4
    weight_decay: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 5000
    max_grad_norm: float = 1.0
    
    # Evaluation
    eval_every: int = 200
    log_every: int = 200
    eval_full: bool = True
    
    # Constraints
    use_analytical: bool = False
    use_vq: bool = False
    use_lowrank: bool = False
    use_fused_mlp: bool = False
    
    # VQ parameters
    vq_n_codes: int = 64
    vq_ema_decay: float = 0.99
    vq_beta: float = 0.25
    
    # Low-rank parameters
    tier1_rank: int = 4
    tier2_rank: int = 8
    tier3_rank: int = 16
    
    # Fused MLP parameters
    fused_mlp_d_mlp: int = 2048
    
    # Regularization baselines
    attn_dropout: float = 0.0
    
    # Iso-parameter controls
    use_random_patterns: bool = False
    use_uniform_patterns: bool = False
    
    # Checkpointing
    save_dir: Optional[str] = None
    
    # Data
    dataset: str = "wikitext2"
    
    # System
    device: str = "cuda"
    seed: int = 42
    
    @property
    def effective_batch_size(self):
        return self.batch_size * self.grad_accum
