"""Hook registration for attention constraints."""

from collections import defaultdict
import torch


def register_analytical_hooks(model, analytical_heads, prev_pat, pos_pat, uni_pat):
    """Register hooks for analytical attention patterns.
    
    Args:
        model: HookedTransformer model
        analytical_heads: List of (layer, head, pattern_type) tuples
        prev_pat: Previous token pattern
        pos_pat: Positional pattern
        uni_pat: Uniform pattern
        
    Returns:
        Number of heads constrained
    """
    # Map each head type to a static positional pattern.
    # Induction/duplicate heads are content-dependent in their ideal form,
    # but static approximations work when training from scratch (the model
    # routes content-dependent functions to other heads). See exp36i for
    # the formula selection (variant D outperformed exact pretrained copies).
    pattern_map = {}
    for (l, h, htype) in analytical_heads:
        if htype == "prev_token":
            pattern_map[(l, h)] = prev_pat
        elif htype in ("positional", "duplicate"):
            # Duplicate-token heads: positional decay approximation
            pattern_map[(l, h)] = pos_pat
        elif htype == "induction":
            # Induction heads: uniform causal approximation
            pattern_map[(l, h)] = uni_pat

    by_layer = defaultdict(list)
    for (l, h) in pattern_map:
        by_layer[l].append(h)

    for layer, heads in by_layer.items():
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        
        def make_hook(ly, hs):
            def fn(pattern, hook):
                out = pattern.clone()
                T = pattern.shape[-1]
                for h in hs:
                    out[:, h, :T, :T] = pattern_map[(ly, h)][:T, :T]
                return out
            return fn
            
        model.add_hook(hook_name, make_hook(layer, heads), is_permanent=True)
        
    return len(analytical_heads)


def register_codebook_hooks(model, vq_heads, vq, d_head=64):
    """Register hooks for VQ codebook quantization.
    
    Args:
        model: HookedTransformer model
        vq_heads: List of (layer, head) tuples
        vq: VQCodebooks instance
        d_head: Head dimension
        
    Returns:
        Number of heads constrained
    """
    by_layer = defaultdict(list)
    for (l, h) in vq_heads:
        by_layer[l].append(h)
        
    for layer, heads in by_layer.items():
        hook_name = f"blocks.{layer}.attn.hook_k"
        
        def make_hook(ly, hs):
            def fn(keys, hook):
                B, T = keys.shape[0], keys.shape[1]
                out = keys.clone()
                k_batch = keys[:, :, hs, :]
                k_flat = k_batch.reshape(len(hs), B * T, d_head)
                for i, h in enumerate(hs):
                    k_q = vq.quantize(k_flat[i], ly, h)
                    out[:, :, h, :] = k_q.reshape(B, T, d_head)
                return out
            return fn
            
        model.add_hook(hook_name, make_hook(layer, heads), is_permanent=True)
        
    return len(vq_heads)


def register_lowrank_hooks(model, multi_proj, all_heads):
    """Register hooks for low-rank projections.
    
    Args:
        model: HookedTransformer model
        multi_proj: MultiTierProjectors instance
        all_heads: Set of all (layer, head) tuples with low-rank constraints
        
    Returns:
        Number of heads constrained
    """
    layers_with_lr = set()
    for (l, h) in all_heads:
        layers_with_lr.add(l)

    for layer in layers_with_lr:
        # Q hook
        hook_name_q = f"blocks.{layer}.attn.hook_q"
        
        def make_hook_q(ly, proj):
            def fn(queries, hook):
                return proj.project_batched(queries, ly)
            return fn
            
        model.add_hook(hook_name_q, make_hook_q(layer, multi_proj),
                       is_permanent=True)

        # K hook
        hook_name_k = f"blocks.{layer}.attn.hook_k"
        
        def make_hook_k(ly, proj):
            def fn(keys, hook):
                return proj.project_batched(keys, ly)
            return fn
            
        model.add_hook(hook_name_k, make_hook_k(layer, multi_proj),
                       is_permanent=True)
                       
    return len(all_heads)


def register_fused_mlp_hooks(model, fused_mlp, n_layers):
    """Register hooks for fused MLP architecture.
    
    Args:
        model: HookedTransformer model
        fused_mlp: FusedMLP instance
        n_layers: Number of layers
    """
    captured = {}
    
    for layer in range(n_layers):
        # Capture pre-attention residual
        def make_resid_hook(l):
            def fn(resid, hook):
                captured[f"resid_{l}"] = resid.detach().clone()
                return resid
            return fn
            
        model.add_hook(f"blocks.{layer}.hook_resid_pre",
                       make_resid_hook(layer), is_permanent=True)

        # Capture attention output
        def make_z_hook(l):
            def fn(z, hook):
                captured[f"z_{l}"] = z.reshape(z.shape[0], z.shape[1], -1)
                return z
            return fn
            
        model.add_hook(f"blocks.{layer}.attn.hook_z",
                       make_z_hook(layer), is_permanent=True)

        # Replace MLP output
        def make_mlp_hook(l):
            def fn(mlp_out, hook):
                x_pre = captured.get(f"resid_{l}")
                z_flat = captured.get(f"z_{l}")
                if x_pre is not None and z_flat is not None:
                    return fused_mlp.forward(l, x_pre, z_flat)
                return mlp_out
            return fn
            
        model.add_hook(f"blocks.{layer}.hook_mlp_out",
                       make_mlp_hook(layer), is_permanent=True)


def register_dropout_hooks(model, dropout_rate, n_layers):
    """Register attention dropout hooks.
    
    Applies dropout to attention patterns during training.
    Used for regularization baseline experiments.
    
    Args:
        model: HookedTransformer model
        dropout_rate: Dropout probability (e.g., 0.1)
        n_layers: Number of layers
        
    Returns:
        Number of hooks registered
    """
    import torch.nn.functional as F
    
    for layer in range(n_layers):
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        
        def make_hook(rate):
            def fn(pattern, hook):
                if model.training:
                    return F.dropout(pattern, p=rate, training=True)
                return pattern
            return fn
            
        model.add_hook(hook_name, make_hook(dropout_rate), is_permanent=True)
        
    return n_layers


def register_random_pattern_hooks(model, analytical_heads, n_ctx, device="cuda"):
    """Register hooks with random fixed attention patterns.
    
    Used as iso-parameter control: same number of heads frozen
    to fixed patterns, but patterns are random instead of analytical.
    
    Args:
        model: HookedTransformer model
        analytical_heads: List of (layer, head, pattern_type) tuples
            (pattern_type is ignored; random patterns are used)
        n_ctx: Context length
        device: Device for tensors
        
    Returns:
        Number of heads constrained
    """
    # Generate random causal attention patterns
    pattern_map = {}
    for (l, h, _) in analytical_heads:
        pat = torch.rand(n_ctx, n_ctx, device=device)
        # Apply causal mask
        causal_mask = torch.tril(torch.ones(n_ctx, n_ctx, device=device))
        pat = pat * causal_mask
        # Normalize rows
        row_sums = pat.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        pat = pat / row_sums
        pattern_map[(l, h)] = pat

    by_layer = defaultdict(list)
    for (l, h) in pattern_map:
        by_layer[l].append(h)

    for layer, heads in by_layer.items():
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        
        def make_hook(ly, hs):
            def fn(pattern, hook):
                out = pattern.clone()
                T = pattern.shape[-1]
                for h in hs:
                    out[:, h, :T, :T] = pattern_map[(ly, h)][:T, :T]
                return out
            return fn
            
        model.add_hook(hook_name, make_hook(layer, heads), is_permanent=True)
        
    return len(analytical_heads)


def register_uniform_pattern_hooks(model, analytical_heads, n_ctx, device="cuda"):
    """Register hooks with uniform attention patterns.
    
    Each constrained head attends uniformly over all previous tokens.
    Used as iso-parameter control.
    
    Args:
        model: HookedTransformer model
        analytical_heads: List of (layer, head, pattern_type) tuples
        n_ctx: Context length
        device: Device for tensors
        
    Returns:
        Number of heads constrained
    """
    uni_pat = torch.zeros(n_ctx, n_ctx, device=device)
    for i in range(n_ctx):
        uni_pat[i, :i + 1] = 1.0 / (i + 1)

    by_layer = defaultdict(list)
    for (l, h, _) in analytical_heads:
        by_layer[l].append(h)

    for layer, heads in by_layer.items():
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        
        def make_hook(ly, hs):
            def fn(pattern, hook):
                out = pattern.clone()
                T = pattern.shape[-1]
                for h in hs:
                    out[:, h, :T, :T] = uni_pat[:T, :T]
                return out
            return fn
            
        model.add_hook(hook_name, make_hook(layer, heads), is_permanent=True)
        
    return len(analytical_heads)


def freeze_mlp_layers(model, n_layers):
    """Freeze original MLP parameters when using fused MLP.
    
    Args:
        model: HookedTransformer model
        n_layers: Number of layers to freeze
    """
    for l in range(n_layers):
        for p in model.blocks[l].mlp.parameters():
            p.requires_grad = False
