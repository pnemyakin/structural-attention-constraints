"""Head lists for structural constraints.

Based on QK rank analysis of pretrained GPT-2 small
(see docs/transformer_anatomy.md for the full taxonomy pipeline).
Head classifications are derived from the pretrained model and applied
as constraints when training from scratch.

NOTE ON TIER NUMBERING CONVENTIONS
===================================
Three different numbering contexts coexist in this project.
All are internally consistent; none need "fixing."

1. PAPER (main.tex, RESULTS.md):
   Global T0–T5 across all constraint types.
   T0=Analytical, T1=VQ, T2=LR(r=4), T3=LR(r=8), T4=LR(r=16), T5=Full-rank.

2. CODE (this file, config.py, lowrank.py):
   Local sub-numbering within the low-rank family only.
   LOWRANK_TIER1 (r=4), LOWRANK_TIER2 (r=8), LOWRANK_TIER3 (r=16).
   These correspond to paper T2, T3, T4 respectively.

3. ABLATION CONFIGS & RESULTS (tier_ablation.json):
   Step-based numbering for progressive addition experiments.
   T0=vanilla baseline, T1=+analytical, T2=+VQ, T3=+LR4, etc.

This is NOT a bug. Each convention makes sense in its own context.
"""

# Analytical heads (27 total): exact formula replacement
# Format: (layer, head, pattern_type)
ANALYTICAL_HEADS = [
    (0, 1, "duplicate"), (0, 5, "induction"), (0, 7, "prev_token"),
    (1, 0, "prev_token"), (1, 2, "positional"), (1, 3, "positional"),
    (1, 4, "positional"), (1, 10, "positional"), (1, 11, "duplicate"),
    (2, 2, "prev_token"), (2, 3, "prev_token"), (2, 4, "prev_token"),
    (2, 5, "prev_token"), (2, 7, "positional"), (2, 8, "prev_token"),
    (2, 9, "prev_token"), (2, 11, "positional"), (3, 0, "induction"),
    (3, 2, "prev_token"), (3, 3, "prev_token"), (3, 6, "prev_token"),
    (3, 7, "prev_token"), (3, 8, "prev_token"), (3, 10, "positional"),
    (4, 11, "prev_token"), (6, 8, "prev_token"), (7, 0, "prev_token"),
]

# VQ codebook heads (18 total): discrete key clustering
# Format: (layer, head)
VQ_HEADS = [
    (1, 9), (3, 4), (4, 4), (4, 8), (4, 10),
    (6, 10), (7, 2), (7, 6), (10, 10),
    (11, 2), (11, 4), (11, 6), (11, 9),
    (5, 9), (9, 4), (9, 5), (9, 6),
    (5, 1),
]

# Low-rank Tier 1 (16 heads): rank 4
LOWRANK_TIER1 = [
    (4, 2), (4, 6), (5, 11), (6, 2), (6, 3), (6, 5), (6, 6), (7, 3),
    (8, 0), (8, 9), (8, 10), (8, 11), (9, 1), (10, 6), (11, 3), (11, 5),
]

# Low-rank Tier 2 (23 heads): rank 8
LOWRANK_TIER2 = [
    (1, 8), (3, 5), (5, 8), (6, 1), (6, 4), (6, 9), (7, 1), (7, 7),
    (7, 9), (7, 10), (7, 11), (8, 1), (8, 3), (8, 4), (9, 7), (9, 8),
    (9, 9), (10, 1), (10, 2), (10, 5), (10, 8), (11, 1), (11, 7),
]

# Low-rank Tier 3 (24 heads): rank 16
LOWRANK_TIER3 = [
    (0, 3), (2, 1), (4, 5), (4, 9), (5, 0), (5, 4), (5, 5), (5, 6),
    (5, 7), (6, 7), (6, 11), (7, 4), (7, 5), (8, 2), (8, 6), (9, 2),
    (9, 10), (9, 11), (10, 0), (10, 3), (10, 4), (10, 7), (10, 9), (11, 10),
]


def count_constrained_heads(use_analytical=True, use_vq=True, 
                            use_lowrank=True, total_heads=144):
    """Count total constrained heads."""
    count = 0
    if use_analytical:
        count += len(ANALYTICAL_HEADS)
    if use_vq:
        count += len(VQ_HEADS)
    if use_lowrank:
        count += len(LOWRANK_TIER1) + len(LOWRANK_TIER2) + len(LOWRANK_TIER3)
    
    return count, 100.0 * count / total_heads
