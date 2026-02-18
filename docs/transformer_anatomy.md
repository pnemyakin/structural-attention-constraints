# Transformer Anatomy: GPT-2 Small

Complete map of attention head functions in GPT-2 small (124M parameters), based on systematic analysis of all 144 heads. This taxonomy drives the constraint assignments used in training.

**Note on seeds:** This head map was built from runs with `seed=42`. With different seeds, specific heads may shuffle indices (e.g., a role may shift from L3H0 to another head), but the functional types and overall distribution are preserved.

## Model Card

| Parameter | Value |
|-----------|-------|
| Model | GPT-2 small (124M params) |
| Layers | 12 |
| Heads per layer | 12 (144 total) |
| d_model | 768 |
| d_head | 64 |
| n_ctx | 1024 (experiments use 512) |
| Vocab | 50,257 (BPE) |
| Position encoding | Learned absolute |
| Activation | GELU |
| Framework | TransformerLens |

## Head Discovery Pipeline

The taxonomy below was produced through a 4-step analysis pipeline applied to a fully trained vanilla GPT-2 small (seed=42, 5000 steps on WikiText-2).

### Step 1: Analytical Detection

For each head, compute the average attention pattern across ~1000 chunks. Compare against reference patterns using cosine similarity:

- **prev_token:** reference pattern is a shifted identity matrix (attn[i, i-1] = 1). Heads with cosine sim > 0.95 are classified as prev_token.
- **positional:** compute variance across chunks. Heads where cross-chunk cosine sim > 0.95 (pattern is input-independent) are positional.
- **induction:** run on synthetic repeated sequences (ABCD...ABCD). Heads where >80% of attention lands on the correct induction target are classified.
- **duplicate:** measure attention mass on positions with matching tokens. Heads with >80% mass on duplicates are classified.

All 27 analytical heads were validated by hardcoded replacement: substituting the learned QK weights with the formula and measuring validation loss change (experiment 36c). Result: loss improves by -2.18%, confirming the formulas are at least as good as learned weights.

### Step 2: VQ Codebook Discovery

For the remaining 117 heads, extract all key vectors from the training set and apply k-means clustering (k=64). Measure cluster quality via:

- **Effective cluster count:** number of clusters used by >1% of keys (~52 for all heads).
- **JSD (Jensen-Shannon Divergence):** between the head's attention distribution using original keys vs. quantized keys. Heads with JSD < 0.05 are VQ candidates.

18 heads passed both criteria. Validated by training from scratch with a shared codebook (M=64 codes): no quality loss (experiment 36m). The codebook entries correspond to syntactic categories with 85.1% POS-tag purity.

### Step 3: Low-Rank Spectrum Analysis

For the remaining 99 heads, compute joint PCA on the activation space (Q and K concatenated, ~50K samples per head). Measure compression quality via top-1 attention agreement: what fraction of queries select the same key after projecting Q and K to rank r.

| Threshold | Rank | Heads | Tier |
|-----------|------|-------|------|
| >95% agreement | r=4 | 16 | Tier 1 |
| 90-95% agreement | r=4 (use r=8) | 23 | Tier 2 |
| 80-90% agreement | r=4 (use r=16) | 24 | Tier 3 |
| <80% agreement | r=4 (keep r=64) | 36 | Tier 4 |

Validated by training from scratch with learnable orthogonal projectors. Adding Tier 1 constraints is free (delta = -0.03%). Adding all three tiers (Tier 1+2+3, 63 heads) has delta = +0.05%, within noise (experiment 36r).

### Step 4: Combined Validation

All three constraint types are applied simultaneously during training from scratch:
- 27 analytical heads: hardcoded patterns
- 18 VQ heads: shared codebook with EMA updates
- 63 low-rank heads: orthogonal projectors (r=4/8/16)

Total: 108/144 = 75% of heads constrained. Result: validation loss improves by -5.31% vs vanilla (5-seed average, p < 10^-15). See main results in the README.

## Head Taxonomy (144 heads)

### Summary

| Category | Count | % | Mechanism | Constraint |
|----------|-------|---|-----------|------------|
| Analytical | 27 | 18.8% | Formula, 0 trainable QK params | Hardcoded pattern |
| VQ codebook | 18 | 12.5% | 64 discrete codes, lookup | Shared codebook |
| Low-rank T1 | 16 | 11.1% | d_eff = 2-4, projector r=4 | Orthogonal projector |
| Low-rank T2 | 23 | 16.0% | d_eff = 4-8, projector r=8 | Orthogonal projector |
| Low-rank T3 | 24 | 16.7% | d_eff = 8-16, projector r=16 | Orthogonal projector |
| Full neural T4 | 36 | 25.0% | d_head = 64 | Unconstrained |

### Analytical Heads (27)

Replaceable by exact formulas without quality loss. Training from scratch with hardcoded patterns **improves** validation loss by -3.95%.

**prev_token (16)** -- attends to position i-1:

```
L0H7  L1H0  L2H2  L2H3  L2H4  L2H5  L2H8  L2H9
L3H2  L3H3  L3H6  L3H7  L3H8  L4H11 L6H8  L7H0
```

Implementation: `attn[i, i-1] = 1.0`, everything else = 0.
Most common type. Concentrated in L2-L3 (10 of 16).

**positional (7)** -- fixed pattern independent of token identity:

```
L1H2  L1H3  L1H4  L1H10  L2H7  L2H11  L3H10
```

Implementation: `attn = mean_pattern` (average across chunks, cosine sim > 0.95).
Function: fixed-width context window (sigma = 7-12 positions).

**induction (2)** -- "if A was followed by B earlier, and A appears again, attend to B":

```
L0H5  L3H0
```

Implementation: find k where `tokens[k] = tokens[q-1]`, attend to k+1.
94.4% logit preservation on synthetic data. Multifunctional on real text.

**duplicate (2)** -- attends to all positions with the same token:

```
L0H1  L1H11
```

Implementation: `attn[q, j] = 1.0 if tokens[j] == tokens[q]` (uniform).

### VQ Codebook Heads (18)

Key vectors cluster into ~52 discrete groups. Replaced with a shared codebook (M=64 codes):

```
Safe (13):    L1H9  L3H4  L4H4  L4H8  L4H10  L6H10  L7H2
              L7H6  L10H10  L11H2  L11H4  L11H6  L11H9

Marginal (4): L5H9  L9H4  L9H5  L9H6

Trap B (1):   L5H1  (low JSD=0.031 but +0.58 BPC at inference)
```

**What they encode:** syntactic categories with 85.1% POS-tag purity. GPT-2 independently rediscovers POS tagging: determiners, prepositions, pronouns, verbs.

**Shared codebook:** One universal codebook (M=64) serves all 18 heads. 18x compression with no quality loss (delta = -0.01).

**~52 effective clusters** is an architectural constant of d_head=64, independent of training data.

### Low-Rank Heads (63 total)

Activation-space joint PCA (Q and K combined) reveals that many heads operate in low-dimensional subspaces. Constrained with learnable orthogonal projectors.

**Tier 1: >95% top-1 agreement at rank=4 (16 heads)**

```
L4H2  L4H6  L5H11  L6H2  L6H3  L6H5  L6H6  L7H3
L8H0  L8H9  L8H10  L8H11  L9H1  L10H6  L11H3  L11H5
```

Joint stable rank: 1.66-3.20. Attention is almost fully reproduced in a 4-dimensional subspace. Training with orthogonal projector (64->4) is free: delta = -0.03%.

**Tier 2: 90-95% at rank=4, use rank=8 projector (23 heads)**

```
L1H8  L3H5  L5H8  L6H1  L6H4  L6H9  L7H1  L7H7
L7H9  L7H10  L7H11  L8H1  L8H3  L8H4  L9H7  L9H8
L9H9  L10H1  L10H2  L10H5  L10H8  L11H1  L11H7
```

**Tier 3: 80-90% at rank=4, use rank=16 projector (24 heads)**

```
L0H3  L2H1  L4H5  L4H9  L5H0  L5H4  L5H5  L5H6
L5H7  L6H7  L6H11  L7H4  L7H5  L8H2  L8H6  L9H2
L9H10  L9H11  L10H0  L10H3  L10H4  L10H7  L10H9  L11H10
```

**Tier 4: <80% at rank=4 -- unconstrained (36 heads)**

```
L0H0  L0H2  L0H4  L0H6  L0H8  L0H9  L0H10  L0H11
L1H1  L1H5  L1H6  L1H7  L2H0  L2H6  L2H10  L3H1
L3H9  L3H11  L4H0  L4H1  L4H3  L4H7  L5H2  L5H3
L5H10  L6H0  L7H8  L8H5  L8H7  L8H8  L9H0  L9H3
L10H11  L11H0  L11H8  L11H11
```

Anomalies: L4H7 (3.8% top-1 at r=4), L11H8 (19.7%) -- these use full 64-dimensional QK space.

## Layer-Level Patterns

### Compressibility by layer

Average top-1 attention agreement at rank=4 for non-analytical/non-VQ heads:

| Layer | Remaining heads | Avg top-1 @ r=4 | Character |
|-------|----------------|-----------------|-----------|
| L0 | 9 | 0.474 | Early, full-rank, positional patterns |
| L1 | 5 | 0.457 | Early, full-rank |
| L2 | 4 | 0.733 | Transitional |
| L3 | 4 | 0.712 | Transitional |
| L4 | 8 | 0.665 | Mixed |
| L5 | 10 | 0.828 | Middle, compressible |
| L6 | 10 | 0.882 | Middle, highly compressible |
| L7 | 9 | 0.901 | Most compressible |
| L8 | 12 | 0.873 | Middle, compressible |
| L9 | 9 | 0.875 | Middle, compressible |
| L10 | 11 | 0.877 | Middle, compressible |
| L11 | 8 | 0.770 | Late, intermediate |

**Pattern:** Early layers (L0-L1) are least compressible (~47%), middle layers (L5-L10) are most compressible (~88%), L11 is intermediate (77%).

### Head-type distribution by layer

| Layer | Analytical | VQ | T1 | T2 | T3 | T4 | Total |
|-------|-----------|-----|-----|-----|-----|-----|-------|
| L0 | 3 | 0 | 0 | 0 | 1 | 8 | 12 |
| L1 | 6 | 1 | 0 | 1 | 0 | 4 | 12 |
| L2 | 8 | 0 | 0 | 0 | 1 | 3 | 12 |
| L3 | 7 | 1 | 0 | 1 | 0 | 3 | 12 |
| L4 | 1 | 3 | 2 | 0 | 2 | 4 | 12 |
| L5 | 0 | 2 | 1 | 1 | 5 | 3 | 12 |
| L6 | 1 | 1 | 4 | 3 | 2 | 1 | 12 |
| L7 | 1 | 2 | 1 | 5 | 2 | 1 | 12 |
| L8 | 0 | 0 | 4 | 3 | 2 | 3 | 12 |
| L9 | 0 | 3 | 1 | 3 | 3 | 2 | 12 |
| L10 | 0 | 1 | 1 | 4 | 5 | 1 | 12 |
| L11 | 0 | 4 | 2 | 2 | 1 | 3 | 12 |

## MLP: Not Replaceable

MLP layers cannot be replaced with analytical methods:
- Only 0.8% of neurons are classifiable
- Transplantation yields -202.9% recovery
- Crystallization does not help: -150.7% recovery
- **Boundary:** attention routing = structural, MLP computation = contextual

## Structural Findings

### 1. Attention = Information Routing

Attention heads perform **information routing**, not computation. Most analytical heads are variants of "copy information from position X."

### 2. Discrete-to-Continuous Spectrum

There is no sharp boundary between discrete and neural heads. Instead, a spectrum:

| Type | Effective bits |
|------|---------------|
| prev_token | 1 bit |
| VQ codebook | ~6 bits (log2 64) |
| Low-rank | ~2-4 bits effective dimensionality |
| Full-rank | 64 bits |

### 3. Syntactic Structure Emerges

The 64-code codebook corresponds to POS tagging (85.1% purity). This is not a training artifact -- it emerges from scratch when training with VQ constraints.

### 4. ~52 Effective Modes = Architectural Constant

The number of effective clusters in d_head=64 is approximately 52 +/- 4, independent of training data (verified across GPT-2 WebText and Pythia/The Pile). This reflects the geometric capacity of well-separated regions in 64-dimensional space.

### 5. Constraints Improve Training

Replacing head computations with formulas **improves** training (-3.87% loss at 42.4% constrained). Hypothesis: analytical heads act as implicit regularizers; the formula makes this explicit.

### 6. Low-Rank Constraints Scale Freely

Tier 1 heads operate in 4D subspace. Tier 2 (r=8) and Tier 3 (r=16) are also free to constrain. Going from 42.4% to 75.0% constrained: delta = +0.05%, within noise. All projectors remain perfectly conditioned (cond=1.000) throughout training.

### 7. OV and QK Have Different Compression Axes

OV circuits (W_V @ W_O) are harder to compress than QK: cos_sim at r=8 is approximately 0.5, vs QK top-1 at r=4 > 0.95. In Tier 4, 13 heads have complex QK but simple OV ("GPS with suitcase") and are potentially OV-compressible. Only 5 of 36 Tier 4 heads are truly irreducible (high QK rank + high OV rank).

## QK Parameter Budget

| Component | Heads | QK Params | Mechanism |
|-----------|-------|-----------|-----------|
| Analytical | 27 | 0 | Formula |
| VQ codebook | 18 | ~4K | 1 shared codebook (M=64, d=64) |
| Tier 1 (r=4) | 16 | 4K | Learnable projector P in R^{64x4} |
| Tier 2 (r=8) | 23 | 12K | Learnable projector P in R^{64x8} |
| Tier 3 (r=16) | 24 | 25K | Learnable projector P in R^{64x16} |
| Tier 4 (full) | 36 | ~3.5M | Full W_Q, W_K |
| **Total** | **144** | **~3.5M** | **108/144 = 75.0% constrained** |

## Complete Head Map

```
Layer 0:  [dup]  [.T4]  [.T4]  [*T3]  [.T4]  [ind]  [.T4]  [prv]  [.T4]  [.T4]  [.T4]  [.T4]
Layer 1:  [prv]  [.T4]  [pos]  [pos]  [pos]  [.T4]  [.T4]  [.T4]  [*T2]  [VQ ]  [pos]  [dup]
Layer 2:  [.T4]  [*T3]  [prv]  [prv]  [prv]  [prv]  [.T4]  [pos]  [prv]  [prv]  [.T4]  [pos]
Layer 3:  [ind]  [.T4]  [prv]  [prv]  [VQ ]  [*T2]  [prv]  [prv]  [prv]  [.T4]  [pos]  [.T4]
Layer 4:  [.T4]  [.T4]  [*T1]  [.T4]  [VQ ]  [*T3]  [*T1]  [.T4]  [VQ ]  [*T3]  [VQ ]  [prv]
Layer 5:  [*T3]  [VQ!]  [.T4]  [.T4]  [*T3]  [*T3]  [*T3]  [*T3]  [*T2]  [VQ ]  [.T4]  [*T1]
Layer 6:  [.T4]  [*T2]  [*T1]  [*T1]  [*T2]  [*T1]  [*T1]  [*T3]  [prv]  [*T2]  [VQ ]  [*T3]
Layer 7:  [prv]  [*T2]  [VQ ]  [*T1]  [*T3]  [*T3]  [VQ ]  [*T2]  [.T4]  [*T2]  [*T2]  [*T2]
Layer 8:  [*T1]  [*T2]  [*T3]  [*T2]  [*T2]  [.T4]  [*T3]  [.T4]  [.T4]  [*T1]  [*T1]  [*T1]
Layer 9:  [.T4]  [*T1]  [*T3]  [.T4]  [VQ ]  [VQ ]  [VQ ]  [*T2]  [*T2]  [*T2]  [*T3]  [*T3]
Layer 10: [*T3]  [*T2]  [*T2]  [*T3]  [*T3]  [*T2]  [*T1]  [*T3]  [*T2]  [*T3]  [VQ ]  [.T4]
Layer 11: [.T4]  [*T2]  [VQ ]  [*T1]  [VQ ]  [*T1]  [VQ ]  [*T2]  [.T4]  [VQ ]  [*T3]  [.T4]
```

Legend: `prv`=prev_token, `pos`=positional, `ind`=induction, `dup`=duplicate,
`VQ`=codebook, `VQ!`=Trap B, `*T1`=Tier 1 (r=4), `*T2`=Tier 2 (r=8), `*T3`=Tier 3 (r=16), `.T4`=unconstrained.
