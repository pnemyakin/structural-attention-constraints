"""Generate paper figures from reference result JSON files.

Usage:
    python scripts/plot_figures.py                    # All figures
    python scripts/plot_figures.py --figure 1         # Single figure
    python scripts/plot_figures.py --output-dir paper/ # Save as PDF for paper
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print("Error: matplotlib is required for plotting.")
    print("Run: pip install matplotlib")
    sys.exit(1)


# ── Style ──────────────────────────────────────────────────────────
COLORS = {
    'vanilla': '#4C72B0',
    'constrained': '#DD8452',
    'fused': '#55A868',
    'dropout': '#C44E52',
    'heavy_wd': '#8172B3',
    'dropout_wd': '#937860',
}

def setup_style():
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.3,
    })


# ── Data Loading ───────────────────────────────────────────────────
def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── Figure 1: Training Convergence (20K steps) ────────────────────
def fig1_convergence(output_dir, ext):
    """Figure 1: Training convergence curves."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # Data from Table 6 in paper (2-seed mean, 20K steps)
    steps = [2000, 3000, 5000, 7000, 10000, 15000, 20000]
    vanilla = [5.733, 5.727, 6.366, 7.329, 8.124, 8.374, 8.533]
    constrained = [5.493, 5.602, 6.474, 7.301, 7.584, 7.575, 7.694]

    ax.plot(steps, vanilla, 'o-', color=COLORS['vanilla'],
            label='A: Vanilla', linewidth=2, markersize=6)
    ax.plot(steps, constrained, 's-', color=COLORS['constrained'],
            label='B: 75% Constrained', linewidth=2, markersize=6)

    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Validation Loss (NLL)')
    ax.set_title('Training Convergence (20K Steps)')
    ax.legend()
    ax.set_xlim(0, 21000)

    path = output_dir / f'fig1_convergence.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 2: Cross-Family Scaling Law ─────────────────────────────
def fig2_scaling_law(output_dir, ext):
    """Figure 2: Constrainable head fraction vs model size."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # GPT-2 family
    gpt2_params = [124e6, 345e6, 774e6, 1.5e9]
    gpt2_pct = [61.8, 64.0, 53.3, 53.0]
    gpt2_err = [2.6, 0.5, 0.4, 1.5]

    # Pythia family
    pythia_params = [162e6, 405e6, 1.01e9, 1.41e9]
    pythia_pct = [15.1, 34.2, 30.0, 37.2]
    pythia_err = [0.7, 0.8, 0.8, 0.9]

    ax.errorbar(gpt2_params, gpt2_pct, yerr=gpt2_err, fmt='o-',
                color=COLORS['constrained'], label='GPT-2 (learned PE)',
                linewidth=2, markersize=8, capsize=4)
    ax.errorbar(pythia_params, pythia_pct, yerr=pythia_err, fmt='s-',
                color=COLORS['vanilla'], label='Pythia (RoPE)',
                linewidth=2, markersize=8, capsize=4)

    ax.set_xscale('log')
    ax.set_xlabel('Parameters')
    ax.set_ylabel('Constrainable Heads (%)')
    ax.set_title('Cross-Family Scaling Law')
    ax.legend()
    ax.set_ylim(0, 80)

    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f'{x/1e6:.0f}M' if x < 1e9 else f'{x/1e9:.1f}B'))

    path = output_dir / f'fig2_scaling_law.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 3: Tier Ablation ───────────────────────────────────────
def fig3_tier_ablation(output_dir, ext):
    """Figure 3: Marginal contribution of each constraint tier."""
    path_json = Path('results/tier_ablation.json')

    tiers = ['Vanilla', '+T0\n(Analytical)', '+T1\n(VQ)',
             '+T2\n(LR r=4)', '+T3\n(LR r=8)', '+T4\n(LR r=16)']
    vals = [5.6513, 5.3294, 5.3538, 5.3469, 5.3483, 5.3476]
    marginals = [0, -5.70, +0.43, -0.12, +0.02, -0.01]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: absolute values
    colors = [COLORS['vanilla']] + [COLORS['constrained']] * 5
    bars = ax1.bar(tiers, vals, color=colors, edgecolor='white', linewidth=0.5)
    ax1.set_ylabel('Validation Loss')
    ax1.set_title('Tier Ablation: Absolute Values')
    ax1.set_ylim(5.2, 5.75)

    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=9)

    # Right: marginal contributions
    marg_colors = ['gray'] + ['green' if m < 0 else 'red' for m in marginals[1:]]
    bars2 = ax2.bar(tiers, marginals, color=marg_colors,
                    edgecolor='white', linewidth=0.5)
    ax2.set_ylabel('Marginal Δ (%)')
    ax2.set_title('Tier Ablation: Marginal Contributions')
    ax2.axhline(y=0, color='black', linewidth=0.5)

    for bar, val in zip(bars2, marginals):
        y = bar.get_height()
        offset = -0.3 if y < 0 else 0.1
        ax2.text(bar.get_x() + bar.get_width()/2., y + offset,
                 f'{val:+.2f}%', ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    path = output_dir / f'fig3_tier_ablation.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 4: Regularization Baseline ─────────────────────────────
def fig4_reg_baseline(output_dir, ext):
    """Figure 4: Structural constraints vs standard regularization."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    labels = ['A: Vanilla\n(WD=0.1)', 'D: Dropout\n(0.1)',
              'E: Heavy WD\n(0.3)', 'F: Drop+WD', 'B: Constrained\n(75%)']
    vals = [5.651, 5.809, 5.624, 5.787, 5.349]
    stds = [0.008, 0.014, 0.009, 0.016, 0.009]
    colors_list = [COLORS['vanilla'], COLORS['dropout'], COLORS['heavy_wd'],
                   COLORS['dropout_wd'], COLORS['constrained']]

    bars = ax.bar(labels, vals, yerr=stds, color=colors_list,
                  capsize=5, edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Validation Loss')
    ax.set_title('Regularization Ablation')
    ax.set_ylim(5.2, 5.9)

    for bar, val, std in zip(bars, vals, stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    path = output_dir / f'fig4_reg_baseline.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 5a: Multi-Seed Validation (5 seeds) ────────────────────
def fig5a_multiseed(output_dir, ext):
    """Figure 5a: Per-seed validation losses (original 5 seeds)."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    seeds = [42, 137, 256, 1337, 2024]
    vanilla_vals = [5.6489, 5.6597, 5.6454, 5.6565, 5.6519]
    constr_vals = [5.3435, 5.3594, 5.3484, 5.3606, 5.3504]

    x = np.arange(len(seeds))
    w = 0.35

    bars1 = ax.bar(x - w/2, vanilla_vals, w, label='A: Vanilla',
                   color=COLORS['vanilla'])
    bars2 = ax.bar(x + w/2, constr_vals, w, label='B: 75% Constrained',
                   color=COLORS['constrained'])

    ax.set_ylabel('Validation Loss')
    ax.set_title('Multi-Seed Validation (WikiText-2, n_ctx=512)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Seed {s}' for s in seeds])
    ax.legend()
    ax.set_ylim(5.2, 5.8)

    # Add delta labels
    for i, (v, c) in enumerate(zip(vanilla_vals, constr_vals)):
        delta = 100 * (c - v) / v
        ax.text(x[i] + w/2, c - 0.01, f'{delta:.1f}%',
                ha='center', va='top', fontsize=8, color='white',
                fontweight='bold')

    fig.tight_layout()
    path = output_dir / f'fig5a_wt2_5seed.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 5c: Context Scaling ─────────────────────────────────────
def fig5c_context_scaling(output_dir, ext):
    """Figure 5c: Improvement vs context length."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    ctx_lengths = [256, 512, 1024]
    deltas = [-3.45, -4.96, -6.90]
    cohen_d = [8.2, 13.2, 31.6]

    ax.bar(range(len(ctx_lengths)), [-d for d in deltas],
           color=COLORS['constrained'], edgecolor='white')
    ax.set_xticks(range(len(ctx_lengths)))
    ax.set_xticklabels([str(c) for c in ctx_lengths])
    ax.set_xlabel('Context Length (n_ctx)')
    ax.set_ylabel('Improvement (−Δ%)')
    ax.set_title('Context Length Scaling: B vs A')

    for i, (d, cd) in enumerate(zip(deltas, cohen_d)):
        ax.text(i, -d + 0.1, f'{d:.2f}%\n(d={cd:.1f})',
                ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    path = output_dir / f'fig5c_context_scaling.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 6: Downstream Evaluation ───────────────────────────────
def fig6_downstream(output_dir, ext):
    """Figure 6: Downstream task performance."""
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    metrics = ['Test NLL\n(lower=better)', 'LAMBADA\nAccuracy',
               'Punctuation\nAccuracy', 'Content Word\nAccuracy']
    # Normalized improvements for visualization
    vanilla_vals = [5.719, 19.7, 33.4, 10.8]
    constr_vals = [5.432, 23.1, 47.7, 12.7]
    rel_improve = [100*(c-v)/v for v, c in zip(vanilla_vals, constr_vals)]
    rel_improve[0] = -rel_improve[0]  # Invert NLL (lower is better)

    colors_list = [COLORS['constrained']] * len(metrics)
    bars = ax.bar(metrics, rel_improve, color=colors_list,
                  edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Relative Improvement (%)')
    ax.set_title('Downstream Evaluation: B vs A')
    ax.axhline(y=0, color='black', linewidth=0.5)

    for bar, val in zip(bars, rel_improve):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., y + 0.5,
                f'+{val:.1f}%', ha='center', va='bottom', fontsize=10,
                fontweight='bold')

    fig.tight_layout()
    path = output_dir / f'fig6_downstream.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 7: GPT-2 Medium ────────────────────────────────────────
def fig7_medium(output_dir, ext):
    """Figure 7: GPT-2 Medium scaling validation."""
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    labels = ['Vanilla\n(384 heads)', 'Constrained\n(261/384 = 68%)']
    vals = [5.676, 5.468]
    stds = [0.067, 0.079]
    colors_list = [COLORS['vanilla'], COLORS['constrained']]

    bars = ax.bar(labels, vals, yerr=stds, color=colors_list,
                  capsize=6, edgecolor='white')
    ax.set_ylabel('Validation Loss')
    ax.set_title('GPT-2 Medium (345M) — 3 Seeds')
    ax.set_ylim(5.0, 5.9)

    delta = 100 * (vals[1] - vals[0]) / vals[0]
    ax.annotate(f'{delta:.2f}%\np = 0.005',
                xy=(1, vals[1]), xytext=(1.3, 5.55),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='black'),
                ha='center')

    fig.tight_layout()
    path = output_dir / f'fig7_medium_scale.{ext}'
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Main ───────────────────────────────────────────────────────────
FIGURES = {
    1: ('Training Convergence (20K)', fig1_convergence),
    2: ('Cross-Family Scaling Law', fig2_scaling_law),
    3: ('Tier Ablation', fig3_tier_ablation),
    4: ('Regularization Baseline', fig4_reg_baseline),
    5: ('Multi-Seed Validation', fig5a_multiseed),
    6: ('Downstream Evaluation', fig6_downstream),
    7: ('GPT-2 Medium Scaling', fig7_medium),
    8: ('Context Length Scaling', fig5c_context_scaling),
}


def main():
    parser = argparse.ArgumentParser(
        description='Generate paper figures from results'
    )
    parser.add_argument('--figure', type=int, default=None,
                        help='Generate only this figure number (1-8)')
    parser.add_argument('--output-dir', type=str, default='figures',
                        help='Output directory for figures')
    parser.add_argument('--format', type=str, default='png',
                        choices=['png', 'pdf', 'svg'],
                        help='Output format (default: png)')
    args = parser.parse_args()

    setup_style()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    if args.figure:
        if args.figure not in FIGURES:
            print(f"Error: Figure {args.figure} not found. Available: {list(FIGURES.keys())}")
            return
        name, fn = FIGURES[args.figure]
        print(f"Generating Figure {args.figure}: {name}")
        fn(output_dir, args.format)
    else:
        print(f"Generating all {len(FIGURES)} figures...")
        for num, (name, fn) in sorted(FIGURES.items()):
            print(f"\nFigure {num}: {name}")
            fn(output_dir, args.format)

    print(f"\nDone! Figures saved to {output_dir}/")


if __name__ == '__main__':
    main()
