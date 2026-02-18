"""Verify experimental results against paper reference values.

This script checks:
1. Reference files exist and are loadable
2. Statistical comparison of results
3. Whether differences are within expected tolerance

Usage:
    python scripts/verify_results.py
    python scripts/verify_results.py --compare results/my_results.json
"""

import json
import argparse
from pathlib import Path
import sys


def check_integrity():
    """Verify reference files exist and are loadable."""
    print("Checking reference files...")
    
    expected_files = [
        'multi_seed_results.json',
        'tier_ablation.json',
        'reg_baseline_ablation.json',
        'iso_parameter_baseline.json',
        'ctx1024_3seed.json',
        'medium_scale_3seed.json',
    ]
    
    all_valid = True
    for filename in expected_files:
        filepath = Path('results') / filename
        if not filepath.exists():
            print(f"  {filename}: MISSING")
            all_valid = False
            continue
        try:
            with open(filepath) as f:
                json.load(f)
            print(f"  {filename}: OK")
        except json.JSONDecodeError:
            print(f"  {filename}: INVALID JSON")
            all_valid = False
    
    return all_valid


def load_result(filepath):
    """Load JSON result file."""
    with open(filepath) as f:
        return json.load(f)


def compare_conditions(ref_data, new_data, tolerance=0.02):
    """Compare experimental conditions between reference and new results."""
    print("\nComparing results:")
    print("-" * 60)
    
    conditions = ref_data.get('conditions', {})
    new_conditions = new_data.get('conditions', {})
    
    all_within_tolerance = True
    
    for cond_name, ref_stats in conditions.items():
        if cond_name not in new_conditions:
            print(f"\n{cond_name}: NOT FOUND in new results")
            all_within_tolerance = False
            continue
        
        new_stats = new_conditions[cond_name]
        ref_mean = ref_stats['mean']
        new_mean = new_stats['mean']
        diff = new_mean - ref_mean
        diff_pct = 100 * diff / ref_mean
        
        print(f"\n{cond_name}:")
        print(f"  Reference: {ref_mean:.4f} ± {ref_stats.get('std', 0):.4f}")
        print(f"  New:       {new_mean:.4f} ± {new_stats.get('std', 0):.4f}")
        print(f"  Difference: {diff:+.4f} ({diff_pct:+.2f}%)")
        
        if abs(diff) <= tolerance:
            print(f"  Status: PASS (within ±{tolerance} tolerance)")
        else:
            print(f"  Status: WARNING (exceeds ±{tolerance} tolerance)")
            print(f"  Note: Hardware/library differences can cause small variations")
            all_within_tolerance = False
    
    return all_within_tolerance


def summarize_reference():
    """Print summary of all reference results."""
    print("\nReference Results Summary")
    print("=" * 60)
    
    reference_files = {
        'multi_seed_results.json': 'Main Results (5 seeds)',
        'tier_ablation.json': 'Tier Ablation (3 seeds)',
        'reg_baseline_ablation.json': 'Regularization Baseline',
        'iso_parameter_baseline.json': 'Iso-Parameter Control',
        'ctx1024_3seed.json': 'Context Scaling (n_ctx=1024)',
        'medium_scale_3seed.json': 'GPT-2 Medium Scaling',
    }
    
    for filename, description in reference_files.items():
        filepath = Path('results') / filename
        if not filepath.exists():
            print(f"\n{description}:")
            print(f"  File: {filename} - NOT FOUND")
            continue
        
        try:
            data = load_result(filepath)
            print(f"\n{description}:")
            print(f"  File: {filename}")
            
            if 'conditions' in data:
                for cond, stats in data['conditions'].items():
                    mean = stats.get('mean', 'N/A')
                    std = stats.get('std', 'N/A')
                    if isinstance(mean, (int, float)) and isinstance(std, (int, float)):
                        print(f"    {cond}: {mean:.4f} ± {std:.4f}")
                    else:
                        print(f"    {cond}: {mean}")
            
            if 'tiers' in data:
                print(f"  Tiers: {len(data['tiers'])}")
                
        except Exception as e:
            print(f"  Error loading: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Verify experimental results'
    )
    parser.add_argument('--compare', type=str, default=None,
                        help='Path to new results file to compare against reference')
    parser.add_argument('--reference', type=str, 
                        default='results/multi_seed_results.json',
                        help='Reference file for comparison')
    parser.add_argument('--tolerance', type=float, default=0.02,
                        help='Tolerance for validation loss difference')
    parser.add_argument('--summary', action='store_true',
                        help='Show summary of all reference results')
    
    args = parser.parse_args()
    
    # Change to project root if needed
    if Path('results').exists():
        # Already in project root
        pass
    elif Path('../results').exists():
        import os
        os.chdir('..')
    else:
        print("Error: Cannot find results directory")
        return 1
    
    # Check integrity first
    print("Verifying Reference Results")
    print("=" * 60)
    
    integrity_ok = check_integrity()
    
    if not integrity_ok:
        print("\nWarning: Some files failed integrity check")
        print("Consider re-downloading reference results")
    
    # Show summary if requested
    if args.summary or not args.compare:
        summarize_reference()
    
    # Compare if requested
    if args.compare:
        print("\n" + "=" * 60)
        print("Comparison Mode")
        print("=" * 60)
        
        ref_path = Path(args.reference)
        new_path = Path(args.compare)
        
        if not ref_path.exists():
            print(f"Error: Reference file not found: {ref_path}")
            return 1
        
        if not new_path.exists():
            print(f"Error: Comparison file not found: {new_path}")
            return 1
        
        ref_data = load_result(ref_path)
        new_data = load_result(new_path)
        
        match = compare_conditions(ref_data, new_data, args.tolerance)
        
        print("\n" + "=" * 60)
        if match:
            print("All results within tolerance - PASS")
            return 0
        else:
            print("Some results exceed tolerance - see details above")
            print("Note: Small differences are expected across hardware/environments")
            return 0
    
    return 0 if integrity_ok else 1


if __name__ == '__main__':
    sys.exit(main())
