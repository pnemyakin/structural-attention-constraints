"""Verify installation and configuration.

Run this before starting experiments to check everything is set up correctly.
"""

import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def check_python_version():
    """Check Python version is 3.8+"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"Error: Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"Python version: {version.major}.{version.minor}.{version.micro} - OK")
    return True


def check_dependencies():
    """Check required packages are installed"""
    required = [
        'torch',
        'transformer_lens',
        'transformers',
        'numpy',
        'scipy',
        'datasets',
        'yaml',
    ]
    
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
            print(f"  {pkg}: OK")
        except ImportError:
            missing.append(pkg)
            print(f"  {pkg}: MISSING")
    
    if missing:
        print(f"\nError: Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    return True


def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"CUDA: {device} ({mem:.1f}GB) - OK")
            if mem < 14:
                print("  Warning: Less than 16GB VRAM, may need to reduce batch size")
            return True
        else:
            print("CUDA: Not available - will run on CPU (very slow)")
            return True
    except Exception:
        print("CUDA: Error checking")
        return False


def check_data():
    """Check if data is prepared"""
    wt2_path = Path('data/wikitext2_processed.npz')
    owt_path = Path('data/openwebtext_tokens.npz')
    
    if wt2_path.exists():
        print(f"WikiText-2 data: OK")
    else:
        print(f"WikiText-2 data: MISSING")
        print("  Run: python scripts/prepare_data.py")
        return False
    
    if owt_path.exists():
        print(f"OpenWebText data: OK")
    else:
        print(f"OpenWebText data: Not found (optional)")
    
    return True


def check_configs():
    """Check configuration files exist"""
    configs = [
        'configs/baseline/vanilla.yaml',
        'configs/main_results/constrained_75pct.yaml',
        'configs/main_results/constrained_fused.yaml',
    ]
    
    for cfg in configs:
        if Path(cfg).exists():
            print(f"  {cfg}: OK")
        else:
            print(f"  {cfg}: MISSING")
            return False
    
    return True


def test_imports():
    """Test all src modules import correctly"""
    try:
        from src.config import ExperimentConfig
        from src.model import create_model
        from src.data import load_data
        from src.heads import ANALYTICAL_HEADS, VQ_HEADS
        from src.analytical import compute_analytical_patterns
        from src.codebook import VQCodebooks
        from src.lowrank import MultiTierProjectors
        from src.fused_mlp import FusedMLP
        from src.hooks import register_analytical_hooks
        from src.training import train_model, evaluate
        
        print("All src modules: OK")
        
        # Quick sanity checks
        assert len(ANALYTICAL_HEADS) == 27, f"Wrong analytical head count: {len(ANALYTICAL_HEADS)}"
        assert len(VQ_HEADS) == 18, f"Wrong VQ head count: {len(VQ_HEADS)}"
        
        return True
    except Exception as e:
        print(f"Import error: {e}")
        return False


def main():
    print("Verifying Installation")
    print("=" * 60)
    
    checks = [
        ("Python version", check_python_version),
        ("Dependencies", check_dependencies),
        ("CUDA", check_cuda),
        ("Data files", check_data),
        ("Config files", check_configs),
        ("Module imports", test_imports),
    ]
    
    results = []
    for name, check_fn in checks:
        print(f"\n{name}:")
        result = check_fn()
        results.append((name, result))
    
    print("\n" + "=" * 60)
    print("Summary:")
    
    all_passed = all(r for _, r in results)
    
    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"  {name}: {status}")
    
    print("=" * 60)
    
    if all_passed:
        print("\nAll checks passed! Ready to run experiments.")
        print("\nNext steps:")
        print("  1. Quick test: python train.py --config configs/baseline/vanilla.yaml")
        print("  2. See docs/reproduction_guide.md for full instructions")
        return 0
    else:
        print("\nSome checks failed. Please fix the issues above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
