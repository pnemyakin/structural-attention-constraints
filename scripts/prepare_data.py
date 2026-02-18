"""Download and prepare datasets for training.

Run this script before training:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --dataset openwebtext
"""

import argparse
import numpy as np
from datasets import load_dataset
from transformers import GPT2TokenizerFast
from pathlib import Path


def prepare_wikitext2():
    """Download and tokenize WikiText-2."""
    print("Downloading WikiText-2...")
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1')
    
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    
    print("Tokenizing train set...")
    train_text = '\n\n'.join(dataset['train']['text'])
    train_tokens = tokenizer.encode(train_text)
    
    print("Tokenizing validation set...")
    val_text = '\n\n'.join(dataset['validation']['text'])
    val_tokens = tokenizer.encode(val_text)
    
    output_path = Path('data/wikitext2_processed.npz')
    output_path.parent.mkdir(exist_ok=True)
    
    np.savez(output_path,
             train=train_tokens,
             val=val_tokens)
    
    print(f"Saved to {output_path}")
    print(f"  Train: {len(train_tokens):,} tokens")
    print(f"  Val:   {len(val_tokens):,} tokens")


def prepare_openwebtext():
    """Download and tokenize OpenWebText subset."""
    print("Downloading OpenWebText (this may take a while)...")
    dataset = load_dataset('openwebtext', split='train[:5%]')
    
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    
    print("Tokenizing OpenWebText...")
    all_tokens = []
    for i, item in enumerate(dataset):
        if i % 10000 == 0:
            print(f"  Processed {i:,} documents...")
        tokens = tokenizer.encode(item['text'])
        all_tokens.extend(tokens)
    
    all_tokens = np.array(all_tokens, dtype=np.int64)
    
    output_path = Path('data/openwebtext_tokens.npz')
    output_path.parent.mkdir(exist_ok=True)
    
    np.savez(output_path, tokens=all_tokens)
    
    print(f"Saved to {output_path}")
    print(f"  Total: {len(all_tokens):,} tokens")


def main():
    parser = argparse.ArgumentParser(
        description='Prepare datasets for training'
    )
    parser.add_argument('--dataset', default='wikitext2',
                        choices=['wikitext2', 'openwebtext', 'both'],
                        help='Which dataset to prepare')
    
    args = parser.parse_args()
    
    if args.dataset in ['wikitext2', 'both']:
        prepare_wikitext2()
        
    if args.dataset in ['openwebtext', 'both']:
        prepare_openwebtext()
        
    print("\nDataset preparation complete!")


if __name__ == '__main__':
    main()
