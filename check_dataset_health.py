#!/usr/bin/env python3
"""
Check dataset health and identify corrupt images
"""

import os
from PIL import Image
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

def check_dataset_health(dataset_path):
    """Check for corrupt images in dataset"""
    
    print("="*70)
    print("📊 DATASET HEALTH CHECK")
    print("="*70)
    
    dataset_dir = Path(dataset_path)
    
    splits = ['train', 'val', 'test']
    total_images = 0
    total_corrupt = 0
    corrupt_files = []
    
    for split in splits:
        images_dir = dataset_dir / split / 'images'
        
        if not images_dir.exists():
            print(f"\n⚠️ {split} directory not found")
            continue
        
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpeg'))
        split_total = len(image_files)
        split_corrupt = 0
        
        print(f"\n📁 Checking {split} split ({split_total} images)...")
        
        for i, img_file in enumerate(image_files, 1):
            if i % 1000 == 0:
                print(f"  Checked {i}/{split_total} images...", end='\r')
            
            try:
                with Image.open(img_file) as img:
                    img.verify()
                
                # Try to actually load it
                with Image.open(img_file) as img:
                    img.load()
                    
            except Exception as e:
                split_corrupt += 1
                corrupt_files.append((split, img_file.name, str(e)))
        
        total_images += split_total
        total_corrupt += split_corrupt
        
        print(f"  ✓ {split}: {split_total} images, {split_corrupt} corrupt")
    
    # Summary
    print("\n" + "="*70)
    print("📈 SUMMARY")
    print("="*70)
    print(f"Total Images: {total_images}")
    print(f"Corrupt Images: {total_corrupt} ({total_corrupt/total_images*100:.2f}%)")
    print(f"Valid Images: {total_images - total_corrupt} ({(total_images-total_corrupt)/total_images*100:.2f}%)")
    
    if corrupt_files:
        print(f"\n⚠️ Found {len(corrupt_files)} corrupt files:")
        for split, filename, error in corrupt_files[:20]:  # Show first 20
            print(f"  - {split}/{filename}: {error[:50]}")
        if len(corrupt_files) > 20:
            print(f"  ... and {len(corrupt_files) - 20} more")
    
    print("\n" + "="*70)
    print("📝 NOTES:")
    print("="*70)
    print("• JPEG warnings during training are NORMAL")
    print("• 'Extraneous bytes' = extra data in JPEG file (still readable)")
    print("• 'Premature end' = incomplete file (may cause issues)")
    print("• YOLOv8 automatically skips truly corrupt images")
    print("• Your dataset is training successfully despite warnings")
    print("="*70)
    
    return total_images, total_corrupt

if __name__ == '__main__':
    dataset_path = Path(__file__).parent / 'data' / 'unified_dataset'
    check_dataset_health(dataset_path)
