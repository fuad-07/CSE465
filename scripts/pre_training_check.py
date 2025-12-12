#!/usr/bin/env python3
"""
Pre-training verification script
Checks all prerequisites before starting model training
"""

import yaml
import json
from pathlib import Path
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_pre_training_check():
    """Run all pre-training checks"""
    
    logger.info("\n" + "=" * 70)
    logger.info("🔍 PRE-TRAINING VERIFICATION")
    logger.info("=" * 70)
    
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    data_yaml = project_root / "data/unified/data.yaml"
    
    checks_passed = 0
    checks_total = 0
    
    # Check 1: data.yaml exists
    logger.info("\n[1] Checking data.yaml...")
    checks_total += 1
    
    if not data_yaml.exists():
        logger.error("  ❌ data.yaml not found")
    else:
        logger.info(f"  ✓ Found: {data_yaml}")
        checks_passed += 1
    
    # Check 2: Load and validate YAML
    logger.info("\n[2] Validating YAML structure...")
    checks_total += 1
    
    try:
        with open(data_yaml, 'r') as f:
            config = yaml.safe_load(f)
        
        # Verify required fields
        required = ['path', 'train', 'val', 'test', 'nc', 'names']
        missing = [f for f in required if f not in config]
        
        if missing:
            logger.error(f"  ❌ Missing fields: {missing}")
        else:
            logger.info(f"  ✓ All required fields present")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ YAML error: {str(e)}")
    
    # Check 3: Verify paths
    logger.info("\n[3] Verifying data paths...")
    checks_total += 1
    
    try:
        data_root = project_root / config['path']
        paths_valid = True
        total_images = 0
        
        for split in ['train', 'val', 'test']:
            split_path = data_root / config[split]
            if not split_path.exists():
                logger.error(f"  ❌ {split} path not found: {split_path}")
                paths_valid = False
            else:
                img_count = len(list(split_path.glob('*.jpg'))) + len(list(split_path.glob('*.png')))
                total_images += img_count
                logger.info(f"  ✓ {split}: {img_count} images")
        
        if paths_valid and total_images > 0:
            logger.info(f"  ✓ Total images: {total_images}")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Path verification error: {str(e)}")
    
    # Check 4: Verify label files
    logger.info("\n[4] Verifying label files...")
    checks_total += 1
    
    try:
        labels_valid = True
        total_labels = 0
        
        for split in ['train', 'val', 'test']:
            labels_dir = data_root / split / 'labels'
            label_count = len(list(labels_dir.glob('*.txt')))
            total_labels += label_count
            
            if label_count == 0:
                logger.error(f"  ❌ {split}: No label files found")
                labels_valid = False
            else:
                logger.info(f"  ✓ {split}: {label_count} labels")
        
        if labels_valid and total_labels > 0:
            logger.info(f"  ✓ Total annotations: {total_labels}")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Label verification error: {str(e)}")
    
    # Check 5: Verify class configuration
    logger.info("\n[5] Verifying class configuration...")
    checks_total += 1
    
    try:
        nc = config['nc']
        names = config['names']
        
        if len(names) != nc:
            logger.error(f"  ❌ Class count mismatch: nc={nc}, names={len(names)}")
        else:
            logger.info(f"  ✓ {nc} classes configured")
            for cid, cname in sorted(list(names.items())[:5]):
                logger.info(f"    {cid}: {cname}")
            if len(names) > 5:
                logger.info(f"    ... and {len(names) - 5} more")
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Class configuration error: {str(e)}")
    
    # Check 6: Python environment
    logger.info("\n[6] Verifying Python environment...")
    checks_total += 1
    
    try:
        import torch
        from ultralytics import YOLO
        import numpy as np
        import cv2
        
        logger.info(f"  ✓ PyTorch: {torch.__version__}")
        logger.info(f"  ✓ NumPy: {np.__version__}")
        logger.info(f"  ✓ OpenCV: {cv2.__version__}")
        logger.info(f"  ✓ YOLO: Available")
        checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Environment error: {str(e)}")
    
    # Check 7: Verify metadata
    logger.info("\n[7] Verifying metadata files...")
    checks_total += 1
    
    try:
        metadata_path = data_root / 'metadata.json'
        unif_report = data_root / 'unification_report.json'
        
        metadata_exists = metadata_path.exists()
        report_exists = unif_report.exists()
        
        if metadata_exists:
            logger.info(f"  ✓ metadata.json found")
        if report_exists:
            logger.info(f"  ✓ unification_report.json found")
        
        if metadata_exists or report_exists:
            checks_passed += 1
    
    except Exception as e:
        logger.error(f"  ❌ Metadata check error: {str(e)}")
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info(f"RESULTS: {checks_passed}/{checks_total} checks passed")
    logger.info("=" * 70)
    
    if checks_passed == checks_total:
        logger.info("\n✅ ALL CHECKS PASSED - READY TO TRAIN!")
        logger.info("\nNext command:")
        logger.info(f"  yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16")
        return True
    else:
        logger.error(f"\n❌ {checks_total - checks_passed} checks failed")
        logger.error("Please fix issues before training")
        logger.error("\nSee guides for troubleshooting:")
        logger.error("  • DATA_UNIFICATION_GUIDE.md")
        logger.error("  • DATA_YAML_GUIDE.md")
        logger.error("  • COMPLETE_DATA_PIPELINE.md")
        return False


if __name__ == "__main__":
    success = run_pre_training_check()
    sys.exit(0 if success else 1)
