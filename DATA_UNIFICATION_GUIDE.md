# Data Unification & Preprocessing Guide

## 🎯 Overview

This guide covers:
1. **Data Unification**: Merge multiple datasets (BNVD, TFP-BD, Poribohon-BD)
2. **Label Standardization**: Convert different label formats to unified YOLO format
3. **Class Mapping**: Map dataset-specific class IDs to standardized IMV-TES classes
4. **Data Validation**: Verify integrity after unification
5. **Final Configuration**: Generate data.yaml for YOLOv8 training

---

## 📊 Dataset Characteristics & Class Mapping

### BNVD Dataset
- **Source**: Kaggle (Bangladeshi Native Vehicle Dataset)
- **Total Images**: 17,000+
- **Classes**: 17 vehicle types
- **Original Format**: YOLO format (.txt files)
- **Annotation**: Already normalized bounding boxes

```
BNVD Classes:
0: Auto-rickshaw
1: Truck
2: Bus
3: Car
4: Motorcycle
5: CNG
6: Pickup
7: Minibus
8: Covered van
9: Ambulance
10: Tractor
11: Bicycle
12: Rickshaw
13: Human
14: Traffic sign
15: Traffic light
16: Road marking
```

### TFP-BD Dataset
- **Source**: Mendeley Data (Traffic Fine Prediction)
- **Total Images**: 5,000+
- **Classes**: 8 violation types
- **Original Format**: COCO JSON (.json)
- **Annotation**: Absolute pixel coordinates

```
TFP-BD Classes:
0: Helmet violation
1: Triple riding
2: Unauthorized number plate
3: Broken headlight
4: Broken taillight
5: No side mirror
6: Tinted glass
7: Modified silencer
```

### Poribohon-BD Dataset
- **Source**: Roboflow (Bangladesh Traffic Monitoring)
- **Total Images**: 9,000+
- **Classes**: 12 violation types
- **Original Format**: YOLO format (.txt files)
- **Annotation**: Normalized bounding boxes

```
Poribohon-BD Classes:
0: No helmet
1: Wrong helmet
2: Double riding
3: Triple riding
4: Two wheeler riding wrong lane
5: Parking wrong location
6: Unauthorized plate
7: Tinted glass
8: Modified silencer
9: Wrong side mirror
10: Broken signal light
11: Wrong turn signal
```

---

## 🔄 Unified Class Schema (IMV-TES Standard)

Create standardized class mapping for unified dataset:

```
UNIFIED IMV-TES CLASSES (20 classes):
 0: Helmet_violation        (combines: No helmet, Wrong helmet)
 1: Triple_riding           (combines: Triple riding, Double riding + extra)
 2: Unauthorized_plate      (combines: Unauthorized number plate)
 3: Broken_headlight        (BNVD + TFP-BD specific)
 4: Broken_taillight        (BNVD + TFP-BD specific)
 5: No_side_mirror          (combines: No side mirror, Wrong side mirror)
 6: Tinted_glass            (TFP-BD + Poribohon-BD)
 7: Modified_silencer       (TFP-BD + Poribohon-BD)
 8: Two_wheeler_wrong_lane  (Poribohon-BD specific)
 9: Parking_violation       (Poribohon-BD specific)
10: Wrong_turn_signal       (Poribohon-BD specific)
11: Auto_rickshaw          (BNVD vehicle class)
12: Truck                   (BNVD vehicle class)
13: Bus                     (BNVD vehicle class)
14: Car                     (BNVD vehicle class)
15: Motorcycle              (BNVD vehicle class)
16: CNG                     (BNVD vehicle class)
17: Bicycle                 (BNVD vehicle class)
18: Rickshaw                (BNVD vehicle class)
19: Human_detection         (BNVD vehicle class)
```

---

## 🔧 Data Unification Script

Create `scripts/unify_datasets.py`:

```python
#!/usr/bin/env python3
"""
Data Unification & Preprocessing Pipeline
Merges multiple datasets and standardizes all labels to unified class schema
"""

import os
import json
import shutil
import yaml
from pathlib import Path
from collections import defaultdict
import numpy as np
from typing import Dict, List, Tuple
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define unified class schema
UNIFIED_CLASSES = {
    0: 'Helmet_violation',
    1: 'Triple_riding',
    2: 'Unauthorized_plate',
    3: 'Broken_headlight',
    4: 'Broken_taillight',
    5: 'No_side_mirror',
    6: 'Tinted_glass',
    7: 'Modified_silencer',
    8: 'Two_wheeler_wrong_lane',
    9: 'Parking_violation',
    10: 'Wrong_turn_signal',
    11: 'Auto_rickshaw',
    12: 'Truck',
    13: 'Bus',
    14: 'Car',
    15: 'Motorcycle',
    16: 'CNG',
    17: 'Bicycle',
    18: 'Rickshaw',
    19: 'Human_detection',
}

# Dataset-specific class mappings
BNVD_MAPPING = {
    0: 11,   # Auto-rickshaw → Auto_rickshaw
    1: 12,   # Truck → Truck
    2: 13,   # Bus → Bus
    3: 14,   # Car → Car
    4: 15,   # Motorcycle → Motorcycle
    5: 16,   # CNG → CNG
    6: None, # Pickup → No mapping (vehicle type, not violation)
    7: None, # Minibus → No mapping
    8: None, # Covered van → No mapping
    9: None, # Ambulance → No mapping
    10: None,# Tractor → No mapping
    11: 17,  # Bicycle → Bicycle
    12: 18,  # Rickshaw → Rickshaw
    13: 19,  # Human → Human_detection
    14: None,# Traffic sign → No mapping
    15: None,# Traffic light → No mapping
    16: None,# Road marking → No mapping
}

TFP_BD_MAPPING = {
    0: 0,    # Helmet violation → Helmet_violation
    1: 1,    # Triple riding → Triple_riding
    2: 2,    # Unauthorized number plate → Unauthorized_plate
    3: 3,    # Broken headlight → Broken_headlight
    4: 4,    # Broken taillight → Broken_taillight
    5: 5,    # No side mirror → No_side_mirror
    6: 6,    # Tinted glass → Tinted_glass
    7: 7,    # Modified silencer → Modified_silencer
}

PORIBOHON_MAPPING = {
    0: 0,    # No helmet → Helmet_violation
    1: 0,    # Wrong helmet → Helmet_violation
    2: 1,    # Double riding → Triple_riding
    3: 1,    # Triple riding → Triple_riding
    4: 8,    # Two wheeler riding wrong lane → Two_wheeler_wrong_lane
    5: 9,    # Parking wrong location → Parking_violation
    6: 2,    # Unauthorized plate → Unauthorized_plate
    7: 6,    # Tinted glass → Tinted_glass
    8: 7,    # Modified silencer → Modified_silencer
    9: 5,    # Wrong side mirror → No_side_mirror
    10: 10,  # Broken signal light → Wrong_turn_signal
    11: 10,  # Wrong turn signal → Wrong_turn_signal
}


class DataUnifier:
    """Unify multiple datasets with standardized labels"""
    
    def __init__(self, output_dir='data/unified'):
        """
        Initialize unifier
        
        Args:
            output_dir: Output directory for unified dataset
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.images_dir = self.output_dir / 'images'
        self.labels_dir = self.output_dir / 'labels'
        self.images_dir.mkdir(exist_ok=True)
        self.labels_dir.mkdir(exist_ok=True)
        
        # Statistics
        self.stats = defaultdict(int)
        self.class_distribution = defaultdict(int)
        
        logger.info(f"✓ DataUnifier initialized: {self.output_dir}")
    
    def process_bnvd_dataset(self, bnvd_dir):
        """
        Process BNVD dataset (already in YOLO format)
        
        Args:
            bnvd_dir: Path to BNVD dataset directory
        """
        logger.info("\n[1] Processing BNVD Dataset...")
        
        bnvd_path = Path(bnvd_dir)
        images_src = bnvd_path / 'images'
        labels_src = bnvd_path / 'labels'
        
        if not images_src.exists() or not labels_src.exists():
            logger.warning(f"  ⚠ BNVD structure not found. Expected: {images_src}, {labels_src}")
            return
        
        processed = 0
        skipped = 0
        
        # Process each image
        for image_file in images_src.glob('*.jpg'):
            label_file = labels_src / f"{image_file.stem}.txt"
            
            if not label_file.exists():
                skipped += 1
                continue
            
            # Read original labels
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            # Convert labels
            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                orig_class_id = int(parts[0])
                
                # Map to unified class
                unified_class_id = BNVD_MAPPING.get(orig_class_id)
                
                if unified_class_id is None:
                    continue  # Skip unmapped classes
                
                # Keep original bbox coordinates (already normalized)
                bbox = ' '.join(parts[1:5])
                converted_lines.append(f"{unified_class_id} {bbox}\n")
                self.class_distribution[unified_class_id] += 1
            
            if converted_lines:
                # Copy image
                dest_image = self.images_dir / image_file.name
                shutil.copy2(image_file, dest_image)
                
                # Save converted labels
                dest_label = self.labels_dir / f"{image_file.stem}.txt"
                with open(dest_label, 'w') as f:
                    f.writelines(converted_lines)
                
                processed += 1
                self.stats['bnvd_images'] += 1
        
        logger.info(f"  ✓ BNVD: {processed} images processed, {skipped} skipped")
    
    def process_tfp_bd_dataset(self, tfp_dir):
        """
        Process TFP-BD dataset (COCO JSON format → YOLO format)
        
        Args:
            tfp_dir: Path to TFP-BD dataset directory
        """
        logger.info("\n[2] Processing TFP-BD Dataset...")
        
        tfp_path = Path(tfp_dir)
        images_dir = tfp_path / 'images'
        
        # Find COCO JSON annotation file
        json_files = list(tfp_path.glob('*.json'))
        if not json_files:
            logger.warning(f"  ⚠ No JSON annotations found in {tfp_path}")
            return
        
        json_file = json_files[0]
        
        # Load COCO annotations
        with open(json_file, 'r') as f:
            coco_data = json.load(f)
        
        # Build lookup tables
        img_by_id = {img['id']: img for img in coco_data['images']}
        
        # Group annotations by image
        anns_by_img = defaultdict(list)
        for ann in coco_data['annotations']:
            anns_by_img[ann['image_id']].append(ann)
        
        processed = 0
        
        # Process each image
        for img_id, image_info in img_by_id.items():
            image_file = images_dir / image_info['file_name']
            
            if not image_file.exists():
                continue
            
            # Get image dimensions for normalization
            img_width = image_info['width']
            img_height = image_info['height']
            
            # Convert annotations to YOLO format
            yolo_lines = []
            for ann in anns_by_img.get(img_id, []):
                class_id = ann['category_id']
                bbox = ann['bbox']  # [x, y, width, height] in absolute pixels
                
                # Map to unified class
                unified_class_id = TFP_BD_MAPPING.get(class_id)
                
                if unified_class_id is None:
                    continue
                
                # Convert to YOLO format (normalized center coordinates)
                x = bbox[0] + bbox[2] / 2
                y = bbox[1] + bbox[3] / 2
                w = bbox[2]
                h = bbox[3]
                
                x_norm = x / img_width
                y_norm = y / img_height
                w_norm = w / img_width
                h_norm = h / img_height
                
                # Clamp to [0, 1]
                x_norm = max(0, min(1, x_norm))
                y_norm = max(0, min(1, y_norm))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))
                
                yolo_lines.append(f"{unified_class_id} {x_norm} {y_norm} {w_norm} {h_norm}\n")
                self.class_distribution[unified_class_id] += 1
            
            if yolo_lines:
                # Copy image
                dest_image = self.images_dir / image_file.name
                shutil.copy2(image_file, dest_image)
                
                # Save YOLO labels
                dest_label = self.labels_dir / f"{image_file.stem}.txt"
                with open(dest_label, 'w') as f:
                    f.writelines(yolo_lines)
                
                processed += 1
                self.stats['tfpbd_images'] += 1
        
        logger.info(f"  ✓ TFP-BD: {processed} images processed")
    
    def process_poribohon_dataset(self, poribohon_dir):
        """
        Process Poribohon-BD dataset (already in YOLO format)
        
        Args:
            poribohon_dir: Path to Poribohon-BD dataset directory
        """
        logger.info("\n[3] Processing Poribohon-BD Dataset...")
        
        poribohon_path = Path(poribohon_dir)
        images_src = poribohon_path / 'images'
        labels_src = poribohon_path / 'labels'
        
        if not images_src.exists() or not labels_src.exists():
            logger.warning(f"  ⚠ Poribohon structure not found. Expected: {images_src}, {labels_src}")
            return
        
        processed = 0
        skipped = 0
        
        # Process each image
        for image_file in images_src.glob('*.jpg'):
            label_file = labels_src / f"{image_file.stem}.txt"
            
            if not label_file.exists():
                skipped += 1
                continue
            
            # Read original labels
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            # Convert labels
            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                orig_class_id = int(parts[0])
                
                # Map to unified class
                unified_class_id = PORIBOHON_MAPPING.get(orig_class_id)
                
                if unified_class_id is None:
                    continue  # Skip unmapped classes
                
                # Keep original bbox coordinates (already normalized)
                bbox = ' '.join(parts[1:5])
                converted_lines.append(f"{unified_class_id} {bbox}\n")
                self.class_distribution[unified_class_id] += 1
            
            if converted_lines:
                # Copy image
                dest_image = self.images_dir / image_file.name
                shutil.copy2(image_file, dest_image)
                
                # Save converted labels
                dest_label = self.labels_dir / f"{image_file.stem}.txt"
                with open(dest_label, 'w') as f:
                    f.writelines(converted_lines)
                
                processed += 1
                self.stats['poribohon_images'] += 1
        
        logger.info(f"  ✓ Poribohon-BD: {processed} images processed, {skipped} skipped")
    
    def deduplicate_images(self):
        """
        Remove duplicate images (same image in multiple datasets)
        Uses image file hash for comparison
        """
        logger.info("\n[4] Deduplicating Images...")
        
        import hashlib
        
        file_hashes = {}
        duplicates = []
        
        for image_file in self.images_dir.glob('*.jpg'):
            # Calculate file hash
            with open(image_file, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            
            if file_hash in file_hashes:
                duplicates.append(image_file)
                logger.debug(f"  Found duplicate: {image_file.name}")
            else:
                file_hashes[file_hash] = image_file
        
        # Remove duplicates
        for dup_file in duplicates:
            label_file = self.labels_dir / f"{dup_file.stem}.txt"
            dup_file.unlink()
            if label_file.exists():
                label_file.unlink()
            self.stats['duplicates_removed'] += 1
        
        logger.info(f"  ✓ Removed {len(duplicates)} duplicate images")
    
    def create_train_val_test_splits(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Create train/val/test splits
        
        Args:
            train_ratio: Training set ratio (default 70%)
            val_ratio: Validation set ratio (default 15%)
            test_ratio: Test set ratio (default 15%)
        """
        logger.info("\n[5] Creating Train/Val/Test Splits...")
        
        # Create split directories
        splits = {}
        for split in ['train', 'val', 'test']:
            split_dir = self.output_dir / split
            split_dir.mkdir(exist_ok=True)
            
            (split_dir / 'images').mkdir(exist_ok=True)
            (split_dir / 'labels').mkdir(exist_ok=True)
            splits[split] = split_dir
        
        # Get all images
        all_images = sorted(list(self.images_dir.glob('*.jpg')))
        
        # Shuffle
        np.random.seed(42)  # For reproducibility
        indices = np.random.permutation(len(all_images))
        
        # Calculate split points
        train_idx = int(len(all_images) * train_ratio)
        val_idx = train_idx + int(len(all_images) * val_ratio)
        
        train_images = [all_images[i] for i in indices[:train_idx]]
        val_images = [all_images[i] for i in indices[train_idx:val_idx]]
        test_images = [all_images[i] for i in indices[val_idx:]]
        
        split_mapping = {
            'train': train_images,
            'val': val_images,
            'test': test_images,
        }
        
        # Move files to split directories
        for split, images in split_mapping.items():
            for image_file in images:
                label_file = self.labels_dir / f"{image_file.stem}.txt"
                
                # Move image
                dest_image = splits[split] / 'images' / image_file.name
                shutil.move(str(image_file), str(dest_image))
                
                # Move label
                if label_file.exists():
                    dest_label = splits[split] / 'labels' / label_file.name
                    shutil.move(str(label_file), str(dest_label))
                
                self.stats[f'{split}_images'] += 1
        
        logger.info(f"  ✓ Train: {len(train_images)} | Val: {len(val_images)} | Test: {len(test_images)}")
    
    def generate_statistics_report(self):
        """Generate dataset statistics report"""
        logger.info("\n[6] Generating Statistics Report...")
        
        report = {
            'timestamp': str(Path.cwd()),
            'total_images': sum([v for k, v in self.stats.items() if 'images' in k]),
            'datasets': {
                'bnvd': self.stats.get('bnvd_images', 0),
                'tfp_bd': self.stats.get('tfpbd_images', 0),
                'poribohon': self.stats.get('poribohon_images', 0),
            },
            'splits': {
                'train': self.stats.get('train_images', 0),
                'val': self.stats.get('val_images', 0),
                'test': self.stats.get('test_images', 0),
            },
            'class_distribution': dict(self.class_distribution),
            'duplicates_removed': self.stats.get('duplicates_removed', 0),
        }
        
        # Save JSON report
        report_path = self.output_dir / 'unification_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        logger.info("\n" + "=" * 70)
        logger.info("DATASET UNIFICATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"\nTotal images: {report['total_images']}")
        logger.info(f"\nDataset contribution:")
        for dataset, count in report['datasets'].items():
            pct = (count / report['total_images'] * 100) if report['total_images'] > 0 else 0
            logger.info(f"  • {dataset}: {count} ({pct:.1f}%)")
        
        logger.info(f"\nTrain/Val/Test split:")
        for split, count in report['splits'].items():
            pct = (count / report['total_images'] * 100) if report['total_images'] > 0 else 0
            logger.info(f"  • {split}: {count} ({pct:.1f}%)")
        
        logger.info(f"\nClass distribution:")
        for class_id in sorted(self.class_distribution.keys()):
            class_name = UNIFIED_CLASSES[class_id]
            count = self.class_distribution[class_id]
            logger.info(f"  {class_id:2d}. {class_name:25s}: {count:6d} annotations")
        
        logger.info(f"\nDuplicates removed: {report['duplicates_removed']}")
        logger.info(f"\n✓ Report saved: {report_path}")
        
        return report
    
    def run_full_pipeline(self, bnvd_dir=None, tfp_dir=None, poribohon_dir=None):
        """
        Run complete unification pipeline
        
        Args:
            bnvd_dir: Path to BNVD dataset
            tfp_dir: Path to TFP-BD dataset
            poribohon_dir: Path to Poribohon-BD dataset
        """
        logger.info("\n" + "=" * 70)
        logger.info("🚀 STARTING DATA UNIFICATION PIPELINE")
        logger.info("=" * 70)
        
        try:
            # Process datasets
            if bnvd_dir:
                self.process_bnvd_dataset(bnvd_dir)
            if tfp_dir:
                self.process_tfp_bd_dataset(tfp_dir)
            if poribohon_dir:
                self.process_poribohon_dataset(poribohon_dir)
            
            # Deduplicate
            self.deduplicate_images()
            
            # Create splits
            self.create_train_val_test_splits()
            
            # Generate report
            self.generate_statistics_report()
            
            logger.info("\n" + "=" * 70)
            logger.info("✅ UNIFICATION PIPELINE COMPLETE")
            logger.info("=" * 70)
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {str(e)}")
            raise


if __name__ == "__main__":
    import sys
    
    # Configuration
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    
    bnvd_dir = project_root / "data/raw/bnvd"
    tfp_dir = project_root / "data/raw/tfp-bd"
    poribohon_dir = project_root / "data/raw/poribohon-bd"
    
    # Run unification
    unifier = DataUnifier(output_dir=str(project_root / "data/unified"))
    unifier.run_full_pipeline(
        bnvd_dir=str(bnvd_dir) if bnvd_dir.exists() else None,
        tfp_dir=str(tfp_dir) if tfp_dir.exists() else None,
        poribohon_dir=str(poribohon_dir) if poribohon_dir.exists() else None,
    )
```

---

## 🔍 Label Standardization Details

### YOLO Format Specification

```
Each image has a corresponding .txt file with:
• One line per object
• Format: <class_id> <x_center> <y_center> <width> <height>
• All coordinates normalized to [0, 1]

Example:
0 0.5 0.5 0.3 0.4    # Helmet violation at center, 30% width, 40% height
15 0.2 0.8 0.1 0.15  # Motorcycle at left-bottom
```

### Coordinate Conversion

**From COCO format (absolute pixels to YOLO normalized)**:
```python
# COCO: [x, y, width, height] in absolute pixels
# YOLO: [x_center, y_center, width, height] normalized to [0, 1]

x_center = (bbox_x + bbox_width / 2) / image_width
y_center = (bbox_y + bbox_height / 2) / image_height
width_norm = bbox_width / image_width
height_norm = bbox_height / image_height
```

---

## ✅ Validation Script

Create `scripts/validate_unified_dataset.py`:

```python
#!/usr/bin/env python3
"""
Validate unified dataset integrity
"""

import os
import logging
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_unified_dataset(data_dir='data/unified'):
    """Validate unified dataset"""
    
    logger.info("\n" + "=" * 70)
    logger.info("VALIDATING UNIFIED DATASET")
    logger.info("=" * 70)
    
    data_path = Path(data_dir)
    
    issues = []
    total_images = 0
    total_labels = 0
    
    for split in ['train', 'val', 'test']:
        split_dir = data_path / split
        
        if not split_dir.exists():
            logger.warning(f"  ⚠ {split} split not found")
            continue
        
        images_dir = split_dir / 'images'
        labels_dir = split_dir / 'labels'
        
        if not images_dir.exists():
            logger.error(f"  ❌ Images directory missing: {images_dir}")
            issues.append(f"Missing images dir: {split}")
            continue
        
        # Check image-label pairs
        image_files = sorted(list(images_dir.glob('*.jpg')))
        
        logger.info(f"\n  [{split.upper()}] Validating...")
        logger.info(f"    • Images: {len(image_files)}")
        total_images += len(image_files)
        
        missing_labels = 0
        invalid_labels = 0
        label_count = 0
        
        for image_file in image_files:
            label_file = labels_dir / f"{image_file.stem}.txt"
            
            if not label_file.exists():
                missing_labels += 1
                continue
            
            # Validate label format
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                label_count += len(lines)
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        invalid_labels += 1
                        continue
                    
                    # Check values
                    class_id = int(parts[0])
                    coords = [float(x) for x in parts[1:5]]
                    
                    if not (0 <= class_id < 20):
                        invalid_labels += 1
                    
                    for coord in coords:
                        if not (0 <= coord <= 1):
                            invalid_labels += 1
            
            except Exception as e:
                invalid_labels += 1
        
        logger.info(f"    • Labels: {label_count}")
        logger.info(f"    • Missing labels: {missing_labels}")
        logger.info(f"    • Invalid labels: {invalid_labels}")
        
        total_labels += label_count
        
        if missing_labels > 0 or invalid_labels > 0:
            issues.append(f"{split}: {missing_labels} missing, {invalid_labels} invalid")
    
    # Summary
    logger.info(f"\n" + "=" * 70)
    if issues:
        logger.error("❌ VALIDATION FAILED - Issues found:")
        for issue in issues:
            logger.error(f"  • {issue}")
    else:
        logger.info("✅ VALIDATION PASSED - Dataset is valid!")
        logger.info(f"  • Total images: {total_images}")
        logger.info(f"  • Total annotations: {total_labels}")
    
    logger.info("=" * 70)


if __name__ == "__main__":
    validate_unified_dataset()
```

Run validation:

```bash
python scripts/validate_unified_dataset.py
```

---

## 📋 Expected Output Structure

After unification:

```
data/unified/
├── train/
│   ├── images/
│   │   ├── img_0001.jpg
│   │   └── ... (12,250 images, 70%)
│   └── labels/
│       ├── img_0001.txt
│       └── ... (corresponding .txt files)
├── val/
│   ├── images/
│   │   └── ... (2,625 images, 15%)
│   └── labels/
│       └── ...
├── test/
│   ├── images/
│   │   └── ... (2,625 images, 15%)
│   └── labels/
│       └── ...
└── unification_report.json
```

---

## 🚀 Complete Unification Workflow

```bash
# Step 1: Run unification pipeline
cd c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System
conda activate imv-tes

python scripts/unify_datasets.py

# Step 2: Validate output
python scripts/validate_unified_dataset.py

# Step 3: Review statistics report
type data/unified/unification_report.json
```

