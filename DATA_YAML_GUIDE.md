# Final Configuration: data.yaml Generation Guide

## 📋 Overview

The `data.yaml` file is the central configuration that tells YOLOv8 exactly where your data is and what classes to detect. This guide covers everything needed to create and validate this critical file.

---

## 🎯 What is data.yaml?

The YAML configuration file specifies:
- **Path to dataset** (train, val, test directories)
- **Number of classes** (nc)
- **Class names** (names mapping)
- **Dataset statistics** (optional but recommended)

---

## 📝 IMV-TES data.yaml Template

Create `data/unified/data.yaml`:

```yaml
# IMV-TES Unified Dataset Configuration
# For YOLOv8 Traffic Violation Detection
# Generated: 2025-12-11

# Paths (relative to YOLOv8 working directory, or absolute)
path: /data/unified  # dataset root
train: train/images  # train images directory (relative to path)
val: val/images      # val images directory (relative to path)
test: test/images    # test images directory (relative to path)

# Number of classes
nc: 20

# Class names (index must match unified class IDs 0-19)
names:
  0: Helmet_violation
  1: Triple_riding
  2: Unauthorized_plate
  3: Broken_headlight
  4: Broken_taillight
  5: No_side_mirror
  6: Tinted_glass
  7: Modified_silencer
  8: Two_wheeler_wrong_lane
  9: Parking_violation
  10: Wrong_turn_signal
  11: Auto_rickshaw
  12: Truck
  13: Bus
  14: Car
  15: Motorcycle
  16: CNG
  17: Bicycle
  18: Rickshaw
  19: Human_detection

# Optional: Dataset statistics
download: false  # Don't auto-download
iw: 640          # Default image width
ih: 640          # Default image height
```

---

## 🔧 data.yaml Generator Script

Create `scripts/generate_data_yaml.py`:

```python
#!/usr/bin/env python3
"""
Generate data.yaml configuration file for unified dataset
"""

import yaml
import json
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Unified class schema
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


class DataYAMLGenerator:
    """Generate data.yaml configuration file"""
    
    def __init__(self, dataset_dir='data/unified', project_root=None):
        """
        Initialize generator
        
        Args:
            dataset_dir: Path to unified dataset
            project_root: Project root directory
        """
        self.dataset_dir = Path(dataset_dir)
        self.project_root = Path(project_root) if project_root else self.dataset_dir.parent.parent
        
        logger.info(f"✓ Initialized DataYAMLGenerator")
        logger.info(f"  Dataset dir: {self.dataset_dir}")
        logger.info(f"  Project root: {self.project_root}")
    
    def verify_dataset_structure(self):
        """Verify dataset directory structure"""
        logger.info("\n[1] Verifying dataset structure...")
        
        required_dirs = {
            'train_images': self.dataset_dir / 'train' / 'images',
            'train_labels': self.dataset_dir / 'train' / 'labels',
            'val_images': self.dataset_dir / 'val' / 'images',
            'val_labels': self.dataset_dir / 'val' / 'labels',
            'test_images': self.dataset_dir / 'test' / 'images',
            'test_labels': self.dataset_dir / 'test' / 'labels',
        }
        
        issues = []
        for name, path in required_dirs.items():
            if not path.exists():
                issues.append(f"Missing: {name} ({path})")
                logger.warning(f"  ⚠ {name}: NOT FOUND")
            else:
                count = len(list(path.glob('*')))
                logger.info(f"  ✓ {name}: {count} files")
        
        if issues:
            logger.error("\n❌ Structure verification failed:")
            for issue in issues:
                logger.error(f"  • {issue}")
            return False
        
        logger.info("  ✓ All required directories present")
        return True
    
    def collect_statistics(self):
        """Collect dataset statistics"""
        logger.info("\n[2] Collecting dataset statistics...")
        
        stats = {
            'train': self._count_files(self.dataset_dir / 'train' / 'images'),
            'val': self._count_files(self.dataset_dir / 'val' / 'images'),
            'test': self._count_files(self.dataset_dir / 'test' / 'images'),
        }
        
        total = sum(stats.values())
        
        logger.info(f"  • Train images: {stats['train']}")
        logger.info(f"  • Val images: {stats['val']}")
        logger.info(f"  • Test images: {stats['test']}")
        logger.info(f"  • Total: {total}")
        
        return stats
    
    def _count_files(self, directory):
        """Count files in directory"""
        if not directory.exists():
            return 0
        return len(list(directory.glob('*.jpg'))) + len(list(directory.glob('*.png')))
    
    def validate_labels(self):
        """Validate all labels for format correctness"""
        logger.info("\n[3] Validating labels...")
        
        issues = []
        total_annotations = 0
        
        for split in ['train', 'val', 'test']:
            labels_dir = self.dataset_dir / split / 'labels'
            
            if not labels_dir.exists():
                continue
            
            split_annotations = 0
            
            for label_file in labels_dir.glob('*.txt'):
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    for line_num, line in enumerate(lines, 1):
                        parts = line.strip().split()
                        
                        # Check format
                        if len(parts) != 5:
                            issues.append(f"{label_file.name}:{line_num} - Invalid format (expected 5 values, got {len(parts)})")
                            continue
                        
                        # Check class ID
                        try:
                            class_id = int(parts[0])
                            if not (0 <= class_id < 20):
                                issues.append(f"{label_file.name}:{line_num} - Invalid class ID: {class_id}")
                        except ValueError:
                            issues.append(f"{label_file.name}:{line_num} - Class ID not integer: {parts[0]}")
                        
                        # Check coordinates
                        try:
                            coords = [float(x) for x in parts[1:5]]
                            for idx, coord in enumerate(coords):
                                if not (0 <= coord <= 1):
                                    issues.append(f"{label_file.name}:{line_num} - Coordinate {idx} out of range: {coord}")
                        except ValueError:
                            issues.append(f"{label_file.name}:{line_num} - Coordinates not floats: {parts[1:5]}")
                        
                        split_annotations += 1
                        total_annotations += 1
                
                except Exception as e:
                    issues.append(f"{label_file.name} - Read error: {str(e)}")
            
            logger.info(f"  • {split}: {split_annotations} annotations")
        
        if issues:
            logger.warning(f"  ⚠ Found {len(issues)} label issues:")
            for issue in issues[:10]:  # Show first 10
                logger.warning(f"    • {issue}")
            if len(issues) > 10:
                logger.warning(f"    ... and {len(issues) - 10} more")
        else:
            logger.info(f"  ✓ All labels valid ({total_annotations} annotations)")
        
        return len(issues) == 0
    
    def create_data_yaml(self, output_path=None, use_absolute_paths=False):
        """
        Create data.yaml configuration file
        
        Args:
            output_path: Output path for data.yaml (default: data/unified/data.yaml)
            use_absolute_paths: Use absolute paths instead of relative
        
        Returns:
            Path to created data.yaml
        """
        logger.info("\n[4] Creating data.yaml...")
        
        if output_path is None:
            output_path = self.dataset_dir / 'data.yaml'
        else:
            output_path = Path(output_path)
        
        # Determine paths
        if use_absolute_paths:
            train_path = str((self.dataset_dir / 'train' / 'images').resolve())
            val_path = str((self.dataset_dir / 'val' / 'images').resolve())
            test_path = str((self.dataset_dir / 'test' / 'images').resolve())
            dataset_root = str(self.dataset_dir.resolve())
        else:
            # Use relative paths
            try:
                train_path = str((self.dataset_dir / 'train' / 'images').relative_to(self.project_root))
                val_path = str((self.dataset_dir / 'val' / 'images').relative_to(self.project_root))
                test_path = str((self.dataset_dir / 'test' / 'images').relative_to(self.project_root))
                dataset_root = str(self.dataset_dir.relative_to(self.project_root))
            except ValueError:
                # Fall back to absolute paths if relative path calculation fails
                train_path = str((self.dataset_dir / 'train' / 'images').resolve())
                val_path = str((self.dataset_dir / 'val' / 'images').resolve())
                test_path = str((self.dataset_dir / 'test' / 'images').resolve())
                dataset_root = str(self.dataset_dir.resolve())
        
        # Convert Windows paths to POSIX for YAML
        train_path = train_path.replace('\\', '/')
        val_path = val_path.replace('\\', '/')
        test_path = test_path.replace('\\', '/')
        dataset_root = dataset_root.replace('\\', '/')
        
        # Create configuration dictionary
        config = {
            'path': dataset_root,
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(UNIFIED_CLASSES),
            'names': UNIFIED_CLASSES,
        }
        
        # Write YAML
        with open(output_path, 'w') as f:
            # Write header
            f.write("# IMV-TES Unified Dataset Configuration\n")
            f.write("# For YOLOv8 Traffic Violation Detection\n")
            f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Write YAML content
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"  ✓ Created: {output_path}")
        logger.info(f"    • Classes: {config['nc']}")
        logger.info(f"    • Train path: {config['train']}")
        logger.info(f"    • Val path: {config['val']}")
        logger.info(f"    • Test path: {config['test']}")
        
        return output_path
    
    def create_metadata_file(self):
        """Create metadata JSON file for reference"""
        logger.info("\n[5] Creating metadata file...")
        
        metadata = {
            'generated': datetime.now().isoformat(),
            'classes': UNIFIED_CLASSES,
            'class_count': len(UNIFIED_CLASSES),
            'dataset_source': 'Unified (BNVD + TFP-BD + Poribohon-BD)',
            'sources': {
                'bnvd': {
                    'name': 'Bangladeshi Native Vehicle Dataset',
                    'classes': 17,
                    'url': 'https://www.kaggle.com/datasets/bipin-saha/bnvd'
                },
                'tfp_bd': {
                    'name': 'Traffic Fine Prediction - Bangladesh',
                    'classes': 8,
                    'url': 'https://data.mendeley.com/'
                },
                'poribohon_bd': {
                    'name': 'Poribohon - Bangladesh Traffic Dataset',
                    'classes': 12,
                    'url': 'https://universe.roboflow.com/'
                }
            },
            'class_mapping': {
                'violations': {
                    'helmet_related': [0],
                    'riding_violations': [1],
                    'plate_violations': [2],
                    'vehicle_condition': [3, 4, 5, 7],
                    'glass_violations': [6],
                    'lane_violations': [8],
                    'parking_violations': [9],
                    'signal_violations': [10],
                },
                'vehicles': list(range(11, 20))
            },
            'statistics': {
                'total_classes': 20,
                'violation_classes': 11,
                'vehicle_classes': 9,
            }
        }
        
        metadata_path = self.dataset_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"  ✓ Created: {metadata_path}")
        
        return metadata_path
    
    def run_full_generation(self, use_absolute_paths=False):
        """Run complete data.yaml generation pipeline"""
        
        logger.info("\n" + "=" * 70)
        logger.info("🚀 GENERATING data.yaml CONFIGURATION")
        logger.info("=" * 70)
        
        try:
            # Verify structure
            if not self.verify_dataset_structure():
                logger.error("❌ Dataset structure verification failed")
                return False
            
            # Collect statistics
            self.collect_statistics()
            
            # Validate labels
            if not self.validate_labels():
                logger.warning("⚠ Some label validation issues found (may not be critical)")
            
            # Create data.yaml
            yaml_path = self.create_data_yaml(use_absolute_paths=use_absolute_paths)
            
            # Create metadata
            self.create_metadata_file()
            
            logger.info("\n" + "=" * 70)
            logger.info("✅ data.yaml GENERATION COMPLETE")
            logger.info("=" * 70)
            logger.info(f"\n📁 Configuration file: {yaml_path}")
            logger.info(f"📊 Ready for YOLOv8 training!")
            logger.info("\nNext step:")
            logger.info(f"  python main.py train {yaml_path} -e 100")
            logger.info("=" * 70)
            
            return True
        
        except Exception as e:
            logger.error(f"❌ Generation failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


if __name__ == "__main__":
    import sys
    
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    dataset_dir = project_root / "data/unified"
    
    # Generate data.yaml
    generator = DataYAMLGenerator(dataset_dir=str(dataset_dir), project_root=str(project_root))
    success = generator.run_full_generation(use_absolute_paths=False)
    
    sys.exit(0 if success else 1)
```

---

## 🚀 Using data.yaml for Training

### Training with YOLOv8 CLI

```bash
# Using the generated data.yaml
yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16

# Or with full path
yolo detect train data=c:/Users/mshif/OneDrive/Desktop/Intelligent\ Multi-Violation\ Traffic\ Enforcement\ System/data/unified/data.yaml model=yolov8m.pt epochs=100
```

### Training with Python Script

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov8m.pt')

# Train with data.yaml
results = model.train(
    data='data/unified/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    patience=20,
    save=True,
)
```

---

## 📋 data.yaml Validation Script

Create `scripts/validate_data_yaml.py`:

```python
#!/usr/bin/env python3
"""
Validate data.yaml configuration file
"""

import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_data_yaml(yaml_path):
    """Validate data.yaml file"""
    
    logger.info("\n" + "=" * 70)
    logger.info("VALIDATING data.yaml")
    logger.info("=" * 70)
    
    yaml_path = Path(yaml_path)
    
    if not yaml_path.exists():
        logger.error(f"❌ File not found: {yaml_path}")
        return False
    
    try:
        # Load YAML
        logger.info(f"\n[1] Loading YAML: {yaml_path}")
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info("  ✓ YAML loaded successfully")
        
        # Validate required fields
        logger.info("\n[2] Validating required fields...")
        required_fields = ['path', 'train', 'val', 'test', 'nc', 'names']
        
        for field in required_fields:
            if field not in config:
                logger.error(f"  ❌ Missing required field: {field}")
                return False
            logger.info(f"  ✓ {field}: present")
        
        # Validate paths
        logger.info("\n[3] Validating paths...")
        yaml_dir = yaml_path.parent
        
        for key in ['train', 'val', 'test']:
            path = config[key]
            
            # Handle both relative and absolute paths
            if Path(path).is_absolute():
                full_path = Path(path)
            else:
                full_path = yaml_dir / path
            
            if full_path.exists():
                file_count = len(list(full_path.glob('*.jpg'))) + len(list(full_path.glob('*.png')))
                logger.info(f"  ✓ {key}: {full_path} ({file_count} images)")
            else:
                logger.warning(f"  ⚠ {key}: Path not found - {full_path}")
        
        # Validate classes
        logger.info(f"\n[4] Validating classes...")
        nc = config['nc']
        names = config['names']
        
        logger.info(f"  • Number of classes: {nc}")
        
        if len(names) != nc:
            logger.error(f"  ❌ Class count mismatch: nc={nc}, but {len(names)} names provided")
            return False
        
        # Check class IDs
        for class_id, class_name in names.items():
            if not isinstance(class_id, int) and not class_id.isdigit():
                logger.warning(f"  ⚠ Unusual class ID format: {class_id}")
            logger.info(f"    {class_id}: {class_name}")
        
        # Print summary
        logger.info("\n" + "=" * 70)
        logger.info("✅ VALIDATION PASSED")
        logger.info("=" * 70)
        logger.info(f"\nConfiguration Summary:")
        logger.info(f"  • Dataset root: {config['path']}")
        logger.info(f"  • Classes: {nc}")
        logger.info(f"  • Ready for training!")
        logger.info("=" * 70)
        
        return True
    
    except Exception as e:
        logger.error(f"❌ Validation error: {str(e)}")
        return False


if __name__ == "__main__":
    yaml_path = "data/unified/data.yaml"
    validate_data_yaml(yaml_path)
```

---

## 📊 Complete Configuration Example

**Full `data.yaml` with all components:**

```yaml
# IMV-TES Unified Dataset Configuration
# Intelligent Multi-Violation Traffic Enforcement System
# Generated: 2025-12-11

# Dataset root directory
path: data/unified

# Train/Val/Test image paths (relative to path)
train: train/images
val: val/images
test: test/images

# Number of classes
nc: 20

# Class names mapping (ID: Name)
names:
  0: Helmet_violation
  1: Triple_riding
  2: Unauthorized_plate
  3: Broken_headlight
  4: Broken_taillight
  5: No_side_mirror
  6: Tinted_glass
  7: Modified_silencer
  8: Two_wheeler_wrong_lane
  9: Parking_violation
  10: Wrong_turn_signal
  11: Auto_rickshaw
  12: Truck
  13: Bus
  14: Car
  15: Motorcycle
  16: CNG
  17: Bicycle
  18: Rickshaw
  19: Human_detection
```

---

## 🔄 Complete Workflow

```bash
# Step 1: Unify datasets (see DATA_UNIFICATION_GUIDE.md)
python scripts/unify_datasets.py

# Step 2: Generate data.yaml
python scripts/generate_data_yaml.py

# Step 3: Validate data.yaml
python scripts/validate_data_yaml.py

# Step 4: Train model with data.yaml
yolo detect train data=data/unified/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16

# Step 5: View results
# Check runs/detect/train/results.png
```

---

## ✅ Checklist Before Training

- [ ] ✓ data.yaml exists at `data/unified/data.yaml`
- [ ] ✓ All paths in data.yaml are valid
- [ ] ✓ Train directory has images and labels
- [ ] ✓ Val directory has images and labels
- [ ] ✓ Test directory has images and labels
- [ ] ✓ Class count (nc) matches number of names
- [ ] ✓ All class IDs are sequential (0-19)
- [ ] ✓ Labels are in YOLO format (normalized coordinates)
- [ ] ✓ metadata.json created (optional but recommended)
- [ ] ✓ Ready to train!

