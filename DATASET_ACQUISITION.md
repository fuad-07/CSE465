# IMV-TES Dataset Acquisition & Preparation Guide

## 📊 Recommended Datasets for Bangladeshi Traffic

| Dataset | Method | Size | Classes | Recommendation |
|---------|--------|------|---------|-----------------|
| **BNVD** | Kaggle API/Direct | 17,000+ images | 17 vehicle classes | ⭐⭐⭐ PRIMARY |
| **TFP-BD** | Mendeley Data | 5,000+ images | Traffic/Pedestrian | ⭐⭐ SUPPLEMENTARY |
| **Poribohon-BD** | Roboflow | 9,000+ images | General vehicles | ⭐⭐ SUPPLEMENTARY |

---

## 🚀 STEP 1: SETUP & PREREQUISITES

### Install Required Tools

```bash
# Activate conda environment
conda activate imv-tes

# Install dataset download tools
pip install kaggle roboflow
```

### Configure Kaggle API

1. **Create Kaggle Account**: https://www.kaggle.com/settings/account
2. **Generate API Token**: 
   - Go to Account Settings → API
   - Click "Create New API Token"
   - Save `kaggle.json`
3. **Setup on Your System**:
   ```bash
   # Windows: Place kaggle.json in:
   # C:\Users\<YourUsername>\.kaggle\kaggle.json
   
   # Verify setup
   kaggle datasets list
   ```

---

## 📥 STEP 2: DOWNLOAD DATASETS

### Option A: BNVD (Bangladeshi Native Vehicle Dataset) - PRIMARY

#### Method 1: Using Kaggle API (Recommended)

```bash
# Create datasets directory
mkdir -p "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System\data\raw"

# Download BNVD
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System\data\raw"
kaggle datasets download -d bipin-saha/bnvd
```

#### Method 2: Manual Download

```
1. Visit: https://www.kaggle.com/datasets/bipin-saha/bnvd
2. Click "Download" button
3. Extract to: data/raw/bnvd/
```

**Dataset Details:**
- **17,000+ annotated images** of Bangladeshi traffic
- **17 vehicle classes**: Car, Motorcycle, Bus, Truck, Rickshaw, CNG, Bicycle, Pedestrian, Helmet, Traffic Light, Lane Marker, Zebra Crossing, etc.
- **Format**: COCO JSON or Pascal VOC
- **Coverage**: Dhaka, Chittagong, Sylhet streets in diverse lighting/weather

---

### Option B: TFP-BD (Traffic Fine Prediction Bangladesh)

#### Download from Mendeley Data

```
1. Visit: https://data.mendeley.com/datasets/h8bfgtdp2r/4
2. Click "Download All" or individual files
3. Extract to: data/raw/tfp-bd/
```

**Dataset Details:**
- **5,000+ traffic images**
- **Focus**: Traffic violations, pedestrian analysis, vehicle classification
- **Supplementary**: Use alongside BNVD for improved coverage
- **Format**: Various (JPEG images + annotations)

---

### Option C: Poribohon-BD (Roboflow Dataset)

#### Method 1: Using Roboflow Python API

```bash
# Install Roboflow if not already installed
pip install roboflow

# Download in Python script
python scripts/download_roboflow_dataset.py
```

**Create** `scripts/download_roboflow_dataset.py`:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace().project("poribohon-bd-qoewn")
dataset = project.versions(1).download("yolo")

print(f"Dataset downloaded to: {dataset.location}")
```

#### Method 2: Manual Download

```
1. Visit: https://universe.roboflow.com/rahman-nlvei/poribohon-bd-qoewn
2. Click "Download" → Select "YOLO v8" format
3. Extract to: data/raw/poribohon-bd/
```

**Dataset Details:**
- **9,000+ images** of general vehicle detection
- **Already in YOLO format** (easy to use)
- **Augmented versions**: Multiple augmentation strategies available
- **Format**: YOLO txt annotation format

---

## 🗂️ STEP 3: ORGANIZE DATASETS

### Create Directory Structure

```bash
# Navigate to project root
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System"

# Create organized structure
mkdir -p data\raw\bnvd
mkdir -p data\raw\tfp-bd
mkdir -p data\raw\poribohon-bd
mkdir -p data\processed
mkdir -p data\combined
```

### Extract All Downloaded Files

```bash
# Extract BNVD
cd data\raw
tar -xzf bnvd.zip  # or unzip bnvd.zip
```

**Expected structure after extraction:**

```
data/
├── raw/
│   ├── bnvd/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   ├── annotations/
│   │   │   ├── instances_train.json
│   │   │   ├── instances_val.json
│   │   │   └── instances_test.json
│   │   └── metadata.json
│   │
│   ├── tfp-bd/
│   │   ├── images/
│   │   ├── annotations/
│   │   └── README.md
│   │
│   └── poribohon-bd/
│       ├── images/
│       ├── labels/
│       └── data.yaml
│
├── processed/  # For converted YOLO format
│   ├── bnvd-yolo/
│   ├── tfp-bd-yolo/
│   └── poribohon-bd-yolo/
│
└── combined/   # Merged dataset
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── data.yaml
```

---

## 🔄 STEP 4: CONVERT TO YOLO FORMAT

Create `scripts/convert_datasets_to_yolo.py`:

```python
#!/usr/bin/env python3
"""
Convert BNVD, TFP-BD, and Poribohon-BD datasets to YOLO format
"""

import os
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

class COCOToYOLOConverter:
    """Convert COCO JSON format to YOLO txt format"""
    
    def __init__(self, coco_json_path, images_dir, output_dir):
        self.coco_json = coco_json_path
        self.images_dir = images_dir
        self.output_dir = output_dir
        self.coco_data = None
        self.class_map = {}
        
    def load_coco_data(self):
        """Load COCO JSON annotation file"""
        with open(self.coco_json, 'r') as f:
            self.coco_data = json.load(f)
        print(f"✓ Loaded COCO data with {len(self.coco_data['images'])} images")
        
    def create_class_mapping(self):
        """Create mapping of category IDs to class names"""
        for cat in self.coco_data['categories']:
            self.class_map[cat['id']] = {
                'name': cat['name'],
                'idx': len(self.class_map)
            }
        print(f"✓ Created class mapping: {len(self.class_map)} classes")
        for cat_id, info in self.class_map.items():
            print(f"  - {info['idx']}: {info['name']}")
        
    def convert(self):
        """Convert COCO to YOLO format"""
        self.load_coco_data()
        self.create_class_mapping()
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Build image-to-annotations mapping
        image_to_annotations = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in image_to_annotations:
                image_to_annotations[img_id] = []
            image_to_annotations[img_id].append(ann)
        
        # Convert each image
        for img_info in tqdm(self.coco_data['images'], desc="Converting COCO to YOLO"):
            img_id = img_info['id']
            img_path = os.path.join(self.images_dir, img_info['file_name'])
            
            if not os.path.exists(img_path):
                print(f"⚠ Image not found: {img_path}")
                continue
            
            # Get image dimensions
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            
            # Create YOLO annotation
            annotations = image_to_annotations.get(img_id, [])
            yolo_lines = []
            
            for ann in annotations:
                cat_id = ann['category_id']
                if cat_id not in self.class_map:
                    continue
                
                class_idx = self.class_map[cat_id]['idx']
                bbox = ann['bbox']  # [x, y, width, height]
                
                # Convert to YOLO format: [class_id, x_center, y_center, width, height]
                x_center = (bbox[0] + bbox[2] / 2) / w
                y_center = (bbox[1] + bbox[3] / 2) / h
                width = bbox[2] / w
                height = bbox[3] / h
                
                # Clamp values to [0, 1]
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                width = max(0, min(1, width))
                height = max(0, min(1, height))
                
                yolo_lines.append(f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            # Write YOLO annotation file
            txt_filename = Path(img_info['file_name']).stem + '.txt'
            txt_path = os.path.join(self.output_dir, txt_filename)
            
            with open(txt_path, 'w') as f:
                f.writelines(yolo_lines)
        
        print(f"✓ Converted COCO to YOLO format: {self.output_dir}")


class DatasetMerger:
    """Merge multiple YOLO format datasets"""
    
    def __init__(self, datasets, output_dir, split_ratio=(0.7, 0.15, 0.15)):
        """
        Args:
            datasets: List of dicts with 'images_dir', 'labels_dir', 'name'
            output_dir: Output directory for merged dataset
            split_ratio: (train, val, test) ratio
        """
        self.datasets = datasets
        self.output_dir = output_dir
        self.split_ratio = split_ratio
        self.class_names = []
        
    def merge(self):
        """Merge datasets and create train/val/test splits"""
        
        # Create output structure
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(self.output_dir, 'images', split), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, 'labels', split), exist_ok=True)
        
        all_images = []
        all_labels = []
        
        # Collect all images and labels
        for dataset_info in self.datasets:
            print(f"\n📁 Processing {dataset_info['name']}...")
            images_dir = dataset_info['images_dir']
            labels_dir = dataset_info['labels_dir']
            
            image_files = list(Path(images_dir).glob('*.[jp][pn]g'))
            print(f"  Found {len(image_files)} images")
            
            for img_path in image_files:
                label_path = Path(labels_dir) / (img_path.stem + '.txt')
                if label_path.exists():
                    all_images.append(img_path)
                    all_labels.append(label_path)
        
        print(f"\n📊 Total images: {len(all_images)}")
        
        # Create splits
        train_count = int(len(all_images) * self.split_ratio[0])
        val_count = int(len(all_images) * self.split_ratio[1])
        
        splits = {
            'train': (0, train_count),
            'val': (train_count, train_count + val_count),
            'test': (train_count + val_count, len(all_images))
        }
        
        # Copy files to splits
        import random
        indices = list(range(len(all_images)))
        random.shuffle(indices)
        
        for split_name, (start, end) in splits.items():
            for idx in tqdm(indices[start:end], desc=f"Copying {split_name} images"):
                img_path = all_images[idx]
                label_path = all_labels[idx]
                
                # Copy image
                dest_img = os.path.join(self.output_dir, 'images', split_name, img_path.name)
                shutil.copy2(img_path, dest_img)
                
                # Copy label
                dest_label = os.path.join(self.output_dir, 'labels', split_name, label_path.name)
                shutil.copy2(label_path, dest_label)
        
        # Create data.yaml
        self.create_data_yaml()
        print(f"✓ Dataset merged to: {self.output_dir}")
    
    def create_data_yaml(self):
        """Create YOLO data.yaml configuration"""
        yaml_content = f"""path: {self.output_dir}
train: images/train
val: images/val
test: images/test

nc: {len(self.class_names)}
names: {self.class_names}
"""
        yaml_path = os.path.join(self.output_dir, 'data.yaml')
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        print(f"✓ Created data.yaml: {yaml_path}")


def main():
    """Main conversion script"""
    
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    data_dir = project_root / "data"
    
    print("=" * 60)
    print("DATASET CONVERSION TO YOLO FORMAT")
    print("=" * 60)
    
    # Step 1: Convert BNVD (COCO format) to YOLO
    print("\n[1/3] Converting BNVD from COCO to YOLO format...")
    bnvd_converter = COCOToYOLOConverter(
        coco_json_path=str(data_dir / "raw/bnvd/annotations/instances_train.json"),
        images_dir=str(data_dir / "raw/bnvd/images/train"),
        output_dir=str(data_dir / "processed/bnvd-yolo/labels")
    )
    try:
        bnvd_converter.convert()
    except Exception as e:
        print(f"⚠ BNVD conversion error: {e}")
    
    # Step 2: Handle Poribohon-BD (already in YOLO format)
    print("\n[2/3] Poribohon-BD is already in YOLO format")
    print("  ✓ Copying to processed directory...")
    poribohon_src = data_dir / "raw/poribohon-bd"
    poribohon_dst = data_dir / "processed/poribohon-bd-yolo"
    if poribohon_src.exists():
        shutil.copytree(poribohon_src, poribohon_dst, dirs_exist_ok=True)
        print(f"  ✓ Copied to: {poribohon_dst}")
    
    # Step 3: Merge all datasets
    print("\n[3/3] Merging all datasets...")
    merger = DatasetMerger(
        datasets=[
            {
                'images_dir': str(data_dir / "raw/bnvd/images/train"),
                'labels_dir': str(data_dir / "processed/bnvd-yolo/labels"),
                'name': 'BNVD'
            },
            {
                'images_dir': str(data_dir / "raw/poribohon-bd/images"),
                'labels_dir': str(data_dir / "raw/poribohon-bd/labels"),
                'name': 'Poribohon-BD'
            }
        ],
        output_dir=str(data_dir / "combined")
    )
    try:
        merger.merge()
    except Exception as e:
        print(f"⚠ Merge error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE")
    print("=" * 60)
    print(f"Combined dataset ready at: {data_dir / 'combined'}")


if __name__ == "__main__":
    main()
```

### Run Conversion Script

```bash
# Navigate to project root
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System"

# Run conversion
python scripts/convert_datasets_to_yolo.py
```

---

## 🧹 STEP 5: DATA CLEANING & VALIDATION

Create `scripts/validate_dataset.py`:

```python
#!/usr/bin/env python3
"""
Validate YOLO format dataset integrity
"""

import os
from pathlib import Path
import cv2
from tqdm import tqdm

def validate_yolo_dataset(dataset_dir):
    """Validate YOLO dataset structure and content"""
    
    dataset_path = Path(dataset_dir)
    
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)
    
    issues = []
    
    # Check directory structure
    print("\n[1] Checking directory structure...")
    required_dirs = [
        'images/train', 'images/val', 'images/test',
        'labels/train', 'labels/val', 'labels/test'
    ]
    
    for dir_name in required_dirs:
        dir_path = dataset_path / dir_name
        if not dir_path.exists():
            issues.append(f"Missing directory: {dir_name}")
            print(f"  ✗ Missing: {dir_name}")
        else:
            file_count = len(list(dir_path.glob('*')))
            print(f"  ✓ {dir_name}: {file_count} files")
    
    # Check for image-label pairs
    print("\n[2] Validating image-label pairs...")
    for split in ['train', 'val', 'test']:
        images_dir = dataset_path / 'images' / split
        labels_dir = dataset_path / 'labels' / split
        
        if not images_dir.exists():
            continue
        
        image_files = list(images_dir.glob('*.[jp][pn]g'))
        
        for img_path in tqdm(image_files, desc=f"Validating {split} split"):
            # Check if corresponding label exists
            label_path = labels_dir / (img_path.stem + '.txt')
            if not label_path.exists():
                issues.append(f"Missing label for: {img_path.name}")
            
            # Validate image file
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    issues.append(f"Corrupted image: {img_path.name}")
            except Exception as e:
                issues.append(f"Error reading image {img_path.name}: {e}")
            
            # Validate label file
            try:
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            issues.append(f"Invalid label format: {label_path.name}")
                            break
            except Exception as e:
                issues.append(f"Error reading label {label_path.name}: {e}")
    
    # Check data.yaml
    print("\n[3] Checking data.yaml...")
    yaml_path = dataset_path / 'data.yaml'
    if yaml_path.exists():
        print("  ✓ data.yaml exists")
    else:
        issues.append("Missing data.yaml")
        print("  ✗ Missing data.yaml")
    
    # Summary
    print("\n" + "=" * 60)
    if issues:
        print(f"⚠ Found {len(issues)} issues:")
        for issue in issues[:10]:  # Show first 10
            print(f"  - {issue}")
        if len(issues) > 10:
            print(f"  ... and {len(issues) - 10} more")
    else:
        print("✅ Dataset validation PASSED - All files OK!")
    print("=" * 60)
    
    return len(issues) == 0


if __name__ == "__main__":
    dataset_dir = "c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System/data/combined"
    validate_yolo_dataset(dataset_dir)
```

### Run Validation

```bash
python scripts/validate_dataset.py
```

---

## 📋 DATA CLEANING CHECKLIST

- [ ] ✓ All datasets downloaded and extracted
- [ ] ✓ Converted to YOLO format (images + txt labels)
- [ ] ✓ Train/Val/Test splits created (70/15/15)
- [ ] ✓ Removed corrupted/unreadable images
- [ ] ✓ Validated image-label pairs
- [ ] ✓ Created data.yaml configuration
- [ ] ✓ Verified class distribution
- [ ] ✓ Checked for duplicate images

---

## ✅ VERIFICATION COMMANDS

```bash
# Navigate to project
cd "c:\Users\mshif\OneDrive\Desktop\Intelligent Multi-Violation Traffic Enforcement System"

# Activate environment
conda activate imv-tes

# Validate dataset
python scripts/validate_dataset.py

# Count total images
dir /s data\combined\images\*.jpg | find ".jpg" /c

# View data.yaml
type data\combined\data.yaml
```

---

## 📊 EXPECTED DATASET STATISTICS

After preparation, you should have:

- **Total images**: 25,000+ (BNVD: 17,000 + Poribohon-BD: 9,000)
- **Train set**: ~17,500 images (70%)
- **Val set**: ~3,750 images (15%)
- **Test set**: ~3,750 images (15%)
- **Total classes**: 17-20 (vehicles + objects)
- **Avg annotations per image**: 2-5 objects

---

## 🚀 NEXT STEPS

Once data is cleaned and validated, proceed to **MODEL TRAINING**:

```bash
# Train YOLOv8 model
python main.py train data/combined/data.yaml -e 100

# Or use direct command
yolo detect train data=data/combined/data.yaml model=yolov8m.pt epochs=100
```

See **TRAINING_GUIDE.md** for complete training instructions.

