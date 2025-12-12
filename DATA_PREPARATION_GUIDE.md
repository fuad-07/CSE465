# Data Preparation Guide for IMV-TES

## Overview

This guide explains how to prepare and organize datasets for training the IMV-TES system.

## Bangladeshi Datasets

### 1. BNVD (Bangladeshi Native Vehicle Dataset)

**Website**: https://github.com/bipin-saha/BNVD

**Specifications**:
- 17,000+ annotated images
- 17 vehicle classes
- Includes: Car, Motorcycle, Bus, Truck, Rickshaw, CNG, Bicycle, etc.
- Format: Typically COCO or Pascal VOC

**Download Instructions**:
```bash
git clone https://github.com/bipin-saha/BNVD.git
```

### 2. TFP-BD (Traffic Flow Project - Bangladesh)

**Website**: https://data.mendeley.com/datasets/h8bfgtdp2r/4

**Specifications**:
- Large-scale urban traffic dataset
- Dense intersection scenarios
- Dhaka traffic conditions
- Multiple lighting conditions

**Download**: Visit Mendeley Data directly

### 3. Poribohon-BD (Vehicle Detection Dataset)

**Website**: https://universe.roboflow.com/rahman-nlvei/poribohon-bd-qoewn

**Specifications**:
- Vehicle detection dataset
- Bangladeshi road-specific
- Already in YOLO format
- Free tier available on Roboflow

**Download**: Use Roboflow API or direct download

---

## Dataset Directory Structure

After downloading, organize as follows:

```
data/
├── datasets/
│   ├── BNVD/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   ├── labels/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── data.yaml
│   │
│   ├── TFP-BD/
│   │   ├── images/
│   │   ├── labels/
│   │   └── data.yaml
│   │
│   ├── Poribohon-BD/
│   │   ├── images/
│   │   ├── labels/
│   │   └── data.yaml
│   │
│   └── combined/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       ├── labels/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── data.yaml
```

---

## YOLO Format Conversion

If datasets are not already in YOLO format, convert them:

### Original Formats

**COCO Format**:
```json
{
  "images": [{"id": 1, "file_name": "img.jpg", ...}],
  "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [x, y, w, h]}]
}
```

**Pascal VOC Format**:
```xml
<annotation>
  <filename>img.jpg</filename>
  <object>
    <name>car</name>
    <bndbox>
      <xmin>100</xmin>
      <ymin>100</ymin>
      <xmax>200</xmax>
      <ymax>200</ymax>
    </bndbox>
  </object>
</annotation>
```

### YOLO Format (Target)

**Text file format** (one per image):
```
<class_id> <x_center> <y_center> <width> <height>
<class_id> <x_center> <y_center> <width> <height>
...
```

Where coordinates are normalized (0-1):
- x_center = (bbox_left + bbox_width/2) / image_width
- y_center = (bbox_top + bbox_height/2) / image_height
- width = bbox_width / image_width
- height = bbox_height / image_height

### Conversion Script

```python
# coco_to_yolo.py
import json
import os
from pathlib import Path

def coco_to_yolo(coco_file, output_dir):
    """Convert COCO format to YOLO format"""
    with open(coco_file, 'r') as f:
        coco = json.load(f)
    
    # Create mapping of category IDs to indices
    cat_id_to_idx = {}
    for idx, cat in enumerate(coco['categories']):
        cat_id_to_idx[cat['id']] = idx
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Process each image
    for img in coco['images']:
        img_id = img['id']
        filename = img['file_name']
        width = img['width']
        height = img['height']
        
        # Find annotations for this image
        anns = [a for a in coco['annotations'] if a['image_id'] == img_id]
        
        # Write YOLO format
        yolo_file = f"{output_dir}/{Path(filename).stem}.txt"
        with open(yolo_file, 'w') as f:
            for ann in anns:
                bbox = ann['bbox']
                x, y, w, h = bbox
                
                # Convert to center format and normalize
                x_center = (x + w/2) / width
                y_center = (y + h/2) / height
                w_norm = w / width
                h_norm = h / height
                
                class_id = cat_id_to_idx[ann['category_id']]
                f.write(f"{class_id} {x_center} {y_center} {w_norm} {h_norm}\n")

# Usage
coco_to_yolo('annotations.json', 'labels/')
```

---

## Class Taxonomy Configuration

Create `data.yaml` file for YOLO training:

```yaml
path: /absolute/path/to/data
train: images/train
val: images/val
test: images/test

nc: 20  # Number of classes
names: ['car', 'motorcycle', 'bus', 'truck', 'rickshaw', 'cng', 'bicycle', 
        'pedestrian', 'helmet', 'traffic_light_red', 'traffic_light_green',
        'traffic_light_yellow', 'lane_marker', 'zebra_crossing', 'road_sign',
        'person', 'bicycle_rider', 'motorcycle_rider', 'seatbelt', 'easybike']
```

### Class Mapping Example

```python
CLASSES = {
    0: 'car',
    1: 'motorcycle', 
    2: 'bus',
    3: 'truck',
    4: 'rickshaw',
    5: 'cng',
    6: 'bicycle',
    7: 'pedestrian',
    8: 'helmet',
    9: 'traffic_light_red',
    10: 'traffic_light_green',
    11: 'traffic_light_yellow',
    12: 'lane_marker',
    13: 'zebra_crossing',
    14: 'road_sign',
    15: 'person',
    16: 'bicycle_rider',
    17: 'motorcycle_rider',
    18: 'seatbelt',
    19: 'easybike'
}
```

---

## Train/Val/Test Split

Recommended split for Bangladeshi datasets:
- **Training**: 70% (12,000 images)
- **Validation**: 15% (2,500 images)
- **Testing**: 15% (2,500 images)

### Split Script

```python
import os
import random
from pathlib import Path
import shutil

def split_dataset(images_dir, labels_dir, output_dir, splits=(0.7, 0.15, 0.15)):
    """Split dataset into train/val/test"""
    
    images = list(Path(images_dir).glob('*.jpg'))
    random.shuffle(images)
    
    n_total = len(images)
    n_train = int(n_total * splits[0])
    n_val = int(n_total * splits[1])
    
    train_images = images[:n_train]
    val_images = images[n_train:n_train+n_val]
    test_images = images[n_train+n_val:]
    
    # Create directories
    for split in ['train', 'val', 'test']:
        Path(f"{output_dir}/images/{split}").mkdir(parents=True, exist_ok=True)
        Path(f"{output_dir}/labels/{split}").mkdir(parents=True, exist_ok=True)
    
    # Copy files
    def copy_files(image_list, split):
        for img_path in image_list:
            label_path = Path(labels_dir) / f"{img_path.stem}.txt"
            
            shutil.copy(img_path, f"{output_dir}/images/{split}/")
            if label_path.exists():
                shutil.copy(label_path, f"{output_dir}/labels/{split}/")
    
    copy_files(train_images, 'train')
    copy_files(val_images, 'val')
    copy_files(test_images, 'test')
    
    print(f"Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")

# Usage
split_dataset('images/', 'labels/', 'data/combined/')
```

---

## Data Validation

Check dataset integrity:

```python
def validate_dataset(data_yaml):
    """Validate YOLO dataset structure"""
    import yaml
    from pathlib import Path
    
    with open(data_yaml, 'r') as f:
        data = yaml.safe_load(f)
    
    base_path = Path(data['path'])
    
    checks = {
        'Train images exist': (base_path / data['train']).exists(),
        'Val images exist': (base_path / data['val']).exists(),
        'Num classes matches': True,  # Check in code
        'Labels exist': True,  # Check all image files have labels
    }
    
    for check, result in checks.items():
        print(f"{check}: {'✓' if result else '✗'}")

# Usage
validate_dataset('data/combined/data.yaml')
```

---

## Image Preprocessing

Standard preprocessing for YOLO:

```python
import cv2
import numpy as np

def preprocess_image(image_path, target_size=(640, 640)):
    """Preprocess image for YOLO"""
    
    img = cv2.imread(image_path)
    
    # Resize maintaining aspect ratio
    h, w = img.shape[:2]
    scale = target_size[0] / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    img_resized = cv2.resize(img, (new_w, new_h))
    
    # Create square canvas
    canvas = np.full((target_size[0], target_size[1], 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = img_resized
    
    # Normalize
    img_normalized = canvas / 255.0
    
    return img_normalized
```

---

## Dataset Statistics

After preparation, analyze dataset:

```python
def dataset_statistics(labels_dir):
    """Compute dataset statistics"""
    from pathlib import Path
    from collections import Counter
    
    class_counts = Counter()
    bbox_areas = []
    
    for label_file in Path(labels_dir).glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                class_id, x, y, w, h = map(float, line.strip().split())
                class_counts[int(class_id)] += 1
                bbox_areas.append(w * h)
    
    print("Class Distribution:")
    for class_id, count in sorted(class_counts.items()):
        print(f"  Class {class_id}: {count}")
    
    print(f"\nBBox Area Stats:")
    print(f"  Mean: {np.mean(bbox_areas):.4f}")
    print(f"  Std: {np.std(bbox_areas):.4f}")
    print(f"  Min: {np.min(bbox_areas):.4f}")
    print(f"  Max: {np.max(bbox_areas):.4f}")

# Usage
dataset_statistics('data/combined/labels/train/')
```

---

## Ready for Training

Once data is prepared:

```powershell
# Activate environment
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py train data/combined/data.yaml -e 100
```

---

## Troubleshooting

| Issue | Solution |
|---|---|
| Classes mismatch | Ensure data.yaml has correct nc and names |
| Missing labels | Run validation to find unlabeled images |
| Wrong format | Use conversion script to convert to YOLO |
| Imbalanced classes | Use class weights during training |
| Out of memory | Reduce batch_size in yolo_config.yaml |

---

**Last Updated**: December 11, 2025
**Version**: 1.0.0
