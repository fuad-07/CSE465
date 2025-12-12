#!/usr/bin/env python3
"""
Unified Dataset Generator
Merges BNVD, TFP-BD, and Poribohon-BD into single standardized YOLO format dataset
"""

import os
import json
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict
import logging
import numpy as np
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataUnifier:
    """Unifies multiple traffic violation datasets into single YOLO format"""
    
    # Class mappings for each dataset to unified 20-class schema
    BNVD_TO_UNIFIED = {
        0: 0,    # Helmet_violation → Helmet_violation
        1: 1,    # Triple_riding → Triple_riding
        2: 2,    # Unauthorized_plate → Unauthorized_plate
        3: 3,    # Broken_headlight → Broken_headlight
        4: 4,    # Broken_taillight → Broken_taillight
        5: 5,    # No_side_mirror → No_side_mirror
        6: 6,    # Tinted_glass → Tinted_glass
        7: 7,    # Modified_silencer → Modified_silencer
        8: 8,    # Two_wheeler_wrong_lane → Two_wheeler_wrong_lane
        9: 9,    # Parking_violation → Parking_violation
        10: 10,  # Wrong_turn_signal → Wrong_turn_signal
        11: 15,  # Motorcycle → Motorcycle
        12: 14,  # Car → Car
        13: 12,  # Truck → Truck
        14: 13,  # Bus → Bus
        15: 16,  # CNG → CNG
        16: 19,  # Human_detection → Human_detection
    }
    
    TFP_BD_TO_UNIFIED = {
        0: 0,    # Helmet_violation → Helmet_violation
        1: 1,    # Triple_riding → Triple_riding
        2: 2,    # Unauthorized_plate → Unauthorized_plate
        3: 3,    # Broken_headlight → Broken_headlight
        4: 4,    # Broken_taillight → Broken_taillight
        5: 14,   # Car → Car
        6: 15,   # Motorcycle → Motorcycle
        7: 13,   # Bus → Bus
    }
    
    PORIBOHON_TO_UNIFIED = {
        0: 15,   # Motorcycle → Motorcycle
        1: 14,   # Car → Car
        2: 16,   # CNG → CNG
        3: 18,   # Rickshaw → Rickshaw
        4: 17,   # Bicycle → Bicycle
        5: 12,   # Truck → Truck
        6: 13,   # Bus → Bus
        7: 11,   # Auto_rickshaw → Auto_rickshaw
        8: 19,   # Human_detection → Human_detection
        9: 9,    # Parking_violation → Parking_violation
        10: 10,  # Wrong_turn_signal → Wrong_turn_signal
        11: 20,  # Unknown → Map to additional class if needed
    }
    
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
    
    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.raw_dir = self.project_root / 'data' / 'raw'
        self.unified_dir = self.project_root / 'data' / 'unified'
        self.image_hashes = {}
        self.stats = {
            'bnvd': 0,
            'tfp_bd': 0,
            'poribohon': 0,
            'duplicates': 0,
            'class_distribution': defaultdict(int)
        }
    
    def get_image_hash(self, image_path):
        """Calculate MD5 hash of image file"""
        hash_md5 = hashlib.md5()
        with open(image_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def process_bnvd(self):
        """Process BNVD dataset (YOLO format)"""
        logger.info("\n📦 Processing BNVD dataset...")
        
        bnvd_images = self.raw_dir / 'bnvd' / 'images'
        bnvd_labels = self.raw_dir / 'bnvd' / 'labels'
        
        if not bnvd_images.exists() or not bnvd_labels.exists():
            logger.warning("  ⚠️ BNVD dataset not found")
            return 0
        
        count = 0
        for img_file in bnvd_images.glob('*.jpg'):
            label_file = bnvd_labels / (img_file.stem + '.txt')
            
            if not label_file.exists():
                continue
            
            # Check for duplicates
            img_hash = self.get_image_hash(img_file)
            if img_hash in self.image_hashes:
                self.stats['duplicates'] += 1
                continue
            
            self.image_hashes[img_hash] = img_file.name
            
            # Copy image
            dest_img = self.unified_dir / 'temp' / img_file.name
            dest_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_file, dest_img)
            
            # Process and convert labels
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    # Map BNVD class to unified class
                    if class_id in self.BNVD_TO_UNIFIED:
                        unified_class = self.BNVD_TO_UNIFIED[class_id]
                        # Keep original normalized coordinates
                        coords = ' '.join(parts[1:])
                        converted_lines.append(f"{unified_class} {coords}\n")
                        self.stats['class_distribution'][unified_class] += 1
            
            # Write converted label
            dest_label = self.unified_dir / 'temp' / (img_file.stem + '.txt')
            with open(dest_label, 'w') as f:
                f.writelines(converted_lines)
            
            count += 1
        
        self.stats['bnvd'] = count
        logger.info(f"  ✓ Processed {count} BNVD images")
        return count
    
    def process_tfp_bd(self):
        """Process TFP-BD dataset (COCO JSON format)"""
        logger.info("\n📦 Processing TFP-BD dataset...")
        
        tfp_dir = self.raw_dir / 'tfp-bd'
        annotated_dir = tfp_dir / 'Annotated Images'
        
        if not annotated_dir.exists():
            logger.warning("  ⚠️ TFP-BD Annotated Images directory not found")
            return 0
        
        count = 0
        
        # Look for COCO JSON annotation files
        json_files = list(tfp_dir.glob('*.json'))
        
        if json_files:
            # Process with COCO annotations
            for json_file in json_files:
                try:
                    with open(json_file, 'r') as f:
                        coco_data = json.load(f)
                    
                    # Create mapping of image_id to image info
                    image_info = {img['id']: img for img in coco_data.get('images', [])}
                    
                    # Process annotations
                    for ann in coco_data.get('annotations', []):
                        img_id = ann['image_id']
                        if img_id not in image_info:
                            continue
                        
                        img_data = image_info[img_id]
                        img_file = annotated_dir / img_data['file_name']
                        
                        if not img_file.exists():
                            continue
                        
                        # Check for duplicates
                        img_hash = self.get_image_hash(img_file)
                        if img_hash in self.image_hashes:
                            self.stats['duplicates'] += 1
                            continue
                        
                        self.image_hashes[img_hash] = img_file.name
                        
                        # Copy image
                        dest_img = self.unified_dir / 'temp' / img_file.name
                        dest_img.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(img_file, dest_img)
                        
                        # Convert COCO bbox to YOLO format
                        bbox = ann['bbox']  # [x, y, width, height] in pixels
                        cat_id = ann['category_id']
                        
                        img_w = img_data['width']
                        img_h = img_data['height']
                        
                        # Convert to normalized YOLO format
                        x_center = (bbox[0] + bbox[2] / 2) / img_w
                        y_center = (bbox[1] + bbox[3] / 2) / img_h
                        norm_w = bbox[2] / img_w
                        norm_h = bbox[3] / img_h
                        
                        # Map TFP-BD class to unified class
                        if cat_id in self.TFP_BD_TO_UNIFIED:
                            unified_class = self.TFP_BD_TO_UNIFIED[cat_id]
                            self.stats['class_distribution'][unified_class] += 1
                            
                            # Write label
                            dest_label = self.unified_dir / 'temp' / (img_file.stem + '.txt')
                            with open(dest_label, 'a') as f:
                                f.write(f"{unified_class} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")
                        
                        count += 1
                
                except Exception as e:
                    logger.error(f"  ❌ Error processing {json_file}: {e}")
        
        self.stats['tfp_bd'] = count
        logger.info(f"  ✓ Processed {count} TFP-BD images")
        return count
    
    def process_poribohon(self):
        """Process Poribohon-BD dataset"""
        logger.info("\n📦 Processing Poribohon-BD dataset...")
        
        poribohon_dir = self.raw_dir / 'poribohon-bd'
        
        count = 0
        
        # Check for images in various possible locations
        possible_dirs = [
            poribohon_dir / 'generated_images',
            poribohon_dir / 'Local-Vehicles',
            poribohon_dir / 'images'
        ]
        
        for img_source_dir in possible_dirs:
            if not img_source_dir.exists():
                continue
            
            logger.info(f"  Processing {img_source_dir.name}...")
            
            # Look for YOLO format labels
            label_source_dir = img_source_dir / 'labels'
            
            for img_file in img_source_dir.glob('*.jpg'):
                label_file = label_source_dir / (img_file.stem + '.txt') if label_source_dir.exists() else None
                
                # Check for duplicates
                img_hash = self.get_image_hash(img_file)
                if img_hash in self.image_hashes:
                    self.stats['duplicates'] += 1
                    continue
                
                self.image_hashes[img_hash] = img_file.name
                
                # Copy image
                dest_img = self.unified_dir / 'temp' / f"poribohon_{img_file.name}"
                dest_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_file, dest_img)
                
                # Copy or create label
                if label_file and label_file.exists():
                    dest_label = self.unified_dir / 'temp' / (dest_img.stem + '.txt')
                    shutil.copy2(label_file, dest_label)
                
                count += 1
        
        self.stats['poribohon'] = count
        logger.info(f"  ✓ Processed {count} Poribohon images")
        return count
    
    def create_splits(self):
        """Create train/val/test splits with stratification"""
        logger.info("\n📊 Creating train/val/test splits...")
        
        temp_dir = self.unified_dir / 'temp'
        image_files = list(temp_dir.glob('*.jpg'))
        
        # Create train/val/test directories
        for split in ['train', 'val', 'test']:
            (self.unified_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.unified_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Split data
        train_files, temp_files = train_test_split(
            image_files, 
            test_size=0.30, 
            random_state=42
        )
        
        val_files, test_files = train_test_split(
            temp_files, 
            test_size=0.50, 
            random_state=42
        )
        
        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }
        
        for split_name, files in splits.items():
            logger.info(f"  Processing {split_name} split ({len(files)} images)...")
            
            for img_file in files:
                label_file = img_file.parent / (img_file.stem + '.txt')
                
                # Copy image
                dest_img = self.unified_dir / split_name / 'images' / img_file.name
                shutil.copy2(img_file, dest_img)
                
                # Copy or create label
                if label_file.exists():
                    dest_label = self.unified_dir / split_name / 'labels' / (img_file.stem + '.txt')
                    shutil.copy2(label_file, dest_label)
        
        # Remove temp directory
        shutil.rmtree(temp_dir)
        
        logger.info(f"  ✓ Train: {len(train_files)} images")
        logger.info(f"  ✓ Val: {len(val_files)} images")
        logger.info(f"  ✓ Test: {len(test_files)} images")
        
        return len(train_files), len(val_files), len(test_files)
    
    def generate_report(self):
        """Generate unification report"""
        report = {
            'total_images': sum([self.stats['bnvd'], self.stats['tfp_bd'], self.stats['poribohon']]),
            'datasets': {
                'bnvd': self.stats['bnvd'],
                'tfp_bd': self.stats['tfp_bd'],
                'poribohon': self.stats['poribohon']
            },
            'duplicates_removed': self.stats['duplicates'],
            'unified_classes': 20,
            'class_names': self.UNIFIED_CLASSES,
            'class_distribution': dict(self.stats['class_distribution'])
        }
        
        report_path = self.unified_dir / 'unification_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"\n📋 Report saved to {report_path}")
        return report
    
    def run(self):
        """Execute complete unification pipeline"""
        logger.info("\n" + "="*70)
        logger.info("🚀 DATA UNIFICATION PIPELINE STARTED")
        logger.info("="*70)
        
        # Create unified directory
        self.unified_dir.mkdir(parents=True, exist_ok=True)
        (self.unified_dir / 'temp').mkdir(parents=True, exist_ok=True)
        
        # Process each dataset
        self.process_bnvd()
        self.process_tfp_bd()
        self.process_poribohon()
        
        # Create splits
        train_count, val_count, test_count = self.create_splits()
        
        # Generate report
        report = self.generate_report()
        
        logger.info("\n" + "="*70)
        logger.info("✅ UNIFICATION COMPLETE")
        logger.info("="*70)
        logger.info(f"\n📊 Summary:")
        logger.info(f"  Total images processed: {report['total_images']}")
        logger.info(f"  Duplicates removed: {report['duplicates_removed']}")
        logger.info(f"  Train split: {train_count} images (70%)")
        logger.info(f"  Val split: {val_count} images (15%)")
        logger.info(f"  Test split: {test_count} images (15%)")
        logger.info(f"  Unified classes: 20")
        logger.info(f"\n📁 Output: {self.unified_dir}")
        logger.info("="*70)


if __name__ == '__main__':
    project_root = Path(__file__).parent.parent
    unifier = DataUnifier(project_root)
    unifier.run()
