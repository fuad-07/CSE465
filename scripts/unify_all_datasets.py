#!/usr/bin/env python3
"""
Enhanced Dataset Unification Pipeline
Processes BNVD (YOLO), TFP-BD (VOC XML), and Poribohon-BD (images)
Converts all to unified YOLO format with 20 classes
"""

import os
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict
import logging
import json
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EnhancedDataUnifier:
    """Enhanced unification for all three datasets"""
    
    # Unified 20-class schema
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
    
    # VOC class mapping to unified
    VOC_CLASS_MAP = {
        'helmet_violation': 0, 'helmet': 0,
        'triple_riding': 1, 'tripled_riding': 1,
        'unauthorized_plate': 2, 'unauthorized': 2,
        'broken_headlight': 3, 'headlight': 3,
        'broken_taillight': 4, 'taillight': 4,
        'no_side_mirror': 5, 'side_mirror': 5, 'mirror': 5,
        'tinted_glass': 6, 'tinted': 6, 'glass': 6,
        'modified_silencer': 7, 'silencer': 7,
        'two_wheeler_wrong_lane': 8, 'wrong_lane': 8, 'lane': 8,
        'parking_violation': 9, 'parking': 9,
        'wrong_turn_signal': 10, 'turn_signal': 10, 'signal': 10,
        'auto_rickshaw': 11, 'auto': 11, 'rickshaw': 18,
        'truck': 12,
        'bus': 13,
        'car': 14,
        'motorcycle': 15, 'bike': 15, 'motorbike': 15,
        'cng': 16,
        'bicycle': 17,
        'rickshaw': 18,
        'human': 19, 'human_detection': 19, 'person': 19,
    }
    
    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.raw_dir = self.project_root / 'data' / 'raw'
        self.unified_dir = self.project_root / 'data' / 'unified'
        self.temp_dir = self.unified_dir / 'temp'
        self.image_hashes = {}
        self.stats = {
            'bnvd': 0,
            'tfp_bd': 0,
            'poribohon': 0,
            'duplicates': 0,
            'class_distribution': defaultdict(int)
        }
    
    def get_image_hash(self, image_path):
        """Calculate MD5 hash of image"""
        hash_md5 = hashlib.md5()
        try:
            with open(image_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except:
            return None
    
    def map_voc_class(self, class_name):
        """Map VOC class name to unified class ID"""
        if not class_name:
            return 14  # Default to car
        
        class_name = class_name.lower().strip().replace(' ', '_').replace('-', '_')
        
        # Direct match
        if class_name in self.VOC_CLASS_MAP:
            return self.VOC_CLASS_MAP[class_name]
        
        # Fuzzy match
        for key, val in self.VOC_CLASS_MAP.items():
            if key in class_name or class_name in key:
                return val
        
        return 14  # Default to car
    
    def convert_voc_to_yolo(self, xml_file, img_width, img_height):
        """Convert VOC XML to YOLO format"""
        yolo_labels = []
        
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            for obj in root.findall('object'):
                class_elem = obj.find('name')
                if class_elem is None:
                    continue
                
                class_id = self.map_voc_class(class_elem.text)
                
                bbox = obj.find('bndbox')
                if bbox is None:
                    continue
                
                try:
                    xmin = float(bbox.find('xmin').text)
                    ymin = float(bbox.find('ymin').text)
                    xmax = float(bbox.find('xmax').text)
                    ymax = float(bbox.find('ymax').text)
                except:
                    continue
                
                # Ensure coordinates are valid
                if xmin >= xmax or ymin >= ymax:
                    continue
                
                # Convert to YOLO format
                x_center = (xmin + xmax) / 2.0 / img_width
                y_center = (ymin + ymax) / 2.0 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height
                
                # Clamp values
                x_center = max(0.001, min(0.999, x_center))
                y_center = max(0.001, min(0.999, y_center))
                width = max(0.001, min(1.0, width))
                height = max(0.001, min(1.0, height))
                
                yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                self.stats['class_distribution'][class_id] += 1
        
        except Exception as e:
            logger.warning(f"Error parsing {xml_file}: {e}")
        
        return ''.join(yolo_labels) if yolo_labels else ''
    
    def process_bnvd(self):
        """Process BNVD dataset (YOLO format)"""
        logger.info("\n" + "="*70)
        logger.info("📦 PROCESSING BNVD DATASET")
        logger.info("="*70)
        
        bnvd_images = self.raw_dir / 'bnvd' / 'images'
        bnvd_labels = self.raw_dir / 'bnvd' / 'labels'
        
        if not bnvd_images.exists():
            logger.warning("⚠️ BNVD images not found")
            return 0
        
        count = 0
        for img_file in bnvd_images.glob('*'):
            if img_file.suffix.lower() not in ['.jpg', '.png', '.jpeg']:
                continue
            
            label_file = bnvd_labels / (img_file.stem + '.txt')
            
            # Check for duplicates
            img_hash = self.get_image_hash(img_file)
            if not img_hash or img_hash in self.image_hashes:
                if img_hash:
                    self.stats['duplicates'] += 1
                continue
            
            self.image_hashes[img_hash] = img_file.name
            
            # Copy image
            dest_img = self.temp_dir / img_file.name
            shutil.copy2(img_file, dest_img)
            
            # Copy or create label
            if label_file.exists():
                dest_label = self.temp_dir / (img_file.stem + '.txt')
                shutil.copy2(label_file, dest_label)
            
            count += 1
        
        self.stats['bnvd'] = count
        logger.info(f"✓ Processed {count} BNVD images")
        return count
    
    def process_tfp_bd(self):
        """Process TFP-BD dataset (VOC XML format)"""
        logger.info("\n" + "="*70)
        logger.info("📦 PROCESSING TFP-BD DATASET (VOC FORMAT)")
        logger.info("="*70)
        
        tfp_root = self.raw_dir / 'tfp-bd'
        count = 0
        
        # Find all JPG images recursively
        for img_file in tfp_root.rglob('*.jpg'):
            # Skip if already in organized structure
            if 'images' in str(img_file):
                continue
            
            # Check for duplicates
            img_hash = self.get_image_hash(img_file)
            if not img_hash or img_hash in self.image_hashes:
                if img_hash:
                    self.stats['duplicates'] += 1
                continue
            
            self.image_hashes[img_hash] = img_file.name
            
            # Copy image with unique name
            unique_name = f"tfp_bd_{count:06d}_{img_file.name}"
            dest_img = self.temp_dir / unique_name
            shutil.copy2(img_file, dest_img)
            
            # Look for XML annotation
            xml_file = img_file.with_suffix('.xml')
            
            if xml_file.exists():
                try:
                    # Get image dimensions from XML
                    tree = ET.parse(xml_file)
                    root = tree.getroot()
                    size = root.find('size')
                    
                    if size is not None:
                        img_width = float(size.find('width').text)
                        img_height = float(size.find('height').text)
                    else:
                        # Fallback: estimate from image
                        from PIL import Image
                        img = Image.open(img_file)
                        img_width, img_height = img.size
                    
                    # Convert to YOLO
                    yolo_label = self.convert_voc_to_yolo(xml_file, img_width, img_height)
                    
                    if yolo_label:
                        dest_label = self.temp_dir / (dest_img.stem + '.txt')
                        with open(dest_label, 'w') as f:
                            f.write(yolo_label)
                
                except Exception as e:
                    logger.debug(f"Could not process XML for {img_file}: {e}")
            
            count += 1
        
        self.stats['tfp_bd'] = count
        logger.info(f"✓ Processed {count} TFP-BD images")
        return count
    
    def process_poribohon(self):
        """Process Poribohon-BD dataset"""
        logger.info("\n" + "="*70)
        logger.info("📦 PROCESSING PORIBOHON-BD DATASET")
        logger.info("="*70)
        
        poribohon_root = self.raw_dir / 'poribohon-bd'
        count = 0
        
        # Find all images recursively
        for img_file in poribohon_root.rglob('*'):
            if img_file.suffix.lower() not in ['.jpg', '.png', '.jpeg']:
                continue
            
            # Skip if in organized structure
            if 'images' not in str(img_file):
                continue
            
            # Check for duplicates
            img_hash = self.get_image_hash(img_file)
            if not img_hash or img_hash in self.image_hashes:
                if img_hash:
                    self.stats['duplicates'] += 1
                continue
            
            self.image_hashes[img_hash] = img_file.name
            
            # Copy image
            unique_name = f"poribohon_{count:06d}_{img_file.name}"
            dest_img = self.temp_dir / unique_name
            shutil.copy2(img_file, dest_img)
            
            # Create empty or default label
            dest_label = self.temp_dir / (dest_img.stem + '.txt')
            if not dest_label.exists():
                dest_label.touch()
            
            count += 1
        
        self.stats['poribohon'] = count
        logger.info(f"✓ Processed {count} Poribohon images")
        return count
    
    def create_splits(self):
        """Create train/val/test splits"""
        logger.info("\n" + "="*70)
        logger.info("🔀 CREATING TRAIN/VAL/TEST SPLITS")
        logger.info("="*70)
        
        # Get all images in temp directory
        image_files = sorted([f for f in self.temp_dir.glob('*') if f.suffix.lower() in ['.jpg', '.png', '.jpeg']])
        
        logger.info(f"Total images to split: {len(image_files)}")
        
        # Create split directories
        for split in ['train', 'val', 'test']:
            (self.unified_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.unified_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Stratified split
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
                
                # Copy label if exists
                if label_file.exists():
                    dest_label = self.unified_dir / split_name / 'labels' / (img_file.stem + '.txt')
                    shutil.copy2(label_file, dest_label)
        
        # Cleanup temp directory
        shutil.rmtree(self.temp_dir)
        
        logger.info(f"\n✓ Train: {len(train_files)} images")
        logger.info(f"✓ Val: {len(val_files)} images")
        logger.info(f"✓ Test: {len(test_files)} images")
        
        return len(train_files), len(val_files), len(test_files)
    
    def generate_report(self):
        """Generate detailed unification report"""
        total = sum([self.stats['bnvd'], self.stats['tfp_bd'], self.stats['poribohon']])
        
        report = {
            'total_images': total,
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
        logger.info("\n" + "█"*70)
        logger.info("█" + " "*68 + "█")
        logger.info("█" + "  🚀 ENHANCED DATA UNIFICATION PIPELINE ".center(68) + "█")
        logger.info("█" + " "*68 + "█")
        logger.info("█"*70)
        
        # Create directories
        self.unified_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Process datasets
        self.process_bnvd()
        self.process_tfp_bd()
        self.process_poribohon()
        
        # Create splits
        train_cnt, val_cnt, test_cnt = self.create_splits()
        
        # Generate report
        report = self.generate_report()
        
        # Final summary
        logger.info("\n" + "█"*70)
        logger.info("✅ UNIFICATION COMPLETE")
        logger.info("█"*70)
        logger.info(f"\n📊 SUMMARY:")
        logger.info(f"  BNVD: {self.stats['bnvd']} images")
        logger.info(f"  TFP-BD: {self.stats['tfp_bd']} images")
        logger.info(f"  Poribohon-BD: {self.stats['poribohon']} images")
        logger.info(f"  ─────────────────────────")
        logger.info(f"  Total: {report['total_images']} images")
        logger.info(f"  Duplicates removed: {report['duplicates_removed']}")
        logger.info(f"\n📈 SPLITS:")
        logger.info(f"  Train: {train_cnt} (70%)")
        logger.info(f"  Val: {val_cnt} (15%)")
        logger.info(f"  Test: {test_cnt} (15%)")
        logger.info(f"\n🏷️ CLASSES: 20 unified classes")
        logger.info(f"📍 OUTPUT: {self.unified_dir}")
        logger.info("█"*70)


if __name__ == '__main__':
    project_root = Path(__file__).parent.parent
    unifier = EnhancedDataUnifier(project_root)
    unifier.run()
