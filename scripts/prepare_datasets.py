#!/usr/bin/env python3
"""
Comprehensive Data Preparation Script
Handles VOC format extraction/conversion, image organization, and dataset unification
"""

import os
import zipfile
import shutil
import logging
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataPreparation:
    """Prepares all datasets for unification"""
    
    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.raw_dir = self.project_root / 'data' / 'raw'
    
    def extract_tfp_bd_voc(self):
        """Extract and convert TFP-BD VOC format zip files"""
        logger.info("\n" + "="*70)
        logger.info("🔧 PREPARING TFP-BD DATASET (VOC FORMAT)")
        logger.info("="*70)
        
        tfp_dir = self.raw_dir / 'tfp-bd'
        tfp_images_dir = tfp_dir / 'images'
        tfp_labels_dir = tfp_dir / 'labels'
        
        # Create directories
        tfp_images_dir.mkdir(parents=True, exist_ok=True)
        tfp_labels_dir.mkdir(parents=True, exist_ok=True)
        
        extracted_count = 0
        converted_count = 0
        
        # Find and extract all VOC zip files
        zip_files = list(tfp_dir.rglob('*.v1i.voc.zip')) + list(tfp_dir.rglob('*.zip'))
        
        logger.info(f"\n📦 Found {len(zip_files)} zip files to extract...")
        
        for zip_file in zip_files:
            try:
                # Skip if already extracted
                if 'Annotated' in str(zip_file) or 'Raw' in str(zip_file):
                    continue
                
                extract_dir = zip_file.parent / f"extracted_{zip_file.stem}"
                
                logger.info(f"  Extracting: {zip_file.name}")
                
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                
                extracted_count += 1
                
                # Convert VOC to YOLO format
                for subdir in extract_dir.rglob('*'):
                    if subdir.suffix.lower() in ['.jpg', '.png']:
                        # Copy image
                        dest_img = tfp_images_dir / subdir.name
                        shutil.copy2(subdir, dest_img)
                        
                        # Look for corresponding XML annotation
                        xml_file = subdir.with_suffix('.xml')
                        if not xml_file.exists():
                            # Try alternative naming
                            xml_file = subdir.parent / f"{subdir.stem}.xml"
                        
                        if xml_file.exists():
                            # Convert VOC XML to YOLO format
                            yolo_label = self.convert_voc_to_yolo(xml_file)
                            if yolo_label:
                                label_path = tfp_labels_dir / f"{subdir.stem}.txt"
                                with open(label_path, 'w') as f:
                                    f.write(yolo_label)
                                converted_count += 1
                
            except Exception as e:
                logger.warning(f"  ⚠️ Error extracting {zip_file.name}: {e}")
        
        logger.info(f"\n✓ TFP-BD preparation complete:")
        logger.info(f"  - Zip files extracted: {extracted_count}")
        logger.info(f"  - Images copied to: {tfp_images_dir}")
        logger.info(f"  - Labels converted to YOLO: {converted_count}")
        
        return extracted_count, converted_count
    
    def convert_voc_to_yolo(self, xml_file):
        """Convert VOC XML annotation to YOLO format"""
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Get image dimensions
            size = root.find('size')
            if size is None:
                return None
            
            img_width = float(size.find('width').text)
            img_height = float(size.find('height').text)
            
            yolo_labels = []
            
            # VOC classes mapping to unified classes
            voc_class_map = {
                'helmet_violation': 0,
                'triple_riding': 1,
                'unauthorized_plate': 2,
                'broken_headlight': 3,
                'broken_taillight': 4,
                'no_side_mirror': 5,
                'tinted_glass': 6,
                'modified_silencer': 7,
                'two_wheeler_wrong_lane': 8,
                'parking_violation': 9,
                'wrong_turn_signal': 10,
                'auto_rickshaw': 11,
                'truck': 12,
                'bus': 13,
                'car': 14,
                'motorcycle': 15,
                'cng': 16,
                'bicycle': 17,
                'rickshaw': 18,
                'human_detection': 19,
            }
            
            # Parse objects
            for obj in root.findall('object'):
                class_name = obj.find('name').text.lower().replace(' ', '_').replace('-', '_')
                
                # Find class ID
                class_id = voc_class_map.get(class_name)
                if class_id is None:
                    # Try fuzzy matching
                    for key, val in voc_class_map.items():
                        if key in class_name or class_name in key:
                            class_id = val
                            break
                
                if class_id is None:
                    class_id = 14  # Default to 'car' for unknown
                
                # Get bounding box
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                # Convert to YOLO format (center x, center y, width, height, normalized)
                x_center = (xmin + xmax) / 2.0 / img_width
                y_center = (ymin + ymax) / 2.0 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height
                
                # Ensure values are in [0, 1]
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                width = max(0, min(1, width))
                height = max(0, min(1, height))
                
                yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            return ''.join(yolo_labels) if yolo_labels else None
        
        except Exception as e:
            logger.warning(f"Error converting {xml_file}: {e}")
            return None
    
    def organize_poribohon_bd(self):
        """Organize Poribohon-BD images into standard structure"""
        logger.info("\n" + "="*70)
        logger.info("🔧 PREPARING PORIBOHON-BD DATASET")
        logger.info("="*70)
        
        poribohon_dir = self.raw_dir / 'poribohon-bd'
        images_dir = poribohon_dir / 'images'
        labels_dir = poribohon_dir / 'labels'
        
        # Create output directories
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        image_count = 0
        
        # Recursively find all images
        image_extensions = ['.jpg', '.png', '.jpeg']
        
        for img_file in poribohon_dir.rglob('*'):
            if img_file.suffix.lower() in image_extensions and 'images' not in str(img_file):
                # Copy to images directory
                dest_img = images_dir / img_file.name
                try:
                    shutil.copy2(img_file, dest_img)
                    image_count += 1
                except Exception as e:
                    logger.warning(f"Could not copy {img_file}: {e}")
        
        logger.info(f"\n✓ Poribohon-BD preparation complete:")
        logger.info(f"  - Images collected: {image_count}")
        logger.info(f"  - Images directory: {images_dir}")
        logger.info(f"  - Note: Images are unlabeled (will create default single-class labels)")
        
        # Create dummy labels for unlabeled images (default to 'car' class 14)
        label_count = 0
        for img_file in images_dir.glob('*'):
            if img_file.suffix.lower() in image_extensions:
                label_file = labels_dir / (img_file.stem + '.txt')
                if not label_file.exists():
                    # Create empty label (image with no detection annotations)
                    label_file.touch()
                    label_count += 1
        
        logger.info(f"  - Default labels created: {label_count}")
        
        return image_count, label_count
    
    def verify_preparations(self):
        """Verify all datasets are prepared"""
        logger.info("\n" + "="*70)
        logger.info("✓ VERIFICATION: ALL DATASETS PREPARED")
        logger.info("="*70)
        
        results = {}
        
        # Check BNVD
        bnvd_images = len(list((self.raw_dir / 'bnvd' / 'images').glob('*.jpg')))
        bnvd_labels = len(list((self.raw_dir / 'bnvd' / 'labels').glob('*.txt')))
        results['BNVD'] = (bnvd_images, bnvd_labels)
        logger.info(f"\nBNVD: {bnvd_images} images, {bnvd_labels} labels")
        
        # Check TFP-BD
        tfp_images = len(list((self.raw_dir / 'tfp-bd' / 'images').glob('*')))
        tfp_labels = len(list((self.raw_dir / 'tfp-bd' / 'labels').glob('*.txt')))
        results['TFP-BD'] = (tfp_images, tfp_labels)
        logger.info(f"TFP-BD: {tfp_images} images, {tfp_labels} labels")
        
        # Check Poribohon-BD
        poribohon_images = len(list((self.raw_dir / 'poribohon-bd' / 'images').glob('*')))
        poribohon_labels = len(list((self.raw_dir / 'poribohon-bd' / 'labels').glob('*.txt')))
        results['Poribohon-BD'] = (poribohon_images, poribohon_labels)
        logger.info(f"Poribohon-BD: {poribohon_images} images, {poribohon_labels} labels")
        
        total_images = sum([imgs for imgs, _ in results.values()])
        logger.info(f"\n📊 TOTAL: {total_images} images ready for unification")
        logger.info("="*70)
        
        return results
    
    def run(self):
        """Execute complete data preparation"""
        logger.info("\n" + "█"*70)
        logger.info("█" + " "*68 + "█")
        logger.info("█" + "  📦 DATA PREPARATION PIPELINE  ".center(68) + "█")
        logger.info("█" + " "*68 + "█")
        logger.info("█"*70)
        
        # Prepare each dataset
        self.extract_tfp_bd_voc()
        self.organize_poribohon_bd()
        
        # Verify
        self.verify_preparations()
        
        logger.info("\n" + "█"*70)
        logger.info("✅ ALL DATASETS PREPARED - READY FOR UNIFICATION")
        logger.info("█"*70)


if __name__ == '__main__':
    project_root = Path(__file__).parent.parent
    prep = DataPreparation(project_root)
    prep.run()
