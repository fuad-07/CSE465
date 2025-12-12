#!/usr/bin/env python3
"""
Generate data.yaml configuration file for YOLOv8 training
"""

import json
import yaml
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataYAMLGenerator:
    """Generates data.yaml for YOLO training"""
    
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
        self.unified_dir = self.project_root / 'data' / 'unified'
        self.data_yaml_path = self.unified_dir / 'data.yaml'
    
    def verify_dataset_structure(self):
        """Verify that unified dataset has required structure"""
        logger.info("\n🔍 Verifying dataset structure...")
        
        required_splits = ['train', 'val', 'test']
        
        for split in required_splits:
            split_dir = self.unified_dir / split
            if not split_dir.exists():
                logger.error(f"  ❌ Missing split directory: {split_dir}")
                return False
            
            images_dir = split_dir / 'images'
            labels_dir = split_dir / 'labels'
            
            if not images_dir.exists() or not labels_dir.exists():
                logger.error(f"  ❌ Missing images or labels in {split}")
                return False
            
            img_count = len(list(images_dir.glob('*.jpg')))
            label_count = len(list(labels_dir.glob('*.txt')))
            
            logger.info(f"  ✓ {split}: {img_count} images, {label_count} labels")
        
        return True
    
    def collect_statistics(self):
        """Collect class distribution statistics"""
        logger.info("\n📊 Collecting statistics...")
        
        class_counts = {i: 0 for i in range(20)}
        total_annotations = 0
        
        for split in ['train', 'val', 'test']:
            labels_dir = self.unified_dir / split / 'labels'
            
            for label_file in labels_dir.glob('*.txt'):
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            if 0 <= class_id < 20:
                                class_counts[class_id] += 1
                                total_annotations += 1
        
        logger.info(f"  ✓ Total annotations: {total_annotations}")
        
        for class_id, count in class_counts.items():
            class_name = self.UNIFIED_CLASSES[class_id]
            logger.info(f"    {class_id:2d}: {class_name:30s} - {count:5d} instances")
        
        return class_counts
    
    def generate_data_yaml(self):
        """Generate data.yaml file"""
        logger.info("\n📝 Generating data.yaml...")
        
        data_config = {
            'path': str(self.unified_dir),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': 20,
            'names': self.UNIFIED_CLASSES
        }
        
        # Write YAML
        with open(self.data_yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"  ✓ Created: {self.data_yaml_path}")
        return data_config
    
    def generate_metadata(self, class_counts):
        """Generate metadata JSON file"""
        logger.info("\n📋 Generating metadata...")
        
        metadata = {
            'dataset_name': 'IMV-TES Unified Dataset',
            'version': '1.0',
            'created_from': ['BNVD', 'TFP-BD', 'Poribohon-BD'],
            'total_classes': 20,
            'classes': self.UNIFIED_CLASSES,
            'class_statistics': {
                str(class_id): count 
                for class_id, count in class_counts.items()
            }
        }
        
        metadata_path = self.unified_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"  ✓ Created: {metadata_path}")
        return metadata
    
    def run(self):
        """Execute YAML generation pipeline"""
        logger.info("\n" + "="*70)
        logger.info("🔧 DATA YAML GENERATION STARTED")
        logger.info("="*70)
        
        # Verify structure
        if not self.verify_dataset_structure():
            logger.error("❌ Dataset structure verification failed")
            return False
        
        # Collect statistics
        class_counts = self.collect_statistics()
        
        # Generate YAML
        data_config = self.generate_data_yaml()
        
        # Generate metadata
        metadata = self.generate_metadata(class_counts)
        
        logger.info("\n" + "="*70)
        logger.info("✅ YAML GENERATION COMPLETE")
        logger.info("="*70)
        logger.info(f"\n📊 Configuration Summary:")
        logger.info(f"  Data path: {data_config['path']}")
        logger.info(f"  Classes: {data_config['nc']}")
        logger.info(f"  Train split: train/images")
        logger.info(f"  Val split: val/images")
        logger.info(f"  Test split: test/images")
        logger.info(f"\n📁 Files created:")
        logger.info(f"  - {self.data_yaml_path}")
        logger.info(f"  - {self.unified_dir / 'metadata.json'}")
        logger.info("="*70)
        
        return True


if __name__ == '__main__':
    project_root = Path(__file__).parent.parent
    generator = DataYAMLGenerator(project_root)
    generator.run()
