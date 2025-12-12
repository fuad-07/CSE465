# Model Evaluation & Testing Framework

## 🎯 Overview

Comprehensive evaluation framework for YOLOv8 models trained on IMV-TES dataset.

---

## 📊 EVALUATION SCRIPT

Create `scripts/evaluate_model.py`:

```python
#!/usr/bin/env python3
"""
Model evaluation framework for IMV-TES
Evaluates trained YOLOv8 models on test set with comprehensive metrics
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import yaml
from datetime import datetime


class ModelEvaluator:
    """Comprehensive model evaluation framework"""
    
    def __init__(self, model_path, data_yaml, test_dir=None):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to trained model (.pt file)
            data_yaml: Path to data.yaml configuration
            test_dir: Path to test images directory
        """
        self.model_path = Path(model_path)
        self.data_yaml = data_yaml
        self.test_dir = test_dir
        self.model = None
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path('runs/evaluation') / self.timestamp
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Evaluator initialized")
        print(f"  Model: {self.model_path}")
        print(f"  Output: {self.output_dir}")
    
    def load_model(self):
        """Load trained model"""
        print("\n[1] Loading model...")
        self.model = YOLO(str(self.model_path))
        print(f"  ✓ Model loaded: {self.model_path.name}")
        return self.model
    
    def load_dataset_config(self):
        """Load dataset configuration"""
        print("\n[2] Loading dataset configuration...")
        with open(self.data_yaml, 'r') as f:
            config = yaml.safe_load(f)
        
        self.nc = config['nc']  # Number of classes
        self.class_names = config['names']  # Class names
        
        print(f"  ✓ Classes: {self.nc}")
        print(f"  ✓ Class names: {self.class_names}")
        return config
    
    def validate_on_val_set(self):
        """Validate on validation set"""
        print("\n[3] Validating on validation set...")
        val_results = self.model.val(data=self.data_yaml)
        
        self.results['validation'] = {
            'mAP50': float(val_results.box.map50),
            'mAP50_95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
        }
        
        print(f"  ✓ mAP@0.5: {self.results['validation']['mAP50']:.4f}")
        print(f"  ✓ mAP@0.5:0.95: {self.results['validation']['mAP50_95']:.4f}")
        print(f"  ✓ Precision: {self.results['validation']['precision']:.4f}")
        print(f"  ✓ Recall: {self.results['validation']['recall']:.4f}")
        
        return val_results
    
    def test_on_test_set(self):
        """Test on test set with detailed metrics"""
        print("\n[4] Testing on test set...")
        
        # Run predictions
        results = self.model.predict(
            source='data/combined/images/test',
            conf=0.25,
            iou=0.45,
            save=False,
            verbose=False
        )
        
        print(f"  ✓ Predictions complete: {len(results)} images")
        
        # Collect metrics
        tp_all = 0  # True positives
        fp_all = 0  # False positives
        fn_all = 0  # False negatives
        
        detections_per_class = defaultdict(int)
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls)
                    detections_per_class[class_id] += 1
                    tp_all += 1
        
        # Calculate metrics
        total_detections = sum(detections_per_class.values())
        avg_conf = np.mean([float(box.conf) for r in results if r.boxes for box in r.boxes]) \
                   if total_detections > 0 else 0
        
        self.results['test'] = {
            'total_images': len(results),
            'total_detections': total_detections,
            'avg_confidence': avg_conf,
            'detections_per_class': dict(detections_per_class),
        }
        
        print(f"  ✓ Total detections: {total_detections}")
        print(f"  ✓ Average confidence: {avg_conf:.4f}")
        
        return results
    
    def analyze_detections(self, results):
        """Analyze detection distribution"""
        print("\n[5] Analyzing detection distribution...")
        
        # Count predictions
        detections_by_class = defaultdict(int)
        confidences_by_class = defaultdict(list)
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls)
                    conf = float(box.conf)
                    
                    detections_by_class[class_id] += 1
                    confidences_by_class[class_id].append(conf)
        
        # Create report
        report_data = []
        for class_id, count in sorted(detections_by_class.items()):
            class_name = self.class_names[class_id]
            avg_conf = np.mean(confidences_by_class[class_id])
            
            report_data.append({
                'class_id': class_id,
                'class_name': class_name,
                'detections': count,
                'avg_confidence': avg_conf,
                'min_confidence': np.min(confidences_by_class[class_id]),
                'max_confidence': np.max(confidences_by_class[class_id]),
            })
        
        df_report = pd.DataFrame(report_data)
        self.results['detection_analysis'] = df_report.to_dict('records')
        
        print("\n  📊 Detection Distribution:")
        print(df_report.to_string(index=False))
        
        return df_report
    
    def generate_plots(self):
        """Generate evaluation plots"""
        print("\n[6] Generating plots...")
        
        # Plot 1: Detection distribution
        if 'detection_analysis' in self.results:
            df = pd.DataFrame(self.results['detection_analysis'])
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # Detections per class
            ax = axes[0, 0]
            ax.bar(df['class_name'], df['detections'], color='steelblue')
            ax.set_title('Detections per Class')
            ax.set_ylabel('Count')
            ax.tick_params(axis='x', rotation=45)
            
            # Average confidence per class
            ax = axes[0, 1]
            ax.bar(df['class_name'], df['avg_confidence'], color='coral')
            ax.set_title('Average Confidence per Class')
            ax.set_ylabel('Confidence')
            ax.tick_params(axis='x', rotation=45)
            ax.set_ylim([0, 1])
            
            # Confidence range
            ax = axes[1, 0]
            ax.errorbar(df['class_name'], 
                       df['avg_confidence'],
                       yerr=[df['avg_confidence'] - df['min_confidence'],
                             df['max_confidence'] - df['avg_confidence']],
                       fmt='o', capsize=5)
            ax.set_title('Confidence Range by Class')
            ax.set_ylabel('Confidence')
            ax.tick_params(axis='x', rotation=45)
            ax.set_ylim([0, 1])
            
            # Metrics summary
            ax = axes[1, 1]
            ax.axis('off')
            
            metrics_text = f"""
VALIDATION METRICS
━━━━━━━━━━━━━━━━━━━
mAP@0.5:     {self.results['validation']['mAP50']:.4f}
mAP@0.5:0.95: {self.results['validation']['mAP50_95']:.4f}
Precision:    {self.results['validation']['precision']:.4f}
Recall:       {self.results['validation']['recall']:.4f}

TEST METRICS
━━━━━━━━━━━━━━━━━━━
Test Images:   {self.results['test']['total_images']}
Detections:    {self.results['test']['total_detections']}
Avg Confidence: {self.results['test']['avg_confidence']:.4f}
            """
            
            ax.text(0.1, 0.5, metrics_text, fontfamily='monospace',
                   fontsize=10, verticalalignment='center')
            
            plt.tight_layout()
            plot_path = self.output_dir / 'evaluation_summary.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"  ✓ Saved: {plot_path.name}")
            plt.close()
    
    def generate_report(self):
        """Generate comprehensive evaluation report"""
        print("\n[7] Generating evaluation report...")
        
        report_path = self.output_dir / 'evaluation_report.json'
        with open(report_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"  ✓ Report saved: {report_path.name}")
        
        # Also save as text
        text_report_path = self.output_dir / 'evaluation_report.txt'
        with open(text_report_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("IMV-TES MODEL EVALUATION REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Model: {self.model_path.name}\n")
            f.write(f"Timestamp: {self.timestamp}\n\n")
            
            f.write("VALIDATION RESULTS\n")
            f.write("-" * 70 + "\n")
            for key, value in self.results['validation'].items():
                f.write(f"  {key:.<40} {value:.4f}\n")
            
            f.write("\nTEST RESULTS\n")
            f.write("-" * 70 + "\n")
            for key, value in self.results['test'].items():
                if key != 'detections_per_class':
                    f.write(f"  {key:.<40} {value}\n")
            
            if 'detection_analysis' in self.results:
                f.write("\nDETECTION ANALYSIS\n")
                f.write("-" * 70 + "\n")
                df = pd.DataFrame(self.results['detection_analysis'])
                f.write(df.to_string(index=False))
        
        print(f"  ✓ Text report saved: {text_report_path.name}")
    
    def print_summary(self):
        """Print evaluation summary"""
        print("\n" + "=" * 70)
        print("✅ EVALUATION COMPLETE")
        print("=" * 70)
        
        print(f"\n📊 VALIDATION METRICS:")
        for key, value in self.results['validation'].items():
            print(f"  • {key}: {value:.4f}")
        
        print(f"\n🧪 TEST METRICS:")
        print(f"  • Images: {self.results['test']['total_images']}")
        print(f"  • Detections: {self.results['test']['total_detections']}")
        print(f"  • Avg Confidence: {self.results['test']['avg_confidence']:.4f}")
        
        print(f"\n📁 Results saved to: {self.output_dir}/")
        
    def run_full_evaluation(self):
        """Run complete evaluation pipeline"""
        print("\n" + "=" * 70)
        print("🚀 STARTING MODEL EVALUATION")
        print("=" * 70)
        
        self.load_model()
        self.load_dataset_config()
        self.validate_on_val_set()
        results = self.test_on_test_set()
        self.analyze_detections(results)
        self.generate_plots()
        self.generate_report()
        self.print_summary()


def compare_models(model_paths, data_yaml):
    """Compare multiple trained models"""
    
    print("\n" + "=" * 70)
    print("🔍 MODEL COMPARISON")
    print("=" * 70)
    
    comparison_results = {}
    
    for model_path in model_paths:
        print(f"\nEvaluating: {Path(model_path).name}")
        evaluator = ModelEvaluator(model_path, data_yaml)
        evaluator.load_model()
        evaluator.load_dataset_config()
        evaluator.validate_on_val_set()
        
        comparison_results[Path(model_path).stem] = evaluator.results['validation']
    
    # Create comparison DataFrame
    df_comparison = pd.DataFrame(comparison_results).T
    print("\n" + df_comparison.to_string())
    
    # Save comparison
    comparison_path = Path('runs/evaluation/model_comparison.csv')
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    df_comparison.to_csv(comparison_path)
    
    print(f"\n✓ Comparison saved: {comparison_path}")


if __name__ == "__main__":
    import sys
    
    # Configuration
    project_root = Path("c:/Users/mshif/OneDrive/Desktop/Intelligent Multi-Violation Traffic Enforcement System")
    
    # Find latest trained model
    runs_dir = project_root / 'runs/detect'
    if runs_dir.exists():
        training_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
        if training_dirs:
            latest_run = training_dirs[-1]
            best_model = latest_run / 'weights/best.pt'
            
            if best_model.exists():
                evaluator = ModelEvaluator(
                    model_path=str(best_model),
                    data_yaml=str(project_root / 'data/combined/data.yaml')
                )
                evaluator.run_full_evaluation()
            else:
                print("❌ No trained model found")
        else:
            print("❌ No training runs found")
    else:
        print("❌ No runs directory found")
```

---

## 🔍 INFERENCE & VISUALIZATION

Create `scripts/inference_visualization.py`:

```python
#!/usr/bin/env python3
"""
Inference visualization for model predictions
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


class InferenceVisualizer:
    """Visualize model predictions"""
    
    def __init__(self, model_path, class_names=None):
        self.model = YOLO(str(model_path))
        self.class_names = class_names or [f"Class {i}" for i in range(20)]
    
    def predict_image(self, image_path, conf=0.25):
        """Predict on single image"""
        results = self.model.predict(
            source=str(image_path),
            conf=conf,
            save=False,
            verbose=False
        )
        return results[0]
    
    def visualize_prediction(self, image_path, result, output_path=None):
        """Visualize prediction on image"""
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        h, w = image.shape[:2]
        
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls)
                conf = float(box.conf)
                
                # Draw bbox
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"{self.class_names[class_id]}: {conf:.2f}"
                cv2.putText(image, label, (x1, y1 - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if output_path:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), image_bgr)
        
        return image
    
    def batch_process(self, image_dir, output_dir, conf=0.25):
        """Process multiple images"""
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for image_path in image_dir.glob('*.jpg'):
            result = self.predict_image(image_path, conf)
            output_path = output_dir / image_path.name
            self.visualize_prediction(image_path, result, output_path)
            print(f"✓ Processed: {image_path.name}")


# Usage
if __name__ == "__main__":
    model_path = "runs/detect/imv-tes-training/weights/best.pt"
    
    visualizer = InferenceVisualizer(model_path)
    
    # Single image
    result = visualizer.predict_image("test_image.jpg", conf=0.25)
    visualizer.visualize_prediction("test_image.jpg", result, "output.jpg")
    
    # Batch processing
    # visualizer.batch_process("data/combined/images/test", "runs/predictions")
```

---

## ✅ RUNNING EVALUATION

```bash
# Basic evaluation
python scripts/evaluate_model.py

# Compare multiple models
# (Edit script to specify model paths)
python scripts/evaluate_model.py --compare
```

---

## 📈 EXPECTED RESULTS

**Validation Performance**:
- mAP@0.5: 0.65-0.72
- mAP@0.5:0.95: 0.45-0.55
- Precision: 0.70-0.78
- Recall: 0.62-0.70

**Test Set Performance**:
- Average detection confidence: 0.70+
- Most detections: Vehicle classes (helmet, riders)
- High false positives possible: Road markings, shadows

