#!/usr/bin/env python
"""
IMV-TES Command Line Interface
Main entry point for the system
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import create_pipeline
from src.detection import create_detector
from src.tracking import create_tracker
from src.violations import create_engine
from src.utils import load_config, create_directory


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description='Intelligent Multi-Violation Traffic Enforcement System'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Process video command
    process_parser = subparsers.add_parser('process', help='Process video file')
    process_parser.add_argument('video', help='Path to video file')
    process_parser.add_argument('-o', '--output', help='Output video path')
    process_parser.add_argument('-c', '--config', default='configs',
                              help='Configuration directory')
    process_parser.add_argument('--no-display', action='store_true',
                              help='Do not display results')
    
    # Train model command
    train_parser = subparsers.add_parser('train', help='Train detection model')
    train_parser.add_argument('data', help='Path to dataset YAML')
    train_parser.add_argument('-e', '--epochs', type=int, default=100,
                            help='Number of epochs')
    train_parser.add_argument('-b', '--batch', type=int, default=16,
                            help='Batch size')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate system')
    eval_parser.add_argument('video', help='Path to test video')
    eval_parser.add_argument('-c', '--config', default='configs',
                           help='Configuration directory')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Run tests')
    test_parser.add_argument('--coverage', action='store_true',
                           help='Generate coverage report')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run demo')
    
    args = parser.parse_args()
    
    if args.command == 'process':
        process_video(args.video, args.output, args.config, 
                     not args.no_display)
    elif args.command == 'train':
        train_model(args.data, args.epochs, args.batch)
    elif args.command == 'evaluate':
        evaluate(args.video, args.config)
    elif args.command == 'test':
        run_tests(args.coverage)
    elif args.command == 'demo':
        run_demo()
    else:
        parser.print_help()


def process_video(video_path, output_path, config_dir, display):
    """Process video file"""
    print(f"Processing video: {video_path}")
    
    pipeline = create_pipeline(config_dir)
    violations = pipeline.process_video(video_path, output_path, draw_results=display)
    
    # Print statistics
    stats = pipeline.get_violation_statistics()
    print("\n=== Violation Detection Results ===")
    print(f"Total violations detected: {stats['total_violations']}")
    print(f"Unique violation types: {stats['unique_violations']}")
    print(f"Average confidence: {stats['average_confidence']:.2f}")
    print("\nBreakdown:")
    for violation_type, count in stats['violation_breakdown'].items():
        print(f"  {violation_type}: {count}")


def train_model(data_yaml, epochs, batch_size):
    """Train detection model"""
    print(f"Training model on dataset: {data_yaml}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    
    detector = create_detector()
    results = detector.train(data_yaml, epochs=epochs, img_size=640)
    print("Training completed!")


def evaluate(video_path, config_dir):
    """Evaluate system on video"""
    print(f"Evaluating on: {video_path}")
    
    pipeline = create_pipeline(config_dir)
    violations = pipeline.process_video(video_path, output_path=None, draw_results=True)
    
    stats = pipeline.get_violation_statistics()
    print("\n=== Evaluation Results ===")
    print(f"Total violations: {stats['total_violations']}")
    print(f"Average confidence: {stats['average_confidence']:.2f}")


def run_tests(coverage=False):
    """Run test suite"""
    import pytest
    
    args = ['tests/', '-v']
    if coverage:
        args.extend(['--cov=src', '--cov-report=html'])
    
    pytest.main(args)


def run_demo():
    """Run demo on sample frame"""
    print("Running IMV-TES demo...")
    
    import numpy as np
    import cv2
    
    # Create dummy frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, 'IMV-TES Demo', (200, 240),
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
    cv2.putText(frame, 'Ready for processing', (180, 280),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1)
    
    cv2.imshow('IMV-TES', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("Demo completed!")


if __name__ == '__main__':
    main()
