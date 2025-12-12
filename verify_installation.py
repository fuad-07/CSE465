"""
Verification script to check if all dependencies are installed
Run this after pip installation completes
"""

def check_installation():
    """Check if all required packages are installed"""
    
    packages = [
        'torch',
        'torchvision',
        'ultralytics',
        'cv2',  # opencv-python
        'numpy',
        'pandas',
        'PIL',  # Pillow
        'matplotlib',
        'seaborn',
        'FastAPI',
        'uvicorn',
        'streamlit',
        'sklearn',  # scikit-learn
        'grad_cam',
        'lime',
        'filterpy',
        'yaml',  # pyyaml
        'tqdm',
        'requests',
        'jupyter',
        'pytest',
        'black',
        'flake8'
    ]
    
    missing = []
    installed = []
    
    print("=" * 60)
    print("IMV-TES Dependency Installation Verification")
    print("=" * 60)
    print()
    
    for package in packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'sklearn':
                import sklearn
            elif package == 'grad_cam':
                import grad_cam
            elif package == 'PIL':
                import PIL
            elif package == 'yaml':
                import yaml
            else:
                __import__(package)
            
            installed.append(package)
            print(f"✅ {package.ljust(20)} - Installed")
        except ImportError:
            missing.append(package)
            print(f"❌ {package.ljust(20)} - NOT FOUND")
    
    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"✅ Installed: {len(installed)}/{len(packages)}")
    print(f"❌ Missing: {len(missing)}/{len(packages)}")
    
    if missing:
        print()
        print("Missing packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print()
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print()
        print("🎉 ALL DEPENDENCIES INSTALLED SUCCESSFULLY!")
        return True


def verify_environment():
    """Verify Python environment and system"""
    import sys
    import platform
    
    print()
    print("=" * 60)
    print("Environment Information")
    print("=" * 60)
    
    print(f"Python Version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Machine: {platform.machine()}")
    
    # Check CUDA availability (for GPU)
    try:
        import torch
        print(f"PyTorch Version: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    except:
        print("PyTorch not available yet")


def verify_project_structure():
    """Verify project directory structure"""
    from pathlib import Path
    
    print()
    print("=" * 60)
    print("Project Structure Verification")
    print("=" * 60)
    
    required_dirs = [
        'src',
        'configs',
        'data/datasets',
        'models/weights',
        'tests',
        'notebooks'
    ]
    
    required_files = [
        'Academic_Proposal.md',
        'README.md',
        'requirements.txt',
        'main.py',
        'setup.py',
        '.gitignore'
    ]
    
    print("\nRequired Directories:")
    for dir_path in required_dirs:
        exists = Path(dir_path).exists()
        status = "✅" if exists else "❌"
        print(f"{status} {dir_path}")
    
    print("\nRequired Files:")
    for file_path in required_files:
        exists = Path(file_path).exists()
        status = "✅" if exists else "❌"
        print(f"{status} {file_path}")


def verify_modules():
    """Verify IMV-TES modules can be imported"""
    print()
    print("=" * 60)
    print("IMV-TES Modules Verification")
    print("=" * 60)
    
    modules = [
        ('src.detection', 'YOLOv8Detector'),
        ('src.tracking', 'DeepSORTTracker'),
        ('src.violations', 'ViolationEngine'),
        ('src.xai', 'ExplainabilityModule'),
        ('src.pipeline', 'IMVTESPipeline'),
    ]
    
    for module_name, class_name in modules:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)
            print(f"✅ {module_name}.{class_name}")
        except ImportError as e:
            print(f"❌ {module_name}.{class_name} - {str(e)}")
        except AttributeError:
            print(f"❌ {module_name}.{class_name} - Class not found")


if __name__ == '__main__':
    try:
        print("\n" + "🚀 " * 20)
        print("IMV-TES Installation Verification")
        print("🚀 " * 20 + "\n")
        
        # Run all checks
        deps_ok = check_installation()
        verify_environment()
        verify_project_structure()
        
        if deps_ok:
            try:
                verify_modules()
            except Exception as e:
                print(f"\nNote: Module import test requires project to be in Python path")
        
        print("\n" + "=" * 60)
        if deps_ok:
            print("✅ VERIFICATION COMPLETE - System Ready!")
        else:
            print("⚠️  VERIFICATION COMPLETE - Some packages missing")
        print("=" * 60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Verification Error: {str(e)}\n")
