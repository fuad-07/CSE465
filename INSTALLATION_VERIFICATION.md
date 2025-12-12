# Installation Verification Guide

## After Dependencies Installation Completes

Once `pip install` finishes installing all 44 packages, run this verification script to confirm everything is working.

## Run Verification

```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python verify_installation.py
```

## What Gets Verified

The script checks:

1. **All 24 Core Dependencies**
   - PyTorch, TorchVision, UltraLytics
   - OpenCV, NumPy, Pandas, Pillow
   - FastAPI, Streamlit, Jupyter
   - And more...

2. **Python Environment**
   - Python version
   - CUDA availability (GPU support)
   - Platform information

3. **Project Structure**
   - All required directories exist
   - All required files present
   - Proper organization

4. **IMV-TES Modules**
   - Detection module loads ✓
   - Tracking module loads ✓
   - Violation engine loads ✓
   - Explainability module loads ✓
   - Pipeline loads ✓

## Expected Output

```
============================================================
IMV-TES Installation Verification
============================================================

✅ torch                 - Installed
✅ torchvision           - Installed
✅ ultralytics           - Installed
✅ cv2                   - Installed
✅ numpy                 - Installed
✅ pandas                - Installed
... (total 24 packages)

============================================================
Summary
============================================================
✅ Installed: 24/24
❌ Missing: 0/24

🎉 ALL DEPENDENCIES INSTALLED SUCCESSFULLY!

============================================================
Environment Information
============================================================
Python Version: 3.10.19
Platform: Windows-10
PyTorch Version: 2.1.2
CUDA Available: True (if GPU)

============================================================
Project Structure Verification
============================================================

Required Directories:
✅ src
✅ configs
✅ data/datasets
✅ models/weights
✅ tests
✅ notebooks

Required Files:
✅ Academic_Proposal.md
✅ README.md
✅ requirements.txt
✅ main.py
✅ setup.py
✅ .gitignore

============================================================
VERIFICATION COMPLETE - System Ready!
============================================================
```

## If Something is Missing

### Missing Python Packages

```powershell
# Re-run installation
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes pip install -r requirements.txt
```

### Missing Project Files/Directories

If any directories or files are missing, the project initialization was incomplete. Contact support or re-initialize:

```powershell
# Verify git status
git status

# Or re-clone/re-setup project
```

## Next Steps After Verification Passes

### 1. Run Demo
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py demo
```

### 2. Download Bangladeshi Datasets
Follow `DATA_PREPARATION_GUIDE.md` to download and prepare datasets

### 3. Run Tests
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes pytest tests/ -v
```

### 4. Start Training
```powershell
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py train data/dataset.yaml -e 100
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "pip: command not found" | Use full conda path: `C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes pip install` |
| "ModuleNotFoundError: No module named 'torch'" | Run `pip install -r requirements.txt` again |
| "CUDA not available" | System doesn't have GPU, will use CPU (slower) |
| "Project structure missing" | Ensure you're in correct directory with all files |

## Verification Checklist

Before starting development, ensure:

- ✅ Verification script runs without errors
- ✅ All 24+ packages installed
- ✅ Project structure complete
- ✅ All modules load successfully
- ✅ Python version is 3.10
- ✅ Conda environment activated

## Quick Command Summary

```powershell
# Verify installation
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python verify_installation.py

# Test with demo
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python main.py demo

# Run unit tests
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes pytest tests/ -v

# Check versions
C:\Users\mshif\anaconda3\Scripts\conda.exe run -n imv-tes python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

---

**Document**: Installation Verification Guide
**Created**: December 11, 2025
**Version**: 1.0.0
**Status**: Ready to Use
