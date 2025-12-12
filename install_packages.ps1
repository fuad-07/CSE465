# IMV-TES Package Installation Script
# Run: powershell -ExecutionPolicy Bypass -File install_packages.ps1

$env:CONDA_PREFIX = "C:\Users\mshif\anaconda3\envs\imv-tes"
$pip_exe = "C:\Users\mshif\anaconda3\Scripts\conda.exe"

Write-Host "========================================" -ForegroundColor Green
Write-Host "IMV-TES Package Installation" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# Stage 1: Core packages
Write-Host "`n[Stage 1] Installing core packages..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install --upgrade pip setuptools wheel

# Stage 2: Data science stack
Write-Host "`n[Stage 2] Installing data science packages..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install numpy pandas pillow matplotlib seaborn pyyaml tqdm requests

# Stage 3: PyTorch CPU
Write-Host "`n[Stage 3] Installing PyTorch (CPU)..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Stage 4: Computer Vision & ML
Write-Host "`n[Stage 4] Installing computer vision packages..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install opencv-python ultralytics scikit-learn filterpy

# Stage 5: Explainability
Write-Host "`n[Stage 5] Installing explainability packages..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install "pytorch-grad-cam>=1.4.8" lime

# Stage 6: APIs and Web
Write-Host "`n[Stage 6] Installing API packages..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install fastapi uvicorn streamlit

# Stage 7: Development tools
Write-Host "`n[Stage 7] Installing development tools..." -ForegroundColor Yellow
& $pip_exe run -n imv-tes pip install jupyter notebook ipython pytest black flake8

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "Installation Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
