from setuptools import setup, find_packages

setup(
    name="imv-tes",
    version="1.0.0",
    description="Intelligent Multi-Violation Traffic Enforcement System for Bangladeshi Roads",
    author="IMV-TES Development Team",
    python_requires=">=3.8",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "ultralytics>=8.0.0",
        "opencv-python>=4.8.0",
        "filterpy>=1.4.0",
        "scikit-learn>=1.3.0",
        "grad-cam>=1.4.0",
        "lime>=0.2.0",
        "numpy>=1.24.0",
        "pandas>=2.1.0",
        "Pillow>=10.0.0",
        "matplotlib>=3.8.0",
        "FastAPI>=0.104.0",
        "uvicorn>=0.24.0",
        "Streamlit>=1.28.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
    ],
    entry_points={
        "console_scripts": [
            "imv-tes=src.cli:main",
        ],
    },
)
