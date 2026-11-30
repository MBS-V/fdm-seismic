@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install "numpy>=1.26.4" "scipy>=1.13.1" matplotlib einops tqdm scikit-image
.venv\Scripts\python scripts\10_check_reproducibility.py --weights ours
pause
