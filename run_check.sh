#!/bin/bash
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install "numpy>=1.26.4" "scipy>=1.13.1" matplotlib einops tqdm scikit-image
.venv/bin/python scripts/10_check_reproducibility.py --weights ours
