#!/bin/bash
# Step 1: one-time software setup on the MFS LOGIN node (light work only:
# downloading and installing packages; nothing heavy is run here).
#
#   cd ~/fdm-seismic && bash setup_env.sh
set -e
cd "$(dirname "$0")"

# 1) conda: use the cluster's /opt/miniforge; install Miniconda only if none exists
if [ ! -f /opt/miniforge/etc/profile.d/conda.sh ] && [ ! -d "$HOME/miniconda3" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
fi
# activate conda wherever it is installed (MFS: /opt/miniforge)
for p in /opt/miniforge "$HOME/miniforge3" "$HOME/miniconda3"; do [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break; done

# 2) a clean environment with fixed versions (reproducibility)
if ! conda env list | grep -q "^fdm "; then
    conda create -y -n fdm python=3.10
fi
conda activate fdm
conda install -y -c conda-forge git-lfs
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir -r requirements.txt

# 3) the authors' code + pretrained weights (Git LFS, 154 MB)
mkdir -p third_party
if [ ! -d third_party/Mariana ]; then
    git lfs install
    git clone https://github.com/lexiaoheng/Mariana third_party/Mariana
fi
( cd third_party/Mariana && git checkout b63ecabc6b448e2133a78f0593640e609cf8f39e && git lfs pull )
W=third_party/Mariana/Mariana_Core/NoiseAttenuation/diffusion_model/Pretrained_model.pth
echo "authors' weights: $(du -h $W | cut -f1)  (must be ~154M, not a few hundred bytes)"
pip freeze > results_env_freeze.txt
conda clean -a -y >/dev/null 2>&1 || true
echo "SETUP DONE"
