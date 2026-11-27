#!/bin/bash
#SBATCH --job-name=fdm_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out
# Full training (200 epochs). --resume continues from checkpoints/last.pth
# if an earlier job stopped, so you can simply submit this file again.
# activate conda wherever it is installed (MFS: /opt/miniforge)
for p in /opt/miniforge "$HOME/miniforge3" "$HOME/miniconda3"; do [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break; done
conda activate fdm
cd "$SLURM_SUBMIT_DIR"
python scripts/03_train.py --resume
