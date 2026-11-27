#!/bin/bash
#SBATCH --job-name=fdm_repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# activate conda wherever it is installed (MFS: /opt/miniforge)
for p in /opt/miniforge "$HOME/miniforge3" "$HOME/miniconda3"; do [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break; done
conda activate fdm
cd "$SLURM_SUBMIT_DIR"
python scripts/10_check_reproducibility.py --weights ours
