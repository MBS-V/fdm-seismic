#!/bin/bash
#SBATCH --job-name=fdm_rest
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
. /opt/miniforge/etc/profile.d/conda.sh && conda activate fdm
cd "$SLURM_SUBMIT_DIR"
set -x
python scripts/04_eval_synthetic.py --data overthrust --weights ours
for N in land2d marine2d land3d marine3d; do
    [ -f data/processed/field/$N/noisy.npy ] && python scripts/08_denoise_field.py --name $N --weights ours
done
python scripts/09_figures.py
