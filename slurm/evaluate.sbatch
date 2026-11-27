#!/bin/bash
#SBATCH --job-name=fdm_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# All experiments after training: synthetic (3 datasets x 2 weight sets) and
# field (4 datasets), then figures and tables.
# activate conda wherever it is installed (MFS: /opt/miniforge)
for p in /opt/miniforge "$HOME/miniforge3" "$HOME/miniconda3"; do [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break; done
conda activate fdm
cd "$SLURM_SUBMIT_DIR"
set -x
for W in ours authors; do
    python scripts/04_eval_synthetic.py --data faultseg --weights $W
done
python scripts/04_eval_synthetic.py --data faultseg --weights ours --estimate_t --methods fdm
for D in marmousi2 overthrust; do
    python scripts/04_eval_synthetic.py --data $D --weights ours
done
for N in land2d marine2d land3d marine3d; do
    [ -f data/processed/field/$N/noisy.npy ] && python scripts/08_denoise_field.py --name $N --weights ours
done
python scripts/09_figures.py
