#!/bin/bash
#SBATCH --job-name=fdm_synth
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
. /opt/miniforge/etc/profile.d/conda.sh && conda activate fdm
cd "$SLURM_SUBMIT_DIR"
set -x
python scripts/04_eval_synthetic.py --data faultseg  --weights ours
python scripts/04_eval_synthetic.py --data faultseg  --weights authors
python scripts/04_eval_synthetic.py --data faultseg  --weights ours --estimate_t --methods fdm
python scripts/04_eval_synthetic.py --data marmousi2 --weights ours
