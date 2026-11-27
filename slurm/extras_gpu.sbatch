#!/bin/bash
#SBATCH --job-name=fdm_extra
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Extra experiments (no existing result is changed):
#   A2/A5: sub-chain length (paper Figs. 2-3) and eq. 32 S/N curve
#   A3   : FDM with the other saved checkpoints (checkpoint selection)
. /opt/miniforge/etc/profile.d/conda.sh && conda activate fdm
cd "$SLURM_SUBMIT_DIR"; set -x
python scripts/12_subchain_and_snr_curve.py --weights ours
python scripts/12_subchain_and_snr_curve.py --weights authors
for E in ep50 ep150 ep200_diverged; do
  python scripts/04_eval_synthetic.py --data faultseg --weights checkpoints/fdm_ours_$E.pth --methods fdm
done
python scripts/13_field_t_maps.py --weights ours
