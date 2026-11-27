#!/bin/bash
#SBATCH --job-name=fdm_all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# Every experiment again with the corrected fast update (paper eq. 17),
# plus the released-code update on FaultSeg for comparison, then all figures.
. /opt/miniforge/etc/profile.d/conda.sh && conda activate fdm
cd "$SLURM_SUBMIT_DIR"
set -x
rm -rf results/synthetic results/field results/figures results/tables
python scripts/11_check_fast_update.py | tee results_oracle_test.txt
python scripts/04_eval_synthetic.py --data faultseg   --weights ours    --methods fdm,fdm_code,ddpm,fxdecon
python scripts/04_eval_synthetic.py --data faultseg   --weights authors --methods fdm,fdm_code,ddpm,fxdecon
python scripts/04_eval_synthetic.py --data faultseg   --weights ours    --estimate_t --methods fdm
python scripts/04_eval_synthetic.py --data marmousi2  --weights ours
python scripts/04_eval_synthetic.py --data overthrust --weights ours
for N in land2d marine2d land3d marine3d; do
    [ -f data/processed/field/$N/noisy.npy ] && python scripts/08_denoise_field.py --name $N --weights ours
done
python scripts/09_figures.py
