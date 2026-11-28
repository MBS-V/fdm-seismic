#!/bin/bash
#SBATCH --job-name=fdm_b3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
# B3: every experiment after training, on the new SEG Wiki data (from B2).
# Keeps results/qc. A failing step is recorded and the job carries on.
. /opt/miniforge/etc/profile.d/conda.sh && conda activate fdm
cd "$SLURM_SUBMIT_DIR"
FAILS=""
run() { echo; echo ">>>>> $(date +%H:%M:%S) $*"; "$@" || FAILS="$FAILS
  FAILED: $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
rm -rf results/synthetic results/field results/figures results/tables

# 1. oracle test of the fast update (paper eq. 17 vs released code)
run bash -c "python scripts/11_check_fast_update.py | tee results/oracle_test.txt"
# 2. FaultSeg (paper Figs. 4-5): our weights and the authors' weights
for W in ours authors; do
  run python scripts/04_eval_synthetic.py --data faultseg --weights $W --methods fdm,fdm_code,ddpm,fxdecon
  run python scripts/04_eval_synthetic.py --data faultseg --weights $W --estimate_t --methods fdm
done
# 3. SEG Wiki synthetics: Marmousi2 and Overthrust
for D in marmousi2 overthrust; do
  for W in ours authors; do
    run python scripts/04_eval_synthetic.py --data $D --weights $W
  done
done
# 4. field data: 2-D land, 2-D marine, 3-D land, 3-D marine
for N in land2d marine2d land3d marine3d; do
  for W in ours authors; do
    run python scripts/08_denoise_field.py --name $N --weights $W
  done
done
run python scripts/13_field_t_maps.py --weights ours
# 5. sub-chain length + eq. 32 curve (paper Figs. 2-3) and best L for every t
for W in ours authors; do
  run python scripts/12_subchain_and_snr_curve.py --weights $W
  run python scripts/18_optimal_L.py --weights $W
done
# 6. checkpoint comparison (only if the files exist)
for E in ep50 ep150 ep200_diverged; do
  [ -f checkpoints/fdm_ours_$E.pth ] && run python scripts/04_eval_synthetic.py --data faultseg --weights checkpoints/fdm_ours_$E.pth --methods fdm
done
# 7. reproducibility check against the numbers just saved
run python scripts/10_check_reproducibility.py --weights ours

echo; echo "================ B3 SUMMARY ================"
if [ -z "$FAILS" ]; then echo "ALL STEPS OK"; else echo "$FAILS"; fi
find results -name summary.json | sort
echo "B3 DONE $(date)"
