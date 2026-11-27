#!/bin/bash
#SBATCH --job-name=fdm_base
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=20
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Paper baselines with the original MATLAB codes in GNU Octave (CPU only, no GPU).
. /opt/miniforge/etc/profile.d/conda.sh
cd "$SLURM_SUBMIT_DIR"; set -x
conda activate fdm
python scripts/14_export_baseline_inputs.py || exit 1
conda activate octave
mkdir -p data/processed/baselines/out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for f in data/processed/baselines/in/*.mat; do        # 16 inputs, one Octave process each
  b=$(basename $f)
  octave --no-gui --quiet --eval "addpath('octave'); run_baselines('$f', 'data/processed/baselines/out/$b')" \
    > logs/octave_${b%.mat}.log 2>&1 &
done
wait
grep -h "f-x" logs/octave_*.log
ls data/processed/baselines/out | wc -l
conda activate fdm
python scripts/15_merge_baselines.py && python scripts/09_figures.py
