#!/bin/bash
#SBATCH --job-name=fdm_prepare
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# CPU-only data preparation (no GPU needed). Edit the field-file names if yours differ.
# activate conda wherever it is installed (MFS: /opt/miniforge)
for p in /opt/miniforge "$HOME/miniforge3" "$HOME/miniconda3"; do [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break; done
conda activate fdm
cd "$SLURM_SUBMIT_DIR"
set -x
python scripts/02_prepare_faultseg.py --src data/raw/faultseg
python scripts/05_make_seg_synthetics.py --model marmousi2  --src data/raw/marmousi2
python scripts/05_make_seg_synthetics.py --model overthrust --src data/raw/overthrust
for f in data/raw/land2d/*.sgy data/raw/marine2d/*.s*gy data/raw/land3d/*.sgy; do
    python scripts/06_inspect_segy.py "$f"
done
