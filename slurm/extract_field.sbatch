#!/bin/bash
#SBATCH --job-name=fdm_extract
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
. /opt/miniforge/etc/profile.d/conda.sh && conda activate fdm
cd "$SLURM_SUBMIT_DIR"
set -x
# 2D marine: Viking Graben
python scripts/06_inspect_segy.py data/raw/marine2d/seismic.segy
python scripts/07_extract_field.py --name marine2d --file data/raw/marine2d/seismic.segy --kind shot
# 3D land: Stratton
python scripts/06_inspect_segy.py data/raw/land3d/Stratton3D_32bit.sgy
python scripts/07_extract_field.py --name land3d --file data/raw/land3d/Stratton3D_32bit.sgy --kind inline
# 3D marine: F3
python3 -m zipfile -e data/raw/marine3d/f3_data.zip data/raw/marine3d/
F3=$(find data/raw/marine3d -name train_seismic.npy | head -1)
python scripts/07_extract_field.py --name marine3d --file "$F3" --kind npy_inline
