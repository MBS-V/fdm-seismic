# Fast Diffusion Model (FDM) for seismic noise attenuation: reproduction and new-data study

DAT-102 course project. We reproduce Peng et al. (2025), *Fast diffusion model for seismic data noise
attenuation*, Geophysics 90(4), doi:10.1190/geo2024-0187.1, and apply it to two SEG wiki synthetic
models and four field datasets (2D land, 2D marine, 3D land, 3D marine).

The authors' code is used unchanged from https://github.com/lexiaoheng/Mariana (commit b63ecab),
cloned into `third_party/Mariana`. Our files only wrap it (see `src/fdm_core.py` for the list of what is
added and why).

## Run order (MFS cluster, Slurm)

| Step | Where | Command |
|---|---|---|
| 1 setup | login node | `bash setup_env.sh` |
| 0 GPU check | GPU job | `sbatch slurm/env_check.sbatch` |
| 2 download | login node | `bash scripts/01_download_data.sh` |
| 3 prepare data | CPU job | `sbatch slurm/prepare.sbatch` |
| 4 extract field examples | CPU job | `scripts/07_extract_field.py` (once per dataset) |
| 5 train | GPU job | `sbatch slurm/train.sbatch` |
| 6 all experiments + figures | GPU job | `sbatch slurm/evaluate.sbatch` |
| 7 reproducibility check | GPU job | `sbatch slurm/reproduce.sbatch` |
| 8 package | login node | `bash make_submission.sh` |

## Folder layout

```
config.py            all settings (paper values)
src/fdm_core.py      model loading, eq. 26 t-estimate, eq. 30 normalisation, FDM/DDPM, patching
src/metrics.py       S/N, local similarity (Chen and Fomel, 2015)
src/fxdecon.py       f-x deconvolution baseline
scripts/00-10        one script per step
slurm/*.sbatch       Slurm job files
data/raw             downloads (not submitted)      data/processed  data used in every experiment
checkpoints          our trained weights + loss log  results         numbers, figures, LaTeX tables
```

## Data credits

FaultSeg3D (Wu et al., 2019); AGL Elastic Marmousi (CC BY 4.0); SEG/EAGE Overthrust model (CC BY 4.0);
Poland 2D Vibroseis Line 001 (Geofizyka Torun, public domain); Mobil AVO Viking Graben Line 12;
Stratton 3D (Bureau of Economic Geology, UT Austin); Kerry-3D (New Zealand Petroleum and Minerals).

## Data sources and credits

All datasets are publicly available. Only small processed subsets are stored in this repository
(`data/processed`); `scripts/01_download_data.sh` downloads the originals. Please cite the original
sources and follow each dataset's licence.

| Use | Dataset | Source |
|---|---|---|
| Training / validation | FaultSeg synthetic volumes | Wu et al. (2019), *Geophysics* |
| SEG synthetic 1 | Marmousi2 | Martin et al. (2006); files from the Allied Geophysical Lab, Univ. of Houston |
| SEG synthetic 2 | SEG/EAGE Overthrust model | Aminzadeh et al. (1997); HDF5 copy from Zenodo record 4252588 |
| 2D land | USGS NPRA regional line R-21 | U.S. Geological Survey Open-File Report 01-0337 |
| 2D marine | Mobil AVO Viking Graben line 12 | SEG open data |
| 3D land | Stratton 3D | Bureau of Economic Geology, Univ. of Texas at Austin (SEG wiki open data) |
| 3D marine | F3 Netherlands | dGB Earth Sciences; copy from Zenodo record 3755060 |

Method and original code: Peng et al. (2025), "Fast diffusion model for seismic data noise attenuation",
*Geophysics* 90(4), doi:10.1190/geo2024-0187.1; code at github.com/lexiaoheng/Mariana (not
redistributed here; `setup_env.sh` clones it at a fixed commit).

## Getting the trained checkpoint

`checkpoints/fdm_ours_final.pth` is stored with Git LFS, so clone the repository (the "Download ZIP"
button does not include LFS files):

    git clone https://github.com/MBS-V/fdm-seismic.git
    cd fdm-seismic && git lfs pull

If the LFS download fails, download the checkpoint from the repository's Releases page and place it in `checkpoints/`.
