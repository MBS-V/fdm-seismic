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
