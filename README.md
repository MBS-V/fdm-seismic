# Fast Diffusion Model (FDM) for seismic noise attenuation: reproduction on SEG Wiki data

DAT-102 course project (IIT Roorkee). We reproduce Peng et al. (2025), *Fast diffusion model for seismic
data noise attenuation*, Geophysics 90(4), V357-V372, doi:10.1190/geo2024-0187.1, and test it on two SEG
Wiki synthetic models and four SEG Wiki field datasets (2-D land, 2-D marine, 3-D land, 3-D marine).

The authors' code is used unchanged from https://github.com/lexiaoheng/Mariana (commit b63ecab), cloned
into `third_party/Mariana` by `setup_env.sh`. Our files only wrap it (see `src/fdm_core.py`).
All FDM results use the paper's derivation-consistent fast update (eq. 16 with N = 0, `src/fast_eq17.py`);
the released code's update is kept as `fdm_code` for comparison.

## Data (all listed on the SEG Wiki Open Data page, https://wiki.seg.org/wiki/Open_data)

| Use | Dataset | SEG Wiki section | Notes |
|---|---|---|---|
| Training / validation | FaultSeg3D synthetic volumes | - | Wu et al. (2019), as in the paper |
| Synthetic 1 | AGL Elastic Marmousi (Marmousi2) | 14.1 | Vp + density SEG-Y from the SEG Wiki download link |
| Synthetic 2 | SEG/EAGE 3-D Overthrust | 17.1 | SEG link now returns 403; identical model from Zenodo 4252588 (states it re-hosts the SEG Wiki models). The 20 padded 1.5 km/s rows on top are removed (original 801 x 801 x 187 grid) |
| 2-D land | USGS NPRA regional line R-21 | 12 (NPRA, USGS) | USGS Open-File Report 01-0337 |
| 2-D marine | Mobil AVO Viking Graben line 12 | 5.3 | shot 503 (middle shot) |
| 3-D land | Stratton 3D | 6.2 | Bureau of Economic Geology, UT Austin; inline 156 |
| 3-D marine | F3 Netherlands | 7.1 | original data NAM / dGB Earth Sciences; benchmark copy Zenodo 3755060 (Alaudah et al., 2019), inline index 200 |

Synthetic sections are made by convolutional modelling (impedance -> two-way time at 2 ms -> reflectivity
-> 25 Hz Ricker), the same kind of data as FaultSeg3D. Trace spacing: Marmousi2 12.5 m, Overthrust 25 m.
Overthrust density from Gardner's relation. 100 test patches (128 x 128) per model are drawn at random
(seed 2026) from the whole section below the sea floor; their positions are in `data/processed/<model>/patch_locs.npy`.

## Run order (MFS cluster, Slurm)

| Step | Where | Command |
|---|---|---|
| setup | login node | `bash setup_env.sh` |
| download | login node | `bash scripts/01_download_data.sh` (Overthrust / F3 via the Zenodo links in the script) |
| FaultSeg preparation | CPU job | `python scripts/02_prepare_faultseg.py --src data/raw/faultseg` |
| training (done once) | GPU job | `sbatch slurm/train.sbatch` -> `checkpoints/fdm_ours_final.pth` (epoch 100) |
| B1 raw-data check | CPU | `python scripts/16_check_raw_data.py` |
| B2 prepare all test data + QC figures | CPU | `python scripts/17_prepare_all.py` |
| B3 every experiment | GPU job | `sbatch slurm/b3_rerun.sbatch` |
| B4 f-x decon + LDRR (Octave) | CPU job | `sbatch slurm/baselines_cpu.sbatch` |
| C  paper-style figures + tables | CPU | `python scripts/15_merge_baselines.py && python scripts/19_paper_figures.py` |

Scripts 05, 07 and 09 are the earlier (v1) versions of 17 and 19 and are kept only for reference.

## Outputs

```
results/qc/              QC figures of every dataset (velocity model, full section, patch positions)
results/synthetic/       S/N and time per method and noise level (summary.json), example patches
results/field/           denoised sections, local-similarity maps, estimated-t maps (summary.json)
results/paper_figures/   Figs. 2-10 of the paper redrawn from our results (+ extras)
results/paper_tables/    the same numbers as CSV tables
results/oracle_test.txt  fast-update check with a perfect noise predictor
```

## Folder layout

```
config.py            all settings (paper values)
src/fdm_core.py      model loading, eq. 26 t-estimate, eq. 30 normalisation, FDM/DDPM, patching
src/fast_eq17.py     the paper's fast reverse step
src/metrics.py       S/N, local similarity (Chen and Fomel, 2015)
octave/              f-x decon (SeismicLab) and LDRR (MATdrr) drivers for GNU Octave
scripts/             one script per step
slurm/               Slurm job files
data/processed       data used in every experiment    checkpoints   our trained weights + loss log
```

## Getting the trained checkpoint

`checkpoints/fdm_ours_final.pth` is stored with Git LFS, so clone the repository (the "Download ZIP"
button does not include LFS files):

    git clone https://github.com/MBS-V/fdm-seismic.git
    cd fdm-seismic && git lfs pull

If the LFS download fails, download the checkpoint from the repository's Releases page and place it in `checkpoints/`.

## Credits

Method and original code: Peng et al. (2025). Datasets: FaultSeg3D (Wu et al., 2019); AGL Elastic
Marmousi (Martin et al., 2006); SEG/EAGE Overthrust (Aminzadeh et al., 1997); USGS NPRA; Mobil AVO Viking
Graben (SEG); Stratton 3D (Bureau of Economic Geology, UT Austin); F3 Netherlands (NAM, dGB Earth
Sciences; Alaudah et al., 2019). Please follow each dataset's licence.
