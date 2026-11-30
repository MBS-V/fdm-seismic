DAT-102 FDM project - how to check that the results reproduce
Mallipeddi Bhavagna Sai (24125027), Sneha Srishti (24125036)
=====================================================================

What the check does
  scripts/10_check_reproducibility.py reloads our trained network
  (checkpoints/fdm_ours_final.pth), adds the same noise with the same seed,
  runs FDM again on
    - the 100 FaultSeg3D test patches at t = 50, 100, 150, 200, and
    - the four field sections (2-D land, 2-D marine, 3-D land, 3-D marine),
  and compares every number with the value saved in results/.
  It prints one line per number and ends with
      REPRODUCIBILITY CHECK: PASS
  No GPU is needed. On a normal laptop CPU it takes about 10-20 minutes.

Expected output (saved results)
  synthetic t= 50: saved 14.300 dB    synthetic t=100: saved 10.522 dB
  synthetic t=150: saved  7.511 dB    synthetic t=200: saved  3.769 dB
  field land2d 0.5680   land3d 0.2359   marine2d 0.0817   marine3d 0.3779

Steps (Windows)
  1. Install Python 3.10 - 3.13 from python.org (tick "Add Python to PATH").
  2. Unzip this folder, open it, and double-click  run_check.bat
     (first run installs the packages: torch and torchvision (CPU), numpy,
     scipy, einops, tqdm, matplotlib, scikit-image - needs internet once,
     about 300 MB).

Steps (Linux / macOS)
     bash run_check.sh

Where everything is
  (report and presentation: folders 1_Presentation and 2_Manuscript on the USB)
  results/paper_figures/  every figure of the report, in the paper's formats
  results/paper_tables/   the numbers behind them (CSV)
  results/qc/             quality-control figures of every dataset
  data/processed/         the exact data used in every experiment
  scripts/, slurm/        the code that produced everything, in run order
  third_party/Mariana/    the authors' code (Peng et al. 2025), unchanged
Online copy: https://github.com/MBS-V/fdm-seismic (release v2.0)
