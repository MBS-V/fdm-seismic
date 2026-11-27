"""Central settings for the whole project. Every script imports from here,
so a value is changed in one place only.

All numbers below come from the paper (Peng et al., 2025, Geophysics 90(4))
or from the authors' code (github.com/lexiaoheng/Mariana).
"""
import os

# ---------------------------------------------------------------- paths
ROOT = os.path.dirname(os.path.abspath(__file__))
MARIANA_DIR = os.path.join(ROOT, "third_party", "Mariana")        # authors' repo (git clone)
DATA_RAW = os.path.join(ROOT, "data", "raw")                       # downloaded files, untouched
DATA_PROC = os.path.join(ROOT, "data", "processed")                # .npy / .mat we create
RESULTS = os.path.join(ROOT, "results")                            # numbers, figures
CKPT_DIR = os.path.join(ROOT, "checkpoints")                       # our trained weights

# authors' pretrained weights (154 MB, Git LFS)
AUTHOR_WEIGHTS = os.path.join(MARIANA_DIR, "Mariana_Core", "NoiseAttenuation",
                              "diffusion_model", "Pretrained_model.pth")
OUR_WEIGHTS = os.path.join(CKPT_DIR, "fdm_ours_final.pth")

# ---------------------------------------------------------------- model (paper + code)
IMAGE_SIZE = 128            # patch size used everywhere
CHANNELS = 1
DIM_MULTS = (1, 2, 4)
TIMESTEPS = 200             # length of the DDPM Markov chain
BETA_START = 0.00115
BETA_END = 0.031
SCHEDULE = "linear_beta_schedule"

# ---------------------------------------------------------------- training (code: train.py)
BATCH_SIZE = 6
EPOCHS = 200
LR = 1e-3
LOSS = "huber"
N_TRAIN = 1000              # paper: 1000 training samples
N_VAL = 100                 # paper: 100 validation samples
SEED = 2026

# ---------------------------------------------------------------- normalisation constants
# mu_0 and sigma_0^2 of the training set (paper eqs. 28-30).
# The authors hard-code these for THEIR pretrained model.
AUTHOR_MU0 = 5.0297e-5
AUTHOR_SIGMA0_2 = 1.0853
# For OUR model they are computed from our training set and saved here:
OUR_STATS = os.path.join(DATA_PROC, "faultseg", "train_stats.json")

# ---------------------------------------------------------------- experiments
NOISE_LEVELS = [50, 100, 150, 200]   # paper: synthetic tests at t = 50, 100, 150, 200
