"""Thin wrapper around the authors' Fast Diffusion Model (FDM) code.

We import the authors' network and diffusion classes unchanged from
third_party/Mariana. What this file adds:
  * building / loading the model in one call,
  * the paper's normalisation (eqs. 28-30) with mu_0, sigma_0^2 as inputs
    instead of hard-coded numbers (needed for our own trained model),
  * the paper's noise-level -> t estimate (eq. 26) WITHOUT the integer
    rounding bug in the authors' utils/cul_t.py (int() of the PCA noise
    variance makes t = 0 whenever the data amplitudes are small),
  * batched denoising of many 128x128 patches that share one t,
  * patching / stitching of whole sections (paper: field data are cut into
    patches and every patch is processed separately).

Index convention (follows the authors' code exactly):
  alphas_cumprod[k], k = 0..199.  A patch "at step k" is
      x_k = sqrt(abar[k]) * x0 + sqrt(1 - abar[k]) * z
  FDM  reverse from step k : model.p_fast_sample_loop(x, t=k)
  DDPM reverse from step k : model.p_sample_loop(x, t=k+1)
  The paper's noise levels t = 50, 100, 150, 200 are steps k = t - 1.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

if C.MARIANA_DIR not in sys.path:
    sys.path.insert(0, C.MARIANA_DIR)

from Mariana_Core.NoiseAttenuation.diffusion_model.noisePredictModels.Unet.UNet import Unet  # noqa: E402
from Mariana_Core.NoiseAttenuation.diffusion_model.diffusionModels.simpleDiffusion.simpleDiffusion import DiffusionModel  # noqa: E402
from Mariana_Core.utils.noise_level_estimate import noise_level_estimate  # noqa: E402
from src.fast_eq17 import p_fast_sample_loop_eq17  # noqa: E402

# same beta schedule as the model (used by normalisation and t estimate)
BETAS = np.linspace(C.BETA_START, C.BETA_END, C.TIMESTEPS)
ABAR = np.cumprod(1.0 - BETAS)


# ----------------------------------------------------------------------------- model
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(device=None):
    device = device or get_device()
    unet = Unet(dim=C.IMAGE_SIZE, channels=C.CHANNELS, dim_mults=C.DIM_MULTS)
    model = DiffusionModel(schedule_name=C.SCHEDULE, timesteps=C.TIMESTEPS,
                           beta_start=C.BETA_START, beta_end=C.BETA_END,
                           denoise_model=unet).to(device)
    return model


def load_model(weights, device=None):
    """weights: 'authors', 'ours', or a path to a .pth state_dict."""
    device = device or get_device()
    path = {"authors": C.AUTHOR_WEIGHTS, "ours": C.OUR_WEIGHTS}.get(weights, weights)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"weights not found: {path}")
    if os.path.getsize(path) < 1_000_000:
        raise RuntimeError(f"{path} is only {os.path.getsize(path)} bytes - this is a Git LFS "
                           "pointer, not the real weights. Run `git lfs pull` in third_party/Mariana.")
    model = build_model(device)
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:          # our checkpoints
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    return model


def get_stats(weights):
    """mu_0 and sigma_0^2 that belong to a set of weights."""
    if weights == "authors":
        return C.AUTHOR_MU0, C.AUTHOR_SIGMA0_2
    import json
    with open(C.OUR_STATS) as f:
        s = json.load(f)
    return s["mu0"], s["sigma0_2"]


# ----------------------------------------------------------------------------- paper eqs.
def estimate_noise_var(patch, device=None):
    """PCA noise-variance estimate (Chen et al. 2015), multiscale, as in
    the authors' cul_t.py - but kept as a float (bug fix)."""
    device = device or get_device()
    x = torch.tensor(np.ascontiguousarray(patch), dtype=torch.float64, device=device)[None, None]
    est = 0.0
    while x.shape[2] > 9 and x.shape[3] > 9:
        est = max(est, float(noise_level_estimate(x)))
        x = x[:, :, ::2, ::2]
    return est


def estimate_t(patch, sigma0_2, device=None):
    """Paper eq. 26: find step k whose abar matches the patch's S/N."""
    sigma_y2 = float(np.var(patch))
    sigma_n2 = estimate_noise_var(patch, device)
    if sigma_y2 <= 0:
        return 1
    abar_field = (sigma_y2 - sigma_n2) / (sigma_n2 * sigma0_2 - sigma_n2 + sigma_y2)
    k = int(np.argmin(np.abs(ABAR - abar_field)))
    return int(np.clip(k, 1, C.TIMESTEPS - 1))


def normalise(patch, k, mu0, sigma0_2):
    """Paper eq. 30 (authors' utils/norm.py, mode='norm')."""
    mu, var = float(np.mean(patch)), float(np.var(patch)) + 1e-20
    a = ABAR[k - 1]
    out = mu0 * np.sqrt(a) + (patch - mu) / np.sqrt(var) * np.sqrt(a * sigma0_2 + 1 - a)
    return out, mu, var


def denormalise(out, k, mu, var, sigma0_2):
    """Authors' utils/norm.py, mode='reverse' (restores field amplitudes)."""
    a = ABAR[k - 1]
    s2 = var - var * (1 - a) / (sigma0_2 * a - a + 1)
    o_mu, o_var = float(np.mean(out)), float(np.var(out)) + 1e-20
    return (out - o_mu) / np.sqrt(o_var) * np.sqrt(max(s2, 0.0)) + mu


def add_diffusion_noise(x0, k, rng):
    """Paper's synthetic test: x_k = sqrt(abar_k) x0 + sqrt(1-abar_k) z."""
    z = rng.standard_normal(x0.shape).astype(np.float32)
    return (np.sqrt(ABAR[k]) * x0 + np.sqrt(1 - ABAR[k]) * z).astype(np.float32)


# ----------------------------------------------------------------------------- reverse process
@torch.no_grad()
def reverse(model, patches, k, method="fdm", batch=32):
    """Run the reverse process on N patches (N,128,128) that share step k.
    method: 'fdm' (fast sub-chain, paper) or 'ddpm' (full chain, baseline)."""
    device = next(model.parameters()).device
    out = np.empty_like(patches, dtype=np.float32)
    for i in range(0, len(patches), batch):
        x = torch.tensor(patches[i:i + batch], dtype=torch.float32, device=device)[:, None]
        if method == "fdm":                       # paper eq. 17 (with square roots)
            y = p_fast_sample_loop_eq17(model, x, t=int(k))
        elif method == "fdm_code":                # the released code's update (no square roots)
            y = model.p_fast_sample_loop(x, t=int(k))
        elif method == "ddpm":
            y = model.p_sample_loop(x, t=int(k) + 1)
        else:
            raise ValueError(method)
        out[i:i + batch] = y[:, 0].float().cpu().numpy()
    return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- patching
def to_patches(section, size=C.IMAGE_SIZE):
    """Cut a 2D section (time x traces) into non-overlapping size x size
    patches. The edge is padded by reflection so nothing is lost."""
    nt, nx = section.shape
    pt, px = (-nt) % size, (-nx) % size
    padded = np.pad(section, ((0, pt), (0, px)), mode="reflect")
    rows, cols = padded.shape[0] // size, padded.shape[1] // size
    p = padded.reshape(rows, size, cols, size).transpose(0, 2, 1, 3).reshape(-1, size, size)
    return p.astype(np.float32), (nt, nx, rows, cols)


def from_patches(patches, meta, size=C.IMAGE_SIZE):
    nt, nx, rows, cols = meta
    full = patches.reshape(rows, cols, size, size).transpose(0, 2, 1, 3).reshape(rows * size, cols * size)
    return full[:nt, :nx]


def denoise_section(model, section, sigma0_2, mu0, method="fdm", batch=32, log=print):
    """Field-data workflow of the paper (Algorithm 2), patch by patch:
    estimate t -> normalise -> reverse process -> restore amplitudes."""
    patches, meta = to_patches(section)
    ks = np.array([estimate_t(p, sigma0_2) for p in patches])
    normed = np.empty_like(patches)
    stats = []
    for i, (p, k) in enumerate(zip(patches, ks)):
        normed[i], mu, var = normalise(p, k, mu0, sigma0_2)
        stats.append((mu, var))
    out = np.empty_like(patches)
    sync(); t0 = time.time()
    for k in np.unique(ks):                       # patches with the same t go in one batch
        idx = np.where(ks == k)[0]
        out[idx] = reverse(model, normed[idx], k, method, batch)
    sync(); gpu_time = time.time() - t0
    for i, k in enumerate(ks):
        out[i] = denormalise(out[i], k, *stats[i], sigma0_2)
    log(f"  {method}: {len(patches)} patches, t range {ks.min()}-{ks.max()}, "
        f"reverse time {gpu_time:.2f} s")
    return from_patches(out, meta), ks.reshape(meta[2], meta[3]), gpu_time
