"""Step 8: the paper's field-data experiment on one extracted example.

Model trained on synthetic data, applied WITHOUT fine-tuning (paper:
"transfer learning"). The section is cut into 128 x 128 patches; for every
patch t is estimated (eq. 26), the patch is normalised (eq. 30), the
reverse process is run, and amplitudes are restored.
Methods: FDM (paper), DDPM (baseline, full chain), f-x decon (baseline).
Metrics (paper, no ground truth): average local similarity between the
denoised data and the removed noise (lower = less signal leakage), and time.

    python scripts/08_denoise_field.py --name land2d --weights ours
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from src.fxdecon import fx_decon  # noqa: E402
from src.metrics import mean_local_similarity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default="ours")
    ap.add_argument("--methods", default="fdm,ddpm,fxdecon")
    a = ap.parse_args()

    torch.manual_seed(C.SEED)
    src = os.path.join(C.DATA_PROC, "field", a.name)
    noisy = np.load(os.path.join(src, "noisy.npy")).astype(np.float32)
    model = F.load_model(a.weights)
    mu0, s02 = F.get_stats(a.weights if a.weights in ("ours", "authors") else "ours")
    out = os.path.join(C.RESULTS, "field", f"{a.name}_{os.path.basename(str(a.weights)).replace('.pth', '')}")
    os.makedirs(out, exist_ok=True)
    print(f"{a.name}: section {noisy.shape} (time x trace)")

    summary = {"name": a.name, "weights": str(a.weights), "shape": list(noisy.shape), "methods": {}}
    for m in a.methods.split(","):
        if m in ("fdm", "fdm_code", "ddpm"):
            den, tmap, dt = F.denoise_section(model, noisy, s02, mu0, method=m)
            np.save(os.path.join(out, "t_map.npy"), tmap)
        else:
            t0 = time.time()
            den = fx_decon(noisy)
            dt = time.time() - t0
            print(f"  fxdecon: {dt:.2f} s (CPU)")
        removed = noisy - den
        ls, lmap = mean_local_similarity(den, removed)
        np.save(os.path.join(out, f"{m}_denoised.npy"), den.astype(np.float32))
        np.save(os.path.join(out, f"{m}_localsim.npy"), lmap.astype(np.float32))
        summary["methods"][m] = {"time_s": float(dt), "mean_local_similarity": ls}
        print(f"  {m}: mean local similarity {ls:.4f}")

    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
