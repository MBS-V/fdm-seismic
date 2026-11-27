"""Step 10: prove the results are reproducible (for Ms Ekta Yadav's check).

Re-runs FDM from scratch (same weights, same seed, same noise) on
  * the FaultSeg validation set at t = 50, 100, 150, 200, and
  * every extracted field example,
then compares with the numbers saved in results/. It prints PASS when every
new number matches the saved one within a small tolerance (GPU arithmetic
can differ in the last digits between machines).

    python scripts/10_check_reproducibility.py --weights ours
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from src.metrics import snr_db, mean_local_similarity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ours")
    ap.add_argument("--tol_db", type=float, default=0.05)
    ap.add_argument("--tol_ls", type=float, default=0.005)
    a = ap.parse_args()
    ok = True
    model = F.load_model(a.weights)
    mu0, s02 = F.get_stats(a.weights)

    # ---- synthetic (FDM)
    ref = json.load(open(os.path.join(C.RESULTS, "synthetic", f"faultseg_{a.weights}", "summary.json")))
    torch.manual_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)           # same generator sequence as 04_eval_synthetic.py
    x0 = np.load(os.path.join(C.DATA_PROC, "faultseg", "val_clean.npy"))[:ref["n"]]
    for row in ref["rows"]:
        k = row["t"] - 1
        noisy = F.add_diffusion_noise(x0, k, rng)
        den = F.reverse(model, noisy, k, "fdm")
        snr = float(np.mean([snr_db(c, d) for c, d in zip(x0, den)]))
        good = abs(snr - row["snr_fdm"]) <= a.tol_db
        ok &= good
        print(f"synthetic t={row['t']:3d}: saved {row['snr_fdm']:.3f} dB, now {snr:.3f} dB -> {'OK' if good else 'DIFFERENT'}")

    # ---- field (FDM)
    for d in sorted(glob.glob(os.path.join(C.RESULTS, "field", f"*_{a.weights}"))):
        s = json.load(open(os.path.join(d, "summary.json")))
        if "fdm" not in s["methods"]:
            continue
        torch.manual_seed(C.SEED)
        noisy = np.load(os.path.join(C.DATA_PROC, "field", s["name"], "noisy.npy"))
        den, _, _ = F.denoise_section(model, noisy, s02, mu0, "fdm", log=lambda *x: None)
        ls, _ = mean_local_similarity(den, noisy - den)
        saved = s["methods"]["fdm"]["mean_local_similarity"]
        good = abs(ls - saved) <= a.tol_ls
        ok &= good
        print(f"field {s['name']:9s}: saved {saved:.4f}, now {ls:.4f} -> {'OK' if good else 'DIFFERENT'}")

    print("REPRODUCIBILITY CHECK:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
