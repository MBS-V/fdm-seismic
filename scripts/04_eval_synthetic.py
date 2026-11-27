"""Step 4 / 6: the paper's synthetic experiment (Figs. 4 and 5).

Clean patches x0 (already z-scored like the training data) get noise at the
paper's four levels t = 50, 100, 150, 200:  x_t = sqrt(abar) x0 + sqrt(1-abar) z.
Each noisy patch is denoised with
  FDM   (fast sub-chain, the paper's method)   -> model.p_fast_sample_loop
  DDPM  (full Markov chain, paper baseline)    -> model.p_sample_loop
  f-x decon (conventional baseline, CPU)
and we record the average S/N and the processing time (GPU time for FDM
and DDPM, CPU time for f-x decon, as in the paper).

t is the KNOWN level by default (as in the paper's Fig. 4). With
--estimate_t the PCA estimate (eq. 26) is used instead.

    python scripts/04_eval_synthetic.py --data faultseg   --weights ours
    python scripts/04_eval_synthetic.py --data faultseg   --weights authors
    python scripts/04_eval_synthetic.py --data marmousi2  --weights ours
    python scripts/04_eval_synthetic.py --data overthrust --weights ours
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
from src.metrics import snr_db  # noqa: E402
from src.fxdecon import fx_decon  # noqa: E402

CLEAN = {
    "faultseg": os.path.join(C.DATA_PROC, "faultseg", "val_clean.npy"),
    "marmousi2": os.path.join(C.DATA_PROC, "marmousi2", "patches_clean.npy"),
    "overthrust": os.path.join(C.DATA_PROC, "overthrust", "patches_clean.npy"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(CLEAN), default="faultseg")
    ap.add_argument("--weights", default="ours", help="ours | authors | path.pth")
    ap.add_argument("--n", type=int, default=C.N_VAL, help="number of patches")
    ap.add_argument("--methods", default="fdm,ddpm,fxdecon")
    ap.add_argument("--estimate_t", action="store_true")
    ap.add_argument("--n_fx", type=int, default=20, help="patches for f-x decon (CPU, slow)")
    a = ap.parse_args()

    torch.manual_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)
    x0 = np.load(CLEAN[a.data])[:a.n].astype(np.float32)
    model = F.load_model(a.weights)
    mu0, s02 = F.get_stats(a.weights if a.weights in ("ours", "authors") else "ours")
    methods = a.methods.split(",")
    tag = f"{a.data}_{os.path.basename(str(a.weights)).replace('.pth', '')}" + ("_estt" if a.estimate_t else "")
    out_dir = os.path.join(C.RESULTS, "synthetic", tag)
    os.makedirs(out_dir, exist_ok=True)

    rows, examples = [], {}
    # example patches for the figures: the 2 with the most reflectors (zero crossings in time),
    # chosen among the first n_fx patches so f-x decon has them too. Does not change any number.
    zc = [np.mean(np.abs(np.diff(np.sign(p), axis=0)) > 0) for p in x0[:a.n_fx]]
    EX_IDX = list(np.argsort(zc)[::-1][:2])
    for T in C.NOISE_LEVELS:
        k = T - 1
        noisy = F.add_diffusion_noise(x0, k, rng)
        res = {"t": T, "snr_noisy": float(np.mean([snr_db(c, n) for c, n in zip(x0, noisy)]))}
        if a.estimate_t:
            ks = [F.estimate_t(p, s02) for p in noisy[:20]]
            res["t_estimated_mean"] = float(np.mean(ks) + 1)
            k_used = int(round(np.mean(ks)))
        else:
            k_used = k
        examples[T] = {"clean": x0[EX_IDX], "noisy": noisy[EX_IDX], "idx": EX_IDX}
        for m in methods:
            if m in ("fdm", "fdm_code", "ddpm"):
                F.sync(); t0 = time.time()
                den = F.reverse(model, noisy, k_used, method=m)
                F.sync(); dt = time.time() - t0
                xs = x0
            else:   # f-x decon on the noisy patch, rescaled back to x0 units
                sub = noisy[:a.n_fx]
                t0 = time.time()
                den = np.stack([fx_decon(p) for p in sub]) / np.sqrt(F.ABAR[k])
                dt = (time.time() - t0) * len(x0) / len(sub)   # extrapolated to the full set
                xs = x0[:a.n_fx]
            res[f"snr_{m}"] = float(np.mean([snr_db(c, d) for c, d in zip(xs, den)]))
            res[f"time_{m}_s"] = float(dt)
            examples[T][m] = den[EX_IDX]
        rows.append(res)
        print(json.dumps(res))

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"data": a.data, "weights": str(a.weights), "n": len(x0),
                   "estimate_t": a.estimate_t, "rows": rows}, f, indent=2)
    np.save(os.path.join(out_dir, "examples.npy"), examples, allow_pickle=True)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
