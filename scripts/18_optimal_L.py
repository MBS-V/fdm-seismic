"""Paper Fig. 3 type experiment: the best sub-chain length L for each noise level t.

For t = 20, 40, ..., 200 and L = 3 ... 10, run FDM (eq. 17 along the eq. 20
sub-chain) on the 100 FaultSeg validation patches and record the average S/N.
The best L per t is compared with the paper's rule (eq. 19: L = 3 for t <= 75,
4 for t <= 175, 5 above).

Outputs: results/synthetic/optimal_L_<weights>/{optimal_L.csv, summary.json}

    python scripts/18_optimal_L.py --weights ours
"""
import argparse
import csv
import importlib.util
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from src.metrics import snr_db  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "s12", os.path.join(os.path.dirname(os.path.abspath(__file__)), "12_subchain_and_snr_curve.py"))
S12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ours")
    ap.add_argument("--n", type=int, default=C.N_VAL)
    ap.add_argument("--Lmax", type=int, default=10)
    ap.add_argument("--batch", type=int, default=50)
    a = ap.parse_args()

    torch.manual_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)
    x0 = np.load(os.path.join(C.DATA_PROC, "faultseg", "val_clean.npy"))[:a.n].astype(np.float32)
    model = F.load_model(a.weights)
    dev = next(model.parameters()).device
    tag = os.path.basename(str(a.weights)).replace(".pth", "")
    out = os.path.join(C.RESULTS, "synthetic", f"optimal_L_{tag}")
    os.makedirs(out, exist_ok=True)

    rows = []
    for T in range(20, C.TIMESTEPS + 1, 20):
        k = T - 1
        noisy = F.add_diffusion_noise(x0, k, rng)
        r = {"t": T, "snr_noisy": float(np.mean([snr_db(c, n) for c, n in zip(x0, noisy)])),
             "paper_L": S12.paper_L(T)}
        for L in range(3, a.Lmax + 1):
            seq = S12.subchain(k, L)
            outs = []
            for i in range(0, len(noisy), a.batch):
                xb = torch.tensor(noisy[i:i + a.batch], device=dev)[:, None]
                y, _ = S12.run_chain(model, xb, seq)
                outs.append(y[:, 0].float().cpu().numpy())
            den = np.concatenate(outs)
            r[f"L{L}"] = float(np.mean([snr_db(c, d) for c, d in zip(x0, den)]))
        best = max(range(3, a.Lmax + 1), key=lambda L: r[f"L{L}"])
        r["best_L"], r["best_snr"] = best, r[f"L{best}"]
        r["snr_at_paper_L"] = r[f"L{r['paper_L']}"]
        rows.append(r)
        print(f"t={T:3d} noisy {r['snr_noisy']:6.2f} dB | best L={best} ({r['best_snr']:.2f} dB) | "
              f"paper L={r['paper_L']} ({r['snr_at_paper_L']:.2f} dB)", flush=True)

    with open(os.path.join(out, "optimal_L.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump({"weights": str(a.weights), "n": len(x0), "rows": rows},
              open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
