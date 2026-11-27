"""Step 12: the paper's sub-chain experiment (Figs. 2-3) and its theoretical
S/N curve (eq. 32), on the FaultSeg validation set.

Part 1 - S/N vs sub-chain length L (paper Fig. 2):
  for t = 50, 100, 150, 200 and L = 3 ... 10, run the fast reverse process
  (eq. 17) along the sub-chain of eq. 20 and record the average S/N.
  Paper eq. 20 (states of the sub-chain, i = 1 ... L):
      Reverse(1) = 0,  Reverse(L) = t,
      Reverse(i) = 1 + ceil((i - 2) (t - 1) / (L - 2))   for 1 < i < L
  The last hop x_1 -> x_0 is the ordinary DDPM step (as in the paper / code).
Part 2 - theoretical S/N of x_s (paper eq. 32) vs the S/N actually measured for
  every intermediate state x_s of the default FDM sub-chain:
      S/N(s) = 10 log10( (mu0^2 + s0^2) / ((1 - sqrt(abar_s))^2 (mu0^2 + s0^2) + (1 - abar_s)) )

Outputs: results/synthetic/subchain_<weights>/{subchain.csv, snr_curve.csv, summary.json}
         results/figures/subchain_length_<weights>.png, snr_curve_<weights>.png

    python scripts/12_subchain_and_snr_curve.py --weights ours [--n 100] [--Lmax 10]
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from src.fast_eq17 import fast_step_eq17, final_step  # noqa: E402
from src.metrics import snr_db  # noqa: E402


def paper_L(t):
    """Paper eq. 19 (t = noise level 1..200)."""
    return 3 if t <= 75 else (4 if t <= 175 else 5)


def subchain(k, L):
    """Paper eq. 20 in the code's index space (k = t - 1). Returns the states
    Reverse(2..L) in increasing order, i.e. [1, ..., k]; Reverse(1) = 0 is the
    final DDPM step. Duplicates (possible for very long chains) are removed."""
    seq = [1] + [1 + math.ceil((i - 2) * (k - 1) / (L - 2)) for i in range(3, L)] + [k]
    return sorted(set(seq))


@torch.no_grad()
def run_chain(model, x, seq, x0=None):
    """Reverse along seq (increasing list of states). If x0 is given, also
    returns the S/N of every intermediate state (paired with its state)."""
    trace = []
    for j in range(len(seq) - 1, 0, -1):
        x = fast_step_eq17(model, x, seq[j], seq[j - 1])
        if x0 is not None:
            trace.append((seq[j - 1], x))
    x = final_step(model, x)
    if x0 is not None:
        trace.append((-1, x))   # -1 = x_0 (after the final step)
    return x, trace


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
    mu0, s02 = F.get_stats(a.weights if a.weights in ("ours", "authors") else "ours")
    tag = os.path.basename(str(a.weights)).replace(".pth", "")
    out = os.path.join(C.RESULTS, "synthetic", f"subchain_{tag}")
    os.makedirs(out, exist_ok=True)

    rows, curve_rows = [], []
    for T in C.NOISE_LEVELS:
        k = T - 1
        noisy = F.add_diffusion_noise(x0, k, rng)          # same generator order as script 04
        res = {"t": T, "snr_noisy": float(np.mean([snr_db(c, n) for c, n in zip(x0, noisy)])),
               "paper_L": paper_L(T)}
        for L in range(3, a.Lmax + 1):
            seq = subchain(k, L)
            outs = []
            for i in range(0, len(noisy), a.batch):
                xb = torch.tensor(noisy[i:i + a.batch], device=dev)[:, None]
                y, _ = run_chain(model, xb, seq)
                outs.append(y[:, 0].float().cpu().numpy())
            den = np.concatenate(outs)
            res[f"L{L}"] = float(np.mean([snr_db(c, d) for c, d in zip(x0, den)]))
            print(f"t={T} L={L} states={[0] + seq} S/N={res[f'L{L}']:.2f} dB", flush=True)
        rows.append(res)

        # ---- intermediate S/N along the paper's default sub-chain vs eq. 32
        seq = subchain(k, paper_L(T))
        xb = torch.tensor(noisy, device=dev)[:, None]
        _, trace = run_chain(model, xb, seq, x0=x0)
        for s, xs in trace:
            xs = xs[:, 0].float().cpu().numpy()
            meas = float(np.mean([snr_db(c, d) for c, d in zip(x0, xs)]))
            curve_rows.append({"t": T, "state_index": s, "snr_measured": meas})

    # ---- eq. 32 for every state (code index k = 0..199 -> paper step k + 1)
    abar = F.ABAR
    e0 = mu0 ** 2 + s02
    theory = 10 * np.log10(e0 / ((1 - np.sqrt(abar)) ** 2 * e0 + (1 - abar)))

    with open(os.path.join(out, "subchain.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "snr_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "state_index", "snr_measured", "snr_theory_eq32"]); w.writeheader()
        for r in curve_rows:
            th = float(theory[r["state_index"]]) if r["state_index"] >= 0 else float("inf")
            w.writerow({**r, "snr_theory_eq32": th})
    json.dump({"weights": str(a.weights), "n": len(x0), "mu0": mu0, "sigma0_2": s02, "rows": rows},
              open(os.path.join(out, "summary.json"), "w"), indent=2)

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(C.RESULTS, "figures"); os.makedirs(fig_dir, exist_ok=True)
    Ls = list(range(3, a.Lmax + 1))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), sharey=False)
    for j, r in enumerate(rows):
        ys = [r[f"L{L}"] for L in Ls]
        ax[j].plot(Ls, ys, "o-", color="tab:blue")
        ax[j].axvline(r["paper_L"], color="tab:red", ls="--", lw=1, label="paper eq. 19")
        ax[j].set_title(f"t = {r['t']} (noisy {r['snr_noisy']:.1f} dB)")
        ax[j].set_xlabel("sub-chain length L"); ax[j].set_xticks(Ls)
        if j == 0:
            ax[j].set_ylabel("average S/N (dB)"); ax[j].legend(fontsize=8)
    fig.suptitle(f"S/N vs sub-chain length, FaultSeg validation ({len(x0)} patches, weights: {tag})")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"subchain_length_{tag}.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    steps = np.arange(1, C.TIMESTEPS + 1)
    ax.plot(steps, theory, color="0.3", label="theory, eq. 32")
    for T, col in zip(C.NOISE_LEVELS, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
        pts = [r for r in curve_rows if r["t"] == T and r["state_index"] >= 0]
        ax.plot([T] + [p["state_index"] + 1 for p in pts],
                [rows[C.NOISE_LEVELS.index(T)]["snr_noisy"]] + [p["snr_measured"] for p in pts],
                "o--", color=col, label=f"FDM from t = {T}")
    ax.set_xlabel("diffusion step"); ax.set_ylabel("S/N (dB)"); ax.invert_xaxis(); ax.legend(fontsize=8)
    ax.set_title("S/N along the FDM sub-chain vs theory (FaultSeg)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"snr_curve_{tag}.png"), dpi=200); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
