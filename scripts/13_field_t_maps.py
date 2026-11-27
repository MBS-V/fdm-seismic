"""Step 13: map of the estimated noise level t for every 128 x 128 patch of
each field section (paper eq. 26, as used by FDM and DDPM in script 08).
Reads results/field/<name>_<weights>/t_map.npy (saved by 08); CPU only.

    python scripts/13_field_t_maps.py --weights ours
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

NAMES = [("land2d", "2D land (USGS R-21)"), ("marine2d", "2D marine (Viking Graben)"),
         ("land3d", "3D land (Stratton)"), ("marine3d", "3D marine (F3)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ours")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    stats = {}
    for j, (n, label) in enumerate(NAMES):
        d = os.path.join(C.RESULTS, "field", f"{n}_{a.weights}")
        tm = np.load(os.path.join(d, "t_map.npy")) + 1          # code index -> paper step t
        noisy = np.load(os.path.join(C.DATA_PROC, "field", n, "noisy.npy"))
        nt, nx = noisy.shape
        im = ax[j].imshow(tm, cmap="viridis", vmin=1, vmax=200, aspect="auto",
                          extent=[0, tm.shape[1] * 128, tm.shape[0] * 128, 0])
        ax[j].set_xlim(0, nx); ax[j].set_ylim(nt, 0)
        ax[j].set_title(label, fontsize=10); ax[j].set_xlabel("trace")
        if j == 0:
            ax[j].set_ylabel("time sample")
        stats[n] = {"patches": int(tm.size), "t_min": int(tm.min()), "t_median": float(np.median(tm)),
                    "t_max": int(tm.max())}
        print(n, stats[n])
    fig.colorbar(im, ax=ax, shrink=0.8, label="estimated t (eq. 26)")
    fig.suptitle("Estimated noise level t per 128 x 128 patch")
    out = os.path.join(C.RESULTS, "figures", f"field_t_maps_{a.weights}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    json.dump(stats, open(os.path.join(C.RESULTS, "tables", f"field_t_stats_{a.weights}.json"), "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
