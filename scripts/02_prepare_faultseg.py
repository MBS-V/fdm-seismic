"""Step 2: build the paper's training / validation sets from FaultSeg3D
(Wu et al., 2019) - the synthetic data the paper trains on.

FaultSeg3D: train/seis/0.dat ... 199.dat and validation/seis/0.dat ... 19.dat,
each a 128 x 128 x 128 float32 cube (time is the fastest axis).
Paper: 1000 training samples and 100 validation samples (2D 128x128 slices).

Output (data/processed/faultseg/):
  train/1.mat ... 1000.mat   variable 'data' - the authors' loader format
  val_clean.npy              (100,128,128)
  train_stats.json           mu_0 and sigma_0^2 of the training set
  qc_slices.png              a few slices to check the orientation by eye

    python scripts/02_prepare_faultseg.py --src data/raw/faultseg
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402


def load_cube(path, n=128):
    a = np.fromfile(path, dtype=np.float32)
    if a.size != n ** 3:
        raise ValueError(f"{path}: {a.size} values, expected {n**3}")
    # stored as f[i3][i2][i1] with i1 = time (fastest)
    return a.reshape(n, n, n)


def slices_from(files, n_wanted, rng):
    """Random vertical slices (time x trace). Each slice is z-scored, as
    FaultSeg's own code does before training."""
    out = []
    picks = [(f, ax, i) for f in files for ax in (0, 1) for i in range(128)]
    for j in rng.permutation(len(picks))[:n_wanted]:
        f, ax, i = picks[j]
        cube = load_cube(f)
        s = cube[i, :, :] if ax == 0 else cube[:, i, :]
        s = s.T                                          # -> (time, trace)
        s = (s - s.mean()) / (s.std() + 1e-12)
        out.append(s.astype(np.float32))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(C.DATA_RAW, "faultseg"))
    a = ap.parse_args()
    rng = np.random.default_rng(C.SEED)

    tr = sorted(glob.glob(os.path.join(a.src, "**", "train", "seis", "*.dat"), recursive=True))
    va = sorted(glob.glob(os.path.join(a.src, "**", "validation", "seis", "*.dat"), recursive=True))
    print(f"found {len(tr)} training cubes and {len(va)} validation cubes")
    if not tr or not va:
        sys.exit("FaultSeg3D not found - check --src (needs train/seis/*.dat and validation/seis/*.dat)")

    out = os.path.join(C.DATA_PROC, "faultseg")
    os.makedirs(os.path.join(out, "train"), exist_ok=True)

    train = slices_from(tr, C.N_TRAIN, rng)
    val = slices_from(va, C.N_VAL, rng)          # validation cubes are never used for training
    for i, s in enumerate(train):
        sio.savemat(os.path.join(out, "train", f"{i + 1}.mat"), {"data": s})
    np.save(os.path.join(out, "val_clean.npy"), val)

    stats = {"mu0": float(train.mean()), "sigma0_2": float(train.var()),
             "n_train": int(len(train)), "n_val": int(len(val)), "seed": C.SEED}
    with open(os.path.join(out, "train_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("training-set statistics:", stats)
    print(f"(authors' values for comparison: mu0={C.AUTHOR_MU0}, sigma0^2={C.AUTHOR_SIGMA0_2})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    for j in range(4):
        ax[j].imshow(train[j], cmap="gray", aspect="auto", vmin=-3, vmax=3)
        ax[j].set_title(f"train {j + 1}"); ax[j].set_xlabel("trace"); ax[j].set_ylabel("time sample")
    fig.tight_layout(); fig.savefig(os.path.join(out, "qc_slices.png"), dpi=120)
    print("saved", os.path.join(out, "qc_slices.png"), "- reflectors must look horizontal-ish (time down)")


if __name__ == "__main__":
    main()
