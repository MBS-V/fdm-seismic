"""Step 3: train the FDM noise-prediction network from scratch (paper
Algorithm 1), with exactly the authors' settings from train.py:
U-Net dim 128, dim_mults (1,2,4), 200 steps, betas 0.00115 -> 0.031,
batch 6, 200 epochs, Adam lr 1e-3, Huber loss, t ~ Uniform{0..199}.

Added only for safety on the cluster (no change to the method):
  * a checkpoint after every epoch and --resume (Slurm jobs can end),
  * a CSV loss log, fixed random seeds,
  * --accum to split a batch in two if a GPU ever runs out of memory.

    python scripts/03_train.py                 # full run
    python scripts/03_train.py --epochs 1      # quick test
    python scripts/03_train.py --resume        # continue after a stopped job
"""
import argparse
import csv
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from Mariana_Core.NoiseAttenuation.diffusion_model.utils import dataread  # noqa: E402


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--n_train", type=int, default=C.N_TRAIN)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    set_seed(C.SEED)
    dev = F.get_device()
    os.makedirs(C.CKPT_DIR, exist_ok=True)
    data_dir = os.path.join(C.DATA_PROC, "faultseg", "train")
    ds = dataread.Dataset(data_dir, a.n_train, C.IMAGE_SIZE)
    g = torch.Generator(); g.manual_seed(C.SEED)
    dl = torch.utils.data.DataLoader(ds, batch_size=C.BATCH_SIZE // a.accum, shuffle=True,
                                     num_workers=0, generator=g, drop_last=False)

    model = F.build_model(dev)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    last = os.path.join(C.CKPT_DIR, "last.pth")
    start = 0
    if a.resume and os.path.isfile(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"]); start = ck["epoch"] + 1
        print(f"resumed from epoch {start}")

    log_path = os.path.join(C.CKPT_DIR, "train_log.csv")
    new_log = not (a.resume and os.path.isfile(log_path))
    logf = open(log_path, "w" if new_log else "a", newline="")
    w = csv.writer(logf)
    if new_log:
        w.writerow(["epoch", "mean_loss", "seconds"])

    model.train()
    for ep in range(start, a.epochs):
        t0, losses = time.time(), []
        opt.zero_grad()
        for step, x in enumerate(dl):
            x = x.to(dev)
            t = torch.randint(0, C.TIMESTEPS, (x.shape[0],), device=dev).long()
            loss = model(mode="train", x_start=x, t=t, loss_type=C.LOSS) / a.accum
            loss.backward()
            if (step + 1) % a.accum == 0:
                opt.step(); opt.zero_grad()
            losses.append(loss.item() * a.accum)
        dt = time.time() - t0
        w.writerow([ep, float(np.mean(losses)), round(dt, 1)]); logf.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "rng": torch.get_rng_state(), "epoch": ep}, last)
        if (ep + 1) % 50 == 0:
            torch.save(model.state_dict(), os.path.join(C.CKPT_DIR, f"fdm_ours_ep{ep + 1}.pth"))
        print(f"epoch {ep + 1}/{a.epochs}  loss {np.mean(losses):.4f}  {dt:.1f}s", flush=True)

    torch.save(model.state_dict(), C.OUR_WEIGHTS)
    print("saved final weights to", C.OUR_WEIGHTS)


if __name__ == "__main__":
    main()
