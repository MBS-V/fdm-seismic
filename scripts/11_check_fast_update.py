"""Proof that the paper's eq. 17 is right and the released fast update is not.

The noise-prediction network is replaced by an ORACLE that returns the noise
z that was actually added (x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) z) - the
quantity the network is trained to predict. With this perfect prediction a
correct update stays on the true diffusion path and returns x0 with very high
S/N; any loss of S/N therefore comes from the update formula itself.
No GPU and no trained weights are needed.

    python scripts/11_check_fast_update.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fdm_core as F  # noqa: E402
from src.metrics import snr_db  # noqa: E402


class Oracle(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.z = None
        self.dummy = torch.nn.Parameter(torch.zeros(1))   # authors' loop reads the device from a parameter

    def forward(self, x, t):
        return self.z


torch.manual_seed(0)
model = F.build_model(torch.device("cpu"))
x0 = torch.randn(4, 1, 128, 128)
oracle = Oracle()
model.denoise_model = oracle
print(" t  | S/N noisy | FDM eq.17 (paper) | FDM released code")
for T in (50, 100, 150, 200):
    k = T - 1
    a = model.alphas_cumprod[k]
    oracle.z = torch.randn_like(x0)
    xt = torch.sqrt(a) * x0 + torch.sqrt(1 - a) * oracle.z
    noisy = xt[:, 0].numpy()
    good = F.p_fast_sample_loop_eq17(model, xt.clone(), k)[:, 0].numpy()
    code = model.p_fast_sample_loop(xt.clone(), t=k)[:, 0].numpy()
    c = x0[:, 0].numpy()
    s = lambda d: np.mean([snr_db(a, b) for a, b in zip(c, d)])
    print(f"{T:3d} | {s(noisy):8.2f}  | {s(good):16.2f}  | {s(code):16.2f}")
