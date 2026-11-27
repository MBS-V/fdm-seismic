"""Step 0: check the software and the GPU, and time one training step and
one FDM reverse pass. Run it INSIDE a Slurm GPU job (never on the login node).

    python scripts/00_env_check.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402

print("python  :", sys.version.split()[0])
print("torch   :", torch.__version__, "| CUDA build:", torch.version.cuda)
print("CUDA ok :", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU     :", p.name, f"| {p.total_memory / 2**30:.1f} GB")

dev = F.get_device()
model = F.build_model(dev)
n_par = sum(p.numel() for p in model.parameters())
print(f"model   : {n_par / 1e6:.1f} M parameters")

# one training step at the paper's batch size
opt = torch.optim.Adam(model.parameters(), lr=C.LR)
x = torch.randn(C.BATCH_SIZE, 1, C.IMAGE_SIZE, C.IMAGE_SIZE, device=dev)
for i in range(3):                                   # 1 warm-up + 2 timed
    F.sync(); t0 = time.time()
    t = torch.randint(0, C.TIMESTEPS, (C.BATCH_SIZE,), device=dev)
    loss = model(mode="train", x_start=x, t=t, loss_type=C.LOSS)
    opt.zero_grad(); loss.backward(); opt.step()
    F.sync(); dt = time.time() - t0
steps = C.EPOCHS * (C.N_TRAIN // C.BATCH_SIZE + 1)
print(f"train   : {dt:.3f} s/step -> full training ({steps} steps) ~ {dt * steps / 3600:.2f} h")
if torch.cuda.is_available():
    print(f"GPU mem : peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB at batch {C.BATCH_SIZE}")

# one FDM reverse pass at the hardest noise level
model.eval()
patch = torch.randn(1, 1, C.IMAGE_SIZE, C.IMAGE_SIZE).numpy()[:, 0]
F.sync(); t0 = time.time()
F.reverse(model, patch, k=199, method="fdm")
F.sync()
print(f"FDM     : {time.time() - t0:.3f} s for one 128x128 patch at t=200")
print("ENV CHECK PASSED")
