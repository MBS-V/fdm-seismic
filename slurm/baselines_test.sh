#!/bin/bash
# Quick test (about 1 minute, 2 CPUs) of the Octave baseline driver on 2 patches.
. /opt/miniforge/etc/profile.d/conda.sh
cd ~/fdm-seismic && conda activate fdm
python - <<'PY'
import numpy as np, scipy.io as sio, os, sys
sys.path.insert(0, '.')
from src import fdm_core as F
from src.metrics import snr_db
x0 = np.load('data/processed/faultseg/val_clean.npy')[:2].astype(np.float32)
rng = np.random.default_rng(0); k = 99
noisy = F.add_diffusion_noise(x0, k, rng)
os.makedirs('/tmp/fdmtest', exist_ok=True)
sio.savemat('/tmp/fdmtest/in.mat', {'noisy': noisy.astype(np.float64), 'dt': 0.002, 'k': k})
np.save('/tmp/fdmtest/x0.npy', x0)
print('noisy S/N', np.mean([snr_db(c, n) for c, n in zip(x0, noisy)]))
PY
conda activate octave
octave --no-gui --quiet --eval "addpath('octave'); run_baselines('/tmp/fdmtest/in.mat', '/tmp/fdmtest/out.mat')" || exit 1
conda activate fdm
python - <<'PY'
import numpy as np, scipy.io as sio, sys
sys.path.insert(0, '.')
from src import fdm_core as F
from src.metrics import snr_db
o = sio.loadmat('/tmp/fdmtest/out.mat'); x0 = np.load('/tmp/fdmtest/x0.npy'); a = np.sqrt(F.ABAR[99])
for key in ('fx', 'ldrr'):
    d = o[key] / a
    print(key, d.shape, 'S/N', np.mean([snr_db(c, y) for c, y in zip(x0, d)]))
PY
grep -n -i "mu" third_party/SeismicLab/codes/fx_decon/fx_decon.m | head
