"""Step 14: export the EXACT noisy inputs used in our experiments to .mat files
for the paper's own baseline codes (run in GNU Octave by octave/run_baselines.m):
  * f-x decon  : SeismicLab fx_decon.m (Sacchi), the code the paper cites
  * LDRR       : MATdrr drr3d.m (Chen et al.) applied in local windows

Synthetic: the noisy patches are regenerated with the same seed and the same
random-number order as scripts/04_eval_synthetic.py, so every method sees
identical data (checked against the saved noisy S/N).
Field: the extracted sections data/processed/field/<name>/noisy.npy.

    python scripts/14_export_baseline_inputs.py
Output: data/processed/baselines/in/*.mat
"""
import importlib.util
import json
import os
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from src.metrics import snr_db  # noqa: E402

spec = importlib.util.spec_from_file_location("ev", os.path.join(os.path.dirname(__file__), "04_eval_synthetic.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

DT_SYN = 0.002          # synthetic patches: 2 ms (Marmousi2/Overthrust modelled at 2 ms; FaultSeg assumed 2 ms)
OUT = os.path.join(C.DATA_PROC, "baselines", "in")


def main():
    os.makedirs(OUT, exist_ok=True)
    for data in ["faultseg", "marmousi2", "overthrust"]:
        rng = np.random.default_rng(C.SEED)
        x0 = np.load(ev.CLEAN[data])[:C.N_VAL].astype(np.float32)
        ref = json.load(open(os.path.join(C.RESULTS, "synthetic", f"{data}_ours", "summary.json")))["rows"]
        for T, r in zip(C.NOISE_LEVELS, ref):
            k = T - 1
            noisy = F.add_diffusion_noise(x0, k, rng)
            s = float(np.mean([snr_db(c, n) for c, n in zip(x0, noisy)]))
            assert abs(s - r["snr_noisy"]) < 1e-3, f"{data} t={T}: noisy S/N {s} != saved {r['snr_noisy']}"
            sio.savemat(os.path.join(OUT, f"syn_{data}_t{T}.mat"),
                        {"noisy": noisy.astype(np.float64), "dt": DT_SYN, "k": k}, do_compression=True)
            print(f"{data} t={T}: {noisy.shape}, noisy S/N {s:.2f} dB (matches saved)")
    for name in ["land2d", "marine2d", "land3d", "marine3d"]:
        d = os.path.join(C.DATA_PROC, "field", name)
        sec = np.load(os.path.join(d, "noisy.npy")).astype(np.float64)
        dt = float(json.load(open(os.path.join(d, "meta.json")))["dt_s"])
        sio.savemat(os.path.join(OUT, f"field_{name}.mat"), {"noisy": sec, "dt": dt}, do_compression=True)
        print(f"{name}: {sec.shape}, dt = {dt}")


if __name__ == "__main__":
    main()
