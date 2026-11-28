"""Step 15: read the Octave baseline outputs and put them into our results.
  * synthetic: S/N (after dividing by sqrt(abar_t), as for f-x decon before)
    and CPU time on ALL test patches; examples for the figures
  * field: average local similarity (denoised vs removed noise) and time
The old Python f-x decon numbers are kept under '*_py' keys (not plotted).
Then run scripts/09_figures.py.

    python scripts/15_merge_baselines.py
"""
import json
import os
import shutil
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src import fdm_core as F  # noqa: E402
from src.metrics import snr_db, mean_local_similarity  # noqa: E402

IN = os.path.join(C.DATA_PROC, "baselines", "in")
OUT = os.path.join(C.DATA_PROC, "baselines", "out")
SYN_TAGS = {"faultseg": ["faultseg_ours", "faultseg_authors"], "marmousi2": ["marmousi2_ours", "marmousi2_authors"],
            "overthrust": ["overthrust_ours", "overthrust_authors"]}


def synthetic():
    for data, tags in SYN_TAGS.items():
        clean_path = {"faultseg": os.path.join(C.DATA_PROC, "faultseg", "val_clean.npy"),
                      "marmousi2": os.path.join(C.DATA_PROC, "marmousi2", "patches_clean.npy"),
                      "overthrust": os.path.join(C.DATA_PROC, "overthrust", "patches_clean.npy")}[data]
        x0 = np.load(clean_path)[:C.N_VAL].astype(np.float32)
        res = {}
        for T in C.NOISE_LEVELS:
            k = T - 1
            o = sio.loadmat(os.path.join(OUT, f"syn_{data}_t{T}.mat"))
            fx = o["fx"] / np.sqrt(F.ABAR[k]); ld = o["ldrr"] / np.sqrt(F.ABAR[k])
            res[T] = {"snr_fx": float(np.mean([snr_db(c, d) for c, d in zip(x0, fx)])),
                      "snr_ld": float(np.mean([snr_db(c, d) for c, d in zip(x0, ld)])),
                      "t_fx": float(o["t_fx"].squeeze()), "t_ld": float(o["t_ldrr"].squeeze()), "fx": fx, "ld": ld}
            print(f"{data} t={T}: f-x {res[T]['snr_fx']:.2f} dB ({res[T]['t_fx']:.1f} s), "
                  f"LDRR {res[T]['snr_ld']:.2f} dB ({res[T]['t_ld']:.1f} s)")
        for tag in tags:
            d = os.path.join(C.RESULTS, "synthetic", tag)
            s = json.load(open(os.path.join(d, "summary.json")))
            ex = np.load(os.path.join(d, "examples.npy"), allow_pickle=True).item()
            for r in s["rows"]:
                T = r["t"]
                if "snr_fxdecon" in r and "snr_fxdecon_py" not in r:
                    r["snr_fxdecon_py"], r["time_fxdecon_py_s"] = r["snr_fxdecon"], r["time_fxdecon_s"]
                r["snr_fxdecon"], r["time_fxdecon_s"] = res[T]["snr_fx"], res[T]["t_fx"]
                r["snr_ldrr"], r["time_ldrr_s"] = res[T]["snr_ld"], res[T]["t_ld"]
                idx = list(ex[T].get("idx", [0, 1]))
                if "fxdecon" in ex[T] and "fxdecon_py" not in ex[T]:
                    ex[T]["fxdecon_py"] = ex[T]["fxdecon"]
                ex[T]["fxdecon"], ex[T]["ldrr"] = res[T]["fx"][idx], res[T]["ld"][idx]
            s["baselines"] = "f-x decon: SeismicLab fx_decon (lf=5, mu=0.01, 0-100 Hz, 40x40, 80%); LDRR: MATdrr drr3d (N=2, K=4, 50x20, 50%); GNU Octave, all test patches"
            json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=2)
            np.save(os.path.join(d, "examples.npy"), ex, allow_pickle=True)
            print("updated", tag)


def field():
    for name, w in [(n, w) for n in ["land2d", "marine2d", "land3d", "marine3d"] for w in ("ours", "authors")]:
        d = os.path.join(C.RESULTS, "field", f"{name}_{w}")
        if not os.path.isfile(os.path.join(d, "summary.json")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        noisy = np.load(os.path.join(C.DATA_PROC, "field", name, "noisy.npy")).astype(np.float64)
        o = sio.loadmat(os.path.join(OUT, f"field_{name}.mat"))
        if "fxdecon" in s["methods"] and "old_python_fxdecon" not in s:
            s["old_python_fxdecon"] = s["methods"]["fxdecon"]
            for suf in ("denoised", "localsim"):
                src = os.path.join(d, f"fxdecon_{suf}.npy")
                if os.path.isfile(src):
                    shutil.move(src, os.path.join(d, f"fxdecon_py_{suf}.npy"))
        for m, key, tkey in [("fxdecon", "fx", "t_fx"), ("ldrr", "ldrr", "t_ldrr")]:
            den = np.asarray(o[key], np.float64)
            ls, lmap = mean_local_similarity(den, noisy - den)
            np.save(os.path.join(d, f"{m}_denoised.npy"), den.astype(np.float32))
            np.save(os.path.join(d, f"{m}_localsim.npy"), lmap.astype(np.float32))
            s["methods"][m] = {"time_s": float(o[tkey].squeeze()), "mean_local_similarity": float(ls)}
            print(f"{name}_{w} {m}: LS {ls:.4f}, {float(o[tkey].squeeze()):.1f} s")
        json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    synthetic(); field()
