"""Step 5: clean synthetic seismic sections from two SEG wiki models.

The paper trains and tests on FaultSeg3D, which is itself a convolutional
synthetic (reflectivity * wavelet). To test the method on the professor's
SEG wiki models in the same way, we build noise-free sections by
convolutional modelling:

  velocity v(x,z), density rho(x,z) -> impedance I = rho * v
  depth -> two-way time:  t(z) = 2 * sum(dz / v)
  reflectivity r = (I[k+1]-I[k]) / (I[k+1]+I[k])  on a 2 ms time grid
  section = r convolved with a 25 Hz Ricker wavelet

Marmousi2: real P-velocity and density (SEG-Y files in the AGL tarball).
Overthrust: 3D P-velocity grid 801 x 801 x 187 (25 m); we take the middle
inline; density from Gardner's relation rho = 310 * v^0.25 (no density given).

Outputs data/processed/<model>/section_clean.npy, patches_clean.npy
(each patch z-scored like the training data) and qc_<model>.png.

    python scripts/05_make_seg_synthetics.py --model marmousi2  --src data/raw/marmousi2
    python scripts/05_make_seg_synthetics.py --model overthrust --src data/raw/overthrust
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from src.fdm_core import to_patches  # noqa: E402

DT = 0.002      # s
F_PEAK = 25.0   # Hz


def ricker(f=F_PEAK, dt=DT, half=0.06):
    t = np.arange(-half, half + dt / 2, dt)
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def depth_to_time_reflectivity(v, rho, dz):
    """v, rho: (nz, nx). Returns reflectivity on a regular TWT grid (nt, nx)."""
    nz, nx = v.shape
    imp = v * rho
    twt = np.vstack([np.zeros((1, nx)), 2 * np.cumsum(dz / v, axis=0)[:-1]])
    nt = int(np.ceil(twt.max() / DT)) + 1
    tg = np.arange(nt) * DT
    imp_t = np.stack([np.interp(tg, twt[:, j], imp[:, j]) for j in range(nx)], axis=1)
    r = np.zeros_like(imp_t)
    r[1:] = (imp_t[1:] - imp_t[:-1]) / (imp_t[1:] + imp_t[:-1] + 1e-12)
    return r


def convolve(r):
    w = ricker()
    return np.stack([np.convolve(r[:, j], w, mode="same") for j in range(r.shape[1])], axis=1)


# --------------------------------------------------------------- loaders
def load_marmousi2(src):
    import segyio
    files = glob.glob(os.path.join(src, "**", "*.sgy"), recursive=True) + \
        glob.glob(os.path.join(src, "**", "*.segy"), recursive=True)
    vp = [f for f in files if "P-WAVE" in os.path.basename(f).upper() or "VP" in os.path.basename(f).upper()]
    de = [f for f in files if "DENSITY" in os.path.basename(f).upper()]
    if not vp or not de:
        print("SEG-Y files found:", *files, sep="\n  ")
        sys.exit("Could not find the P-wave velocity and density SEG-Y files. "
                 "Extract every nested .tar.gz first (see guide step 5.2).")
    print("velocity:", vp[0]); print("density :", de[0])

    def read(f):
        with segyio.open(f, ignore_geometry=True) as s:
            return np.stack([np.copy(tr) for tr in s.trace[:]], axis=1)   # (nz, nx)
    v, rho = read(vp[0]).astype(np.float64), read(de[0]).astype(np.float64)
    if v.max() < 20:            # km/s -> m/s
        v *= 1000
    if rho.max() < 20:          # g/cc -> kg/m3
        rho *= 1000
    dz = 1.25                   # Marmousi2 grid spacing (m)
    v, rho = v[::4, ::4], rho[::4, ::4]   # 5 m grid: plenty for a 2 ms / 25 Hz section
    return v, rho, dz * 4


def load_overthrust(src):
    """SEG/EAGE Overthrust P-velocity. Zenodo 4252588 HDF5 (JUDI/Devito):
    'm' = squared slowness (s^2/km^2), 'd' = spacing -> v = 1000/sqrt(m) m/s.
    Falls back to the original raw 801 x 801 x 187 float32 grid."""
    h5s = glob.glob(os.path.join(src, "**", "*.h5"), recursive=True)
    if h5s:
        import h5py
        with h5py.File(h5s[0], "r") as f:
            m = np.asarray(f["m"], np.float64)
            d = np.asarray(f["d"], np.float64) if "d" in f else np.array([25.0, 25.0, 25.0])
        print("velocity grid (HDF5, squared slowness):", h5s[0], m.shape, "spacing", d)
        cube = 1000.0 / np.sqrt(m)
        scores = []
        for ax in range(3):
            prof = cube.mean(axis=tuple(i for i in range(3) if i != ax))
            scores.append(np.corrcoef(np.arange(len(prof)), prof)[0, 1])
        zax = int(np.argmax(scores))
        sp = d[::-1] if d[0] != d[-1] else d
        dz = float(sp[zax]) if sp[zax] > 1 else float(sp[zax]) * 1000.0
        print(f"depth axis {zax} (scores {np.round(scores, 3)}), dz = {dz} m")
        cube = np.moveaxis(cube, zax, 0)
        v = cube[:, cube.shape[1] // 2, :]
        rho = 310.0 * v ** 0.25
        return v, rho, dz
    return load_overthrust_raw(src)


def load_overthrust_raw(src):
    n = (801, 801, 187)
    size = int(np.prod(n)) * 4
    cands = [f for f in glob.glob(os.path.join(src, "**", "*"), recursive=True)
             if os.path.isfile(f) and os.path.getsize(f) == size]
    if not cands:
        sys.exit(f"No file of exactly {size} bytes (801x801x187 float32) found under {src}")
    f = cands[0]
    print("velocity grid:", f)
    best = None
    for dt in (">f4", "<f4"):
        a = np.fromfile(f, dtype=dt).astype(np.float64)
        if not (1000 < np.nanmedian(a) < 8000):
            continue
        for order in ((187, 801, 801), (801, 801, 187)):
            cube = a.reshape(order)
            zax = 0 if order[0] == 187 else 2
            prof = cube.mean(axis=tuple(i for i in range(3) if i != zax))
            score = np.corrcoef(np.arange(len(prof)), prof)[0, 1]   # velocity grows with depth
            if best is None or score > best[0]:
                best = (score, dt, order, zax, cube)
    if best is None:
        sys.exit("Could not interpret the Overthrust file (no plausible m/s values)")
    _, dt, order, zax, cube = best
    print(f"read as {dt}, shape {order}, depth axis {zax}")
    cube = np.moveaxis(cube, zax, 0)                 # (z, a, b)
    v = cube[:, cube.shape[1] // 2, :]               # middle inline -> (nz, nx)
    rho = 310.0 * v ** 0.25                          # Gardner
    return v, rho, 25.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["marmousi2", "overthrust"], required=True)
    ap.add_argument("--src", required=True)
    a = ap.parse_args()

    v, rho, dz = (load_marmousi2 if a.model == "marmousi2" else load_overthrust)(a.src)
    print(f"model grid {v.shape} (z, x), dz = {dz} m, v = {v.min():.0f}-{v.max():.0f} m/s")
    sec = convolve(depth_to_time_reflectivity(v, rho, dz)).astype(np.float32)
    sec = sec[: -int(0.06 / DT)]                                # drop the last 60 ms (interpolation edge)
    sec = (sec - sec.mean()) / (sec.std() + 1e-12)
    print(f"section (time x trace) = {sec.shape}, dt = {DT * 1000:.0f} ms")

    patches, _ = to_patches(sec)
    keep = [p for p in patches if p.std() > 0.05]               # drop empty (water-only) patches
    patches = np.stack([(p - p.mean()) / p.std() for p in keep]).astype(np.float32)
    out = os.path.join(C.DATA_PROC, a.model)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "section_clean.npy"), sec)
    np.save(os.path.join(out, "patches_clean.npy"), patches)
    print(f"saved {len(patches)} clean 128x128 patches to {out}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(v, cmap="jet", aspect="auto"); ax[0].set_title(f"{a.model} velocity (m/s)")
    ax[1].imshow(sec, cmap="gray", aspect="auto", vmin=-3, vmax=3); ax[1].set_title("clean synthetic section")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"qc_{a.model}.png"), dpi=120)


if __name__ == "__main__":
    main()
