"""B2: prepare every test dataset again, from the raw SEG Wiki files.

Synthetics (convolutional modelling, like FaultSeg3D):
  Marmousi2  (SEG Wiki 14.1): Vp + density, 1.25 m grid -> traces every 12.5 m
  Overthrust (SEG Wiki 17.1): Vp, 25 m grid; the 20 padded 1.5 km/s rows on top
             are removed (back to the original 801 x 801 x 187 grid); middle
             vertical slice; density from Gardner (rho = 310 v^0.25)
  impedance -> depth-to-time (2 ms) -> reflectivity -> 25 Hz Ricker.
  100 test patches (128 x 128) drawn at random (seed 2026) from corners on a
  64-sample grid, fully inside the section and fully below the sea floor.
Field data (used as they are, like the paper):
  land2d   NPRA R-21 stack (SEG Wiki 12): CDP 1-1000, 0-6 s
  marine2d Viking Graben line 12 (SEG Wiki 5.3): shot 503 (middle shot)
  land3d   Stratton (SEG Wiki 6.2): middle inline (inline no. in FieldRecord)
  marine3d F3 (SEG Wiki 7.1): inline index 200 (middle)
Every dataset gets a QC figure with labelled axes, units and colour bars.

    python scripts/17_prepare_all.py            (about 5-10 minutes on 8 CPUs)
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

R, P = C.DATA_RAW, C.DATA_PROC
QC = os.path.join(C.RESULTS, "qc")
DT, F_PEAK, PS, N_TEST, STEP = 0.002, 25.0, C.IMAGE_SIZE, C.N_VAL, 64
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})


# ------------------------------------------------------------------ modelling
def ricker(f=F_PEAK, dt=DT, half=0.06):
    t = np.arange(-half, half + dt / 2, dt)
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def model_to_section(v, rho, dz):
    """v (m/s), rho: (nz, nx) on a depth grid -> clean section (nt, nx), reflectivity."""
    nz, nx = v.shape
    imp = v * rho
    twt = np.vstack([np.zeros((1, nx)), 2 * np.cumsum(dz / v, axis=0)[:-1]])
    nt = int(np.floor(twt[-1].min() / DT)) + 1          # stop where the shallowest-ending trace ends
    tg = np.arange(nt) * DT
    imp_t = np.stack([np.interp(tg, twt[:, j], imp[:, j]) for j in range(nx)], axis=1)
    r = np.zeros_like(imp_t)
    r[1:] = (imp_t[1:] - imp_t[:-1]) / (imp_t[1:] + imp_t[:-1])
    w = ricker()
    sec = np.stack([np.convolve(r[:, j], w, mode="same") for j in range(nx)], axis=1)
    sec = sec[: nt - int(0.06 / DT)]                     # drop the last 60 ms (wavelet edge)
    r = r[: sec.shape[0]]
    sec = (sec - sec.mean()) / sec.std()
    return sec.astype(np.float32), r


def sea_floor_index(r):
    """First time sample of each trace with a real reflection (0 if no water)."""
    big = np.abs(r) > 1e-3 * np.abs(r).max()
    return np.argmax(big, axis=0)


def draw_patches(sec, floor, seed=C.SEED, n=N_TEST):
    nt, nx = sec.shape
    cands = []
    for t0 in range(0, nt - PS + 1, STEP):
        for x0 in range(0, nx - PS + 1, STEP):
            if t0 >= floor[x0:x0 + PS].max() + 5 and sec[t0:t0 + PS, x0:x0 + PS].std() > 0.05:
                cands.append((t0, x0))
    if len(cands) < n:
        sys.exit(f"only {len(cands)} valid patch positions (need {n}) - send this output to Claude")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    locs = np.array([cands[i] for i in pick])
    pats = np.stack([sec[t:t + PS, x:x + PS] for t, x in locs])
    pats = (pats - pats.mean(axis=(1, 2), keepdims=True)) / pats.std(axis=(1, 2), keepdims=True)
    return pats.astype(np.float32), locs, len(cands)


# ------------------------------------------------------------------ plotting helpers
def seis(ax, img, extent, clip=None, cbar_label="Amplitude"):
    clip = clip or np.percentile(np.abs(img), 99)
    im = ax.imshow(img, cmap="seismic", vmin=-clip, vmax=clip, aspect="auto", extent=extent,
                   interpolation="bilinear")
    plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.035, pad=0.02)
    return im


def qc_synthetic(name, title, v, dz, dx, sec, locs, n_cand, src_note, pats):
    nz, nx = v.shape
    ns = sec.shape[0]
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.1, 0.8])
    a = fig.add_subplot(gs[0, :])
    im = a.imshow(v / 1000, cmap="jet", aspect="auto", extent=[0, nx * dx / 1000, nz * dz / 1000, 0])
    plt.colorbar(im, ax=a, label="P-wave velocity (km/s)", fraction=0.035, pad=0.02)
    a.set(xlabel="Distance (km)", ylabel="Depth (km)", title=f"(a) {title}: P-wave velocity model ({src_note})")
    b = fig.add_subplot(gs[1, :])
    seis(b, sec, [0, sec.shape[1] * dx / 1000, ns * DT, 0], cbar_label="Amplitude (normalised)")
    for k, (t0, x0) in enumerate(locs):
        b.add_patch(Rectangle((x0 * dx / 1000, t0 * DT), PS * dx / 1000, PS * DT, fill=False,
                              ec="lime" if k < 3 else "k", lw=1.6 if k < 3 else 0.5))
        if k < 3:
            b.text(x0 * dx / 1000, t0 * DT, f" {k + 1}", color="lime", va="top", fontweight="bold")
    b.set(xlabel="Distance (km)", ylabel="Two-way time (s)",
          title=f"(b) Clean synthetic section (25 Hz Ricker, dt = 2 ms, trace spacing {dx:g} m) "
                f"with the {len(locs)} test patches (drawn from {n_cand} candidates)")
    for k in range(3):
        c = fig.add_subplot(gs[2, k])
        t0, x0 = locs[k]
        seis(c, pats[k],
             [x0 * dx / 1000, (x0 + PS) * dx / 1000, (t0 + PS) * DT, t0 * DT], clip=3,
             cbar_label="Amplitude (patch z-scored)")
        c.set(xlabel="Distance (km)", ylabel="Two-way time (s)", title=f"({'cde'[k]}) Test patch {k + 1} (128 x 128)")
    fig.tight_layout()
    os.makedirs(QC, exist_ok=True)
    fig.savefig(os.path.join(QC, f"qc_{name}.png"), dpi=200)
    plt.close(fig)


def save_synthetic(name, title, v, rho, dz, dx, src_note):
    sec, r = model_to_section(v, rho, dz)
    floor = sea_floor_index(r)
    pats, locs, n_cand = draw_patches(sec, floor)
    out = os.path.join(P, name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "section_clean.npy"), sec)
    np.save(os.path.join(out, "patches_clean.npy"), pats)
    np.save(os.path.join(out, "patch_locs.npy"), locs)
    np.save(os.path.join(out, "vp_model.npy"), v.astype(np.float32))
    meta = {"name": name, "source": src_note, "model_grid_z_x": list(v.shape), "dz_m": dz, "dx_m": dx,
            "vp_range_m_s": [float(v.min()), float(v.max())], "section_time_trace": list(sec.shape),
            "dt_s": DT, "wavelet": "Ricker 25 Hz", "n_candidates": n_cand, "n_patches": len(pats),
            "patch_corner_grid": STEP, "seed": C.SEED,
            "sea_floor_twt_s_range": [float(floor.min() * DT), float(floor.max() * DT)],
            "patches_twt_s_range": [float(locs[:, 0].min() * DT), float((locs[:, 0].max() + PS) * DT)],
            "patch_distance_km_range": [float(locs[:, 1].min() * dx / 1000), float((locs[:, 1].max() + PS) * dx / 1000)]}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    qc_synthetic(name, title, v, dz, dx, sec, locs, n_cand, src_note, pats)
    print(json.dumps(meta, indent=2))


# ------------------------------------------------------------------ synthetics
def marmousi2():
    import segyio

    def read(p):
        with segyio.open(p, ignore_geometry=True) as s:
            return np.stack([np.copy(t) for t in s.trace[:]], axis=1).astype(np.float64)
    v = read(f"{R}/marmousi2/vp_marmousi-ii.segy")
    rho = read(f"{R}/marmousi2/density_marmousi-ii.segy")
    if v.max() < 20:
        v *= 1000                       # km/s -> m/s
    v, rho = v[:, ::10], rho[:, ::10]   # 1.25 m -> 12.5 m trace spacing; depth stays at 1.25 m
    save_synthetic("marmousi2", "Marmousi2", v, rho, 1.25, 12.5, "AGL Elastic Marmousi, SEG Wiki")


def overthrust():
    import h5py
    with h5py.File(glob.glob(f"{R}/overthrust/*.h5")[0], "r") as f:
        m = np.asarray(f["m"], np.float64)              # (z, y, x), squared slowness s^2/km^2
    v = 1000.0 / np.sqrt(m)                             # m/s
    pad = int(np.argmax(v.reshape(v.shape[0], -1).max(axis=1) > 1500.1))
    assert pad == 20, f"expected 20 padded rows, found {pad}"
    v = v[pad:]                                         # original 187 x 801 x 801 grid
    v = v[:, v.shape[1] // 2, :]                        # middle vertical slice (y index 400)
    rho = 310.0 * v ** 0.25                             # Gardner
    save_synthetic("overthrust", "SEG/EAGE Overthrust", v, rho, 25.0, 25.0,
                   "SEG/EAGE 3D Overthrust, SEG Wiki; 20 padded rows removed")


# ------------------------------------------------------------------ field data
def finish_field(name, sec, dt, dx, xlab, label, file, ctx=None):
    sec = np.nan_to_num(sec).astype(np.float32)
    out = os.path.join(P, "field", name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "noisy.npy"), sec)
    meta = {"name": name, "file": file, "pick": label, "dt_s": dt, "dx": dx, "x_label": xlab,
            "shape_time_trace": list(sec.shape)}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))
    ncol = 2 if ctx is not None else 1
    fig, ax = plt.subplots(1, ncol, figsize=(7 * ncol, 6), squeeze=False)
    if ctx is not None:
        ctx(ax[0, 0])
    a = ax[0, -1]
    seis(a, sec, [0, sec.shape[1] * dx, sec.shape[0] * dt, 0])
    a.set(xlabel=xlab, ylabel="Time (s)", title=f"{label}")
    fig.tight_layout()
    os.makedirs(QC, exist_ok=True)
    fig.savefig(os.path.join(QC, f"qc_field_{name}.png"), dpi=200)
    plt.close(fig)


def land2d():
    import segyio
    f = f"{R}/land2d/R_21.SGY"
    with segyio.open(f, ignore_geometry=True) as s:
        dt = segyio.tools.dt(s) / 1e6
        cdp = np.array(s.attributes(segyio.TraceField.CDP)[:])
        order = np.argsort(cdp)
        full = np.stack([np.asarray(s.trace[int(i)], np.float32) for i in order], axis=1)
    sec = full[:, :1000]

    def ctx(a):
        seis(a, full[:, ::4], [1, full.shape[1], full.shape[0] * dt, 0])
        a.add_patch(Rectangle((1, 0), 1000, full.shape[0] * dt, fill=False, ec="lime", lw=2))
        a.set(xlabel="CDP number", ylabel="Time (s)", title=f"Whole line R-21 ({full.shape[1]} CDPs); box = part used")
    finish_field("land2d", sec, dt, 1, "CDP number", "2-D land: USGS NPRA line R-21, CDP 1-1000",
                 os.path.basename(f), ctx)


def marine2d():
    import segyio
    f = f"{R}/marine2d/seismic.segy"
    with segyio.open(f, ignore_geometry=True) as s:
        dt = segyio.tools.dt(s) / 1e6
        ffid = np.array(s.attributes(segyio.TraceField.FieldRecord)[:])
        shots = np.unique(ffid)
        pick = int(shots[len(shots) // 2])
        idx = np.where(ffid == pick)[0]
        ch = np.array(s.attributes(segyio.TraceField.TraceNumber)[:])[idx]
        idx = idx[np.argsort(ch, kind="stable")]
        sec = np.stack([np.asarray(s.trace[int(i)], np.float32) for i in idx], axis=1)
    finish_field("marine2d", sec, dt, 1, "Channel number",
                 f"2-D marine: Viking Graben line 12, shot {pick} ({len(idx)} channels)", os.path.basename(f))


def land3d():
    import segyio
    f = f"{R}/land3d/Stratton3D_32bit.sgy"
    with segyio.open(f, ignore_geometry=True) as s:
        dt = segyio.tools.dt(s) / 1e6
        il = np.array(s.attributes(segyio.TraceField.FieldRecord)[:])
        xl = np.array(s.attributes(segyio.TraceField.CDP)[:])
        lines = np.unique(il)
        pick = int(lines[len(lines) // 2])
        idx = np.where(il == pick)[0]
        idx = idx[np.argsort(xl[idx], kind="stable")]
        sec = np.stack([np.asarray(s.trace[int(i)], np.float32) for i in idx], axis=1)
        k = int(1.0 / dt)                                    # time slice at 1.0 s for the map
        tsl = np.zeros((lines.max() + 1, xl.max() + 1), np.float32)
        tsl[il, xl] = s.trace.raw[:][:, k]

    def ctx(a):
        seis(a, tsl[lines.min():, 1:].T, [lines.min(), lines.max(), xl.max(), 1], cbar_label="Amplitude at 1.0 s")
        a.axvline(pick, color="lime", lw=2)
        a.set(xlabel="Inline number", ylabel="Crossline number", title="Time slice at 1.0 s; line = inline used")
    finish_field("land3d", sec, dt, 1, "Crossline number",
                 f"3-D land: Stratton, inline {pick} ({len(idx)} traces)", os.path.basename(f), ctx)


def marine3d():
    p = sorted(glob.glob(f"{R}/marine3d/**/train_seismic.npy", recursive=True))[0]
    vol = np.load(p, mmap_mode="r")
    pick = vol.shape[0] // 2
    sec = np.asarray(vol[pick], np.float32).T
    dt = 0.004
    tsl = np.asarray(vol[:, :, vol.shape[2] // 2], np.float32)

    def ctx(a):
        seis(a, tsl.T, [0, vol.shape[0], vol.shape[1], 0], cbar_label="Amplitude (time slice)")
        a.axvline(pick, color="lime", lw=2)
        a.set(xlabel="Inline index", ylabel="Crossline index",
              title=f"Time slice at {vol.shape[2] // 2 * dt:.2f} s (relative); line = inline used")
    finish_field("marine3d", sec, dt, 1, "Crossline index",
                 f"3-D marine: F3 Netherlands, inline index {pick}", os.path.basename(p), ctx)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["marmousi2", "overthrust", "land2d", "marine2d", "land3d", "marine3d"]
    for s in steps:
        print(f"\n######## {s} ########", flush=True)
        globals()[s]()
    print("\nB2 DONE. QC figures in", QC)
