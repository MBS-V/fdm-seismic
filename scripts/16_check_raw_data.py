"""B1: check that all six raw datasets are present, readable and sensible.
Run:  python scripts/16_check_raw_data.py      (prints one block per dataset, then a summary)
Reads headers and a sample of traces only, so it is light."""
import glob, os, sys
import numpy as np

R = "data/raw"
results = []


def report(name, ok, lines):
    print(f"\n=== {name} ===")
    for l in lines:
        print("   " + l)
    print("   RESULT:", "PASS" if ok else "FAIL")
    results.append((name, ok))


def stats(a):
    a = np.asarray(a, np.float64)
    return (f"min {a.min():.4g}  max {a.max():.4g}  mean {a.mean():.4g}  std {a.std():.4g}  "
            f"NaN/Inf {int((~np.isfinite(a)).sum())}")


def check_segy(name, path, want_dt_ms):
    import segyio
    if not os.path.isfile(path):
        return report(name, False, [f"missing file {path}"])
    T = segyio.TraceField
    with segyio.open(path, ignore_geometry=True) as f:
        n, ns = f.tracecount, len(f.samples)
        dt = segyio.tools.dt(f) / 1000.0
        idx = np.linspace(0, n - 1, min(n, 2000)).astype(int)
        data = np.stack([f.trace[int(i)] for i in idx])
        hdr = {k: np.array(f.attributes(getattr(T, k))[:]) for k in
               ["FieldRecord", "TraceNumber", "CDP", "INLINE_3D", "CROSSLINE_3D"]}
        fmt = f.format
    lines = [f"file {os.path.basename(path)}  ({os.path.getsize(path)/1e6:.0f} MB)",
             f"traces {n}   samples/trace {ns}   dt {dt:g} ms   record length {(ns-1)*dt/1000:.2f} s   format code {fmt}",
             "amplitudes (2000 sampled traces): " + stats(data)]
    for k, v in hdr.items():
        lines.append(f"{k:13s} range {v.min()} .. {v.max()}  ({len(np.unique(v))} unique)")
    ok = n > 0 and abs(dt - want_dt_ms) < 1e-6 and np.isfinite(data).all() and data.std() > 0
    report(name, ok, lines)


# 1. Marmousi2 (SEG Wiki 14.1): P-velocity and density SEG-Y on a 1.25 m grid
try:
    import segyio
    def model(p):
        with segyio.open(p, ignore_geometry=True) as s:
            return np.stack([np.copy(t) for t in s.trace[:]], axis=1)   # (depth, distance)
    vp = model(f"{R}/marmousi2/vp_marmousi-ii.segy")
    de = model(f"{R}/marmousi2/density_marmousi-ii.segy")
    nz, nx = vp.shape
    report("Synthetic 1: Marmousi2 (SEG Wiki 14.1)",
           vp.shape == de.shape and 1.0 < vp.min() < 2000 and vp.max() > 4.0,
           [f"grid (depth x distance) {vp.shape}  -> {nz*1.25/1000:.2f} km deep x {nx*1.25/1000:.2f} km wide at 1.25 m",
            "Vp:      " + stats(vp), "density: " + stats(de),
            "(expected: about 3.5 km x 17 km; Vp about 1.03-4.7 km/s; water at the top)"])
except Exception as e:
    report("Synthetic 1: Marmousi2 (SEG Wiki 14.1)", False, [f"error: {e}"])

# 2. SEG/EAGE Overthrust (SEG Wiki 17.1): HDF5 with squared slowness m (s^2/km^2)
try:
    import h5py
    p = glob.glob(f"{R}/overthrust/*.h5")[0]
    with h5py.File(p, "r") as f:
        keys = list(f.keys())
        m = np.asarray(f["m"], np.float64)
        d = np.asarray(f["d"]) if "d" in f else None
        o = np.asarray(f["o"]) if "o" in f else None
    v = 1.0 / np.sqrt(m)                                     # km/s
    report("Synthetic 2: SEG/EAGE Overthrust (SEG Wiki 17.1)", 1.5 < v.min() and v.max() < 7.0,
           [f"file {os.path.basename(p)}  keys {keys}", f"grid {m.shape}  spacing d = {d}  origin o = {o}",
            "velocity (km/s): " + stats(v), "(expected: about 2.2-6.0 km/s, 25 m grid)"])
except Exception as e:
    report("Synthetic 2: SEG/EAGE Overthrust (SEG Wiki 17.1)", False, [f"error: {e}"])

# 3-5. Field SEG-Y files
check_segy("2-D land: USGS NPRA line R-21 (SEG Wiki 12)", f"{R}/land2d/R_21.SGY", 4.0)
check_segy("2-D marine: Mobil AVO Viking Graben line 12 (SEG Wiki 5.3)", f"{R}/marine2d/seismic.segy", 4.0)
check_segy("3-D land: Stratton 3D (SEG Wiki 6.2)", f"{R}/land3d/Stratton3D_32bit.sgy", 2.0)

# 6. F3 Netherlands (SEG Wiki 7.1): numpy volume (inline, crossline, time)
try:
    p = sorted(glob.glob(f"{R}/marine3d/**/train_seismic.npy", recursive=True))[0]
    vol = np.load(p, mmap_mode="r")
    sl = np.asarray(vol[::20])
    report("3-D marine: F3 Netherlands (SEG Wiki 7.1)", vol.ndim == 3 and np.isfinite(sl).all(),
           [f"file {p}", f"volume (inline, crossline, time) {vol.shape}  dtype {vol.dtype}",
            "amplitudes (every 20th inline): " + stats(sl), "(expected: (401, 701, 255), 4 ms)"])
except Exception as e:
    report("3-D marine: F3 Netherlands (SEG Wiki 7.1)", False, [f"error: {e}"])

print("\n=========== SUMMARY ===========")
for n, ok in results:
    print(f"  {'PASS' if ok else 'FAIL'}  {n}")
print(f"  {sum(ok for _, ok in results)}/6 passed")
sys.exit(0 if all(ok for _, ok in results) and len(results) == 6 else 1)
