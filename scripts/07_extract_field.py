"""Step 7.2: cut one test example out of each field SEG-Y file.

2D prestack lines (land, marine): one shot gather, chosen by the shot
number in the FieldRecord header (default: the middle shot).
3D volumes (land, marine): one inline section (default: middle inline),
using inline/crossline header bytes 189/193, or other bytes if given.

The paper uses the data as they are (no extra processing) and cuts them into
128 x 128 patches later, so we only cut out the example here.

    python scripts/07_extract_field.py --name land2d   --file data/raw/land2d/Line_001.sgy  --kind shot
    python scripts/07_extract_field.py --name marine2d --file data/raw/marine2d/seismic.segy --kind shot
    python scripts/07_extract_field.py --name land3d   --file data/raw/land3d/Stratton3D_32bit.sgy --kind inline
    python scripts/07_extract_field.py --name marine3d --file data/raw/marine3d/Kerry3D.segy --kind inline
Options: --shot N | --inline N | --iline_byte 189 --xline_byte 193 | --tmax_s 4.0
"""
import argparse
import json
import os
import sys

import numpy as np
import segyio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--kind", choices=["shot", "inline", "npy_inline"], required=True,
                    help="npy_inline = a 3D numpy volume (inline, crossline, time), e.g. F3")
    ap.add_argument("--shot", type=int, default=None)
    ap.add_argument("--inline", type=int, default=None)
    ap.add_argument("--iline_byte", type=int, default=189)
    ap.add_argument("--xline_byte", type=int, default=193)
    ap.add_argument("--tmax_s", type=float, default=None, help="cut the record at this time")
    a = ap.parse_args()

    if a.kind == "npy_inline":
        vol = np.load(a.file, mmap_mode="r")             # F3 benchmark: (inline, crossline, time)
        pick = a.inline if a.inline is not None else vol.shape[0] // 2
        sec = np.asarray(vol[pick], np.float32).T          # -> (time, crossline)
        dt = 0.004                                         # F3: 4 ms sampling
        label = f"inline index {pick} of {vol.shape[0]} (volume {tuple(vol.shape)})"
        finish(a, sec, dt, label)
        return

    with segyio.open(a.file, ignore_geometry=True) as f:
        dt = segyio.tools.dt(f) / 1e6
        if a.kind == "shot":
            key = np.array(f.attributes(segyio.TraceField.FieldRecord)[:])
            shots = np.unique(key)
            pick = a.shot if a.shot is not None else int(shots[len(shots) // 2])
            idx = np.where(key == pick)[0]
            chan = np.array(f.attributes(segyio.TraceField.TraceNumber)[:])[idx]
            idx = idx[np.argsort(chan, kind="stable")]
            label = f"shot {pick} ({len(idx)} traces; {len(shots)} shots in file)"
        else:
            il = np.array(f.attributes(a.iline_byte)[:])
            if len(np.unique(il)) < 2:
                sys.exit(f"byte {a.iline_byte} holds no inline numbers - run 06_inspect_segy.py "
                         "and pass the right --iline_byte")
            lines = np.unique(il)
            pick = a.inline if a.inline is not None else int(lines[len(lines) // 2])
            idx = np.where(il == pick)[0]
            xl = np.array(f.attributes(a.xline_byte)[:])[idx]
            idx = idx[np.argsort(xl, kind="stable")]
            label = f"inline {pick} ({len(idx)} traces; {len(lines)} inlines in file)"
        sec = np.stack([np.asarray(f.trace[int(i)], np.float32) for i in idx], axis=1)   # (time, trace)

    finish(a, sec, dt, label)


def finish(a, sec, dt, label):
    if a.tmax_s:
        sec = sec[: int(a.tmax_s / dt)]
    sec = np.nan_to_num(sec)
    out = os.path.join(C.DATA_PROC, "field", a.name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "noisy.npy"), sec)
    meta = {"name": a.name, "file": os.path.basename(a.file), "kind": a.kind, "pick": label,
            "dt_s": dt, "shape_time_trace": list(sec.shape)}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    clip = np.percentile(np.abs(sec), 98)
    plt.figure(figsize=(6, 6))
    plt.imshow(sec, cmap="gray", aspect="auto", vmin=-clip, vmax=clip,
               extent=[0, sec.shape[1], sec.shape[0] * dt, 0])
    plt.title(f"{a.name}: {label}"); plt.xlabel("trace"); plt.ylabel("time (s)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "qc_raw.png"), dpi=120)


if __name__ == "__main__":
    main()
