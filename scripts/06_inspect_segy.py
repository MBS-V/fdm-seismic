"""Step 7.1: look inside a SEG-Y file before using it.

Prints the number of traces and samples, the sample interval, and the range
of the trace-header fields we need to pick one shot gather (2D prestack) or
one inline (3D). Run on every field file once.

    python scripts/06_inspect_segy.py data/raw/land2d/Line_001.sgy
"""
import sys

import numpy as np
import segyio

FIELDS = {
    "FieldRecord (shot no.)": segyio.TraceField.FieldRecord,
    "TraceNumber (channel)": segyio.TraceField.TraceNumber,
    "CDP": segyio.TraceField.CDP,
    "offset": segyio.TraceField.offset,
    "INLINE_3D (byte 189)": segyio.TraceField.INLINE_3D,
    "CROSSLINE_3D (byte 193)": segyio.TraceField.CROSSLINE_3D,
}

path = sys.argv[1]
with segyio.open(path, ignore_geometry=True) as f:
    n, ns = f.tracecount, len(f.samples)
    dt = segyio.tools.dt(f) / 1000.0
    print(f"file       : {path}")
    print(f"traces     : {n}")
    print(f"samples    : {ns}  (dt = {dt} ms, record = {ns * dt / 1000:.2f} s)")
    print(f"format code: {f.format}")
    step = max(1, n // 20000)                     # read every k-th header for speed
    for name, key in FIELDS.items():
        vals = np.array(f.attributes(key)[::step])
        print(f"{name:26s}: min {vals.min():>8} max {vals.max():>8} unique {len(np.unique(vals)):>7}")
    print("text header (first 6 lines):")
    txt = segyio.tools.wrap(f.text[0]).splitlines()
    print("\n".join(txt[:6]))
