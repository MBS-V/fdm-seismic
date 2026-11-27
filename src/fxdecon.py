"""f-x deconvolution (Canales, 1984) - the conventional baseline of the paper.

Paper settings: data split into 40 x 40 patches with 80 % overlap, forward
and backward prediction. Inside each patch every frequency slice is
predicted from neighbouring traces with a short complex AR filter.
"""
import numpy as np


def _fx_window(win, flen=4, fmin=0.0, fmax=0.5, mu=0.01):
    nt, nx = win.shape
    if nx <= 2 * flen:
        return win.copy()
    F = np.fft.rfft(win, axis=0)
    nf = F.shape[0]
    out = np.zeros_like(F)
    lo, hi = int(fmin * 2 * (nf - 1)), int(fmax * 2 * (nf - 1)) + 1
    for f in range(max(lo, 0), min(hi, nf)):
        s = F[f]
        pred_sum = np.zeros(nx, complex)
        cnt = np.zeros(nx)
        for direction in (1, -1):                         # forward, then backward
            x = s if direction == 1 else s[::-1]
            A = np.array([x[i:i + flen][::-1] for i in range(nx - flen)])
            y = x[flen:]
            AhA = A.conj().T @ A
            a = np.linalg.solve(AhA + mu * np.trace(AhA).real / flen * np.eye(flen) + 1e-12 * np.eye(flen),
                                A.conj().T @ y)
            p = np.zeros(nx, complex)
            p[flen:] = A @ a
            c = np.zeros(nx)
            c[flen:] = 1
            if direction == -1:
                p, c = p[::-1], c[::-1]
            pred_sum += p
            cnt += c
        out[f] = np.where(cnt > 0, pred_sum / np.maximum(cnt, 1), s)
    return np.fft.irfft(out, n=nt, axis=0)


def fx_decon(data, patch=40, overlap=0.8, flen=4):
    """Patch-wise f-x decon with tapered overlap-add."""
    data = np.asarray(data, np.float64)
    nt, nx = data.shape
    step = max(1, int(round(patch * (1 - overlap))))
    out = np.zeros_like(data)
    wsum = np.zeros_like(data)
    taper = np.outer(np.hanning(patch + 2)[1:-1], np.hanning(patch + 2)[1:-1])
    ts = list(range(0, max(nt - patch, 0) + 1, step))
    xs = list(range(0, max(nx - patch, 0) + 1, step))
    if ts[-1] != max(nt - patch, 0):
        ts.append(max(nt - patch, 0))
    if xs[-1] != max(nx - patch, 0):
        xs.append(max(nx - patch, 0))
    for t0 in ts:
        for x0 in xs:
            w = data[t0:t0 + patch, x0:x0 + patch]
            tp = taper[:w.shape[0], :w.shape[1]]
            out[t0:t0 + patch, x0:x0 + patch] += _fx_window(w, flen) * tp
            wsum[t0:t0 + patch, x0:x0 + patch] += tp
    return (out / np.maximum(wsum, 1e-12)).astype(np.float32)
