"""Evaluation metrics used in the paper.

* S/N (dB) for synthetic data where the clean signal is known (paper App. A).
* Local similarity (Chen and Fomel, 2015) between the denoised section and
  the removed noise, for field data where no clean signal exists.
  Low similarity = little signal leaked into the removed noise (better).
"""
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.sparse.linalg import LinearOperator, bicgstab


def snr_db(clean, estimate):
    clean = np.asarray(clean, np.float64)
    err = clean - np.asarray(estimate, np.float64)
    return 10.0 * np.log10(np.sum(clean ** 2) / max(np.sum(err ** 2), 1e-30))


def _triangle_smooth(x, rect):
    """Triangle smoothing = two passes of a box filter (as in Madagascar)."""
    for _ in range(2):
        x = uniform_filter(x, size=rect, mode="nearest")
    return x


def _shaping_divide(num, den, rect, niter=20):
    """Regularised division num/den with shaping regularisation
    (Fomel, 2007): solve [lam^2 I + S(D^2 - lam^2 I)] c = S(D num)."""
    shape = num.shape
    lam2 = np.mean(den ** 2) + 1e-30
    d2 = den.ravel() ** 2

    def mv(c):
        return lam2 * c + _triangle_smooth(((d2 - lam2) * c).reshape(shape), rect).ravel()

    A = LinearOperator((d2.size, d2.size), matvec=mv, dtype=np.float64)
    rhs = _triangle_smooth((den * num), rect).ravel()
    c, _ = bicgstab(A, rhs, maxiter=niter)
    return c.reshape(shape)


def local_similarity(a, b, rect=(20, 5), niter=20):
    """Local similarity map c = sqrt(c1 * c2), c1 = a/b, c2 = b/a (regularised)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.std(a) + 1e-30          # amplitude-independent
    a, b = a / scale, b / scale
    c1 = _shaping_divide(a, b, rect, niter)
    c2 = _shaping_divide(b, a, rect, niter)
    return np.sqrt(np.clip(c1 * c2, 0, None))


def mean_local_similarity(denoised, removed_noise, **kw):
    m = local_similarity(denoised, removed_noise, **kw)
    return float(np.mean(m)), m
