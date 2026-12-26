"""Praat-style formant measurement (Burg LPC) for checking synthesized audio."""
import numpy as np
from scipy.signal import resample_poly


def burg(x, order):
    """Burg's method LPC coefficients a[0..order] with a[0] = 1."""
    ef = x[1:].astype(float).copy()
    eb = x[:-1].astype(float).copy()
    a = np.array([1.0])
    for _ in range(order):
        den = np.dot(ef, ef) + np.dot(eb, eb)
        k = -2.0 * np.dot(ef, eb) / den if den > 0 else 0.0
        ae = np.concatenate([a, [0.0]])
        a = ae + k * ae[::-1]
        ef, eb = (ef + k * eb)[1:], (eb + k * ef)[:-1]
    return a


def formants(x, fs, max_formant=5000.0, n=5, win=0.025, step=0.01):
    """Median F1..Fn over frames, like Praat's 'To Formant (burg)'.
    Returns (freqs, per-frame array)."""
    fs2 = int(2 * max_formant)
    y = resample_poly(x, fs2, fs)
    alpha = np.exp(-2 * np.pi * 50.0 / fs2)          # pre-emphasis from 50 Hz
    y = np.append(y[0], y[1:] - alpha * y[:-1])
    nw = int(win * fs2)
    w = np.exp(-12 * ((np.arange(nw) - nw / 2) / nw) ** 2)   # Gaussian-like
    rows = []
    for s in range(0, len(y) - nw, int(step * fs2)):
        seg = y[s:s + nw] * w
        if np.std(seg) < 1e-9:
            continue
        r = np.roots(burg(seg, 2 * n))
        r = r[np.imag(r) > 0]
        f = np.angle(r) * fs2 / (2 * np.pi)
        bw = -np.log(np.abs(r)) * fs2 / np.pi
        ok = (f > 90) & (f < max_formant - 50) & (bw < 600)
        f = np.sort(f[ok])
        row = np.full(n, np.nan)
        row[:min(n, len(f))] = f[:n]
        rows.append(row)
    rows = np.array(rows)
    return np.nanmedian(rows, axis=0), rows
