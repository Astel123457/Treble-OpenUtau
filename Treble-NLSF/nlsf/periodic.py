"""Cycle-coherent harmonic analysis of a steady voiced stretch.

The stretch is cut into glottal cycles along a locally linear pitch track,
each cycle is resampled onto a common phase grid (cubic interpolation) and
the cycles are averaged coherently. Harmonic n is the n-th Fourier
coefficient of the averaged cycle. What repeats from cycle to cycle is the
harmonic part; breath noise, jitter and drift average out. The spread of
each harmonic across cycles gives a debiased power estimate and a
confidence, so weak or noisy partials count for less when comparing.

Pitch and pitch slope are refined by maximising the coherent (repeating)
energy. Harmonics are compared by harmonic number, not FFT bin, so two
signals at slightly different pitches can be compared directly.

Adapted from the PeriodicSpectrum analysis of the earlier Treble Synthesizer
project. Like that one it measures, it does not know the truth: residual
power includes noise and anything else that does not repeat exactly.
"""
from dataclasses import dataclass

import numpy as np

from .synth import estimate_f0

FRAME = 4096           # samples analysed per window at 44.1 kHz
MAX_CYCLES = 8
MIN_CYCLES = 4


@dataclass
class Harmonics:
    db: np.ndarray          # harmonic power, dB relative to total harmonic power
    confidence: np.ndarray  # 0..1 per harmonic: how consistently it repeats
    upper_db: np.ndarray    # upper bound on each harmonic's power (dB, same ref)
    f0: float               # refined pitch, Hz
    slope: float            # refined pitch slope, Hz/s
    residual: float         # fraction of power that does not repeat


def _interp(x, pos):
    """Four-point cubic interpolation of x at fractional positions."""
    lo = np.floor(pos).astype(int)
    f = pos - lo
    a, b, c, d = x[lo - 1], x[lo], x[lo + 1], x[lo + 2]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


def _cycles_for(f0, fs, frame):
    return min(MAX_CYCLES, int((frame - 4) * f0 * 0.75 / fs))


def _bins_for(f0, fs):
    n = 1
    while n < fs / (f0 * 0.75):
        n *= 2
    return n


def _analyse(x, fs, center, pitch, slope, cycles, nh, bins, align_upper=False):
    phase = (np.arange(cycles)[:, None] - cycles / 2.0) + np.arange(bins)[None, :] / bins
    disc = pitch * pitch + 2 * slope * phase
    if np.any(disc <= 0):
        return None
    t = 2 * phase / (pitch + np.sqrt(disc))
    pos = center + t * fs
    if pos.min() < 1 or pos.max() >= len(x) - 3:
        return None
    frame = _interp(x, pos)
    frame = frame - frame.mean(axis=1, keepdims=True)
    F = np.fft.rfft(frame, axis=1) / bins
    coef = F[:, 1:nh + 1]
    mean = coef.mean(axis=0)
    avg_pow = (np.abs(coef) ** 2).mean(axis=0)
    full = float((np.abs(F[:, 1:bins // 2]) ** 2).sum() / cycles)
    if not full > 1e-24:
        return None
    mean_pow = np.abs(mean) ** 2
    var_of_mean = (avg_pow - mean_pow) / (cycles - 1)
    u = (mean_pow - var_of_mean) / full
    coherent = 0.5 * (u + np.sqrt(u * u + 1e-16))        # smooth positive part
    coh = mean_pow / (avg_pow + full * 1e-12)
    uc = (cycles * coh - 1) / (cycles - 1)                # chance-debiased
    rel = (uc + np.sqrt(uc * uc + 1e-8)) / (1 + np.sqrt(1 + 1e-8))
    conf = rel ** 4
    k = slice(None) if align_upper else slice(0, 12)
    w = 1 / np.sqrt(avg_pow[k] + full * 1e-4) if align_upper else 1.0
    score = float(np.sum(mean_pow[k] * w) / (np.sum(avg_pow[k] * w) + 1e-30))
    residual = (full - mean_pow.sum()) / full
    return coherent, avg_pow / full, conf, residual, score


def measure(x, fs, f0=None, center=None, fmax=8000.0, track=True, frame=None):
    """Harmonics of x around `center` (sample index, default the middle).
    f0 is a starting guess (estimated if None). Returns Harmonics or None."""
    x = np.asarray(x, float)
    frame = frame or int(round(FRAME * fs / 44100))
    frame = min(frame, len(x) - 8)
    if center is None:
        center = len(x) / 2.0
    if f0 is None:
        seg = x[int(center - frame / 2):int(center + frame / 2)]
        f0 = estimate_f0(seg, fs, fmin=60, fmax=1200)
    if not np.isfinite(f0) or f0 <= 0:
        return None
    cycles = _cycles_for(f0, fs, frame)
    if cycles < MIN_CYCLES:
        return None
    bins = _bins_for(f0, fs)
    fmax = min(fmax, 0.98 * fs / 2)
    nh = int(fmax / (f0 * 1.15))
    if nh < 2 or nh >= bins // 2:
        return None
    pitch, slope = float(f0), 0.0
    if track:
        for upper in (False, True):
            best = _analyse(x, fs, center, pitch, slope, cycles, nh, bins, upper)
            if best is None:
                return None
            ps, ss = pitch * (0.0005 if upper else 0.008), 15.0 if upper else 120.0
            for _ in range(10 if upper else 8):
                moved = False
                for dp, ds in ((-ps, 0), (ps, 0), (0, -ss), (0, ss)):
                    p2, s2 = pitch + dp, slope + ds
                    if not (0.85 * f0 < p2 < 1.15 * f0) or abs(s2) > 600:
                        continue
                    r = _analyse(x, fs, center, p2, s2, cycles, nh, bins, upper)
                    if r is not None and r[4] > best[4]:
                        best, pitch, slope, moved = r, p2, s2, True
                if not moved:
                    ps, ss = ps / 2, ss / 2
    nh = int(fmax / pitch)
    r = _analyse(x, fs, center, pitch, slope, cycles, nh, bins)
    if r is None:
        return None
    coherent, upper, conf, residual, _ = r
    tot = coherent.sum()
    if not tot > 0:
        return None
    return Harmonics(10 * np.log10(coherent / tot + 1e-10), conf,
                     10 * np.log10((upper + 1e-12) / tot + 1e-10) + 3.0,
                     pitch, slope, float(residual))


def compare(cand, ref):
    """Spectral-shape error (dB^2) of candidate harmonics against reference
    harmonics, harmonic by harmonic. An overall level offset is removed.
    Reference confidence weights each harmonic, so the candidate can't lower
    its error by being noisy; where the reference is unreliable, the
    candidate is only penalised for rising above the reference's upper
    bound (so spurious extra harmonics still cost)."""
    n = min(len(cand.db), len(ref.db))
    if n < 2:
        return np.inf
    d = cand.db[:n] - ref.db[:n]
    w = ref.confidence[:n] ** 2
    tot = w.sum()
    if not tot > 1e-8:
        return np.inf
    off = float(np.sum(d * w) / tot)
    shape = float(np.sum(w * (d - off) ** 2) / tot)
    ex = cand.db[:n] - off - ref.upper_db[:n]
    pos = 0.5 * (ex + np.sqrt(ex * ex + 1e-6))
    return shape + float(np.sum((1 - w) * pos * pos) / n)


# ---------------------------------------------------------------------------
# Does a stretch repeat at the intended pitch? (crack / subharmonic test)
# ---------------------------------------------------------------------------
CRACK_CENTS = 150      # period may sit this far from the target
MIN_REPEAT = 0.8       # self-similarity one period later
SUBHARMONIC = 0.05     # k periods back this much more alike = subharmonic


def _r(x, lag):
    a, b = x[:-lag], x[lag:]
    d = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return np.dot(a, b) / d if d > 0 else 0.0


def repeats_at(seg, fs, target):
    """(ok, pitch): ok if seg is strongly self-similar one period later, for
    a period within CRACK_CENTS of 1/target, and no multiple of that period
    matches clearly better (which would be a subharmonic or a crack)."""
    if np.ptp(seg) < 1e-12:
        return False, np.nan
    x = seg - seg.mean()
    T = fs / target
    span = 2 ** (CRACK_CENTS / 1200)
    lags = range(max(int(T / span), 1), int(np.ceil(T * span)) + 1)
    rs = [_r(x, L) for L in lags]
    T1 = lags[int(np.argmax(rs))]
    r1 = max(rs)

    def near(k):
        lo, hi = int(k * T1 * 0.97), int(np.ceil(k * T1 * 1.03)) + 1
        return max(_r(x, L) for L in range(lo, min(hi, len(x) // 2)))
    ks = [k for k in (2, 3, 4) if 1.03 * k * T1 < len(x) // 2]
    rk = max(near(k) for k in ks) if ks else r1
    if r1 >= MIN_REPEAT and rk - r1 < SUBHARMONIC:
        return True, fs / T1
    return False, estimate_f0(seg, fs, fmin=50, fmax=1600)
