"""Glottal source estimation and LF-style source descriptors.

The voiceprint so far judged the source only through the radiated spectrum,
where source and vocal tract are mixed: a tract shape could absorb a source
error and the other way round. Here the glottal flow itself is estimated
from a recording by Iterative Adaptive Inverse Filtering (IAIF; Alku 1992),
and described with numbers in the spirit of the LF model (Fant,
Liljencrants and Lin 1985):

  NAQ     normalised amplitude quotient, flow AC amplitude / (peak negative
          flow-derivative x period). Low = pressed, abrupt closure; high =
          breathy, gradual. Robust, and closely tracks Fant's Rd.
  H1H2    H1* - H2*: level of the flow's first harmonic over its second (dB).
  slope   spectral slope of the flow derivative over harmonics 2..10
          (dB/octave): how fast the source's upper harmonics fall off.

The same estimator is run on our own synthesis, so its biases (formant
leakage, imperfect closed phases) largely cancel when the two are compared.
On synthesis the true flow is known, so the estimator can be checked.
"""
import numpy as np
from scipy.signal import lfilter, resample_poly

FS = 16000           # IAIF works on a 16 kHz signal (a usual choice)


def _lpc(x, order):
    """Autocorrelation-method LPC coefficients a[0..order], a[0] = 1."""
    x = np.asarray(x, float) * np.hanning(len(x))
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    if r[0] <= 0:
        return np.r_[1.0, np.zeros(order)]
    r[0] *= 1.0 + 1e-9
    a = np.zeros(order + 1)
    a[0] = 1.0
    e = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / e
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        e *= 1 - k * k
    return a


def _integrate(x, rho=0.99):
    return lfilter([1.0], [1.0, -rho], x)


def iaif(x, fs, p_vt=None, p_gl=4):
    """(flow, dflow) at FS from a steady voiced stretch x at fs."""
    y = resample_poly(np.asarray(x, float), FS, int(fs)) if fs != FS else np.asarray(x, float)
    y = lfilter([1.0, -1.0], [1.0, -0.99], y)          # remove DC / very low drift
    p_vt = p_vt or int(FS / 1000) + 2
    # 1: first glottal contribution (1st-order), removed from the signal
    g1 = _lpc(y, 1)
    y1 = lfilter(g1, [1.0], y)
    # 2: tract estimate, removed, integrate -> first flow estimate
    v1 = _lpc(y1, p_vt)
    gf1 = _integrate(lfilter(v1, [1.0], y))
    # 3: glottal model of order p_gl from that estimate, removed
    g2 = _lpc(gf1, p_gl)
    y2 = _integrate(lfilter(g2, [1.0], y))
    # 4: refined tract, removed -> final flow derivative and flow
    v2 = _lpc(y2, p_vt)
    dflow = lfilter(v2, [1.0], y)
    flow = _integrate(dflow)
    return flow, dflow


def descriptors(x, fs, f0, skip=0.1):
    """NAQ, H1*-H2* and derivative slope of a steady voiced stretch at f0,
    from its IAIF flow estimate (or from a known flow via flow_descriptors)."""
    flow, dflow = iaif(x, fs)
    n0 = int(skip * FS)
    return flow_descriptors(flow[n0:], dflow[n0:], FS, f0)


def flow_descriptors(flow, dflow, fs, f0):
    T = fs / f0
    n = int(T)
    cyc = int(len(flow) // T) - 1
    if cyc < 3:
        return None
    naq = []
    for k in range(cyc):
        a, b = int(k * T), int((k + 1) * T)
        f, d = flow[a:b], dflow[a:b]
        if len(f) < n - 1:
            continue
        dmin = -np.min(d)
        if dmin <= 0:
            continue
        naq.append((np.max(f) - np.min(f)) / (dmin * T))
    if not naq:
        return None
    # harmonic levels of the flow and its derivative over whole cycles
    m = int(cyc * T)
    w = np.hanning(m)
    F = np.abs(np.fft.rfft((flow[:m] - np.mean(flow[:m])) * w))
    D = np.abs(np.fft.rfft((dflow[:m] - np.mean(dflow[:m])) * w))
    fr = np.fft.rfftfreq(m, 1 / fs)

    def h(S, k):
        sel = (fr > (k - 0.3) * f0) & (fr < (k + 0.3) * f0)
        return 20 * np.log10(S[sel].max() + 1e-12) if sel.any() else np.nan
    h1h2 = h(F, 1) - h(F, 2)
    ks = np.arange(2, 11)
    ks = ks[ks * f0 < 0.45 * fs]
    lv = np.array([h(D, k) for k in ks])
    ok = np.isfinite(lv)
    slope = float(np.polyfit(np.log2(ks[ok]), lv[ok], 1)[0]) if ok.sum() >= 3 else np.nan
    return dict(naq=float(np.median(naq)), h1h2=float(h1h2), slope=slope)
