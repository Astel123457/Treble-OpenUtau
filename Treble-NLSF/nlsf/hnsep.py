"""Harmonic / noise separation estimates of a voiced stretch, as band powers.

Two independent estimators, used the same way on recordings and on our own
synthesis so their biases largely cancel:

* "world": WORLD's CheapTrick spectral envelope and D4C band aperiodicity
  (the libworldline library that ships with OpenUtau, loaded read-only).
  Aperiodicity A is an amplitude ratio; the noise power fraction is A^2.
* "hnsep": OpenUtau's neural harmonic/noise separator (hnsep_240512 ONNX
  model, installed under OpenUtau/Dependencies). It returns a harmonic
  waveform; the noise is the remainder.

Neither is ground truth: they disagree, especially at low frequencies, and
both can leak harmonics into noise or the reverse. In the earlier Treble
Synthesizer project, WORLD's noise balance sounded closer to the recordings
by ear, so it is the default here when available.

Adapted from that project's separation experiments.
"""
import ctypes as C
import glob
import os
import sys

import numpy as np

BAND_EDGES = (20, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000)


def bands(fs):
    e = [x for x in BAND_EDGES if x < fs / 2] + [fs / 2]
    return list(zip(e[:-1], e[1:]))


# ---------------------------------------------------------------------------
# WORLD
# ---------------------------------------------------------------------------

def _world_paths():
    env = os.environ.get("NLSF_WORLD")
    if os.name == "nt":
        libname = "libworldline.dll"
    elif sys.platform == "darwin":
        libname = "libworldline.dylib"
    else:
        libname = "libworldline.so"
    cands = [env] if env else []
    from .enunu import openutau_dirs
    home = os.path.expanduser("~")
    for d in openutau_dirs():
        cands += glob.glob(os.path.join(d, "runtimes", "*", "native", libname))
        cands.append(os.path.join(d, libname))
    cands.append(os.path.join(home, "openutau", "OpenUtau", "runtimes",
                              "linux-x64", "native", libname))
    if os.name != "nt":
        # broad search is fine on POSIX; on Windows it would crawl the
        # whole home directory, so only the targeted paths above are used
        cands += glob.glob(os.path.join(home, "**", "OpenUtau*", libname))[:5]
    return [c for c in cands if c and os.path.exists(c)]


_lib = None


class _CT(C.Structure):
    _fields_ = [("q1", C.c_double), ("f0_floor", C.c_double), ("fft_size", C.c_int)]


class _AP(C.Structure):
    _fields_ = [("threshold", C.c_double)]


def world_lib():
    global _lib
    if _lib is None:
        paths = _world_paths()
        if not paths:
            _lib = False
            return None
        lib = C.CDLL(paths[0])
        P = C.POINTER(C.c_double)
        PP = C.POINTER(P)
        lib.InitializeCheapTrickOption.argtypes = [C.c_int, C.POINTER(_CT)]
        lib.InitializeD4COption.argtypes = [C.POINTER(_AP)]
        lib.CheapTrick.argtypes = [P, C.c_int, C.c_int, P, P, C.c_int, C.POINTER(_CT), PP]
        lib.D4C.argtypes = [P, C.c_int, C.c_int, P, P, C.c_int, C.c_int, C.POINTER(_AP), PP]
        for f in (lib.InitializeCheapTrickOption, lib.InitializeD4COption, lib.CheapTrick, lib.D4C):
            f.restype = None
        lib.path = paths[0]
        _lib = lib
    return _lib or None


def world_bands(x, fs, f0, t0=None, t1=None, hop=0.005):
    """(harmonic, noise) power per band (bands(fs)), summed over frames in
    [t0, t1] s, from WORLD with a constant (or per-frame) f0."""
    lib = world_lib()
    if lib is None:
        raise RuntimeError("WORLD (libworldline) not found; set NLSF_WORLD")
    x = np.ascontiguousarray(x, dtype=np.float64)
    t = np.arange(0, len(x) / fs, hop)
    f0s = np.ascontiguousarray(np.broadcast_to(np.asarray(f0, float), t.shape), dtype=np.float64)
    ct, ap = _CT(), _AP()
    lib.InitializeCheapTrickOption(int(fs), C.byref(ct))
    lib.InitializeD4COption(C.byref(ap))
    n = ct.fft_size // 2 + 1
    sp = np.zeros((len(t), n))
    aper = np.zeros((len(t), n))
    P = C.POINTER(C.c_double)
    ptr = lambda z: z.ctypes.data_as(P)  # noqa: E731
    sp_rows = (P * len(t))(*(ptr(r) for r in sp))
    ap_rows = (P * len(t))(*(ptr(r) for r in aper))
    lib.CheapTrick(ptr(x), len(x), int(fs), ptr(t), ptr(f0s), len(t), C.byref(ct), sp_rows)
    lib.D4C(ptr(x), len(x), int(fs), ptr(t), ptr(f0s), len(t), ct.fft_size, C.byref(ap), ap_rows)
    f = np.fft.rfftfreq(ct.fft_size, 1 / fs)
    m = np.ones(len(t), bool)
    if t0 is not None:
        m &= t >= t0
    if t1 is not None:
        m &= t <= t1
    frac = np.clip(aper[m], 0, 1) ** 2
    H = (sp[m] * (1 - frac)).sum(0)
    N = (sp[m] * frac).sum(0)
    return _to_bands(H, N, f, fs)


# ---------------------------------------------------------------------------
# hnsep (OpenUtau neural separator)
# ---------------------------------------------------------------------------

_sess = None


def hnsep_model():
    env = os.environ.get("NLSF_HNSEP")
    if env and os.path.exists(env):
        return env
    from .enunu import openutau_dirs
    for d in openutau_dirs():
        p = os.path.join(d, "Dependencies", "hnsep_240512", "model.onnx")
        if os.path.exists(p):
            return p
    return None


def _session():
    global _sess
    if _sess is None:
        model = hnsep_model()
        if model is None:
            raise RuntimeError("hnsep ONNX model not found; set NLSF_HNSEP")
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        _sess = ort.InferenceSession(model, sess_options=o,
                                     providers=["CPUExecutionProvider"])
    return _sess


def hnsep_harmonic(x, nfft=2048, hop=512):
    """Harmonic waveform of x (44.1 kHz) from the separator's complex mask."""
    x = np.asarray(x, np.float64)
    seg = 32 * hop
    t1 = len(x) + hop
    pad = seg * ((t1 - 1) // seg + 1) - t1
    left = pad // 2 // hop * hop
    length = len(x) + pad
    frames = 1 + length // hop
    padded = np.zeros(length + nfft)
    padded[nfft // 2 + left:nfft // 2 + left + len(x)] = x
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nfft) / nfft)
    chunks = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::hop][:frames]
    S = np.fft.rfft(chunks * win, axis=1).T
    inp = np.stack([S.real, S.imag])[None].astype(np.float32)
    s = _session()
    mask = s.run(None, {s.get_inputs()[0].name: inp})[0]
    Y = S * (mask[0, 0] + 1j * mask[0, 1])
    Y[0] = Y[0].real
    Y[-1] = Y[-1].real
    y_t = np.fft.irfft(Y.T, n=nfft, axis=1) * win
    y = np.zeros_like(padded)
    w = np.zeros_like(padded)
    for i in range(frames):
        y[i * hop:i * hop + nfft] += y_t[i]
        w[i * hop:i * hop + nfft] += win ** 2
    sl = slice(nfft // 2 + left, nfft // 2 + left + len(x))
    return y[sl] / np.maximum(w[sl], 1e-8)


def hnsep_bands(x, fs, f0=None, t0=None, t1=None):
    if fs != 44100:
        from scipy.signal import resample_poly
        x = resample_poly(x, 44100, fs)
        fs = 44100
    h = hnsep_harmonic(x)
    nz = np.asarray(x) - h
    a = int((t0 or 0) * fs)
    b = int(t1 * fs) if t1 is not None else len(x)
    from scipy.signal import welch
    f, H = welch(h[a:b], fs, nperseg=2048)
    _, N = welch(nz[a:b], fs, nperseg=2048)
    return _to_bands(H, N, f, fs)


# ---------------------------------------------------------------------------

def _to_bands(H, N, f, fs):
    hb, nb = [], []
    for lo, hi in bands(fs):
        m = (f >= lo) & (f < hi)
        hb.append(float(H[m].sum()))
        nb.append(float(N[m].sum()))
    return np.array(hb), np.array(nb)


def available():
    out = []
    if world_lib() is not None:
        out.append("world")
    if hnsep_model():
        out.append("hnsep")
    return out


def band_powers(x, fs, f0, method="world", t0=None, t1=None):
    if method == "world":
        return world_bands(x, fs, f0, t0, t1)
    return hnsep_bands(x, fs, f0, t0, t1)
