"""High-level interface: control tracks in, audio and diagnostics out."""
import os
from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np

from . import tract
from .constants import FS_OUT, FS_SIM, N_SUPRA

Track = Union[float, np.ndarray, Callable[[np.ndarray], np.ndarray]]

HOP = 64                       # simulation samples per control frame
CAL_FILE = os.path.join(os.path.dirname(__file__), "data", "q_calibration.npz")
CAL_FILE_FALSETTO = os.path.join(os.path.dirname(__file__), "data", "q_calibration_falsetto.npz")

INTERACTION = {"none": (0, 0), "sub": (1, 0), "supra": (0, 1), "both": (1, 1)}


@dataclass
class Controls:
    """Every field may be a constant, an array sampled at the control rate,
    or a function of time in seconds.

    f0              no-load natural frequency of the folds in Hz. Interaction
                    with the tract moves the real pitch away from this, which
                    is the paper's main point. Ignored when `q` is given.
    q               raw tension factor of the two-mass model.
    lung_pressure   kPa (paper uses 0.8 to 1.5).
    adduction       rest glottal area in cm^2. Smaller is more pressed;
                    negative values press the folds together.
    chink           posterior gap that never closes, cm^2 (breathiness).
    aspiration      gain on glottal turbulence noise. 1 is the physical
                    Reynolds-number model; 0 silences it.
    frication       gain on turbulence at tract constrictions (fricatives,
                    bursts). 1 is physical; 0 silences it.
    velum           velopharyngeal port area in cm^2. 0 is closed (oral);
                    about 0.5 to 1 gives nasal consonants.
    expansion       active pharynx expansion, 0 = none, 1 = typical voiced
                    stop. Speakers enlarge the pharynx during /b d g/ so
                    voicing survives the closure.
    tract_scale     vocal tract length relative to the 17.5 cm adult male
                    reference (about 0.85 for an adult female). Areas are
                    still given as 44-section reference shapes.
    asp_cutoff      corner (Hz) of the aspiration noise source; higher is
                    brighter breath noise. None uses 1 kHz.
    hf_loss         frequency-dependent tract loss, 0 to about 0.5. None
                    uses constants.LOSS_LP (0.3). The paper scripts use 0.
    wall_loss       extra per-section wall loss (one-pole absorption per
                    section), 0 = none to about 0.9. Unlike hf_loss it is not
                    compensated in the tract geometry, so it darkens the
                    voice's response. None uses 0.
    register        0 = modal (chest) voice, 1 = falsetto; values between
                    mix the two fold configurations.
    taper           glottal taper in cm: the posterior end is this much wider
                    than the mean and the anterior end this much narrower,
                    so the folds close progressively. Softens the buzz.
    walls           yielding tract walls on or off.
    area            44-element supraglottal area function, or a (frames, 44)
                    array, or a function of time returning a 44 array.
    interaction     'both', 'sub', 'supra' or 'none'.
    mode            'self' for self-oscillating folds, 'forced' for the
                    paper's sinusoidal glottal area (level 1 only).
    forced_amp      peak area excursion in cm^2 for mode='forced'.
    pitch_lock      if True, fold tension is servoed every cycle so the
                    sounding pitch tracks f0 despite interaction. Turn it off
                    to hear the paper's raw F0 pulls and jumps.
    """
    f0: Track = 220.0
    q: Track = None
    lung_pressure: Track = 1.0
    adduction: Track = 0.02
    chink: Track = 0.0
    aspiration: Track = 1.0
    frication: Track = 1.0
    velum: Track = 0.0
    lateral: Track = 0.0          # a lateral's pocket area, cm^2 (stream side branch 1)
    lateral_pos: Track = None     # where it opens, cm from the glottis (None: 14)
    expansion: Track = 0.0
    taper: Track = 0.002
    register: Track = 0.0
    epilarynx: Track = None       # cm^2; None keeps the area track's own
    tract_scale: float = 1.0
    hf_loss: float = None
    wall_loss: float = None
    asp_cutoff: float = None
    pharynx: float = 1.0          # pharynx/mouth proportion (tract.warp)
    chain_eq: dict = None         # recording-chain EQ (stream.chain_filter)
    walls: bool = True
    area: Track = field(default_factory=lambda: tract.vowel("neutral"))
    interaction: str = "both"
    mode: str = "self"
    forced_amp: Track = 0.1
    pitch_lock: bool = False


def _track(v, t, default=0.0):
    if v is None:
        return np.full(len(t), default)
    if callable(v):
        return np.asarray(v(t), float) * np.ones(len(t))
    v = np.asarray(v, float)
    if v.ndim == 0:
        return np.full(len(t), float(v))
    if len(v) == len(t):
        return v
    return np.interp(t, np.linspace(t[0], t[-1], len(v)), v)


def _area_track(v, t):
    if callable(v):
        return np.stack([np.asarray(v(ti), float) for ti in t])
    v = np.asarray(v, float)
    if v.ndim == 1:
        return np.tile(v, (len(t), 1))
    if len(v) == len(t):
        return v
    src = np.linspace(t[0], t[-1], len(v))
    return np.stack([np.interp(t, src, v[:, i]) for i in range(N_SUPRA)], 1)


@dataclass
class Result:
    audio: np.ndarray          # radiated pressure, FS_OUT, peak-normalised
    ug: np.ndarray             # glottal flow, cm^3/s
    ag: np.ndarray             # minimum glottal area, cm^2
    ps: np.ndarray             # subglottal pressure at the glottis, dyn/cm^2
    pe: np.ndarray             # epilarynx input pressure, dyn/cm^2
    x1: np.ndarray             # lower-mass displacement, cm
    u_nose: np.ndarray         # flow out of the nostrils, cm^3/s
    p_velum: np.ndarray        # pharyngeal pressure at the velum, dyn/cm^2
    raw: np.ndarray            # un-normalised radiated signal
    aero_power: float          # mean PL * ug, W
    radiated_power: float      # mean acoustic power leaving the lips, W
    fs: int = FS_OUT

    @property
    def efficiency(self):
        return 100.0 * self.radiated_power / max(self.aero_power, 1e-12)


def render(duration, controls: Controls = None, seed=0, q_override=None):
    """Simulate `duration` seconds and return a Result at 44.1 kHz."""
    from .stream import Voice
    c = controls or Controls()
    n_frames = int(np.ceil(duration * FS_SIM / HOP))
    t = np.arange(n_frames) * HOP / FS_SIM
    ctrl = {k: _track(getattr(c, k), t) for k in
            ("lung_pressure", "adduction", "chink", "aspiration", "frication",
             "velum", "expansion", "taper", "forced_amp", "register", "lateral")}
    if c.lateral_pos is not None:
        ctrl["lateral_pos"] = _track(c.lateral_pos, t)
    ctrl["f0"] = _track(c.f0, t, 220.0)
    if c.epilarynx is not None:
        ctrl["epilarynx"] = _track(c.epilarynx, t)
    if c.q is not None:
        ctrl["q"] = _track(c.q, t)
    ctrl["area"] = _area_track(c.area, t)
    v = Voice(c.tract_scale, c.hf_loss, c.wall_loss, c.interaction, c.walls, c.mode,
              c.pitch_lock, seed, c.asp_cutoff, c.pharynx, c.chain_eq)
    o = v.process(ctrl, n_frames)
    audio = o["raw"] - np.mean(o["raw"])
    peak = np.max(np.abs(audio)) or 1.0
    W = 1e-7   # erg/s -> W
    e = v.energy
    return Result(audio / peak * 0.9, o["ug"], o["ag"], o["ps"], o["pe"],
                  o["x1"], o["u_nose"], o["p_velum"], audio,
                  e[0] / e[2] * W, e[1] / e[2] * W)


# --------------------------------------------------------------------------
# Pitch: map desired no-load F0 to the two-mass tension factor Q.
# --------------------------------------------------------------------------

def estimate_f0(sig, fs=FS_OUT, fmin=50, fmax=1500):
    """Autocorrelation pitch estimate of a steady segment."""
    s = sig - np.linspace(sig[0], sig[-1], len(sig))   # remove drift
    s = s - np.mean(s)
    if np.std(s) < 1e-9:
        return np.nan
    n = len(s)
    spec = np.fft.rfft(s, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    ac /= ac[0] * (n - np.arange(n)) / n           # unbiased
    lo, hi = int(fs / fmax), min(int(fs / fmin), n // 2)
    neg = np.where(ac[:hi] < 0)[0]                  # skip the zero-lag lobe
    if len(neg) == 0:
        return np.nan
    lo = max(lo, neg[0])
    if lo >= hi - 1:
        return np.nan
    seg = ac[lo:hi]
    best = np.max(seg)
    if best < 0.3:
        return np.nan
    # first local peak close to the best one avoids picking 2x or 3x the
    # period. The bar is high: when H1 ~ H2 (/i/, /u/, breath) the main lobe
    # is wide and flat, and a loose bar grabbed a ripple on its early flank,
    # reading 50-85 cents sharp (and now and then an octave high)
    peaks = np.where((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:])
                     & (seg[1:-1] >= 0.97 * best))[0] + 1
    lag = lo + (peaks[0] if len(peaks) else int(np.argmax(seg)))
    if 1 <= lag < n - 1:   # parabolic refinement
        a, b, cc = ac[lag - 1], ac[lag], ac[lag + 1]
        den = a - 2 * b + cc
        if den < 0:
            lag = lag + float(np.clip(0.5 * (a - cc) / den, -0.5, 0.5))
    return fs / lag


def calibrate(qs=None, verbose=True, register=0.0):
    """Measure the no-interaction F0 for a grid of Q values (Simulation 1),
    for modal voice (register 0) or falsetto (register 1).

    Uses the default lung pressure and adduction. Raising lung pressure or
    opening the glottis raises the real F0 somewhat, as in human voices.
    """
    qs = np.geomspace(0.2, 9.0, 48) if qs is None else qs
    f0s = []
    for q in qs:
        r = render(0.5, Controls(q=q, interaction="none", aspiration=0,
                                 frication=0, register=register))
        f = estimate_f0(r.ag[len(r.ag) // 2:])
        f0s.append(f)
        if verbose:
            print(f"  Q={q:5.2f}  F0={f:7.1f} Hz")
    qs, f0s = np.asarray(qs), np.asarray(f0s)
    ok = np.isfinite(f0s)
    path = CAL_FILE_FALSETTO if register else CAL_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, q=qs[ok], f0=f0s[ok])
    return qs[ok], f0s[ok]


_cal = {}


def _q_for(f0, register):
    if register not in _cal:
        path = CAL_FILE_FALSETTO if register else CAL_FILE
        if not os.path.exists(path):
            calibrate(verbose=False, register=register)
        d = np.load(path)
        order = np.argsort(d["f0"])
        _cal[register] = (np.log(d["f0"][order]), np.log(d["q"][order]))
    f, q = _cal[register]
    return np.interp(np.log(f0), f, q)


def f0_to_q(f0, register=0.0):
    """Fold tension factor for a no-load F0. Between registers the log
    tension is interpolated."""
    r = np.clip(np.asarray(register, float), 0.0, 1.0)
    if not np.any(r > 0):
        return np.exp(_q_for(f0, 0))
    return np.exp((1 - r) * _q_for(f0, 0) + r * _q_for(f0, 1))
