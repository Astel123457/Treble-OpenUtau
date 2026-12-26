"""Frame-by-frame fit of a voice profile to labelled singing.

The singer's own recordings with hand labels (labels.py: NAME.wav +
NAME.lab) are copy-synthesized with the labels' phones and timing and the
recording's pitch and loudness (phrasecopy.from_labels), and the profile's
per-phone parameters are changed until the synthesis' spectrum matches the
recording's, frame by frame, inside each labelled phone:

* measure: log mel spectrum (48 bands, 100 Hz - 11 kHz) in 10 ms frames,
  each frame's mean removed (spectral shape, not loudness); the distance is
  the RMS dB difference over bands, averaged over the phone's frames (a
  vowel's middle 60 %, a consonant's whole span), masked spans (trash, vf)
  never counted
* vowels: the chart position (front, open, round) moves by the same amount
  in the base profile and every pitch layer
* consonants: the main constriction's place (shift) and area, turbulence
  (noise), a nasal's velum opening; whatever the phone's kind uses
  (phonemes.adjust)

Each phone symbol is fitted on its own (occurrences rendered as short
snippets with their context), vowels first and consonants with the fitted
vowels, a few symbols at a time in a bounded pool. A small prior keeps every
parameter near where it started. Fit on one song and evaluate on another:
an improvement only on the song it was fitted to is not one.

    python -m nlsf.framefit fit PROFILE NEWNAME TRAIN.wav [...] [--test TEST.wav ...]
    python -m nlsf.framefit eval PROFILE WAV [...]
"""
import copy
import dataclasses
import json
import os
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf

HOP, WIN = 0.010, 0.025
N_MEL, F_LO, F_HI = 48, 100.0, 11000.0
PAD = 0.35                 # s of context rendered around an occurrence
PER = 16                   # occurrences per symbol while fitting
PRIOR = 0.05               # dB per (step/scale)^2: 1 cm of shift costs 0.2 dB
MAXFEV = 30

# parameter: (scale for the prior and first step, low, high); log-factors in ln
VOWEL_P = {"front": (0.15, -0.5, 0.5), "open": (0.15, -0.5, 0.5), "round": (0.2, -0.6, 0.6)}
CONS_P = {"shift": (0.5, -1.5, 1.5), "area": (0.7, -1.6, 1.6), "noise": (0.7, -1.6, 1.6),
          "velum": (0.5, -1.2, 1.2)}
KIND_P = {"approx": ("shift", "area"), "nasal": ("shift", "velum"),
          "fricative": ("shift", "area", "noise"), "stop": ("shift", "noise"),
          "h": ("noise",), "tap": ("shift", "area")}


# --------------------------------------------------------------------------
# measuring

_FB = {}


def _filterbank(fs, nfft):
    key = (fs, nfft)
    if key not in _FB:
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        imel = lambda m: 700 * (10 ** (m / 2595) - 1)
        edges = imel(np.linspace(mel(F_LO), mel(min(F_HI, fs / 2 - 100)), N_MEL + 2))
        f = np.fft.rfftfreq(nfft, 1 / fs)
        fb = np.zeros((N_MEL, len(f)))
        for i in range(N_MEL):
            lo, c, hi = edges[i:i + 3]
            fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
        _FB[key] = fb / (fb.sum(1, keepdims=True) + 1e-12)
    return _FB[key]


def melspec(x, fs):
    """(frame centre times s, log mel dB [frames, bands])."""
    hop, win = int(HOP * fs), int(WIN * fs)
    nfft = 1 << int(np.ceil(np.log2(win)))
    n = max(1 + (len(x) - win) // hop, 0)
    if n == 0:
        return np.zeros(0), np.zeros((0, N_MEL))
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(win), nfft)) ** 2
    M = 10 * np.log10(S @ _filterbank(fs, nfft).T + 1e-10)
    return (np.arange(n) * hop + win / 2) / fs, M


def frames_of(t, a, b, vowel, masked):
    d = b - a
    lo, hi = (a + 0.2 * d, b - 0.2 * d) if vowel else (a, b)
    k = (t >= lo) & (t <= hi)
    for ma, mb in masked:
        k &= ~((t >= ma - WIN / 2) & (t <= mb + WIN / 2))
    return k


BAND_LO = 300.0            # Hz: below this the songs (higher pitch) and the bank differ


def _bands():
    fb = _filterbank(44100, 2048)
    return (fb * np.fft.rfftfreq(2048, 1 / 44100)).sum(1)


def distance(Ms, Mr):
    """Mean over frames of the RMS dB difference in spectral shape (bands
    above BAND_LO)."""
    n = min(len(Ms), len(Mr))
    d = (Ms[:n] - Mr[:n])[:, _bands() >= BAND_LO]
    d = d - d.mean(1, keepdims=True)
    return float(np.mean(np.sqrt(np.mean(d ** 2, 1))))


# --------------------------------------------------------------------------
# occurrences

@dataclasses.dataclass
class Snip:
    sym: str
    a: float                 # the phone, s from the snippet start
    b: float
    clean: list
    tf: np.ndarray
    f0: np.ndarray
    dyn: np.ndarray
    rec: np.ndarray          # recorded log mel over the phone's frames
    keep: np.ndarray         # which frames (bool over the snippet's frames)
    src: str


def occurrences(wav, per=None, log=print):
    """{sym: [Snip]} for one labelled recording."""
    from . import labels, phrasecopy as pc
    from .phonemes import phone
    rows = labels.read_lab(os.path.splitext(wav)[0] + ".lab")
    clean, masked = labels.to_clean(rows)
    x, fs = sf.read(wav, dtype="float32", always_2d=True)
    x = x.mean(1)
    dur = len(x) / fs
    occ = defaultdict(list)
    for s, a, b in clean:
        if s in ("_", "?") or b - a < 0.04 or any(a < mb and b > ma for ma, mb in masked):
            continue
        occ[s].append((a, b))
    out = {}
    for s, lst in sorted(occ.items()):
        if per and len(lst) > per:
            lst = [lst[i] for i in np.linspace(0, len(lst) - 1, per).round().astype(int)]
        vowel = phone(s).kind == "vowel"
        snips = []
        for a, b in lst:
            w0, w1 = max(0.0, a - PAD), min(dur, b + PAD)
            seg = x[int(w0 * fs):int(w1 * fs)]
            cl, tf, f0, dyn, _ = pc.from_labels(seg, fs, rows, w0)
            t, M = melspec(seg.astype(np.float64), fs)
            keep = frames_of(t, a - w0, b - w0, vowel, [(ma - w0, mb - w0) for ma, mb in masked])
            if keep.sum() < 2:
                continue
            snips.append(Snip(s, a - w0, b - w0, cl, tf, f0, dyn, M[keep], keep,
                              f"{os.path.basename(wav)} {a:.2f}s"))
        if snips:
            out[s] = snips
    log(f"  {os.path.basename(wav)}: " + ", ".join(f"{s} {len(v)}" for s, v in out.items()))
    return out


def merge(*occs):
    out = defaultdict(list)
    for o in occs:
        for s, v in o.items():
            out[s] += v
    return dict(out)


# --------------------------------------------------------------------------
# rendering and scoring

def snip_distance(prof, sn):
    from . import phrasecopy as pc
    from .constants import FS_OUT
    y = pc.render(prof, sn.clean, sn.tf, sn.f0, sn.dyn)
    _, M = melspec(np.asarray(y, np.float64), FS_OUT)
    keep = sn.keep[:len(M)]
    return distance(M[:len(keep)][keep], sn.rec)


def score(prof, snips):
    d = []
    for s in snips:
        try:
            d.append(snip_distance(prof, s))
        except Exception as e:                   # name the snip (file, time) that broke
            raise RuntimeError(f"rendering {s.sym} at {s.src}: {type(e).__name__}: {e}") from e
    return np.array(d)


def _robust(d):
    d = np.sort(d)
    return float(d[:max(1, int(np.ceil(0.8 * len(d))))].mean())   # worst 20 % dropped


# --------------------------------------------------------------------------
# parameters

def kind_of(sym):
    from .phonemes import phone
    return phone(sym).kind


def names_of(sym):
    k = kind_of(sym)
    return tuple(VOWEL_P) if k == "vowel" else KIND_P.get(k, ())


def start_of(prof, sym):
    """Current values of the fitted parameters (vowel deltas start at 0;
    consonant factors as ln, from the profile's existing fit)."""
    if kind_of(sym) == "vowel":
        return np.zeros(3)
    adj = prof.consonants.get(sym, {})
    v = []
    for n in names_of(sym):
        if n == "shift":
            v.append(float(adj.get("shift", 0.0)))
        else:
            v.append(float(np.log(adj.get(n, 1.0))))
    return np.array(v)


def with_values(prof, sym, v):
    """A copy of prof with sym's parameters set to v."""
    if kind_of(sym) == "vowel":
        def moved(q):
            if not (isinstance(q, dict) and "front" in q):
                return q
            q = dict(q)
            for k, d in zip(VOWEL_P, v):
                q[k] = float(np.clip(q[k] + d, 0.0, 1.0))
            return q
        vowels = dict(prof.vowels)
        if sym in vowels:
            vowels[sym] = moved(vowels[sym])
        layers = []
        for L in prof.layers or []:
            L = dict(L)
            if sym in (L.get("vowels") or {}):
                L["vowels"] = dict(L["vowels"])
                L["vowels"][sym] = moved(L["vowels"][sym])
            layers.append(L)
        return dataclasses.replace(prof, vowels=vowels, layers=layers)
    cons = dict(prof.consonants)
    adj = dict(cons.get(sym, {}))
    for n, x in zip(names_of(sym), v):
        adj[n] = round(float(x), 4) if n == "shift" else round(float(np.exp(x)), 4)
    adj.setdefault("shift", 0.0)
    adj.setdefault("noise", 1.0)
    cons[sym] = adj
    return dataclasses.replace(prof, consonants=cons)


def fit_symbol(prof, sym, snips, maxfev=MAXFEV):
    """(values, cost before, cost after)."""
    from scipy.optimize import minimize
    names = names_of(sym)
    table = VOWEL_P if kind_of(sym) == "vowel" else CONS_P
    v0 = start_of(prof, sym)
    if not names:
        c = _robust(score(prof, snips))
        return v0, c, c
    scale = np.array([table[n][0] for n in names])
    lo = np.array([table[n][1] for n in names])
    hi = np.array([table[n][2] for n in names])
    memo = {}

    def f(z):
        v = np.clip(v0 + z * scale, lo, hi)
        key = tuple(np.round(v, 3))
        if key not in memo:
            d = _robust(score(with_values(prof, sym, v), snips))
            memo[key] = (d + PRIOR * float(np.sum(((v - v0) / scale) ** 2)), d, v)
        return memo[key][0]

    f(np.zeros(len(names)))
    c0 = next(iter(memo.values()))[1]                 # unchanged
    simplex = [np.zeros(len(names))] + [np.eye(len(names))[i] * 0.8 for i in range(len(names))]
    minimize(f, np.zeros(len(names)), method="Nelder-Mead",
             options=dict(initial_simplex=simplex, maxfev=maxfev, xatol=0.05, fatol=0.02))
    _, d, v = min(memo.values(), key=lambda m: m[0])
    return v, c0, d


def _job(args):
    prof, sym, snips = args
    v, c0, c1 = fit_symbol(prof, sym, snips)
    return sym, v, c0, c1


def fit_round(prof, occ, syms, log=print):
    from .parallel import pool
    jobs = [(prof, s, occ[s]) for s in syms if s in occ and names_of(s)]
    new = prof
    with pool(len(jobs)) as p:
        for sym, v, c0, c1 in p.imap_unordered(_job, jobs):
            names = names_of(sym)
            log(f"  {sym:4s} n={len(occ[sym]):2d}  {c0:5.2f} -> {c1:5.2f} dB   "
                + " ".join(f"{n} {x:+.2f}" for n, x in zip(names, v)))
            if c1 < c0:
                new = with_values(new, sym, v)
    return new


def evaluate(prof, occ, log=print, label=""):
    """{sym: (n, median dB)} over every occurrence; logged per symbol."""
    from .parallel import pool
    syms = sorted(occ)
    out = {}
    with pool(len(syms)) as p:
        res = p.map(_eval_job, [(prof, occ[s]) for s in syms])
    for s, d in zip(syms, res):
        out[s] = (len(d), float(np.median(d)), float(np.percentile(d, 80)))
    return out


def _eval_job(args):
    prof, snips = args
    return score(prof, snips)


# --------------------------------------------------------------------------
# global source fit: the spectral bias every voiced phone shares

GLOBAL_P = {"taper": (0.5, -1.4, 1.4), "lung": (0.3, -0.7, 0.5),
            "aspiration": (0.7, -2.5, 1.0), "epilarynx": (0.3, -0.7, 0.5),   # ln factors
            "hf_loss": (0.2, 0.0, 0.8)}      # absolute (per-section loss; 1.2 diverges)
ABSOLUTE = {"hf_loss"}
VOICED = ("vowel", "nasal", "approx")


def with_global(prof, v):
    p = copy.deepcopy(prof)
    for (k, _), x in zip(GLOBAL_P.items(), v):
        if k in ABSOLUTE:
            p.source[k] = float(x)
            continue
        m = float(np.exp(x))
        if k in p.source:
            p.source[k] = p.source[k] * m
        if k != "epilarynx":
            for L in p.layers or []:
                if k in L.get("source", {}):
                    L["source"][k] = L["source"][k] * m
    return p


def bias(prof, snips):
    """(mean spectral-shape difference per band, RMS of it) over the snips."""
    from .parallel import pool
    with pool() as p:
        D = p.map(_diff_job, [(prof, sn) for sn in snips])
    D = np.concatenate([d for d in D if len(d)])
    m = D.mean(0)
    return m, float(np.sqrt(np.mean(m ** 2)))


def _diff_job(args):
    from . import phrasecopy as pc
    from .constants import FS_OUT
    prof, sn = args
    y = pc.render(prof, sn.clean, sn.tf, sn.f0, sn.dyn)
    _, M = melspec(np.asarray(y, np.float64), FS_OUT)
    keep = sn.keep[:len(M)]
    d = (M[:len(keep)][keep] - sn.rec[:keep.sum()])[:, _bands() >= BAND_LO]
    return d - d.mean(1, keepdims=True)


def fit_global(prof, occ, per=5, maxfev=55, log=print):
    """Fit the source's taper, lung pressure, aspiration and epilarynx to
    every voiced phone at once (mean distance over a sample of them)."""
    from scipy.optimize import minimize
    from .parallel import pool
    snips = []
    for s, v in sorted(occ.items()):
        if kind_of(s) in VOICED:
            snips += v[:per]
    names = list(GLOBAL_P)
    scale = np.array([GLOBAL_P[n][0] for n in names])
    lo = np.array([GLOBAL_P[n][1] for n in names])
    hi = np.array([GLOBAL_P[n][2] for n in names])
    v0 = np.array([float(prof.source.get(n, 0.0)) if n in ABSOLUTE else 0.0 for n in names])
    memo = {}

    with pool() as P:
        def f(z):
            v = np.clip(v0 + z * scale, lo, hi)
            key = tuple(np.round(v, 3))
            if key not in memo:
                d = np.array(P.map(_eval_one, [(with_global(prof, v), sn) for sn in snips]))
                d = float(np.mean(d[np.isfinite(d)])) if np.isfinite(d).mean() > 0.95 else 1e3
                memo[key] = (d + PRIOR * float(np.sum(((v - v0) / scale) ** 2)), d, v)
                log(f"    {d:5.2f} dB  " + _fmt(names, v))
            return memo[key][0]
        f(np.zeros(len(names)))
        c0 = next(iter(memo.values()))[1]
        simplex = [np.zeros(len(names))] + [np.eye(len(names))[i] for i in range(len(names))]
        minimize(f, np.zeros(len(names)), method="Nelder-Mead",
                 options=dict(initial_simplex=simplex, maxfev=maxfev, xatol=0.03, fatol=0.02))
    _, d, v = min(memo.values(), key=lambda m: m[0])
    log(f"  global: {c0:.2f} -> {d:.2f} dB  " + _fmt(names, v))
    return with_global(prof, v), v


def _fmt(names, v):
    return " ".join(f"{n} {x:.2f}" if n in ABSOLUTE else f"{n} x{np.exp(x):.2f}" for n, x in zip(names, v))


def _eval_one(args):
    prof, sn = args
    return snip_distance(prof, sn)


def compare(before, after, title, log=print):
    log(f"\n{title}: spectral distance per phone (median / 80th pct, dB), before -> after")
    tb = ta = n = 0
    for s in sorted(before, key=lambda k: -before[k][0]):
        nb, mb, pb = before[s]
        _, ma, pa = after[s]
        tb += nb * mb
        ta += nb * ma
        n += nb
        flag = "  better" if ma < mb - 0.2 else ("  WORSE" if ma > mb + 0.2 else "")
        log(f"  {s:4s} n={nb:3d}  {mb:5.2f} / {pb:5.2f}  ->  {ma:5.2f} / {pa:5.2f}{flag}")
    if n:
        log(f"  weighted mean {tb / n:.2f} -> {ta / n:.2f} dB")


# --------------------------------------------------------------------------

def main(argv):
    from . import voiceprint as VP
    cmd = argv[0]
    if cmd == "eval":
        prof = VP.load(argv[1])
        occ = merge(*[occurrences(w) for w in argv[2:]])
        r = evaluate(prof, occ)
        compare(r, r, argv[1])
        return
    if cmd != "fit":
        raise SystemExit(__doc__)
    test = []
    if "--test" in argv:
        i = argv.index("--test")
        test, argv = argv[i + 1:], argv[:i]
    prof, new_name, train = VP.load(argv[1]), argv[2], argv[3:]
    path = os.path.join(VP.VOICES, f"{new_name}.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwriting")
    print("occurrences (fitting):")
    occ_fit = merge(*[occurrences(w, PER) for w in train])
    print("occurrences (all, for evaluation):")
    occ_train = merge(*[occurrences(w) for w in train])
    occ_test = merge(*[occurrences(w) for w in test]) if test else {}
    before_tr = evaluate(prof, occ_train)
    before_te = evaluate(prof, occ_test) if test else None
    print("\nfitting the source (all voiced phones):")
    prof, _ = fit_global(prof, occ_fit)
    vowels = [s for s in occ_fit if kind_of(s) == "vowel"]
    cons = [s for s in occ_fit if kind_of(s) != "vowel"]
    print("\nfitting vowels:")
    fitted = fit_round(prof, occ_fit, vowels)
    print("\nfitting consonants (with the fitted vowels):")
    fitted = fit_round(fitted, occ_fit, cons)
    after_tr = evaluate(fitted, occ_train)
    compare(before_tr, after_tr, "fitted songs")
    if test:
        after_te = evaluate(fitted, occ_test)
        compare(before_te, after_te, "held-out songs")
    fitted = dataclasses.replace(fitted, name=new_name)
    fitted.save()
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
