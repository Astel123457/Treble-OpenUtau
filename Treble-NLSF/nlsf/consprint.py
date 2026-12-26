"""Consonant voiceprint: fit the model's obstruents to a voicebank.

For each fricative, stop and /h/ that the bank records in a consonant +
vowel syllable (か, さ, ひ, "k aa", ...), measure in the recordings:

* fricatives and /h/: the noise spectrum's centroid (1-11 kHz) and its
  level relative to the following vowel
* stops: the burst's centroid and level, and the voice onset time (VOT)
  of voiceless stops

then render the same syllable with the voice profile and change three
phone parameters until the synthesized syllable, measured the same way,
matches the median recording:

* shift: moves the main constriction (cm on the reference tract). The
  cavity in front of it sets where the noise peaks, so this fits the
  centroid.
* noise: turbulence gain factor, which fits the level.
* vot: voiceless stops' voicing delay after the release.

The results go into the profile's "consonants" ({symbol: {shift, noise,
vot}}), which phonemes.phone() applies to the base phone and every
diacritic form of it.
"""
import glob
import os

import numpy as np
import soundfile as sf

KINDS = ("fricative", "stop", "h")
PER_CONSONANT = 12
MIN_SAMPLES = 3
# Fits stay near the generic consonant: matching a centroid or level by
# deleting a burst (noise x0.05) or by an extreme VOT makes the numbers agree
# while the consonant stops sounding like itself
SHIFTS = np.arange(-1.0, 1.01, 0.25)    # cm
NOISE_RANGE = (0.25, 4.0)
VOT_RANGE = (0.4, 2.0)                  # x the generic VOT
PRIOR = 1.0                             # cost of a 4x noise change, 1 cm or a doubled VOT
CONTEXT = 0.30                          # s of audio kept before the vowel onset


# --------------------------------------------------------------------------
# collecting

def cv_from_alias(alias, table=None):
    """(consonant, vowel) X-SAMPA for a CV-type oto alias, or None.
    Japanese kana (CV, VCV 'a か', '- か') and ARPAbet ('k aa', '- s ah').
    `table` (a voice's user phoneme table) is tried first: a single-token
    alias whose entry maps to two phones IS the CV; in a two-token alias each
    token's entry (one phone) replaces the ARPA lookup for that token, so a
    table only needs the tokens the defaults get wrong."""
    import re
    from .phonemes import phone, parse
    from .enunu import ARPA
    if table:
        from .voiceprint import table_x
        toks = [t for t in alias.split() if t and t != "-"
                and not re.fullmatch(r"[A-G]#?\d|\d+", t)]
        if len(toks) == 1:
            x = table_x(table, toks[0])
            if x is not None:
                try:
                    ph = [s for s, _ in parse(x, defaults=False)]
                except ValueError:
                    ph = []
                if len(ph) == 2:
                    return ph[0], ph[1]
                if len(ph) == 1:
                    return None             # a table vowel: not a CV
    if re.search(r"[ぁ-ゖァ-ヺ]", alias):
        from .ust import lyric_to_phones
        alias = re.sub(r"_.*$", "", alias).strip()     # sub-bank suffix "_カ"
        if not alias:
            return None
        m = re.search(r"(.)[ぁぃぅぇぉァィゥェォ]", alias)
        if m and m.group(1) not in "ふつてでとどうゔフツテデトドウヴ":
            return None              # きぇ etc.: palatal, not a plain CV
        kind, ph = lyric_to_phones(alias)
        if kind != "sing" or len(ph) != 2:
            return None
        c, v = ph
    else:
        toks = [t for t in alias.split() if t and t != "-"]
        toks = [t for t in toks if not re.fullmatch(r"[A-G]#?\d|\d+", t)]
        if len(toks) != 2:
            return None

        def _tok(t):
            if table:
                x = table_x(table, t)
                if x is not None:
                    try:
                        ph = [s for s, _ in parse(x, defaults=False)]
                    except ValueError:
                        ph = []
                    if len(ph) == 1:
                        return [ph[0]]
                    return [None]      # a table entry must map to one phone here
            return ARPA.get(t.lower(), [None])

        c, v = _tok(toks[0]), _tok(toks[1])
        if len(c) != 1 or len(v) != 1 or None in (c[0], v[0]):
            return None
        c, v = c[0], v[0]
    try:
        pc, pv = phone(c), phone(v)
    except ValueError:
        return None
    if pc.kind not in KINDS or pv.kind != "vowel":
        return None
    return c, v


def collect(bank, folder=None, per=PER_CONSONANT, table=None):
    """{consonant: [(signal, fs, onset_s, vowel, source), ...]}. Only the
    stretch around the consonant is read (CONTEXT before the vowel onset,
    0.25 s after). `table` is the voice's user phoneme table."""
    from .voiceprint import _read_oto
    out, seen = {}, {}
    otos = sorted(glob.glob(os.path.join(bank, "**", "oto.ini"), recursive=True),
                  key=lambda o: (o.count(os.sep), o))     # main folder first
    if folder:
        otos = [o for o in otos if folder in o]
    info = {}
    for oto in otos:
        root = os.path.dirname(oto)
        for line in _read_oto(oto).splitlines():
            if "=" not in line:
                continue
            wav, rest = line.split("=", 1)
            parts = rest.split(",")
            if len(parts) < 6 or not wav:
                continue
            cv = cv_from_alias(parts[0], table)
            if cv is None:
                continue
            c, v = cv
            lst = out.setdefault(c, [])
            fn = os.path.join(root, wav)
            try:
                off, pre = float(parts[1] or 0), float(parts[4] or 0)
            except ValueError:
                continue
            key = (fn, round(off + pre))
            if len(lst) >= per or key in seen:
                continue
            if fn not in info:
                if not os.path.exists(fn):
                    continue
                i = sf.info(fn)
                info[fn] = (i.samplerate, i.frames)
            fs, frames = info[fn]
            onset = (off + pre) / 1000
            a, b = max(onset - CONTEXT, 0.0), min(onset + 0.25, frames / fs)
            if b - onset < 0.15:
                continue
            seg, _ = sf.read(fn, start=int(a * fs), stop=int(b * fs),
                             always_2d=True, dtype="float32")
            seg = seg.mean(1).astype(np.float64)
            if np.sqrt(np.mean(seg ** 2)) < 1e-3:
                continue
            seen[key] = True
            lst.append((seg, fs, onset - a, v, f"{os.path.relpath(fn, bank)} [{parts[0]}]"))
    return {c: s for c, s in out.items() if len(s) >= MIN_SAMPLES}


# --------------------------------------------------------------------------
# measuring (recordings and synthesis alike)

HOP, WIN = 0.0025, 0.010


def _frames(x, fs):
    from scipy.signal import butter, sosfilt
    hop, win = int(HOP * fs), int(WIN * fs)
    hi = sosfilt(butter(4, 2000, "highpass", fs=fs, output="sos"), x)
    lo = sosfilt(butter(4, 900, "lowpass", fs=fs, output="sos"), x)
    n = max((len(x) - win) // hop, 1)
    e = np.empty(n)
    eh = np.empty(n)
    voi = np.empty(n)
    lag_lo, lag_hi = int(fs / 500), int(fs / 70)
    w2 = int(0.025 * fs)
    for i in range(n):
        a = i * hop
        e[i] = np.mean(x[a:a + win] ** 2) + 1e-14
        eh[i] = np.mean(hi[a:a + win] ** 2) + 1e-14
        s = lo[a:a + w2]
        if len(s) < lag_hi + 10:
            voi[i] = 0.0
            continue
        s = s - s.mean()
        den = np.dot(s, s) + 1e-14
        r = [np.dot(s[:-l], s[l:]) / den for l in range(lag_lo, lag_hi, 2)]
        voi[i] = max(r) if r else 0.0
    return e, eh, voi


def _centroid(seg, fs, lo=1000.0, hi=11000.0):
    if len(seg) < 64:
        return np.nan
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / fs)
    m = (f >= lo) & (f <= min(hi, fs / 2 - 500))
    return float(np.sum(f[m] * S[m]) / (np.sum(S[m]) + 1e-20))


def analyse(x, fs, onset_guess, kind):
    """Features of one consonant + vowel stretch: centroid (Hz), level (dB
    re the vowel), vot (s, stops). None when it cannot be measured."""
    e, eh, voi = _frames(x, fs)
    t = np.arange(len(e)) * HOP + WIN / 2
    g = int(onset_guess / HOP)
    ref = e[(t > onset_guess + 0.06) & (t < onset_guess + 0.16)]
    if len(ref) < 5:
        return None
    vref = np.median(ref)
    onset = onset_guess
    for i in range(max(g - int(0.06 / HOP), 0), min(g + int(0.08 / HOP), len(e) - 16)):
        if np.all(voi[i:i + 16] > 0.6) and np.all(e[i:i + 16] > 0.2 * vref):
            onset = t[i]
            break
    v = (t > onset + 0.03) & (t < onset + 0.13)
    if v.sum() < 5:
        return None
    lv = 10 * np.log10(np.mean(e[v]))
    hop = int(HOP * fs)
    if kind == "stop":
        r = np.where((t > onset - 0.15) & (t < onset - 0.003))[0]
        if len(r) < 8:
            return None
        lh = 10 * np.log10(eh[r])
        d = lh[2:] - lh[:-2]                 # rise over 5 ms
        strong = np.where(d > 12)[0]
        k = r[(strong[-1] if len(strong) else int(np.argmax(d))) + 2]
        tb = t[k]
        a = int((tb - WIN / 2) * fs)
        seg = x[max(a, 0):a + int(0.015 * fs)]
        # stops: above 2 kHz, where a voiced stop's burst is not masked by
        # the voicing in its closure; level re the vowel's high band
        k0, k1 = int((tb - WIN / 2) / HOP), int((tb + 0.015) / HOP)
        lvl = 10 * np.log10(np.mean(eh[max(k0, 0):max(k1, k0 + 1)])) \
            - 10 * np.log10(np.mean(eh[v]))
        return dict(centroid=_centroid(seg, fs, lo=2000.0), level=float(lvl),
                    vot=float(onset - tb))
    r = np.where((t > onset - (0.08 if kind == "h" else 0.2)) & (t < onset - 0.01))[0]
    if len(r) < 6:
        return None
    if kind == "h":
        sel = r
    else:
        peak = np.max(eh[r])
        sel = r[eh[r] > peak * 10 ** -1.5]
        if len(sel) < 4:
            return None
        n = len(sel)                         # central part, at most 80 ms
        mid = sel[n // 5: n - n // 5] if n >= 10 else sel
        sel = mid[:int(0.08 / HOP)]
    a, b = int(t[sel[0]] * fs), int(t[sel[-1]] * fs) + int(WIN * fs)
    seg = x[a:b]
    lvl = 10 * np.log10(np.mean(seg ** 2) + 1e-14) - lv
    return dict(centroid=_centroid(seg, fs), level=float(lvl), vot=None)


def target(samples, kind):
    feats = [analyse(x, fs, on, kind) for x, fs, on, _, _ in samples]
    feats = [f for f in feats if f and np.isfinite(f["centroid"])]
    if len(feats) < MIN_SAMPLES:
        return None, 0
    out = dict(centroid=float(np.median([f["centroid"] for f in feats])),
               level=float(np.median([f["level"] for f in feats])))
    vots = [f["vot"] for f in feats if f["vot"] is not None]
    out["vot"] = float(np.median(vots)) if vots else None
    return out, len(feats)


# --------------------------------------------------------------------------
# synthesis and fitting

def render_cv(prof, sym, vowel, adj, f0=None):
    """Render '_ C V _' with the profile and a trial adjustment for C.
    Returns (audio, fs, vowel onset s)."""
    from .constants import FS_OUT
    from .phonemes import phone
    from .score import segment_controls
    from .stream import FRAME_RATE, Voice
    cons = dict(prof.consonants)
    cons[sym] = adj
    p = _with_consonants(prof, cons)
    lead, dc, dv = 0.3, phone(sym).duration, 0.35
    clean = [["_", 0.0, lead], [sym, lead, lead + dc], [vowel, lead + dc, lead + dc + dv],
             ["_", lead + dc + dv, lead + dc + dv + 0.15]]
    nf = int(np.ceil(clean[-1][2] * FRAME_RATE))
    tf = np.arange(nf) / FRAME_RATE
    f = np.full(nf, float(f0 or prof.f0))
    ctrl, voice, _ = segment_controls(clean, tf, f, dict(profile=p, tune="off"))
    v = Voice(seed=1, **voice)
    out = v.process(ctrl, nf)["audio"]
    return out, FS_OUT, lead + dc


def _with_consonants(prof, cons):
    import dataclasses
    return dataclasses.replace(prof, consonants=cons)


def synth_features(prof, sym, vowels, adj, kind):
    """Features of the synthesized consonant: the median over the vowel
    contexts the recordings have (vowels: [(vowel, count)] or one vowel),
    weighted by how often each occurs, like the recorded target."""
    if isinstance(vowels, str):
        vowels = [(vowels, 1)]
    feats, w = [], []
    for v, n in vowels:
        x, fs, on = render_cv(prof, sym, v, adj)
        f = analyse(x, fs, on, kind)
        if f is not None and np.isfinite(f["centroid"]):
            feats.append(f)
            w.append(n)
    if not feats:
        return None
    rep = np.repeat(np.arange(len(feats)), w)
    out = dict(centroid=float(np.median([feats[i]["centroid"] for i in rep])),
               level=float(np.median([feats[i]["level"] for i in rep])), vot=None)
    if all(f["vot"] is not None for f in feats):
        out["vot"] = float(np.median([feats[i]["vot"] for i in rep]))
    return out


SCALES = dict(centroid=0.1, level=2.0, vot=0.005)   # octaves, dB, s


def cost(f, tgt, use_vot):
    if f is None or not np.isfinite(f["centroid"]):
        return 1e6
    c = (np.log2(f["centroid"] / tgt["centroid"]) / SCALES["centroid"]) ** 2
    c += ((f["level"] - tgt["level"]) / SCALES["level"]) ** 2
    if use_vot and f.get("vot") is not None:
        c += ((f["vot"] - tgt["vot"]) / SCALES["vot"]) ** 2
    return float(c)


def fit_one(prof, sym, vowels, tgt, kind):
    """Coarse grid over the place shift (with the level matched at each),
    then a joint Nelder-Mead search over shift, log noise and VOT. /h/ has
    no constriction, so only its noise is fitted."""
    from scipy.optimize import minimize
    from .phonemes import _phone, VOT
    base = _phone(sym)
    use_vot = kind == "stop" and not base.voiced and tgt.get("vot") is not None
    use_shift = kind != "h"
    vot0 = base.vot if base.vot is not None else VOT

    def unpack(p):
        adj = dict(shift=float(np.clip(p[0], SHIFTS[0], SHIFTS[-1])) if use_shift else 0.0,
                   noise=float(np.clip(np.exp(p[1]), *NOISE_RANGE)))
        if use_vot:
            adj["vot"] = float(np.clip(p[2], max(0.008, VOT_RANGE[0] * vot0), VOT_RANGE[1] * vot0))
        return adj

    def prior(adj):
        c = (np.log(adj["noise"]) / np.log(4.0)) ** 2 + adj["shift"] ** 2
        if use_vot:
            c += np.log2(adj["vot"] / vot0) ** 2
        return PRIOR * float(c)

    memo = {}

    def evaluate(p):
        adj = unpack(p)
        key = tuple(round(v, 4) for v in adj.values())
        if key not in memo:
            f = synth_features(prof, sym, vowels, adj, kind)
            memo[key] = (cost(f, tgt, use_vot) + prior(adj), f, adj)
        return memo[key]

    start = []
    for sh in (SHIFTS[::2] if use_shift else [0.0]):
        p = [sh, 0.0, vot0]
        _, f, _ = evaluate(p)
        if f is not None:                     # match the level once
            p[1] = float(np.clip((tgt["level"] - f["level"]) / 20 * np.log(10),
                                 np.log(NOISE_RANGE[0]), np.log(NOISE_RANGE[1])))
        start.append((evaluate(p)[0], p))
    p0 = min(start, key=lambda x: x[0])[1]
    dims = 1 + int(use_shift) + int(use_vot)
    if use_shift:
        x0, steps = [p0[0], p0[1]] + ([p0[2]] if use_vot else []), [0.3, 0.4, 0.015]
        f = lambda q: evaluate([q[0], q[1], q[2] if use_vot else vot0])[0]
    else:
        x0, steps = [p0[1]] + ([p0[2]] if use_vot else []), [0.4, 0.015]
        f = lambda q: evaluate([0.0, q[0], q[1] if use_vot else vot0])[0]
    simplex = [list(x0)]
    for i in range(dims):
        y = list(x0)
        y[i] += steps[i]
        simplex.append(y)
    minimize(f, x0, method="Nelder-Mead",
             options=dict(initial_simplex=simplex, maxfev=40, xatol=0.02, fatol=0.05))
    c, feat, adj = min(memo.values(), key=lambda m: m[0])
    adj = {k: round(v, 4 if k == "vot" else 3) for k, v in adj.items()}
    return adj, feat


def _fit_job(args):
    prof, sym, vowels, tgt, kind = args
    adj, f = fit_one(prof, sym, vowels, tgt, kind)
    base = synth_features(prof, sym, vowels, dict(shift=0.0, noise=1.0), kind)
    return sym, adj, f, base


def fit(prof, samples, log=print, n_jobs=None):
    """Fit every collected consonant. Returns {sym: entry} where entry holds
    the adjustment plus the recorded target and synthesized features."""
    from .phonemes import phone
    from .parallel import pool
    jobs, targets = [], {}
    for sym, smp in sorted(samples.items()):
        kind = phone(sym).kind
        tgt, n = target(smp, kind)
        if tgt is None:
            log(f"  {sym:4s} too few measurable samples, skipped")
            continue
        counts = {}
        for x in smp:
            counts[x[3]] = counts.get(x[3], 0) + 1
        vowels = sorted(counts.items())          # every vowel context, weighted
        targets[sym] = (tgt, n, kind)
        jobs.append((prof, sym, vowels, tgt, kind))
    out = {}
    with pool(n_jobs) as p:
        for sym, adj, f, base in p.imap_unordered(_fit_job, jobs):
            tgt, n, kind = targets[sym]
            out[sym] = dict(adj, target=tgt, synth=f, generic=base, samples=n)
            log(f"  {sym:4s} {describe(out[sym])}")
    return guard(prof, dict(sorted(out.items())), log)


def guard(prof, fits, log=print):
    """Keep a consonant's fit only if a phoneme recognizer (recognize.py,
    an outside listener, optional) hears "V CV" at least as often as the
    unfitted consonant, over several vowels and pitches. Skipped, with a
    note, when the recognizer isn't installed."""
    from . import recognize
    if not recognize.available():
        log("  (phoneme recognizer not available: fits kept without the listening check)")
        return fits
    import copy
    base = copy.deepcopy(prof)
    base.consonants = {}
    ctx = [(v, p) for v in ('a_"', "i", "o_o") for p in (prof.f0, prof.f0 * 1.5)]
    log("  listening check (phoneme recognizer, heard right over 6 contexts):")
    kept = {}
    for sym, e in fits.items():
        if sym not in recognize.EXPECT:
            kept[sym] = e
            continue
        trial = copy.deepcopy(base)
        trial.consonants = {sym: e}
        a = recognize.intelligibility(base, sym, ctx)
        b = recognize.intelligibility(trial, sym, ctx)
        ok = b >= a
        log(f"    {sym:4s} unfitted {a * 100:3.0f}%  fitted {b * 100:3.0f}%  {'kept' if ok else 'fit dropped'}")
        e = dict(e, heard=dict(unfitted=a, fitted=b))
        if ok:
            kept[sym] = e
    return kept


def describe(e):
    def feat(f):
        if not f:
            return "-"
        s = f"{f['centroid'] / 1000:.1f} kHz {f['level']:+.0f} dB"
        if f.get("vot") is not None and e.get("vot") is not None:
            s += f" VOT {f['vot'] * 1000:.0f} ms"
        return s
    adj = f"shift {e['shift']:+.1f} cm, noise x{e['noise']:.2f}"
    if e.get("vot") is not None:
        adj += f", vot {e['vot'] * 1000:.0f} ms"
    return (f"recorded {feat(e['target'])} | generic {feat(e.get('generic'))} | "
            f"fitted {feat(e['synth'])} ({adj}, n={e['samples']})")
