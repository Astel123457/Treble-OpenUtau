"""Fit a profile's glottal settings to LF-style source descriptors.

The recordings' glottal flow is estimated by inverse filtering (glottal.py)
and summarised per vowel as NAQ and H1*-H2*. The same estimator is run on
our synthesis, and the fold settings (closure, taper, breath pressure) are
searched so the two agree, together with the existing harmonic-shape error
(vowelfit.py) so the vowels don't drift. Only vowels whose first resonance
lies well above the second harmonic are used for the descriptors: on
synthesis, where the true flow is known, inverse filtering is reliable there
(NAQ within ~0.04, H1*-H2* within ~1 dB on /a/) and fails on close vowels.

Half the samples set the targets and the other half check: a new source is
kept only if the check half agrees better too. Descriptors are estimates,
not ground truth.
"""
import numpy as np

from . import glottal, vowels, vowelfit

F1_OVER_H2 = 1.3
NAQ_SD, H12_SD = 0.02, 2.0          # scales of the descriptor errors
SHAPE_W = 0.02                      # weight of the harmonic-shape error (dB^2)
KEYS = (("adduction", -0.04, 0.10, False), ("taper", 0.0005, 0.015, True),
        ("lung", 0.5, 2.2, True))


def _usable(prof, v, f0):
    from .score import vowel_f1
    from . import voiceprint as VP
    VP.apply(prof)
    try:
        return vowel_f1(v, prof.tract_scale) > F1_OVER_H2 * 2 * f0
    finally:
        VP.apply(None)


def targets(prof, samples, per=12):
    """Per vowel: fit and check halves of (f0, naq, h1h2) rows, plus the
    harmonic reference groups for the shape term."""
    out = {}
    for v, lst in samples.items():
        if v not in prof.vowels:
            continue
        rows, refs = [], []
        for x, fs, _ in lst[:30]:
            h = vowelfit.reference(x, fs)
            if h is None:
                continue
            refs.append(h)
            if not _usable(prof, v, h.f0) or len(rows) >= per:
                continue
            d = glottal.descriptors(x, fs, h.f0, skip=0.0)
            if d and np.isfinite(d["naq"]) and np.isfinite(d["h1h2"]):
                rows.append((h.f0, d["naq"], d["h1h2"]))
        if len(rows) >= 4:
            r = np.array(sorted(rows))
            out[v] = dict(fit=r[0::2], check=r[1::2], groups=vowelfit.group(refs))
    return out


def _synth_desc(args):
    shape, scale, src, f0, ref_f0 = args
    x = vowelfit.render(vowels.shape(shape), scale, dict(src, aspiration=0.0), f0, ref_f0)
    d = glottal.descriptors(x[int(0.15 * 44100):], 44100, f0, skip=0.0)
    return (d["naq"], d["h1h2"]) if d else (np.nan, np.nan)


HIGH = 2.7           # the source must still phonate and hold pitch this far above ref_f0


def _phonates_high(src, prof_vowels, scale, ref_f0, v, fit_f0=None):
    """A source fitted near the recorded pitch must still sing well above it:
    a pressed, low-pressure fit can leave stiff high-pitched folds silent."""
    from .periodic import repeats_at
    f0 = min(HIGH * (fit_f0 or ref_f0), 900.0)
    x = vowelfit.render(vowels.shape(prof_vowels[v]), scale, dict(src, aspiration=0.0), f0, ref_f0)
    seg = x[int(0.15 * 44100):]
    ok = [np.ptp(seg[i:i + 2400]) > 1e-9 and repeats_at(seg[i:i + 2400], 44100, f0)[0]
          for i in range(0, len(seg) - 2400, 882)]
    return np.mean(ok) >= 0.9 if ok else False


def _cost_job(args):
    src, prof_vowels, scale, ref_f0, tg, half = args
    fit_f0 = float(np.median(np.concatenate([t["fit"][:, 0] for t in tg.values()])))
    if not _phonates_high(src, prof_vowels, scale, ref_f0, next(iter(tg)), fit_f0):
        return 1e6
    tot, n = 0.0, 0
    for v, t in tg.items():
        r = t[half]
        f0, naq, h12 = np.median(r, axis=0)
        s = _synth_desc((prof_vowels[v], scale, src, f0, ref_f0))
        if not np.all(np.isfinite(s)):
            return 1e6
        tot += ((s[0] - naq) / NAQ_SD) ** 2 + ((s[1] - h12) / H12_SD) ** 2
        tot += SHAPE_W * vowelfit.error(vowels.shape(prof_vowels[v]), scale, src, t["groups"], ref_f0)
        n += 1
    return tot / max(n, 1)


def _z(src):
    out = []
    for k, lo, hi, log in KEYS:
        x = src.get(k, {"adduction": 0.02, "taper": 0.002, "lung": 1.0}[k])
        s = (np.log(x / lo) / np.log(hi / lo)) if log else (x - lo) / (hi - lo)
        s = np.clip(s, 1e-3, 1 - 1e-3)
        out.append(np.log(s / (1 - s)))
    return np.array(out)


def _src(z, base):
    out = dict(base)
    for (k, lo, hi, log), zi in zip(KEYS, z):
        s = 1 / (1 + np.exp(-zi))
        out[k] = round(float(lo * (hi / lo) ** s if log else lo + (hi - lo) * s), 5)
    return out


def fit(prof, samples, log=print, budget=120):
    """Fit prof.source (in place) to the recordings' source descriptors."""
    from .parallel import pool as Pool
    tg = targets(prof, samples)
    if not tg:
        log("  source descriptors: no usable open-vowel samples")
        return {}
    log(f"  source descriptors from {', '.join(f'{v} ({len(t['fit']) + len(t['check'])})' for v, t in tg.items())}")
    scale, ref_f0 = prof.tract_scale, prof.f0
    job = lambda s, half: (s, prof.vowels, scale, ref_f0, tg, half)  # noqa: E731
    base = dict(prof.source)
    with Pool() as pool:
        best = pool.map(_cost_job, [job(base, "fit")])[0]
        z, step, used = _z(base), 0.6, 1
        while used < budget and step > 0.04:
            trials = []
            for i in range(len(z)):
                for sg in (1, -1):
                    t = z.copy()
                    t[i] += sg * step
                    trials.append(t)
            costs = pool.map(_cost_job, [job(_src(t, base), "fit") for t in trials])
            used += len(trials)
            k = int(np.argmin(costs))
            if costs[k] < best:
                z, best = trials[k], costs[k]
            else:
                step /= 2
        new = _src(z, base)
        c_old, c_new = pool.map(_cost_job, [job(base, "check"), job(new, "check")])
    f_old = _cost_job(job(base, "fit"))
    keep = c_new < c_old
    log(f"  source fit {f_old:.2f} -> {best:.2f}, check {c_old:.2f} -> {c_new:.2f}: "
        f"{'kept' if keep else 'rejected'} {({k: new[k] for k, *_ in KEYS})}")
    rep = dict(fit=(float(f_old), float(best)), check=(float(c_old), float(c_new)), kept=bool(keep),
               before={k: base.get(k) for k, *_ in KEYS}, after={k: new[k] for k, *_ in KEYS})
    if keep:
        prof.source = new
    return rep


def report(prof, samples, log=print):
    """Recorded vs synthesized descriptors per usable vowel."""
    tg = targets(prof, samples)
    for v, t in tg.items():
        r = np.vstack([t["fit"], t["check"]])
        f0, naq, h12 = np.median(r, axis=0)
        s = _synth_desc((prof.vowels[v], prof.tract_scale, prof.source, f0, prof.f0))
        log(f"  {v:4s} f0 {f0:5.0f}  NAQ {naq:.3f} | {s[0]:.3f}   H1*-H2* {h12:+5.1f} | {s[1]:+5.1f}")
