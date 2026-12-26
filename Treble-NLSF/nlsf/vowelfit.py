"""Analysis-by-synthesis refinement of a voice profile's vowels.

The first voiceprint pass fits tube shapes to the recorded harmonics through
a linear tube model. That model never hears the real source: the coupled,
self-oscillating folds of the simulator interact with the tract (Titze 2008),
so a shape that suits the linear model can sound different when sung. Its
classic failure is putting F1 right on the first harmonic of /i/ or /u/ to
make it loud, which the real source then can't reproduce.

This pass renders every candidate through the actual simulator at the
recordings' own pitches and compares harmonic by harmonic, using
cycle-coherent analysis (periodic.py) on both sides:

* each recorded sample is measured at its own pitch; samples whose cycles
  don't repeat (vocal fry, cracks, unvoiced) are left out;
* samples are grouped by pitch, and a candidate is rendered once per group;
* the error is the confidence-weighted spectral-shape difference (level
  removed), plus a penalty for harmonics the recording doesn't have;
* coordinate search over the existing bounded shape parameters, alternating
  with a shared glottal-source refinement; half the samples fit, the other
  half check, and a vowel keeps its old shape unless the check improves.

The recordings are evidence, not ground truth: the harmonic estimates carry
noise and analysis error, and a lower error is not proof that a vowel sounds
right. Listen to the A/B output.
"""
import numpy as np

from . import periodic, vowels
from .stream import FRAME_RATE, Voice

FMAX = 8000.0          # Hz: harmonics compared up to here
RENDER = 0.4           # s per candidate render
CENTER = 0.3           # s: analysis window centre in the render
ONSET = 0.06           # s: lung pressure ramp
MAX_RESIDUAL = 0.5     # reject samples with more non-repeating power than this
GROUP_SEMITONES = 1.0  # samples within this pitch range share a render
MAX_GROUPS = 4


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

def reference(x, fs):
    """Harmonics of one recorded sample, or None if it isn't a usable
    periodic voiced stretch (fry, cracks, too short, too noisy)."""
    h = periodic.measure(x, fs, fmax=FMAX)
    if h is None or h.residual > MAX_RESIDUAL or h.confidence[:3].mean() < 0.5:
        return None
    h.spec = _spectrum(x, fs)   # the sample's mean spectrum (error()'s
                                # broadband half; absent on bare Harmonics)
    return h


def references(lst):
    """[(pitch, Harmonics)] for a vowel's samples [(x, fs, source)]."""
    out = []
    for x, fs, _ in lst:
        h = reference(x, fs)
        if h is not None:
            out.append(h)
    return out


def group(refs):
    """Group references by pitch: [(render pitch, [Harmonics])], the
    largest MAX_GROUPS groups."""
    refs = sorted(refs, key=lambda h: h.f0)
    groups = []
    for h in refs:
        if groups and 12 * np.log2(h.f0 / groups[-1][0].f0) <= GROUP_SEMITONES:
            groups[-1].append(h)
        else:
            groups.append([h])
    groups.sort(key=len, reverse=True)
    return [(float(np.median([h.f0 for h in g])), g) for g in groups[:MAX_GROUPS]]


def split(refs):
    """Alternate samples into fit and check halves (by pitch order, so both
    halves cover the pitch range)."""
    refs = sorted(refs, key=lambda h: h.f0)
    return refs[0::2], refs[1::2]


# ---------------------------------------------------------------------------
# Rendering and the objective
# ---------------------------------------------------------------------------

def source_controls(source, f0, ref_f0, n):
    """Per-frame glottal controls for singing at f0 with a profile source,
    as the score compiler would set them (pitch-dependent breath pressure and
    glottal posture)."""
    from .score import glottal_posture
    from .voiceprint import pitch_pressure
    reg = float(source.get("register", 0.0))
    add = float(source.get("adduction", 0.02))
    ramp = np.clip(np.arange(n) / (ONSET * FRAME_RATE), 0, 1)
    lung = float(source.get("lung", 1.0)) * float(pitch_pressure(f0, ref_f0))
    return dict(f0=float(f0), lung_pressure=lung * ramp,
                adduction=float(glottal_posture(add, np.array([f0]), np.array([reg]), ref_f0,
                                                source.get("falsetto_gap"))[0]),
                taper=float(source.get("taper", 0.002)),
                aspiration=float(source.get("aspiration", 1.0)), register=reg,
                velum=float(source.get("velum", 0.0)),
                epilarynx=float(source.get("epilarynx", np.nan)))


def render(area, scale, source, f0, ref_f0, seed=1):
    n = Voice.frames_for(RENDER)
    v = Voice(tract_scale=scale, hf_loss=source.get("hf_loss"),
              wall_loss=source.get("wall"),
              asp_cutoff=source.get("asp_cutoff"), pharynx=source.get("pharynx", 1.0),
              chain_eq=source.get("chain_eq"),
              pitch_lock=True, seed=seed)
    c = source_controls(source, f0, ref_f0, n)
    c["area"] = area
    return v.process(c, n)["raw"]


def synth_harmonics(area, scale, source, f0, ref_f0):
    # rendered dry: breath noise leaves the harmonics unchanged (within a dB)
    # but makes the candidate's harmonic estimate noisy. Noise is fitted
    # separately (noisefit.py)
    x = render(area, scale, dict(source, aspiration=0.0), f0, ref_f0)
    if not np.all(np.isfinite(x)):
        return None
    return periodic.measure(x, 44100, f0, center=CENTER * 44100, fmax=FMAX, track=False)


WIN = 2048                                     # spectrum grid for error()'s broadband half
SPEC_HOP = 512


def _spectrum(x, fs):
    """Mean dB spectrum of a sample's steady centre on the shared 44.1 kHz
    grid (same measure as tools/vp_bench.py: the coherent harmonic fit can't
    see the spectrum's tilt or how the synth's peaks sit against the
    recordings' noise floor)."""
    from scipy.signal import resample_poly
    if fs != 44100:
        x = resample_poly(x, 44100, fs)
    n = min(len(x), int(0.35 * 44100))
    seg = x[len(x) // 2 - n // 2:len(x) // 2 + n // 2]
    if len(seg) < WIN:
        seg = np.r_[seg, np.zeros(WIN - len(seg))]
    frames = [seg[i:i + WIN] * np.hanning(WIN) for i in range(0, len(seg) - WIN, SPEC_HOP)]
    if not frames:
        frames = [seg[:WIN] * np.hanning(WIN)]
    S = np.array([np.abs(np.fft.rfft(fr)) for fr in frames])
    f = np.fft.rfftfreq(WIN, 1 / 44100)
    m = f <= FMAX
    return f[m], (20 * np.log10(S[:, m] + 1e-6)).mean(0)


def _broadband(refs, area, scale, source, f0, ref_f0):
    """RMS dB distance between a full render's mean spectrum and the group's
    recordings' (level-aligned on total energy, as vp_bench measures)."""
    specs = [r.spec for r in refs if getattr(r, "spec", None) is not None]
    if not specs:
        return np.inf
    f, rec = specs[0]
    rec = np.mean([db if len(fd) == len(f) else np.interp(f, fd, db) for fd, db in specs], 0)
    x = render(area, scale, source, f0, ref_f0)
    if not np.all(np.isfinite(x)):
        return np.inf
    f2, syn = _spectrum(x, 44100)
    if len(f2) != len(f):
        rec = np.interp(f2, f, rec)
        f = f2
    off = float(10 * np.log10(np.sum(10 ** (rec / 10)) / max(np.sum(10 ** (syn / 10)), 1e-12)))
    return float(np.sqrt(np.mean(((rec - off) - syn) ** 2)))


def error(area, scale, source, groups, ref_f0, bb=1.0):
    """Mean harmonic-shape error over pitch groups (each group's error is
    the mean over its samples), plus `bb` x the squared broadband spectrum
    distance of a full render (aspiration included) — the part of the match
    the coherent harmonics are blind to."""
    tot, n = 0.0, 0
    for f0, refs in groups:
        h = synth_harmonics(area, scale, source, f0, ref_f0)
        if h is None:
            return 1e6
        e = [periodic.compare(h, r) for r in refs]
        e = np.mean([x for x in e if np.isfinite(x)]) if e else 1e6
        if bb:
            eb = _broadband(refs, area, scale, source, f0, ref_f0)
            if np.isfinite(eb):
                e += bb * eb * eb
        tot += e
        n += 1
    return tot / max(n, 1)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def coordinate_search(f, z0, budget, step=0.4, min_step=0.02):
    """Bounded-coordinate pattern search: try +-step on each coordinate,
    keep any improvement, halve the step when a full sweep fails."""
    z = np.array(z0, float)
    best = f(z)
    used = 1
    while used < budget and step >= min_step:
        moved = False
        for i in range(len(z)):
            for sgn in (1, -1):
                if used >= budget:
                    break
                t = z.copy()
                t[i] += sgn * step
                e = f(t)
                used += 1
                if e < best:
                    z, best, moved = t, e, True
                    break
        if not moved:
            step /= 2
    return z, best, used


def _base(v):
    from .voiceprint import JA
    return JA.get(v) or vowels.split_diacritics(v)[0]


CHART_PRIOR_W = 4.0    # dB^2 per prior SD^2 of a chart position's distance from its symbol's


def _shape_penalty(p, v=None):
    if vowels.is_chart(p):
        # a chart position may move, but pays for leaving its symbol's place
        from .voiceprint import chart_prior
        return CHART_PRIOR_W * chart_prior(p, v) if v else 0.0
    # very narrow constrictions are fragile in the simulator and implausible
    # for vowels (the same guard as the first-pass fit)
    return 0.5 * max(0.0, np.log(0.3 / p["constriction"])) ** 2


def _refine_vowel_job(args):
    v, params, scale, source, fit_groups, check_groups, ref_f0, budget = args

    def f(z):
        p = vowels._to_params(z)
        return error(vowels.shape(p), scale, source, fit_groups, ref_f0) + _shape_penalty(p, v)

    z0 = vowels._from_params(params)
    before_fit = f(z0)
    # the start matters more than the search: also try the generic vowel and
    # a more open version of it, each with a short probe, then spend the
    # rest of the budget on the most promising start
    starts = [z0]
    gen = vowels.fitted().get(_base(v), {}).get("params")
    if vowels.is_chart(params):
        c = vowels.canonical_position(v)   # its diacritics included (a_" is central)
        starts.append(vowels._from_params(c))
        starts.append(vowels._from_params(dict(c, open=min(c["open"] + 0.15, 0.95))))
    elif gen:
        g = dict(gen)
        starts.append(vowels._from_params(g))
        g2 = dict(g, constriction=min(g["constriction"] * 2.0, 6.0))
        starts.append(vowels._from_params(g2))
    probe = max(budget // 6, 20)
    tried = [coordinate_search(f, s, probe) for s in starts]
    zb, _, used = min(tried, key=lambda r: r[1])
    used = sum(r[2] for r in tried)
    z, after_fit, more = coordinate_search(f, zb, max(budget - used, 0), step=0.2)
    used += more
    if after_fit > before_fit:
        z, after_fit = z0, before_fit
    newp = {k: round(float(x), 4) for k, x in vowels._to_params(z).items()}
    before_chk = error(vowels.shape(params), scale, source, check_groups, ref_f0)
    after_chk = error(vowels.shape(newp), scale, source, check_groups, ref_f0)
    return v, newp, dict(fit=(before_fit, after_fit), check=(before_chk, after_chk), evals=used)


# shared voice settings searched with every vowel's shape held fixed. hf_loss
# is the tract's frequency-dependent loss (constants.LOSS_LP by default): it
# sets how bright or dark the voice is overall, which no vowel shape can fix.
# wall is the extra per-section wall loss (one-pole absorption per
# section, 0 = none): unlike
# hf_loss it is not compensated in the geometry, so it steepens the roll-off
# the recordings show.
SOURCE_KEYS = (("adduction", -0.03, 0.09, False), ("taper", 0.0005, 0.015, True),
               ("lung", 0.5, 2.0, True), ("hf_loss", 0.02, 0.6, True),
               ("wall", 0.0, 0.9, False))
SOURCE_DEFAULTS = dict(adduction=0.02, taper=0.002, lung=1.0, hf_loss=0.3, wall=0.0)


def _src_to_z(src, keys=None):
    z = []
    for k, lo, hi, log in (keys or SOURCE_KEYS):
        x = src.get(k, SOURCE_DEFAULTS[k])
        x = SOURCE_DEFAULTS[k] if x is None else x
        s = (np.log(x / lo) / np.log(hi / lo)) if log else (x - lo) / (hi - lo)
        s = np.clip(s, 1e-3, 1 - 1e-3)
        z.append(np.log(s / (1 - s)))
    return np.array(z)


def _z_to_src(z, base, keys=None):
    out = dict(base)
    for (k, lo, hi, log), zi in zip(keys or SOURCE_KEYS, z):
        s = 1 / (1 + np.exp(-zi))
        out[k] = round(float(lo * (hi / lo) ** s if log else lo + (hi - lo) * s), 5)
    return out


def _source_error_job(args):
    src, shapes, scale, groups, ref_f0 = args
    return float(np.mean([error(vowels.shape(shapes[v]), scale, src, groups[v], ref_f0)
                          for v in groups]))


def refine_source(source, shapes, scale, groups, ref_f0, budget, pool, keys=None):
    """Coordinate search over the shared glottal settings (closure, taper,
    breath pressure), every vowel's shape held fixed. Breath noise is fitted
    separately (it hardly changes coherent harmonics)."""
    z = _src_to_z(source, keys)
    def batch(zs):
        return pool.map(_source_error_job, [(_z_to_src(t, source, keys), shapes, scale, groups, ref_f0)
                                            for t in zs])
    best = batch([z])[0]
    step, used = 0.5, 1
    while used < budget and step >= 0.05:
        trials = []
        for i in range(len(z)):
            for sgn in (1, -1):
                t = z.copy()
                t[i] += sgn * step
                trials.append(t)
        errs = batch(trials)
        used += len(trials)
        k = int(np.argmin(errs))
        if errs[k] < best:
            z, best = trials[k], errs[k]
        else:
            step /= 2
    return _z_to_src(z, source, keys), best


def refine(prof, samples, log=print, budget=300, rounds=2, source_budget=60, source_keys=None):
    """Refine prof's anchor vowels (and shared source) against the samples
    {vowel: [(x, fs, source)]}. Updates prof in place; returns a report."""
    from .parallel import pool as Pool
    scale, ref_f0 = prof.tract_scale, prof.f0
    anchors = [v for v in samples if v in prof.vowels]
    fit_g, chk_g, used = {}, {}, {}
    for v in anchors:
        refs = references(samples[v])
        if len(refs) < 2:
            log(f"  {v:4s} skipped: {len(refs)} usable periodic samples of {len(samples[v])}")
            continue
        a, b = split(refs)
        fit_g[v], chk_g[v] = group(a), group(b)
        used[v] = (len(refs), len(samples[v]))
    report = {v: dict(samples=used[v]) for v in fit_g}
    shapes = {v: dict(prof.vowels[v]) for v in fit_g}
    source = dict(prof.source)
    with Pool(len(fit_g)) as pool:
        for rnd in range(rounds):
            jobs = [(v, shapes[v], scale, source, fit_g[v], chk_g[v], ref_f0, budget) for v in fit_g]
            for v, p, r in pool.map(_refine_vowel_job, jobs):
                (bf, af), (bc, ac) = r["fit"], r["check"]
                keep = ac < bc
                log(f"  round {rnd + 1} {v:4s} fit {bf:6.1f} -> {af:6.1f}  check {bc:6.1f} -> {ac:6.1f}"
                    f"  {'kept' if keep else 'rejected'} ({r['evals']} renders)")
                if keep:
                    shapes[v] = p
                report[v].setdefault("rounds", []).append(dict(r, kept=keep))
            if rnd < rounds - 1 and source_budget:
                before = _source_error_job((source, shapes, scale, fit_g, ref_f0))
                new, after = refine_source(source, shapes, scale, fit_g, ref_f0, source_budget, pool,
                                           source_keys)
                chk_b = _source_error_job((source, shapes, scale, chk_g, ref_f0))
                chk_a = _source_error_job((new, shapes, scale, chk_g, ref_f0))
                keep = chk_a < chk_b
                log(f"  source fit {before:6.1f} -> {after:6.1f}  check {chk_b:6.1f} -> {chk_a:6.1f}"
                    f"  {'kept' if keep else 'rejected'}: {new}")
                if keep:
                    source = new
    for v in shapes:
        prof.vowels[v] = shapes[v]
    prof.source = source
    return report
