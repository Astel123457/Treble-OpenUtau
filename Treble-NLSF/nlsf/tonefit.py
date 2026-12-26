"""Fit a voice's overall tone: the long-term band balance of its sustained
vowels, harmonics and breath noise together, against its own recordings.

The vowel fit (vowelfit.py) weights harmonics by how reliably they stand
above the noise, so it hardly constrains the top of the spectrum, and the
breath-noise fit (noisefit.py) matches a separator's noise-to-harmonic
ratios, which can be off when the separator misreads either signal. What a
listener hears as timbre is the sum. Here each recorded vowel is rendered as
singing would render it at that pitch (pitch layers included) and the band
levels are compared, ignoring bands below the pitch (a recording sung at
400 Hz holds only room noise at 80-200 Hz). Voice-wide settings are searched:

  hf_loss      tract wall/radiation loss at high frequencies (brightness)
  asp_cutoff   breath noise colour
  add_shift    a closure offset added to every layer's adduction (H1 level)

The breath noise level is not searched here: band levels can't tell weak
upper harmonics from missing noise, and filling them with noise buried the
harmonics. fit_breath sets it from how clearly the harmonics stand out.

Half the samples fit, half check; the harmonic-shape error must not grow by
more than SHAPE_SLACK. Band levels from recordings are a reference, not
ground truth.
"""
import numpy as np
from scipy.signal import resample_poly, welch

from . import vowels, vowelfit

EDGES = [80, 200, 400, 800, 1600, 2500, 3500, 5000, 7000, 10000, 13000, 17000]
ADD_FLOOR = -0.02     # cm^2: fits may not press the folds harder than this (a
                      # pressed posture with weak breath matched adair's band
                      # balance but sounded tense, quiet and slow to start)
KEYS = (("hf_loss", 0.02, 0.6, True), ("asp_cutoff", 1500.0, 12000.0, True),
        ("add_shift", -0.04, 0.04, False), ("epilarynx", 0.25, 0.9, False))      # breath level: fit_breath (below)
PER_VOWEL = 6
TAIL_W = 0.5          # score = per-band bias (rms over bands of each band's median
                      # error) + TAIL_W x the 90th percentile |error|: an average
                      # over everything hides a band that is wrong everywhere
LOWCUT_H1H2 = -12.0   # dB: a recording whose H1 is this far under H2 has a low cut
                      # in its chain (no voice does that); its H1 band is ignored
SHAPE_SLACK = 1.15
SKIP = 0.15


def bands(x, fs):
    f, P = welch(x, fs, nperseg=min(4096, len(x)))
    return np.array([10 * np.log10(P[(f >= a) & (f < c)].sum() + 1e-20)
                     for a, c in zip(EDGES[:-1], EDGES[1:])])


def harmonic_bands(x, fs, f0):
    """Harmonic power per EDGES band (dB), NaN where a band holds no
    harmonic: tone is judged on the voice's harmonics only, so recording
    rumble, breath and room noise don't count as timbre (shizuma's bank has
    +15-26 dB of rumble under its fundamental). Breath is fitted separately."""
    from . import periodic
    h = periodic.measure(x, fs, f0, fmax=min(EDGES[-1], 0.45 * fs))
    if h is None:
        return None
    fr = h.f0 * np.arange(1, len(h.db) + 1)
    p = 10 ** (h.db / 10)
    out = []
    for a, c in zip(EDGES[:-1], EDGES[1:]):
        m = (fr >= a) & (fr < c)
        out.append(10 * np.log10(p[m].sum()) if m.any() else np.nan)
    return np.array(out)


def usable_bands(f0):
    return np.array([c > 1.25 * f0 for c in EDGES[1:]])


def sung_settings(prof, v, f0, source=None):
    """(shape params, source) singing uses for vowel v at f0. The profile
    must be applied (voiceprint.apply) when it has pitch layers."""
    from .score import layer_source
    src = dict(source or prof.source)
    shape = prof.vowels[v]
    if prof.layers:
        shape = vowels.params_at(v, f0) or shape
        src.update({k: float(a[0]) for k, a in layer_source(prof.layers, [f0], src).items()})
        src["register"] = min(prof.layers, key=lambda L: abs(np.log(L["f0"] / f0)))["source"]["register"]
    return shape, src


def targets(prof, samples):
    """[(vowel, f0, recorded bands, harmonic ref)] split into fit and check."""
    rows = []
    for v, lst in samples.items():
        if v not in prof.vowels:
            continue
        k = 0
        order = np.random.default_rng(0).permutation(len(lst))   # spread over pitches
        for x, fs, _ in (lst[i] for i in order):
            h = vowelfit.reference(x, fs)
            if h is None:
                continue
            xr = resample_poly(x, 44100, fs) if fs != 44100 else x
            hb = harmonic_bands(xr, 44100, h.f0)
            if hb is None:
                continue
            rows.append((v, float(h.f0), hb, h))
            k += 1
            if k >= 2 * PER_VOWEL:
                break
    return rows[0::2], rows[1::2]


def _apply(prof_source, z):
    out = dict(prof_source)
    for (k, lo, hi, log), zi in zip(KEYS, z):
        s = 1 / (1 + np.exp(-zi))
        out[k] = round(float(lo * (hi / lo) ** s if log else lo + (hi - lo) * s), 5)
    return out


def _z(src):
    out = []
    for k, lo, hi, log in KEYS:
        x = src.get(k)
        if x is None:
            x = {"hf_loss": 0.3, "aspiration": 1.0, "asp_cutoff": 1500.0, "add_shift": 0.0, "epilarynx": 0.5}[k]
        s = np.log(x / lo) / np.log(hi / lo) if log else (x - lo) / (hi - lo)
        s = np.clip(s, 1e-3, 1 - 1e-3)
        out.append(np.log(s / (1 - s)))
    return np.array(out)


def _settings(prof, src, v, f0):
    """Sung settings with the candidate's voice-wide changes: aspiration as
    a ratio to the profile's (layers carry their own), add_shift added."""
    from . import voiceprint as VP
    VP.apply(prof)
    try:
        shape, s = sung_settings(prof, v, f0, src)
    finally:
        VP.apply(None)
    if prof.layers:
        s["aspiration"] *= src.get("aspiration", 1.0) / max(prof.source.get("aspiration", 1.0), 1e-6)
    s["adduction"] = s.get("adduction", 0.02) + src.get("add_shift", 0.0)
    return vowels.shape(shape), s


def ref_f0(prof):
    """The pitch singing takes the glottal posture from (score.segment_controls)."""
    return max(L["f0"] for L in prof.layers) if prof.layers else prof.f0


def _render_row(prof, src, v, f0):
    area, s = _settings(prof, src, v, f0)
    return vowelfit.render(area, prof.tract_scale, s, f0, ref_f0(prof))[int(SKIP * 44100):]


def _job(args):
    """(band rms error dB, harmonic-shape error, mean band difference)."""
    prof, src, rows = args
    d_all, shape_e = [], []
    for v, f0, rec, h in rows:
        y = _render_row(prof, src, v, f0)
        if not np.all(np.isfinite(y)) or np.ptp(y) < 1e-9:
            return 1e6, 1e6, None, None
        sb = harmonic_bands(y, 44100, f0)
        if sb is None:
            return 1e6, 1e6, None, None
        use = usable_bands(f0) & np.isfinite(rec) & np.isfinite(sb)
        if len(h.db) > 1 and h.db[0] - h.db[1] < LOWCUT_H1H2:
            use = use & (np.array(EDGES[:-1]) > 1.6 * f0)     # skip the H1 band
        d = np.full(len(rec), np.nan)
        dd = sb[use] - rec[use]
        d[use] = dd - dd.mean()
        d_all.append(d)
        from . import periodic
        area, s = _settings(prof, src, v, f0)
        sh = vowelfit.synth_harmonics(area, prof.tract_scale, s, f0, ref_f0(prof))
        if sh is not None:
            shape_e.append(periodic.compare(sh, h))
    D = np.array(d_all)
    err = float(np.sqrt(np.nanmean(D ** 2)))
    return err, float(np.mean(shape_e)) if shape_e else 1e6, np.nanmean(D, axis=0), D


def score(D):
    """Bias + tail score of a (sample x band) difference matrix (dB)."""
    with np.errstate(all="ignore"):
        bias = np.nanmedian(D, axis=0)
    bias = bias[np.isfinite(bias)]
    a = np.abs(D[np.isfinite(D)])
    return float(np.sqrt(np.mean(bias ** 2)) + TAIL_W * np.percentile(a, 90))


def fit(prof, samples, log=print, budget=80):
    """Fit prof.source's tone settings (in place). Returns a report."""
    from .parallel import pool as Pool
    fit_rows, check_rows = targets(prof, samples)
    if len(fit_rows) < 4:
        log("  tone: too few usable samples")
        return {}
    base = dict(prof.source)
    base.setdefault("add_shift", 0.0)
    chunks = lambda rows: [rows[i::4] for i in range(4) if rows[i::4]]  # noqa: E731

    def cost(pool, src, rows):
        res = pool.map(_job, [(prof, src, c) for c in chunks(rows)])
        if any(r[2] is None for r in res):
            return 1e6, 1e6, None
        n = [len(c) for c in chunks(rows)]
        if not n:
            return 1e6, 1e6, None
        s = sum(r[1] * k for r, k in zip(res, n)) / sum(n)
        D = np.concatenate([r[3] for r in res])
        with np.errstate(all="ignore"):
            b = np.nanmedian(D, axis=0)
        return score(D), float(s), b

    with Pool() as pool:
        e0, s0, b0 = cost(pool, base, fit_rows)
        z, best, step, used = _z(base), e0, 0.6, 1
        while used < budget and step > 0.05:
            moved = False
            for i in range(len(z)):
                for sg in (1, -1):
                    t = z.copy()
                    t[i] += sg * step
                    e, s, _ = cost(pool, _apply(base, t), fit_rows)
                    used += 1
                    if e < best and s <= SHAPE_SLACK * s0:
                        z, best, moved = t, e, True
            if not moved:
                step /= 2
        new = _apply(base, z)
        c_old, cs_old, cb_old = cost(pool, base, check_rows)
        c_new, cs_new, cb_new = cost(pool, new, check_rows)
    keep = c_new < c_old and cs_new <= SHAPE_SLACK * cs_old
    names = " ".join(f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:]))
    log(f"  tone fit {e0:.1f} -> {best:.1f} dB, check {c_old:.1f} -> {c_new:.1f} dB "
        f"(shape {cs_old:.0f} -> {cs_new:.0f}): {'kept' if keep else 'rejected'} "
        f"{({k: new[k] for k, *_ in KEYS})}")
    log(f"  synth - recorded by band ({names}):\n    before " + " ".join(f"{x:+.1f}" for x in cb_old)
        + "\n    after  " + " ".join(f"{x:+.1f}" for x in cb_new))
    rep = dict(fit=(e0, best), check=(c_old, c_new), shape_check=(cs_old, cs_new), kept=bool(keep),
               before={k: base.get(k) for k, *_ in KEYS}, after={k: new[k] for k, *_ in KEYS},
               bands_before=np.nan_to_num(cb_old).tolist(), bands_after=np.nan_to_num(cb_new).tolist())
    if keep:
        bake(prof, new)
    return rep


REGISTER_CANDS = (1.0, 0.5, 0.0)
REGISTER_GAIN = 0.03   # a different register must beat the fitted one by 3%


def fit_register(prof, samples, log=print):
    """Pick the register (one value for every layer) by the bias + tail
    score over all usable samples, moving only toward chest. The layer fit chooses by mean harmonic
    error, which a too-strong H1 hides (tarou fitted falsetto: H1-H2 +5.5 dB
    against the recordings' -5.4). Returns the report."""
    import copy
    from .parallel import pool as Pool
    a, b = targets(prof, samples)
    rows = a + b
    if len(rows) < 4:
        return {}
    chunks = [rows[i::4] for i in range(4) if rows[i::4]]
    cur = float(prof.source.get("register", 0.0))
    res = {}
    # only toward chest: a falsetto source can fake a band balance (adair, a
    # chest voice at 107-152 Hz, "fitted" falsetto by its 2.5-4 kHz deficit)
    cands = sorted(r for r in set(REGISTER_CANDS) | {cur} if r <= cur)
    with Pool() as pool:
        for r in cands:
            p = copy.deepcopy(prof)
            for src in [p.source] + [L.setdefault("source", {}) for L in p.layers or []]:
                src["register"] = r
            out = pool.map(_job, [(p, p.source, c) for c in chunks])
            if any(o[2] is None for o in out):
                res[r] = np.inf
                continue
            res[r] = score(np.concatenate([o[3] for o in out]))
    fitted = res[cur] if np.isfinite(res[cur]) else np.inf
    best = min(res, key=res.get)
    choose = best if res[best] < (1 - REGISTER_GAIN) * fitted else cur
    log("  register score (bias + tail, dB): " + ", ".join(f"{r:g}: {e:.1f}" for r, e in sorted(res.items()))
        + f" -> {choose:g}")
    if choose != cur:
        for src in [prof.source] + [L.setdefault("source", {}) for L in prof.layers or []]:
            src["register"] = choose
    return dict(scores={str(k): v for k, v in res.items()}, chose=choose)


def bake(prof, new):
    """Write a fitted tone into the profile: add_shift into every adduction,
    the aspiration change into every layer's own gain."""
    shift = new.pop("add_shift", 0.0)
    ratio = new.get("aspiration", 1.0) / max(prof.source.get("aspiration", 1.0), 1e-6)
    new["adduction"] = round(max(new.get("adduction", 0.02) + shift, ADD_FLOOR), 5)
    for L in prof.layers or []:
        src = L.setdefault("source", {})
        src["adduction"] = round(max(src.get("adduction", 0.02) + shift, ADD_FLOOR), 5)
        src["aspiration"] = round(src.get("aspiration", 1.0) * ratio, 5)
    prof.source = new


# ---------------------------------------------------------------------------
# Breath noise level from harmonic clarity
# ---------------------------------------------------------------------------
# How clearly each harmonic stands out of the noise (periodic.measure's
# confidence) is measured the same way on recordings and on synthesis, so
# unlike a separator's noise ratio it has no bias between the two, and unlike
# band levels it can't confuse missing upper harmonics with missing noise.
CLARITY_BANDS = ((0, 1000), (1000, 2500), (2500, 5000), (5000, 8000))
BREATH_RANGE = (0.1, 30.0)    # breath gain limits: a little breath keeps high
                              # falsetto notes from cracking (tarou G5 at 0.02)
BREATH_SPREAD = 3.0           # no layer breathier than this x the median layer
BREATH_GAINS = (2.0, 1.5, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02)   # x the current gain
                              # (finer steps around 1: with only 2.0 and 1.0 to
                              # choose from, a fit wanting ~1.4x overshot to 2x,
                              # and the second pass could not come back down
                              # finer than 0.5x)


def clarity(h):
    """Median harmonic confidence per CLARITY_BANDS (nan where no harmonic)."""
    fr = h.f0 * np.arange(1, len(h.confidence) + 1)
    out = []
    for a, b in CLARITY_BANDS:
        m = (fr >= a) & (fr < b) & (fr < vowelfit.FMAX)
        out.append(float(np.median(h.confidence[m])) if m.any() else np.nan)
    return np.array(out)


def _clarity_job(args):
    prof, src, v, f0, gains = args
    area, s = _settings(prof, src, v, f0)
    from . import periodic
    out = []
    for g in gains:
        y = vowelfit.render(area, prof.tract_scale, dict(s, aspiration=s["aspiration"] * g), f0, ref_f0(prof))
        h = periodic.measure(y, 44100, f0, center=vowelfit.CENTER * 44100, fmax=vowelfit.FMAX, track=False)
        out.append(clarity(h) if h is not None else np.full(len(CLARITY_BANDS), np.nan))
    return out


def _clarity_targets(samples, per=6):
    rows = []
    for v, lst in samples.items():
        refs = vowelfit.references(lst)[:per]
        if refs:
            f0 = float(np.median([h.f0 for h in refs]))
            rows.append((v, f0, np.nanmedian([clarity(h) for h in refs], axis=0)))
    return rows


def _best_gain(prof, src, rows, pool):
    res = pool.map(_clarity_job, [(prof, src, v, f0, BREATH_GAINS) for v, f0, _ in rows])
    errs = []
    for gi in range(len(BREATH_GAINS)):
        d = np.array([res[k][gi] - rows[k][2] for k in range(len(rows))])
        errs.append(float(np.nanmean(d ** 2)))
    k = int(np.argmin(errs))
    return BREATH_GAINS[k], errs[k], errs[BREATH_GAINS.index(1.0)]


def fit_breath(prof, bank, samples=None, log=print):
    """Scale breath noise (per pitch layer when the profile has layers) so
    the synthesis's harmonics stand out of the noise as the recordings' do."""
    from .parallel import pool as Pool
    from . import layerfit
    rep = {}
    with Pool() as pool:
        if prof.layers:
            found = layerfit.discover(bank, prof, log=lambda *a: None)
            for L in prof.layers:
                match = [x for x in found if abs(np.log2(x["f0"] / L["f0"])) < 1 / 12]
                if not match:
                    continue
                rows = _clarity_targets({v: s for v, s in match[0]["samples"].items() if v in prof.vowels})
                # judge this layer alone: a profile copy whose voice-wide gain is the layer's
                src = dict(prof.source)
                g, e, e0 = _best_gain(prof, src, rows, pool) if rows else (1.0, np.nan, np.nan)
                old = L["source"].get("aspiration", prof.source.get("aspiration", 1.0))
                L["source"]["aspiration"] = round(float(np.clip(old * g, *BREATH_RANGE)), 5)
                log(f"  layer {L['f0']:5.0f} Hz: breath x{g:g} ({old:g} -> {L['source']['aspiration']:g}), "
                    f"clarity error {e0:.3f} -> {e:.3f}")
                rep[f"{L['f0']:.0f}"] = dict(gain=g, before=old, err=(e0, e))
            _smooth_breath(prof, log)
        else:
            rows = _clarity_targets({v: s for v, s in (samples or {}).items() if v in prof.vowels})
            if rows:
                g, e, e0 = _best_gain(prof, prof.source, rows, pool)
                old = prof.source.get("aspiration", 1.0)
                prof.source["aspiration"] = round(float(np.clip(old * g, *BREATH_RANGE)), 5)
                log(f"  breath x{g:g} ({old:g} -> {prof.source['aspiration']:g}), clarity error {e0:.3f} -> {e:.3f}")
                rep["voice"] = dict(gain=g, before=old, err=(e0, e))
    return rep


def _smooth_breath(prof, log=print):
    """Layer breath gains onto a straight line in log gain over log pitch
    (Theil-Sen, robust to a folder recorded in a noisier room)."""
    from scipy.stats import theilslopes
    if len(prof.layers or []) < 3:
        return
    x = np.log2([L["f0"] for L in prof.layers])
    y = np.log([max(L["source"].get("aspiration", 1.0), 1e-3) for L in prof.layers])
    slope, icpt, *_ = theilslopes(y, x)
    vals = np.clip(np.exp(icpt + slope * x), *BREATH_RANGE)
    # blurred harmonics aren't all breath (jitter, a soft "kire" delivery on
    # low notes): tarou's low layers hit the 30 ceiling and sang as a whisper
    vals = np.minimum(vals, BREATH_SPREAD * np.median(vals))
    for L, val in zip(prof.layers, vals):
        L["source"]["aspiration"] = round(float(val), 5)
    log("  breath per layer, smoothed over pitch: "
        + ", ".join(f"{L['f0']:.0f} Hz {L['source']['aspiration']:g}" for L in prof.layers))


# ---------------------------------------------------------------------------
# Recording chain
# ---------------------------------------------------------------------------
# What stays the same across every vowel of a bank (microphone, proximity
# boost, room, the recordings' bandwidth) is not the voice, but it is part of
# how the bank sounds. The long-term spectrum difference left after all the
# physical fits, in 1/3 octaves from 100 Hz to 16 kHz, becomes a smooth output
# EQ (stream.chain_filter). It is the same for every vowel and pitch, so it
# can't stand in for a wrong vowel shape.
CHAIN_HZ = [float(100 * 2 ** (k / 3)) for k in range(23)]     # 100 Hz .. 16 kHz
CHAIN_MAX = 15.0
CHAIN_REF = (300.0, 5000.0)       # level reference band (overall level is not the EQ's job)


def _thirds(x, fs):
    f, P = welch(x, fs, nperseg=min(4096, len(x)))
    out = []
    for c in CHAIN_HZ:
        m = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(P[m].mean() + 1e-30) if m.any() else np.nan)
    return np.array(out)


def _chain_job(args):
    prof, rows = args
    out = []
    for v, f0, x, fs in rows:
        y = _render_row(prof, prof.source, v, f0)
        if not np.all(np.isfinite(y)) or np.ptp(y) < 1e-9:
            continue
        xr = resample_poly(x, 44100, fs) if fs != 44100 else x
        d = _thirds(xr, 44100) - _thirds(y, 44100)
        hz = np.array(CHAIN_HZ)
        use = (hz > 0.8 * f0) & (hz < 0.42 * fs)       # from the band holding H1
        ref = use & (hz >= CHAIN_REF[0]) & (hz <= CHAIN_REF[1])
        if ref.sum() < 3:
            continue
        out.append(np.where(use, d - np.mean(d[ref]), np.nan))
    return out


def fit_chain(prof, samples, log=print, per_vowel=6):
    """Fit prof.source["chain_eq"] (in place, on top of any existing one).
    Consonant fits (consprint) must be redone after it: the EQ applies to
    their noise too."""
    from .parallel import pool as Pool
    rows = []
    for v, lst in samples.items():
        if v not in prof.vowels:
            continue
        k = 0
        for x, fs, _ in lst:
            h = vowelfit.reference(x, fs)
            if h is None:
                continue
            rows.append((v, float(h.f0), x, fs))
            k += 1
            if k >= per_vowel:
                break
    if len(rows) < 6:
        log("  recording chain: too few samples")
        return {}
    with Pool() as pool:
        res = pool.map(_chain_job, [(prof, rows[i::4]) for i in range(4)])
    D = np.array([d for r in res for d in r])
    with np.errstate(all="ignore"):
        med = np.nanmedian(D, axis=0)
    ok = np.isfinite(med)
    if ok.sum() < 5:
        log("  recording chain: too few usable bands")
        return {}
    hz = np.log(CHAIN_HZ)
    lo = int(np.argmax(ok))
    med = np.interp(hz, hz[ok], med[ok])                  # hold the top end flat ...
    med[:lo] *= np.linspace(0.0, 1.0, lo + 1)[:-1]        # ... but fade to 0 dB below the data
    med = np.convolve(np.pad(med, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    old = prof.source.get("chain_eq") or {}
    base = np.interp(hz, np.log(old["hz"]), old["db"]) if old else np.zeros(len(hz))
    new = np.clip(base + med, -CHAIN_MAX, CHAIN_MAX)
    prof.source["chain_eq"] = dict(hz=[round(h, 1) for h in CHAIN_HZ], db=[round(float(x), 2) for x in new])
    log("  recording chain EQ (dB) " + " ".join(f"{h / 1000:g}k:{x:+.0f}" for h, x in
                                                zip(CHAIN_HZ[::2], new[::2])))
    return dict(db=new.tolist(), n=int(len(D)))
