"""Voiceprint: estimate a voice's shape from recordings and fit the model to it.

Not a full recreation of a voice. It measures what the physics can express:

* vocal tract length, from the voice's formant pattern (mainly F3)
* each vowel's tract shape, by fitting the tube so the *synthesized* vowel's
  formants match the recording's (measured the same way, at the same pitch,
  so analysis bias cancels)
* the voice source: how pressed or breathy it is (H1-H2), spectral tilt, and
  noisiness (HNR), by searching glottal adduction, taper and aspiration

and saves it as a profile (nlsf/data/voices/<name>.json) that scores, UST
import and the live UI can use.

Input: an UTAU voicebank folder (oto.ini; CV, VCV or CVVC, single- or
multi-pitch). Pure-vowel aliases (あ, a あ, - い, ...) are found with the UST
lyric parser and their steady part is analysed.
"""
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from . import tract, vowels
from .formants import formants
from .synth import Controls, estimate_f0, render

VOICES = os.path.join(os.path.dirname(__file__), "data", "voices")
# Japanese vowels in the symbols the UST importer uses, with the base vowel
# whose rounding prior the fitter starts from
JA = {'a_"': "a", "i": "i", "M": "M", "e_o": "e", "o_o": "o"}
PRIOR_SD = np.array([0.15, 0.10, 0.08])   # log-formant spread of the vowel prior
PRIOR_WEIGHT = 4.0       # dB^2 per prior standard deviation squared
MIN_SAMPLES = 2          # a vowel needs this many samples to be an anchor (a C+V
                         # bank records each vowel once, under ~3 aliases)
BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]


# ---------------------------------------------------------------------------
# Collecting vowel samples
# ---------------------------------------------------------------------------

def _read_oto(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("cp932", errors="replace")


# English UTAU banks: ARPAbet monophthongs and VOCALOID/X-SAMPA vowels
ARPABET = {"aa": "A", "ae": "{", "ah": "V", "ao": "O", "eh": "E", "er": "3`",
           "ih": "I", "iy": "i", "uh": "U", "uw": "u", "ax": "@"}
XSAMPA_EN = {"i:": "i", "u:": "u", "@r": "3`", "3r": "3`"}
_PITCH = __import__("re").compile(r"^(.*?)([A-G]#?\d|_[A-Za-z]+|\d+)?$")


def table_x(table, tok):
    """A user table's X-SAMPA for one alias token, or None. Tries the token
    as written, pitch-suffix-stripped ('aa3' -> 'aa') and sub-bank-stripped
    ('か_強' -> 'か'), each also lower-case, in that order."""
    import re
    t = tok.lstrip("-")
    m = _PITCH.match(t)
    cands = [t, m.group(1) or ""]
    if "_" in t:
        cands.append(re.sub(r"_.*$", "", t))
    for c in dict.fromkeys(cands):
        if not c:
            continue
        if c in table:
            return table[c]
        low = c.lower()
        if low != c and low in table:
            return table[low]
    return None


def vowel_from_alias(alias, table=None):
    """Pure-vowel X-SAMPA symbol for an oto alias, or None. Handles Japanese
    kana (via the UST lyric parser), ARPAbet ('- aa A#3', 'aa aa') and
    X-SAMPA ('- @', '3 A'). `table` (a voice's user phoneme table) is tried
    first: the last alias token mapped through it must be exactly one phone,
    and that phone decides the vowel."""
    import re
    from .ust import lyric_to_phones
    if table:
        toks = [t for t in alias.split() if t]
        x = table_x(table, toks[-1]) if toks else None
        if x is not None:
            try:
                from .phonemes import parse
                ph = [s for s, _ in parse(x, defaults=False)]
            except ValueError:
                ph = []
            if len(ph) == 1:
                from .phonemes import phone
                try:
                    if phone(ph[0]).kind == "vowel":
                        return ph[0]
                except ValueError:
                    pass
                return None     # a consonant table entry: not a vowel sample
            return None                 # a table entry must map to one phone
    if re.search(r"[ぁ-ゖァ-ヺ]", alias):          # Japanese kana aliases
        kind, ph = lyric_to_phones(alias)
        return ph[0] if kind == "sing" and len(ph) == 1 and ph[0] in JA else None
    toks = [t for t in alias.replace("_", " ").split() if t]
    toks = [t for t in toks if not __import__("re").fullmatch(r"[A-G]#?\d|[A-Z]?\d|S|B|P", t)]
    if not toks:
        return None
    t = toks[-1].lstrip("-")
    t = _PITCH.match(t).group(1) or t
    if len(toks) > 2:
        return None                     # VCC/CV clusters: not a pure vowel
    if len(toks) == 2 and toks[0].lstrip("-") not in ("",) and not _is_vowel_token(toks[0], table):
        return None                     # C V: a consonant before it
    if len(toks) == 2 and toks[0] in ("a", "i", "u", "e", "o", "n", "N") and t in ("y",):
        return None                     # Japanese VC "a y": the glide, not the vowel [y]
    if t.lower() in ARPABET:
        return ARPABET[t.lower()]
    if t in XSAMPA_EN:
        return XSAMPA_EN[t]
    if t in vowels.TABLE and not t.isdigit():   # bare digits are usually
        return t                                # variant numbers, not ɨ ø ɜ
    return None


def _is_vowel_token(t, table=None):
    t = t.lstrip("-")
    if table and (t in table or t.lower() in table):
        return True
    return t == "" or t.lower() in ARPABET or t in XSAMPA_EN or t in vowels.TABLE


# bank folders holding another voice quality than the singer's normal voice
# (tarou: "G3 Soft", "E5 Power Falsetto", "Obsession C4", extras with vocal
# fry). Fitted together with the normal folders they made the voice breathy
# and averaged qualities that never occur together.
QUALITY_SKIP = __import__("re").compile(
    r"soft|whisper|breath|power|growl|fry|scream|belt|obsession|omake|extra|bonus|kire|vcv_?test",
    __import__("re").I)


def normal_quality(rel_folder):
    """True for a bank folder of the singer's normal voice quality."""
    return not QUALITY_SKIP.search(rel_folder or "")


def banks(bank):
    """A bank folder or a list of them (one voice recorded in several banks)."""
    return list(bank) if isinstance(bank, (list, tuple)) else [bank]


def dataset_pairs(folder):
    """A DiffSinger-style dataset folder: (wav, lab) pairs where each .lab sits
    beside its .wav (HTS phone labels). Empty when the folder is not one — an
    OpenUtau voicebank has oto.ini instead, and is not a dataset."""
    folder = str(folder)
    if glob.glob(os.path.join(folder, "**", "oto.ini"), recursive=True):
        return []
    pairs = []
    for wav in sorted(glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True)):
        lab = os.path.splitext(wav)[0] + ".lab"
        if os.path.exists(lab):
            pairs.append((wav, lab))
    return pairs


def is_dataset_folder(folder):
    return bool(dataset_pairs(folder))


def dataset_lang(pairs):
    """'ja' when the labels use the Japanese convention (uppercase N, A, I,
    U, E, O tokens survive read_lab), else 'en' (ARPAbet/X-SAMPA)."""
    from . import labels as L
    toks = set()
    for _, lab in pairs[:20]:
        try:
            toks.update(tok for _, _, tok in L.read_lab(lab))
        except (OSError, ValueError):
            continue
    return "ja" if toks & L.KEEP_CASE else "en"


def scan(bank, folder=None, table=None):
    """Alias census for a bank, without reading any audio: how many distinct
    oto aliases resolve to a pure vowel, to a CV (consonant + vowel), or to
    nothing. `tokens` counts the last alias token of every alias that
    resolved to nothing — the things a user phoneme table could fix."""
    from . import consprint
    otos = sorted(glob.glob(os.path.join(bank, "**", "oto.ini"), recursive=True),
                  key=lambda o: (o.count(os.sep), o))     # main folder first
    if folder:
        otos = [o for o in otos if folder in o]
    counts = {}
    for oto in otos:
        for line in _read_oto(oto).splitlines():
            if "=" not in line:
                continue
            wav, rest = line.split("=", 1)
            parts = rest.split(",")
            if len(parts) < 6 or not wav:
                continue
            alias = parts[0].strip()
            if alias:
                counts[alias] = counts.get(alias, 0) + 1
    out = {"vowel": {}, "cv": {}, "other": {}, "tokens": {}}
    for alias, n in sorted(counts.items()):
        v = vowel_from_alias(alias, table)
        if v is not None:
            out["vowel"][alias] = v
            continue
        cv = consprint.cv_from_alias(alias, table)
        if cv is not None:
            out["cv"][alias] = cv
            continue
        out["other"][alias] = n
        t_last = "?"
        for t in reversed([t for t in alias.split() if t]):
            tt = _PITCH.match(t.lstrip("-")).group(1) or ""
            if tt.strip("-"):
                t_last = tt
                break
        out["tokens"][t_last] = out["tokens"].get(t_last, 0) + n
    return out


def collect(bank, folder=None, per_vowel=40, table=None):
    """{vowel symbol: [(signal, fs, source), ...]} of steady vowel stretches,
    from one bank or several (pooled). Without `folder`, only folders of the
    normal voice quality are used. `table` (a user phoneme table) maps the
    bank's own alias conventions onto the vowels."""
    out = {}
    for b in banks(bank):
        for v, lst in _collect_one(b, folder, per_vowel, table).items():
            out.setdefault(v, []).extend(lst)
    return {k: v for k, v in out.items() if len(v) >= MIN_SAMPLES}


def _collect_one(bank, folder=None, per_vowel=40, table=None):
    if str(bank).startswith("singing:"):        # labelled singing (singdata.py)
        from . import singdata
        name, part, rng = singdata.parse_source(bank)
        return singdata.collect(name, per_vowel, part=part, f0_range=rng)
    out = {}
    otos = sorted(glob.glob(os.path.join(bank, "**", "oto.ini"), recursive=True))
    if folder:
        otos = [o for o in otos if folder in o]
    else:
        otos = [o for o in otos if normal_quality(os.path.relpath(os.path.dirname(o), bank))]
    cache = {}
    for oto in otos:
        root = os.path.dirname(oto)
        for line in _read_oto(oto).splitlines():
            if "=" not in line:
                continue
            wav, rest = line.split("=", 1)
            parts = rest.split(",")
            if len(parts) < 6 or not wav:
                continue
            alias = parts[0]
            v = vowel_from_alias(alias, table)
            if v is None:
                continue
            out.setdefault(v, [])
            if len(out[v]) >= per_vowel:
                continue
            try:
                off, cons, cut, pre = (float(x or 0) for x in parts[1:5])
            except ValueError:
                continue
            fn = os.path.join(root, wav)
            if fn not in cache:              # file info only, never the audio
                if not os.path.exists(fn):
                    continue
                info = sf.info(fn)
                cache[fn] = (info.samplerate, info.frames)
            fs, frames = cache[fn]
            start = (off + max(pre, cons) + 30) / 1000
            end = (off + abs(cut)) / 1000 if cut < 0 else frames / fs - cut / 1000
            end = min(end, start + 0.30)
            if end - start < 0.12:
                continue
            seg, _ = sf.read(fn, start=int(start * fs), stop=int(end * fs),
                             always_2d=True, dtype="float32")
            seg = seg.mean(1).astype(np.float64)
            if np.sqrt(np.mean(seg ** 2)) < 1e-3:
                continue
            out[v].append((seg, fs, f"{os.path.relpath(fn, bank)} [{alias}]"))
    return out


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------

def measure(x, fs, max_formant=None):
    """Formants (F1-F4), F0, H1-H2, HNR and band levels of a steady vowel."""
    f0s = [estimate_f0(x[i:i + 2048], fs, fmin=60, fmax=900)
           for i in range(0, max(len(x) - 2048, 1), 1024)]
    f0 = float(np.nanmedian(f0s)) if np.isfinite(f0s).any() else np.nan
    if max_formant is None:
        max_formant = 5500.0 if (np.isfinite(f0) and f0 > 170) else 5000.0
    F, _ = formants(x, fs, max_formant, 5)
    F = np.atleast_1d(F)                  # all-NaN (silent) input gives a scalar
    n = min(len(x), 8192)
    seg = x[len(x) // 2 - n // 2:len(x) // 2 + n // 2]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / fs)

    def harm(k):
        m = (f > k * f0 * 0.9) & (f < k * f0 * 1.1)
        return 20 * np.log10(S[m].max() + 1e-12) if m.any() else np.nan

    h1h2 = harm(1) - harm(2) if np.isfinite(f0) else np.nan
    # HNR from the normalised autocorrelation at the period
    r = []
    if np.isfinite(f0):
        T = int(round(fs / f0))
        for i in range(0, len(x) - 3 * T, T):
            a, b = x[i:i + 2 * T], x[i + T:i + 3 * T]
            den = np.sqrt(np.sum(a * a) * np.sum(b * b))
            if den > 0:
                r.append(np.sum(a * b) / den)
    rr = np.clip(np.median(r) if r else np.nan, 1e-3, 0.9999)
    hnr = 10 * np.log10(rr / (1 - rr))
    P = S ** 2
    tot = P[(f > 0) & (f < 8000)].sum()
    bands = [10 * np.log10(P[(f >= a) & (f < b)].sum() / tot + 1e-12) for a, b in BANDS]
    return dict(F=[float(v) for v in F[:4]], f0=f0, h1h2=float(h1h2), hnr=float(hnr),
                bands=[float(b) for b in bands])


def analyse(samples):
    """Median measurements per vowel."""
    res = {}
    for v, lst in samples.items():
        ms = [measure(x, fs) for x, fs, _ in lst]
        res[v] = dict(
            n=len(ms),
            F=[float(np.nanmedian([m["F"][k] for m in ms])) for k in range(4)],
            f0=float(np.nanmedian([m["f0"] for m in ms])),
            h1h2=float(np.nanmedian([m["h1h2"] for m in ms])),
            hnr=float(np.nanmedian([m["hnr"] for m in ms])),
            bands=[float(np.nanmedian([m["bands"][k] for m in ms])) for k in range(len(BANDS))])
    return res


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

# --- spectral envelope from harmonics -------------------------------------

def harmonics(x, fs, fmax=5000.0):
    """(frequencies, levels dB) of the harmonics of a steady vowel: each one
    samples the vocal tract's response, so many of them at different pitches
    trace the envelope without picking formants."""
    f0s = [estimate_f0(x[i:i + 2048], fs, fmin=60, fmax=900)
           for i in range(0, max(len(x) - 2048, 1), 1024)]
    if not np.isfinite(f0s).any():
        return np.zeros(0), np.zeros(0)
    f0 = float(np.nanmedian(f0s))
    n = min(len(x), 8192)
    seg = x[len(x) // 2 - n // 2:len(x) // 2 + n // 2]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 4 * len(seg)))
    f = np.fft.rfftfreq(4 * len(seg), 1 / fs)
    fr, lv = [], []
    k = 1
    while k * f0 < fmax:
        m = (f > (k - 0.3) * f0) & (f < (k + 0.3) * f0)
        i = np.argmax(S * m)
        fr.append(f[i])
        lv.append(20 * np.log10(S[i] + 1e-12))
        k += 1
    lv = np.array(lv)
    return np.array(fr), lv - lv.max()


def pooled_harmonics(lst):
    F, L, G = [], [], []
    for gi, (x, fs, _) in enumerate(lst):
        f, l = harmonics(x, fs)
        F.append(f)
        L.append(l)
        G.append(np.full(len(f), gi))
    return np.concatenate(F), np.concatenate(L), np.concatenate(G)


def tract_response(areas, f, scale, pharynx=1.0):
    """|U_lips/U_glottis| x radiation (dB) on the simulator's grid, with
    yielding walls (they raise F1 in the simulator, as in real tracts)."""
    from .constants import RHO, C, WALL_M, WALL_R, WALL_K
    n, sec = vowels.sim_grid(scale)
    A = np.maximum(tract.resample(tract.warp(areas, pharynx), n), 1e-4)
    w = 2 * np.pi * np.asarray(f, float)
    M = np.zeros((len(w), 2, 2), complex)
    M[:, 0, 0] = M[:, 1, 1] = 1.0
    for a in A:
        k = w / C - 1j * 0.0025 * np.sqrt(np.maximum(w, 1.0) / 1000.0) / np.sqrt(a)
        Z0 = RHO * C / a
        ch, sh = np.cos(k * sec), np.sin(k * sec)
        T = np.empty_like(M)
        T[:, 0, 0] = ch
        T[:, 0, 1] = 1j * Z0 * sh
        T[:, 1, 0] = 1j * sh / Z0
        T[:, 1, 1] = ch
        Sw = 2 * np.sqrt(np.pi * a) * sec                      # wall surface
        Yw = Sw / (WALL_R + 1j * w * WALL_M + WALL_K / (1j * w))
        Wm = np.zeros_like(M)
        Wm[:, 0, 0] = Wm[:, 1, 1] = 1.0
        Wm[:, 1, 0] = Yw
        M = M @ T @ Wm
    ZL = tract.radiation_impedance(A[-1], w)
    H = 1.0 / (M[:, 1, 0] * ZL + M[:, 1, 1])
    return 20 * np.log10(np.abs(H) * w + 1e-12)


def envelope_cost(areas, F, L, G, scale, pharynx=1.0):
    """dB misfit after removing a smooth source spectrum (quadratic in
    log-frequency) and a level offset per sample."""
    Hm = tract_response(areas, F, scale, pharynx)
    r = L - Hm
    lf = np.log2(F / 500.0)
    ng = int(G.max()) + 1
    X = np.column_stack([np.eye(ng)[G], lf, lf ** 2])
    coef, *_ = np.linalg.lstsq(X, r, rcond=None)
    res = r - X @ coef
    return float(np.mean(res ** 2)), coef


def fit_scale(samples):
    """Tract length whose generic vowels best fit the harmonic envelopes."""
    pooled = {v: pooled_harmonics(lst) for v, lst in samples.items()}
    best = None
    for sc in np.arange(0.70, 1.16, 0.02):
        err = sum(envelope_cost(tract.vowel(v), *pooled[v], sc)[0] for v in pooled)
        if best is None or err < best[1]:
            best = (float(sc), err)
    return round(best[0], 2), pooled


def _fit_vowel_job(args):
    from scipy.optimize import minimize
    v, (F, L, G), scale = args
    base = JA.get(v) or vowels.split_diacritics(v)[0]
    gen = vowels.fitted().get(base, {}).get("params")
    starts = [dict(gen)] if gen else []
    starts += [dict(pharynx=ph, centre=c, constriction=con, width=5.0, base=3.0,
                    lips=1.0, lip_len=1.2, pharynx_end=7.0)
               for c in (8.0, 12.0) for ph in (1.0, 4.0) for con in (0.4, 1.5)]

    # prior: where this vowel's formants sit for a tract of this length (the
    # generic vowel); the data can move it, but must pay for it
    grid = vowels.sim_grid(scale)
    prior = np.log(_generic_formants(v, grid)[:3])

    def cost(z):
        p = vowels._to_params(z)
        A = vowels.shape(p)
        c, _ = envelope_cost(A, F, L, G, scale)
        Fm = vowels.resonances(A, 3, grid=grid)
        if len(Fm) == 3:
            c += PRIOR_WEIGHT * float(np.sum(((np.log(Fm) - prior) / PRIOR_SD) ** 2))
        else:
            c += 1e3
        return c + 0.5 * max(0.0, np.log(0.3 / p["constriction"])) ** 2

    best = None
    for st in starts:
        r = minimize(cost, vowels._from_params(st), method="Nelder-Mead",
                     options=dict(maxiter=600, xatol=1e-3, fatol=1e-4))
        if best is None or r.fun < best.fun:
            best = r
    p = {k: round(float(x), 4) for k, x in vowels._to_params(best.x).items()}
    return v, p, float(np.sqrt(best.fun))


CHART_SD = dict(front=0.25, open=0.2, round=0.2)   # prior spread around the canonical position


def chart_prior(p, sym):
    """Squared distance (in prior SDs) of a chart position from where the
    vowel symbol sits on the chart."""
    c = vowels.canonical_position(sym)
    return float(sum(((p[k] - c[k]) / sd) ** 2 for k, sd in CHART_SD.items()))


def chart_grid(scale, n=9, pharynx=1.0):
    """[(position, (F1, F2))] over the chart, for a tract of this length and
    pharynx proportion."""
    grid = vowels.sim_grid(scale)
    out = []
    for f in np.linspace(0.02, 0.98, n):
        for o in np.linspace(0.02, 0.98, n):
            for r in (0.02, 0.5, 0.98):
                p = dict(front=float(f), open=float(o), round=r)
                F = vowels.resonances(tract.warp(vowels.shape(p), pharynx), 2, grid=grid)
                if len(F) == 2:
                    out.append((p, F))
    return out


def position_from_formants(F, sym, grid_rows):
    """Chart position whose formants are nearest the measured F1, F2 (log),
    with the symbol's canonical position as a weak tie-breaker."""
    F = np.asarray(F[:2], float)
    if not np.all(np.isfinite(F)):
        return vowels.canonical_position(sym)
    return min(grid_rows, key=lambda r: float(np.sum((np.log(r[1] / F) / 0.08) ** 2))
               + 0.25 * chart_prior(r[0], sym))[0]


def _fit_chart_job(args):
    """First-pass chart position of a vowel: start where its measured
    formants put it, then fit the harmonic envelope (position + rounding
    only), paying for distance from the symbol's canonical position."""
    from scipy.optimize import minimize
    v, (F, L, G), scale, start, pharynx = args
    sym = v                      # with diacritics: a_" sits nearer the centre
    starts = [start, vowels.canonical_position(sym)]

    def cost(z):
        p = vowels._to_params(z)
        c, _ = envelope_cost(vowels.shape(p), F, L, G, scale, pharynx)
        return c + PRIOR_WEIGHT * chart_prior(p, sym)

    best = None
    for st in starts:
        r = minimize(cost, vowels._from_params(st), method="Nelder-Mead",
                     options=dict(maxiter=300, xatol=1e-3, fatol=1e-4))
        if best is None or r.fun < best.fun:
            best = r
    p = {k: round(float(x), 4) for k, x in vowels._to_params(best.x).items()}
    return v, p, float(np.sqrt(best.fun))


def fit_vowels(pooled, scale, meas=None, pharynx=1.0, pool=None):
    """{vowel: (chart position, misfit incl. prior)}."""
    from .parallel import pool as Pool
    rows = chart_grid(scale, pharynx=pharynx)
    jobs = []
    for v in pooled:
        F = (meas or {}).get(v, {}).get("F") or [np.nan, np.nan]
        jobs.append((v, pooled[v], scale, position_from_formants(F, v, rows), pharynx))
    if pool is not None:
        res = pool.map(_fit_chart_job, jobs)
    else:
        with Pool(len(jobs)) as pl:
            res = pl.map(_fit_chart_job, jobs)
    return {v: (p, rms) for v, p, rms in res}


ANATOMY_SCALES = (0.94, 1.0, 1.06, 1.12, 1.18)           # x the uniform-fit tract length
ANATOMY_PHARYNX = (0.7, 0.8, 0.9, 1.0, 1.1)    # pharynx/mouth proportion


def fit_anatomy(pooled, scale, meas, log=print):
    """Tract length and pharynx proportion under which the canonical vowel
    shapes (as chart positions) best explain all the anchors' envelopes."""
    from .parallel import pool as Pool
    best = None
    with Pool() as pool:
        for ks in ANATOMY_SCALES:
            sc = round(scale * ks, 3)
            for ph in ANATOMY_PHARYNX:
                fits = fit_vowels(pooled, sc, meas, ph, pool)
                tot = float(np.mean([r ** 2 for _, r in fits.values()]))
                log(f"  length {sc:.3f} pharynx x{ph:.1f}: misfit {np.sqrt(tot):.2f}")
                if best is None or tot < best[0]:
                    best = (tot, sc, ph, fits)
    return best[1], best[2], best[3]


def _sim_error(prof, fits, scale, pharynx, samples):
    """Mean simulator harmonic error of fitted chart positions under the
    profile's source (the truth the tube-model misfit only approximates)."""
    from . import vowelfit
    src = dict(prof.source, pharynx=pharynx, register=prof.source.get("register", 0.0))
    errs = []
    for v, (p, _) in fits.items():
        g = vowelfit.group(vowelfit.references(samples[v]))
        if g:
            errs.append(vowelfit.error(vowels.shape(p), scale, src, g, prof.f0))
    return float(np.mean(errs)) if errs else np.inf


def inverse_candidates(pooled, samples, log=print):
    """Anatomy + chart-position fits seeded by the learned inverse model
    (nlsf/inverse.py): its voice-level tract length and pharynx (pooled over
    every sample, precision-weighted) and per-vowel positions, refined by one
    chart fit, and by a 3x3 anatomy grid around it. [] without a model."""
    from . import inverse, vowelfit
    from .parallel import pool as Pool
    if not os.path.exists(inverse.MODEL):
        return []
    preds = {v: [inverse.predict(h) for x, fs, _ in lst for h in [vowelfit.reference(x, fs)] if h is not None]
             for v, lst in samples.items()}
    preds = {v: ps for v, ps in preds.items() if ps}
    if not preds:
        return []

    def comb(ps, k):
        m = np.array([q[k][0] for q in ps])
        w = 1 / np.array([q[k][1] for q in ps]) ** 2
        return float(np.sum(w * m) / w.sum())
    allp = [q for ps in preds.values() for q in ps]
    sc, ph = round(comb(allp, "scale"), 3), round(comb(allp, "pharynx"), 3)
    starts = {v: {k: float(np.clip(comb(ps, k), 0.02, 0.98)) for k in vowels.CHART_KEYS}
              for v, ps in preds.items()}
    for v in pooled:
        starts.setdefault(v, vowels.canonical_position(v))
    out = []
    with Pool() as pool:
        best = None
        for ks in (0.97, 1.0, 1.03):
            for kp in (0.92, 1.0, 1.08):
                s_, p_ = round(sc * ks, 3), round(ph * kp, 3)
                res = pool.map(_fit_chart_job, [(v, pooled[v], s_, starts[v], p_) for v in pooled])
                f = {v: (q, r) for v, q, r in res}
                if ks == 1.0 and kp == 1.0:
                    out.append(("inverse + one fit", s_, p_, f))
                tot = float(np.mean([r ** 2 for _, r in f.values()]))
                if best is None or tot < best[0]:
                    best = (tot, s_, p_, f)
    out.append(("inverse + 3x3 grid", best[1], best[2], best[3]))
    log(f"  inverse model: length {sc:.3f}, pharynx x{ph:.2f}")
    return out


def predict_chart(anchors):
    """Chart positions for every X-SAMPA vowel: its canonical position moved
    by the anchors' displacements from theirs (inverse-distance weighted,
    shrinking to no move far from any anchor)."""
    disp = []
    for a, p in anchors.items():
        c = vowels.canonical_position(a)
        disp.append((np.array([c["front"], c["open"]]),
                     np.array([p[k] - c[k] for k in vowels.CHART_KEYS])))
    out = {}
    for sym in vowels.TABLE:
        if sym in anchors:
            continue
        c = vowels.canonical_position(sym)
        xy = np.array([c["front"], c["open"]])
        w = np.array([1.0 / (np.sum((xy - a) ** 2) + 0.05) for a, _ in disp])
        d = sum(wi * di for wi, (_, di) in zip(w, disp)) / (w.sum() + 2.0)
        out[sym] = {k: round(float(np.clip(c[k] + dk, vowels.EDGE, 1 - vowels.EDGE)), 4)
                    for k, dk in zip(vowels.CHART_KEYS, d)}
    return out


ONSET = 0.06          # s: lung pressure ramps up like a score's breath-in


def _render_vowel(area, scale, f0, source, dur):
    vib = lambda t: f0 * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))
    lung = source.get("lung", 1.0)
    # smooth onset, as in scores: settings that only oscillate after a sudden
    # kick (hysteresis near the phonation threshold) are not usable
    return render(dur, Controls(f0=vib, area=area, tract_scale=scale, pitch_lock=True,
                                lung_pressure=lambda t: lung * np.clip(t / ONSET, 0, 1),
                                adduction=source.get("adduction", 0.02),
                                taper=source.get("taper", 0.002),
                                aspiration=source.get("aspiration", 1.0),
                                register=source.get("register", 0.0),
                                velum=source.get("velum", 0.0),
                                epilarynx=source.get("epilarynx"),
                                hf_loss=source.get("hf_loss"),
                                wall_loss=source.get("wall"),
                                asp_cutoff=source.get("asp_cutoff"),
                                pharynx=source.get("pharynx", 1.0),
                                chain_eq=source.get("chain_eq")), seed=1)


def voiced_fraction(ag, fs):
    fr = [np.isfinite(estimate_f0(ag[i:i + 2048], fs, fmin=60, fmax=1200))
          for i in range(0, len(ag) - 2048, 1024)]
    return float(np.mean(fr)) if fr else 0.0


def synth_harmonics(area, scale, f0, source, dur=0.9):
    r = _render_vowel(area, scale, f0, source, dur)
    return r.audio[int(0.3 * r.fs):], r.fs


def synth_measure(area, scale, f0, source, dur=0.9):
    r = _render_vowel(area, scale, f0, source, dur)
    m = measure(r.audio[int(0.3 * r.fs):], r.fs, 5500.0 if f0 > 170 else 5000.0)
    m["voiced"] = voiced_fraction(r.ag[int(0.15 * r.fs):], r.fs)
    return m


def _source_job(args):
    area, scale, f0, src = args
    return src, synth_measure(area, scale, f0, src, dur=0.8)


def holds_pitch(area, scale, f0, source, dur=1.2):
    """Fraction of 40 ms windows (after the onset) sung within 150 cents of
    f0. Below 1 the settings crack or flutter on this vowel."""
    from .periodic import repeats_at
    r = _render_vowel(area, scale, f0, source, dur)
    ag, fs = r.ag, r.fs
    ok = [np.ptp(ag[i:i + 2400]) > 1e-3 and repeats_at(ag[i:i + 2400], fs, f0)[0]
          for i in range(int(0.3 * fs), len(ag) - 2400, 441)]
    return float(np.mean(ok)) if ok else 0.0


def _holds_job(args):
    key, area, scale, f0, src = args
    return key, holds_pitch(area, scale, f0, src)


def close_vowels(shapes, scale, n=2):
    """The n fitted vowels with the lowest F1 (most prone to cracking when
    the voice sings above F1)."""
    f1 = {v: vowels.resonances(vowels.shape(p), 1, grid=vowels.sim_grid(scale))
          for v, p in shapes.items()}
    f1 = {v: float(r[0]) if len(r) else 1e9 for v, r in f1.items()}
    return sorted(f1, key=f1.get)[:n]


def fit_source(meas, shapes, scale, log=None):
    """Search glottal settings and register (0 chest, 1 falsetto) so the
    synthesized /a/ matches the recorded H1-H2, HNR and spectral tilt, and
    the close vowels hold their pitch without cracking."""
    from .parallel import pool as Pool
    v = 'a_"' if 'a_"' in meas else next(iter(meas))
    m = meas[v]
    area = vowels.shape(shapes[v])
    f0 = m["f0"]
    def err(sm):
        if sm.get("voiced", 1.0) < 0.95:      # must phonate on its own
            return 1e9
        e = ((sm["h1h2"] - m["h1h2"]) / 3) ** 2 + ((sm["hnr"] - m["hnr"]) / 4) ** 2
        e += sum(((a - b) / 4) ** 2 for a, b in zip(sm["bands"][1:], m["bands"][1:]))
        return e if np.isfinite(e) else 1e9

    # coarse grid from pressed/bright to soft/breathy, in both registers ...
    # (falsetto keeps a small gap, see score.FALSETTO_ADD)
    from .score import FALSETTO_ADD
    adds = {0.0: (-0.01, 0.02, 0.05, 0.08), 1.0: (0.02, 0.04, 0.06)}
    grid = [dict(adduction=a, taper=t, aspiration=asp, lung=l, register=r)
            for r in (0.0, 1.0)
            for a in adds[r] for t in (0.001, 0.003, 0.006, 0.01)
            for asp in (0.5, 1.5, 4.0) for l in (0.6, 0.9, 1.2)]
    with Pool() as pool:
        res = pool.map(_source_job, [(area, scale, f0, s) for s in grid])
        res.sort(key=lambda r: err(r[1]))
        # ... then refine around the best few with a local grid
        local = []
        for src, _ in res[:4]:
            for da in (-0.015, 0.0, 0.015):
                for ft in (0.7, 1.0, 1.4):
                    for fa in (0.6, 1.0, 1.6):
                        lo, hi = FALSETTO_ADD if src["register"] else (-0.03, 0.09)
                        local.append(dict(adduction=round(float(np.clip(src["adduction"] + da, lo, hi)), 4),
                                          taper=round(min(src["taper"] * ft, 0.012), 5),
                                          aspiration=round(min(src["aspiration"] * fa, 5.0), 3),
                                          lung=src["lung"], register=src["register"]))
        res += pool.map(_source_job, [(area, scale, f0, s) for s in local])
        res.sort(key=lambda r: err(r[1]))
        # the best match that also holds the close vowels steady
        close = [c for c in close_vowels(shapes, scale) if c != v]
        # the 8 best matches in each register, in order of match
        cands, per = [], {0.0: 0, 1.0: 0}
        for r in res:
            g = r[0]["register"]
            if err(r[1]) < 1e9 and per[g] < 8:
                cands.append(r)
                per[g] += 1
        tried = []
        for k in range(0, len(cands), 4):
            batch = cands[k:k + 4]
            jobs = [(i, vowels.shape(shapes[c]), scale, f0, src)
                    for i, (src, _) in enumerate(batch) for c in close]
            held = {}
            for i, h in pool.map(_holds_job, jobs):
                held[i] = min(held.get(i, 1.0), h)
            for i, (src, sm) in enumerate(batch):
                tried.append((held.get(i, 1.0), src, sm))
                if held.get(i, 1.0) >= 0.97:
                    return src, sm
                if log:
                    log(f"  rejected {src}: {', '.join(close)} hold pitch only "
                        f"{held[i] * 100:.0f}% of the time")
    if not tried:
        return min(res, key=lambda r: err(r[1]))
    h, src, sm = max(tried, key=lambda r: r[0])     # the steadiest of the best
    if log:
        log(f"  no setting held every close vowel; using the steadiest ({h * 100:.0f}%)")
    return src, sm


def refit_source(prof, log=print):
    """Refit a profile's glottal settings and register from its stored
    measurements (no voicebank needed)."""
    anchors = prof.model.get("anchors") or list(prof.measured)
    shapes = {v: prof.vowels[v] for v in anchors if v in prof.vowels}
    meas = {v: prof.measured[v] for v in shapes if v in prof.measured}
    log(f"refitting voice source of {prof.name} at {prof.f0:.0f} Hz ...")
    old = dict(prof.source)
    prof.source, sm = fit_source(meas, shapes, prof.tract_scale, log)
    log(f"source: {old} -> {prof.source}")
    for v in shapes:
        if v in prof.synthesized and v in meas:
            prof.synthesized[v]["synth"] = synth_measure(
                vowels.shape(shapes[v]), prof.tract_scale, meas[v]["f0"], prof.source)
    return prof


def _json_safe(obj):
    """Replace non-finite floats (NaN, +/-inf) with None: Python's json
    writes them as bare NaN/Infinity tokens, which strict JSON readers
    such as .NET's System.Text.Json reject."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


@dataclass
class Profile:
    name: str
    tract_scale: float
    vowels: dict                        # symbol -> tube params
    source: dict                        # adduction, taper, aspiration, lung
    f0: float
    measured: dict = field(default_factory=dict)
    synthesized: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)          # vowel-space map
    consonants: dict = field(default_factory=dict)     # symbol -> shift/noise
    refinement: dict = field(default_factory=dict)     # analysis-by-synthesis report
    stability: dict = field(default_factory=dict)      # register -> vowel -> cracking MIDI notes
    layers: list = field(default_factory=list)         # per pitch layer: f0, register, source, vowels
    autopitch: dict = field(default_factory=dict)      # pitch style, measured from singing (autopitch.py)

    def save(self):
        os.makedirs(VOICES, exist_ok=True)
        path = os.path.join(VOICES, f"{self.name}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(_json_safe(self.__dict__), fh, indent=1, ensure_ascii=False)
        return path


def load(name):
    path = name if name.endswith(".json") else os.path.join(VOICES, f"{name}.json")
    with open(path, encoding="utf-8") as fh:
        return Profile(**json.load(fh))


def available():
    return sorted(os.path.splitext(os.path.basename(p))[0]
                  for p in glob.glob(os.path.join(VOICES, "*.json")))


def apply(profile):
    """Make a profile's vowel shapes (and consonant adjustments) the active
    ones; None restores the generic voice."""
    vowels.set_profile(profile.vowels if profile else None,
                       profile.consonants if profile else None)
    vowels.set_layers(profile.layers if profile else None)


def _generic_formants(sym, grid):
    """Formants of the generic (non-profile) shape for a vowel symbol."""
    saved = dict(vowels.PROFILE)
    vowels.PROFILE.clear()
    try:
        return vowels.resonances(tract.vowel(sym), 3, grid=grid)
    finally:
        vowels.PROFILE.update(saved)


class VowelSpace:
    """Affine map from the generic vowel space to the singer's, in log
    formants, fitted on the measured (anchor) vowels:

        [log F1', log F2'] = A [log F1, log F2] + b      F3' = F3 * exp(c)

    regularised toward the identity (ridge strength chosen by leave-one-out
    error). "If this singer pronounced vowel X, its formants would be
    warp(generic X)." """

    def __init__(self, anchors, grid, lam=None):
        self.grid = grid
        self.syms = list(anchors)
        R = np.array([np.log(_generic_formants(a, grid)[:3]) for a in self.syms])
        S = np.array([np.log(vowels.resonances(vowels.shape(anchors[a]), 3, grid=grid)[:3])
                      for a in self.syms])
        self.R, self.S = R, S
        if lam is None:
            lam = min((0.003, 0.01, 0.03, 0.1, 0.3, 1.0), key=lambda l: self._loo(l)[0])
        self.lam = lam
        self.A, self.b, self.c = self._fit(R, S, lam)
        self.loo = self._loo(lam)[1]

    @staticmethod
    def _fit(R, S, lam):
        n = len(R)
        X = np.column_stack([R[:, :2], np.ones(n)])
        # ridge toward A = I, b = 0: solve for the deviation D = [A - I; b]
        Y = S[:, :2] - R[:, :2]
        reg = lam * n * np.diag([1.0, 1.0, 0.0])
        D = np.linalg.solve(X.T @ X + reg + 1e-9 * np.eye(3), X.T @ Y)
        A = np.eye(2) + D[:2].T
        b = D[2]
        c = float(np.mean(S[:, 2] - R[:, 2]))
        return A, b, c

    def _loo(self, lam):
        errs = {}
        n = len(self.R)
        if n < 3:
            return 0.0, {}
        for i in range(n):
            m = np.arange(n) != i
            A, b, c = self._fit(self.R[m], self.S[m], lam)
            pred = A @ self.R[i, :2] + b
            errs[self.syms[i]] = [float(np.exp(pred[k] - self.S[i, k]) - 1) for k in range(2)]
        return float(np.mean([e[0] ** 2 + e[1] ** 2 for e in errs.values()])), errs

    def predict(self, sym):
        r = np.log(_generic_formants(sym, self.grid)[:3])
        f12 = self.A @ r[:2] + self.b
        return np.exp(np.append(f12, r[2] + self.c))


def _predict_vowel_job(args):
    sym, target, grid, start_params = args
    base = vowels.split_diacritics(sym)[0]
    starts = [dict(p) for p in start_params]
    _, p, c = vowels.fit_one(base, tuple(target), starts=starts, iters=600, grid=grid,
                             weights=(4.0, 4.0, 1.0))
    return sym, p


def space_model(space):
    """Profile model fields of a VowelSpace (none for chart profiles)."""
    if space is None:
        return dict(vowel_model="chart")
    return dict(A=space.A.tolist(), b=space.b.tolist(), c=space.c, ridge=space.lam, loo=space.loo)


def predict_all(anchors, scale, log=print):
    """Fit the vowel-space model on the anchors and predict every X-SAMPA
    vowel for this singer. Returns ({symbol: params}, VowelSpace or None).
    Chart-position anchors predict chart positions (predict_chart)."""
    from .parallel import pool as Pool
    if anchors and all(vowels.is_chart(p) for p in anchors.values()):
        log("predicting the other vowels' chart positions from the anchors' moves")
        return predict_chart(anchors), None
    grid = vowels.sim_grid(scale)
    space = VowelSpace(anchors, grid)
    log(f"vowel-space model from {len(anchors)} anchors (ridge {space.lam:g}): "
        f"F1' = {space.A[0, 0]:.2f}·F1 {space.A[0, 1]:+.2f}·F2 ..., F2' = "
        f"{space.A[1, 0]:+.2f}·F1 {space.A[1, 1]:.2f}·F2 ... (log), F3 x{np.exp(space.c):.3f}")
    for a, e in space.loo.items():
        log(f"  leave-one-out: {a:4s} predicted F1 {100 * e[0]:+.1f}%, F2 {100 * e[1]:+.1f}%")
    jobs = []
    for sym in vowels.TABLE:
        if sym in anchors:
            continue
        gen = vowels.fitted()[sym]["params"]
        near = min(anchors, key=lambda a: np.hypot(*np.subtract(vowels.chart_xy(sym), vowels.chart_xy(
            vowels.split_diacritics(a)[0]))))
        jobs.append((sym, space.predict(sym), grid, [gen, anchors[near]]))
    with Pool() as pool:
        res = pool.map(_predict_vowel_job, jobs)
    out = {s: p for s, p in res}
    return out, space


def envelope_match(samples, shapes, scale, source):
    """Synthesize each fitted vowel at its recorded pitch and compare its
    harmonic envelope with the recording's: rms dB difference (after the
    same per-sample level and smooth-tilt removal) and LPC formants."""
    out = {}
    for v, lst in samples.items():
        f0 = float(np.nanmedian([estimate_f0(x[:4096], fs, fmin=60, fmax=900) for x, fs, _ in lst]))
        x, fs = synth_harmonics(vowels.shape(shapes[v]), scale, f0, source)
        fs_, ls_ = harmonics(x, fs)
        F, L, G = pooled_harmonics(lst[:6])
        # compare the two envelopes on the synth's harmonic frequencies
        real = np.interp(fs_, *zip(*sorted(zip(F, L))))
        d = real - ls_
        lf = np.log2(fs_ / 500.0)
        X = np.column_stack([np.ones_like(lf), lf, lf ** 2])
        c, *_ = np.linalg.lstsq(X, d, rcond=None)
        out[v] = dict(rms_db=float(np.sqrt(np.mean((d - X @ c) ** 2))),
                      synth=measure(x, fs), f0=f0)
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def refine_profile(prof, samples, log=print, budget=400):
    """Analysis-by-synthesis pass (vowelfit.py): refine the anchor vowels
    and the shared source by rendering through the simulator at the
    recordings' pitches, then re-predict the rest of the vowel space from
    the refined anchors. A refined vowel that no longer holds its pitch is
    put back."""
    from . import vowelfit
    anchors = prof.model.get("anchors") or list(prof.measured)
    samples = {v: lst for v, lst in samples.items() if v in anchors}
    old = {v: dict(prof.vowels[v]) for v in anchors}
    old_source = dict(prof.source)
    log("refining vowels through the simulator (analysis by synthesis) ...")
    report = vowelfit.refine(prof, samples, log, budget=budget, rounds=3, source_budget=160)
    scale, f0 = prof.tract_scale, prof.f0
    for v in report:
        if prof.vowels[v] == old[v]:
            continue
        h_new = holds_pitch(vowels.shape(prof.vowels[v]), scale, f0, prof.source)
        if h_new < 0.97:
            h_old = holds_pitch(vowels.shape(old[v]), scale, f0, old_source)
            if h_old > h_new:
                log(f"  {v:4s} refined shape holds pitch only {h_new * 100:.0f}% "
                    f"(was {h_old * 100:.0f}%): kept the previous shape")
                prof.vowels[v] = old[v]
                report[v]["reverted"] = True
    shapes = {v: prof.vowels[v] for v in anchors}
    predicted, space = predict_all(shapes, scale, log)
    prof.vowels.update(predicted)
    prof.vowels.update(shapes)
    prof.model.update(anchors=list(shapes), **space_model(space))
    check = envelope_match(samples, shapes, scale, prof.source)
    for v, c in check.items():
        log(f"  {v:4s} synthesized vs recorded envelope: {c['rms_db']:.1f} dB rms")
    prof.synthesized.update(check)
    prof.refinement = _jsonable(dict(report=report, source_before=old_source,
                                     source_after=prof.source))
    fit_noise(prof, samples, log)
    return prof


def fit_glottal(prof, samples, log=print):
    """LF-style source fit (sourcefit.py): fold settings fitted to the
    recordings' inverse-filtered glottal flow (NAQ, H1*-H2*), then the vowel
    shapes re-refined with that source held fixed, then breath noise."""
    from . import sourcefit, vowelfit
    log("fitting the glottal source to inverse-filtered flow (NAQ, H1*-H2*) ...")
    rep = sourcefit.fit(prof, samples, log)
    sourcefit.report(prof, samples, log)
    if rep.get("kept"):
        anchors = prof.model.get("anchors") or list(prof.measured)
        log("re-refining the vowels with the fitted source ...")
        vr = vowelfit.refine(prof, {v: s for v, s in samples.items() if v in anchors}, log,
                             budget=300, rounds=1, source_budget=0)
        shapes = {v: prof.vowels[v] for v in anchors}
        predicted, space = predict_all(shapes, prof.tract_scale, log)
        prof.vowels.update(predicted)
        prof.vowels.update(shapes)
        prof.model.update(**space_model(space))
        rep["vowels"] = vr
    prof.refinement = dict(prof.refinement or {}, glottal=_jsonable(rep))
    fit_noise(prof, samples, log)
    return rep


def fit_noise(prof, samples, log=print, method=None):
    """Breath noise level and colour from the recordings' noise-to-harmonic
    ratios (noisefit.py), WORLD by default. Kept only if every anchor vowel
    still holds its pitch."""
    from . import hnsep, noisefit
    meths = hnsep.available()
    method = method or ("world" if "world" in meths else None)
    if method is None:
        log("breath noise: no separator found (WORLD or hnsep); skipped")
        return None
    log(f"fitting breath noise to the recordings' noise/harmonic ratios ({method}) ...")
    old = dict(prof.source)
    rep = noisefit.fit(prof, samples, log, method=method)
    for v in prof.model.get("anchors", []):
        if v in prof.vowels and holds_pitch(vowels.shape(prof.vowels[v]), prof.tract_scale,
                                            prof.f0, prof.source) < 0.97:
            log(f"  {v} no longer holds its pitch with this much breath: noise fit not kept")
            prof.source = old
            rep["kept"] = False
            break
    else:
        rep["kept"] = True
        if prof.consonants:
            log("  note: this profile's consonants were fitted with the old breath level; "
                "refit them (voiceprint <bank> --name ... --consonants-only)")
    prof.refinement = dict(prof.refinement or {}, noise=_jsonable(rep))
    return rep


STAB_RANGE = (48, 84)       # C3..C6, MIDI
STAB_HOLD = 1.5             # s per held test note
STAB_BAD = 0.03             # share of a hold allowed to miss before it counts as a crack


def _stab_job(args):
    from .periodic import repeats_at
    from .score import compile_score, parse_score
    from .stream import FRAME_RATE, Voice
    prof, v, midi, reg = args
    hz = 440.0 * 2 ** ((midi - 69) / 12)
    comp = compile_score(parse_score(f"bpm 60\nvoice register={reg}\n{hz:.3f} {STAB_HOLD} {v}\n"),
                         default_profile=prof)
    nf = len(comp.ctrl["f0"])
    ag = Voice(**comp.voice).process(comp.ctrl, nf)["ag"]
    fs, n = 44100, comp.notes[0]
    tf = np.arange(nf) / FRAME_RATE
    ts = np.arange(n.start + 0.25, n.end - 0.1, 0.01)
    bad = 0
    for t in ts:
        i = min(np.searchsorted(tf, t), nf - 1)
        seg = ag[int(t * fs) - 1200:int(t * fs) + 1200]
        bad += not (np.ptp(seg) > 1e-3 and repeats_at(seg, fs, comp.ctrl["f0"][i])[0])
    return reg, v, midi, bad / max(len(ts), 1) > STAB_BAD


def stability_map(prof, log=print):
    """Hold each anchor vowel at every semitone C3..C6 in both registers
    (through the singing path) and record where it cracks. Singing then uses
    the fitted register except where this map says it cracks and the other
    register doesn't (score.register_track)."""
    from .parallel import pool as Pool
    anchors = prof.model.get("anchors") or [v for v in prof.measured if v in prof.vowels]
    # plus the cardinal vowels, which other phoneme sets map to
    anchors = list(anchors) + [v for v in ("a", "e", "i", "o", "u") if v not in anchors]
    jobs = [(prof, v, m, r) for r in (0, 1) for v in anchors for m in range(*STAB_RANGE)]
    log(f"stability map: {len(jobs)} held notes ...")
    with Pool() as pool:
        res = pool.map(_stab_job, jobs, chunksize=4)
    out = {"0": {}, "1": {}, "vowels": anchors}
    for reg, v, m, bad in res:
        if bad:
            out[str(reg)].setdefault(v, []).append(m)
    prof.stability = out
    fit = str(int(round(prof.source.get("register", 0.0))))
    for r in ("0", "1"):
        n = sum(len(x) for x in out[r].values())
        log(f"  {'chest' if r == '0' else 'falsetto'}{' (fitted)' if r == fit else ''}: "
            f"{n} of {len(anchors) * (STAB_RANGE[1] - STAB_RANGE[0])} notes crack"
            + ("".join(f"; {v} {sorted(ms)}" for v, ms in out[r].items()) if n else ""))
    return out


def build(bank, name, folder=None, per_vowel=40, log=print, consonants=False, refine=True,
          table=None):
    samples = collect(bank, folder, per_vowel, table)
    if not samples:
        raise ValueError("no pure-vowel samples found (expected あいうえお aliases in oto.ini; run 'nlsf voiceprint --detect BANK' to see which aliases did not resolve)")
    log("samples: " + ", ".join(f"{v} {len(s)}" for v, s in samples.items()))
    meas = analyse(samples)
    for v, m in meas.items():
        log(f"  {v:4s} F0 {m['f0']:.0f} Hz  H1-H2 {m['h1h2']:+.1f} dB  HNR {m['hnr']:.1f} dB")
    scale, pooled = fit_scale(samples)
    log(f"tract length: {scale:.2f} x 17.5 cm = {17.46 * scale:.1f} cm")
    log("fitting vowel shapes to the harmonic envelopes ...")
    fits = fit_vowels(pooled, scale, meas)
    shapes = {v: p for v, (p, _) in fits.items()}
    for v, (p, rms) in fits.items():
        F = vowels.resonances(vowels.shape(p), 3, grid=vowels.sim_grid(scale))
        log(f"  {v:4s} envelope misfit {rms:.1f} dB, tube formants {'/'.join(f'{x:.0f}' for x in F)}, "
            f"chart front {p['front']:.2f} open {p['open']:.2f} round {p['round']:.2f}")
    log("fitting voice source ...")
    source, _ = fit_source(meas, shapes, scale, log)
    log(f"source: {source} ({'falsetto' if source.get('register') else 'chest'} register)")
    check = envelope_match(samples, shapes, scale, source)
    for v, c in check.items():
        log(f"  {v:4s} synthesized vs recorded envelope: {c['rms_db']:.1f} dB rms")
    log("predicting the rest of the vowel space ...")
    predicted, space = predict_all(shapes, scale, log)
    allv = dict(predicted)
    allv.update(shapes)
    f0 = float(np.nanmedian([m["f0"] for m in meas.values()]))
    model = dict(anchors=list(shapes), **space_model(space))
    prof = Profile(name, scale, allv, source, f0, meas, check, model=model)
    if refine:
        refine_profile(prof, samples, log)
        fit_glottal(prof, samples, log)
    stability_map(prof, log)
    if consonants:
        fit_consonants(prof, banks(bank)[0], folder, log)
    return prof, samples


def fit_consonants(prof, bank, folder=None, log=print):
    """Fit the profile's fricatives, stops and /h/ to the bank (consprint)."""
    from . import consprint
    log("fitting consonants (fricatives, stops, h) ...")
    table = (prof.source.get("phoneme_table") or {}).get("map")
    cs = consprint.collect(bank, folder, table=table)
    if not cs:
        log("  no CV consonant samples found")
        return {}
    log("consonant samples: " + ", ".join(f"{c} {len(s)}" for c, s in sorted(cs.items())))
    prof.consonants = consprint.fit(prof, cs, log)
    return cs


def pitch_pressure(f0, ref_f0, exponent=0.5, cap=2.0):
    """Lung-pressure factor for singing above the pitch a profile was fitted
    at. Phonation threshold pressure rises with pitch (stiffer folds), and
    singers raise breath pressure as they go up; without this a profile
    fitted near its threshold stops voicing on high notes."""
    r = np.asarray(f0, float) / max(float(ref_f0), 1.0)
    return np.clip(r, 1.0, None) ** exponent if cap is None else np.clip(np.clip(r, 1.0, None) ** exponent, 1.0, cap)


def refit_chart(prof, bank, folder=None, per_vowel=40, log=print, chain=False):
    """Refit an existing profile's vowels as vowel-chart positions (see
    vowels.chart_shape): first pass from the measured formants and harmonic
    envelopes, then the analysis-by-synthesis, LF-source, pitch-layer and
    tone passes on top. Consonants and tract length are kept."""
    from . import layerfit, tonefit
    prof.source.pop("chain_eq", None)        # refitted last, on top of everything else
    samples = collect(bank, folder, per_vowel)
    anchors = [v for v in (prof.model.get("anchors") or list(prof.measured)) if v in samples]
    samples = {v: samples[v] for v in anchors}
    meas = analyse(samples)
    pooled = {v: pooled_harmonics(lst) for v, lst in samples.items()}
    log("anatomy (tract length, pharynx proportion) and vowel chart positions ...")
    scale, ph, fits = fit_anatomy(pooled, prof.tract_scale, meas, log)
    # challengers from the learned inverse model; the full simulator decides
    cands = [("grid search", scale, ph, fits)] + inverse_candidates(pooled, samples, log)
    if len(cands) > 1:
        scored = [(_sim_error(prof, f, sc, p_, samples), name, sc, p_, f) for name, sc, p_, f in cands]
        for e, name, sc, p_, _ in scored:
            log(f"  {name:20s} length {sc:.3f} pharynx x{p_:.2f}: simulator error {e:.1f}")
        _, name, scale, ph, fits = min(scored, key=lambda r: r[0])
        log(f"  chose {name}")
    log(f"  -> tract length {scale:.3f} (was {prof.tract_scale}), pharynx x{ph:.2f}")
    prof.tract_scale = scale
    prof.source["pharynx"] = ph
    grid = vowels.sim_grid(prof.tract_scale)
    for v, (p, rms) in fits.items():
        F = vowels.resonances(tract.warp(vowels.shape(p), ph), 3, grid=grid)
        c = vowels.canonical_position(v)
        log(f"  {v:4s} measured F1/F2 {meas[v]['F'][0]:.0f}/{meas[v]['F'][1]:.0f} -> front {p['front']:.2f} "
            f"open {p['open']:.2f} round {p['round']:.2f} (canonical {c['front']:.2f}/{c['open']:.2f}/"
            f"{c['round']:.2f}); tube {'/'.join(f'{x:.0f}' for x in F)}, misfit {rms:.1f} dB")
    shapes = {v: p for v, (p, _) in fits.items()}
    predicted, space = predict_all(shapes, prof.tract_scale, log)
    prof.vowels = dict(predicted, **shapes)
    prof.model.update(anchors=list(shapes), **space_model(space))
    for k in ("A", "b", "c", "ridge", "loo"):
        prof.model.pop(k, None)
    prof.layers = []
    refine_profile(prof, samples, log)
    fit_glottal(prof, samples, log)
    if len(layerfit.discover(bank, prof, log=lambda *a: None)) >= 2:
        layerfit.fit(prof, bank, log=log)
    log("register ...")
    tonefit.fit_register(prof, samples, log=log)
    log("breath noise and tone ...")
    tonefit.fit_breath(prof, bank, samples, log=log)
    tonefit.fit(prof, samples, log=log)
    tonefit.fit_breath(prof, bank, samples, log=log)
    if chain:      # off by default: it absorbs the model's errors and colours the voice
        log("recording chain ...")
        tonefit.fit_chain(prof, samples, log=log)
    stability_map(prof, log)
    return prof
