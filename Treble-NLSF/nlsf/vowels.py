"""X-SAMPA vowel inventory, formant targets, and area-function fitting.

Targets are adult-male formants (Hz). The 16 cardinal vowels use the widely
cited average-male table (i y e ø ɛ œ a ɶ ɑ ɒ ʌ ɔ ɤ o ɯ u; see e.g. the
"Formant" article's table, after Catford/Ladefoged recordings). The other
vowels are placed by interpolating within the vowel chart, anchored where
possible on Peterson & Barney (1952) American English means (ɪ ʊ æ ə).
F3 values are rougher estimates and are weighted lightly in the fit.

"95% accurate" is defined here as F1 and F2 within 5% of target, checked
two ways: on the lossless tube model (vowels.resonances) and on audio
synthesised by the full simulator and measured with LPC (tools/vowel_accuracy.py).
"""
import json
import os
import re

import numpy as np

from . import tract
from .constants import C, N_SUPRA, RHO, SECTION_LEN

DATA = os.path.join(os.path.dirname(__file__), "data", "vowels.json")

# X-SAMPA: (IPA, height 0=close..6=open, backness 0=front..4=back, rounded,
#           (F1, F2, F3) adult male)
TABLE = {
    "i":   ("i", 0, 0.0, False, (240, 2400, 3000)),
    "y":   ("y", 0, 0.0, True,  (235, 2100, 2300)),
    "1":   ("ɨ", 0, 2.0, False, (300, 1650, 2500)),
    "}":   ("ʉ", 0, 2.0, True,  (300, 1400, 2300)),
    "M":   ("ɯ", 0, 4.0, False, (300, 1390, 2500)),
    "u":   ("u", 0, 4.0, True,  (250, 595, 2300)),
    "I":   ("ɪ", 1, 0.6, False, (400, 2000, 2650)),
    "Y":   ("ʏ", 1, 0.8, True,  (400, 1750, 2350)),
    "U":   ("ʊ", 1, 3.4, True,  (440, 1020, 2300)),
    "e":   ("e", 2, 0.0, False, (390, 2300, 2800)),
    "2":   ("ø", 2, 0.0, True,  (370, 1900, 2350)),
    "@\\": ("ɘ", 2, 2.0, False, (400, 1650, 2550)),
    "8":   ("ɵ", 2, 2.0, True,  (390, 1300, 2350)),
    "7":   ("ɤ", 2, 4.0, False, (460, 1310, 2500)),
    "o":   ("o", 2, 4.0, True,  (360, 640, 2400)),
    "@":   ("ə", 3, 2.0, False, (500, 1500, 2500)),
    "E":   ("ɛ", 4, 0.0, False, (610, 1900, 2600)),
    "9":   ("œ", 4, 0.0, True,  (585, 1710, 2350)),
    "3":   ("ɜ", 4, 2.0, False, (580, 1580, 2500)),
    "3\\": ("ɞ", 4, 2.0, True,  (570, 1250, 2400)),
    "V":   ("ʌ", 4, 4.0, False, (600, 1170, 2550)),
    "O":   ("ɔ", 4, 4.0, True,  (500, 700, 2500)),
    "{":   ("æ", 5, 0.3, False, (660, 1720, 2450)),
    "6":   ("ɐ", 5, 2.0, False, (720, 1400, 2500)),
    "a":   ("a", 6, 0.0, False, (850, 1610, 2550)),
    "&":   ("ɶ", 6, 0.0, True,  (820, 1530, 2400)),
    "A":   ("ɑ", 6, 4.0, False, (750, 940, 2500)),
    "Q":   ("ɒ", 6, 4.0, True,  (700, 760, 2450)),
}
ALIASES = {"schwa": "@"}

# --------------------------------------------------------------------------
# Area-function parameterisation (7 parameters)
# --------------------------------------------------------------------------
# name, lower, upper bound
PARAMS = [("pharynx", 0.15, 9.0), ("centre", 5.0, 16.5), ("constriction", 0.2, 6.0),
          ("width", 2.0, 14.0), ("base", 0.8, 16.0), ("lips", 0.15, 12.0),
          ("lip_len", 0.8, 2.5), ("pharynx_end", 4.5, 11.0)]


def shape(p, epilarynx=0.5):
    """44-section area function from a parameter dict: either the 8 tube
    parameters, or a vowel-chart position (CHART_KEYS, see chart_shape)."""
    if "front" in p:
        return chart_shape(p, epilarynx)
    return tract.area_function(epilarynx=epilarynx, pharynx=p["pharynx"],
                               base=p["base"], lips=p["lips"],
                               lip_len=p["lip_len"],
                               pharynx_end=p.get("pharynx_end", 7.5),
                               constrictions=[(p["centre"], p["constriction"], p["width"])])


# --------------------------------------------------------------------------
# Exact resonances of the lossless tube (closed glottis, radiation inertance)
# --------------------------------------------------------------------------
_F = np.arange(40.0, 5000.0, 4.0)


def sim_grid(tract_scale=1.0):
    """(sections, section length in cm) the simulator actually uses. The loss
    filter's delay means fewer, acoustically longer sections; the total
    length stays 17.46 cm x tract_scale."""
    from .constants import LOSS_LP
    n = tract.scaled_geometry(tract_scale, LOSS_LP)["n_sup"]
    return n, N_SUPRA * SECTION_LEN * tract_scale / n


def resonances(areas, n=4, f=_F, grid=None):
    """Formant frequencies as zeros of the lossless chain-matrix denominator.

    With M = [[a, jb], [jc, d]] (a, b, c, d real) and a purely reactive lip
    load jX, U_lips/U_glottis = 1/(d - cX). Zero crossings of d - cX are the
    resonances, which stay separate even when two formants are 50 Hz apart.
    """
    sec = SECTION_LEN
    if grid is not None:              # evaluate on the simulator's grid
        areas = tract.resample(areas, grid[0])
        sec = grid[1]
    w = 2 * np.pi * f
    k = w / C
    a = np.ones_like(w)
    b = np.zeros_like(w)
    c = np.zeros_like(w)
    d = np.ones_like(w)
    for A in np.maximum(areas, 1e-4):
        Z = RHO * C / A
        Cs, S = np.cos(k * sec), np.sin(k * sec)
        a, b, c, d = (a * Cs - b * S / Z, a * Z * S + b * Cs,
                      c * Cs + d * S / Z, -c * Z * S + d * Cs)
    AL = max(areas[-1], 1e-4)
    X = w * RHO * 8 * np.sqrt(AL / np.pi) / (3 * np.pi * AL)
    D = d - c * X
    s = np.where(np.sign(D[:-1]) != np.sign(D[1:]))[0]
    out = []                       # D is smooth (no poles): every sign change
    for i in s:                    # is a resonance
        out.append(f[i] + (f[i + 1] - f[i]) * D[i] / (D[i] - D[i + 1]))
        if len(out) == n:
            break
    return np.array(out)


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

LINEAR = ("centre", "pharynx_end")
GRID = None             # set lazily to the simulator's section grid       # positions: linear, not log, scale


def _to_params(z):
    from scipy.special import expit
    s = expit(np.asarray(z))
    if len(s) == len(CHART_KEYS):             # a chart position (all in 0..1)
        return {k: float(x) for k, x in zip(CHART_KEYS, s)}
    return {name: lo * (hi / lo) ** si if name not in LINEAR else lo + (hi - lo) * si
            for (name, lo, hi), si in zip(PARAMS, s)}


def _from_params(p):
    if "front" in p:
        s = np.clip([p[k] for k in CHART_KEYS], 1e-3, 1 - 1e-3)
        return np.log(s / (1 - s))
    z = []
    for name, lo, hi in PARAMS:
        v = p[name]
        s = (np.log(v / lo) / np.log(hi / lo)) if name not in LINEAR else (v - lo) / (hi - lo)
        s = np.clip(s, 1e-3, 1 - 1e-3)
        z.append(np.log(s / (1 - s)))
    return np.array(z)


def cost(z, target, weights=(4.0, 4.0, 0.5), grid=None):
    p = _to_params(z)
    F = resonances(shape(p), 3, grid=grid or GRID)
    if len(F) < 3:
        return 50.0
    e = np.log(F / np.asarray(target))
    c = float(np.sum(np.asarray(weights) * e ** 2))
    # mild preference for plausible shapes: avoid ultra-narrow constrictions
    c += 0.002 * max(0.0, np.log(0.35 / p["constriction"])) ** 2
    c += 0.002 * max(0.0, np.log(0.35 / p["pharynx"])) ** 2
    return c


def fit_one(sym, target=None, starts=None, iters=900, grid=None, weights=(4.0, 4.0, 0.5)):
    """Fit the 9-parameter tube to formant targets (F1, F2, F3) on the
    simulator's grid (default: male length). sym picks the rounding prior."""
    from scipy.optimize import minimize
    global GRID
    if GRID is None:
        GRID = sim_grid()
    grid = grid or GRID
    ipa, h, bk, rnd, F = TABLE[sym]
    target = F if target is None else target
    starts = starts or [
        dict(pharynx=ph, centre=c, constriction=con, width=5.0, base=3.0,
             lips=(0.4 if rnd else 3.0), lip_len=(1.6 if rnd else 1.0),
             pharynx_end=pe)
        for c in (7.0, 10.5, 13.5) for ph in (1.0, 4.5) for con in (0.4, 1.5)
        for pe in (6.0, 9.0)]
    best = None
    for s in starts:
        r = minimize(cost, _from_params(s), args=(target, weights, grid), method="Nelder-Mead",
                     options=dict(maxiter=iters, xatol=1e-4, fatol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    p = {k: round(float(v), 4) for k, v in _to_params(best.x).items()}
    return sym, p, float(best.fun)


def load():
    if not os.path.exists(DATA):
        return {}
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)


_FITTED = None


def fitted():
    global _FITTED
    if _FITTED is None:
        _FITTED = load()
    return _FITTED


SHAPE_MODS = {"_o": "lowered", "_r": "raised", '_"': "centralised",
              "_+": "advanced", "_-": "retracted", "_x": "mid-centralised",
              "_O": "more rounded", "_c": "less rounded",
              "_A": "advanced tongue root", "_q": "retracted tongue root",
              "`": "rhotic"}
DIACRITICS = SHAPE_MODS
RHOTIC = ((12.22, 0.45, 1.0), (6.04, 1.13, 3.0), (17.2, 2.76, 1.0))
_BLEND = ("lowered", "raised", "centralised", "advanced", "retracted")


def _neighbour(sym, how):
    """The vowel a diacritic moves toward: one step lower/higher with the
    same rounding and backness, the central vowel at the same height, or the
    next fronter/backer vowel at the same height."""
    _, h, bk, rnd, _ = TABLE[sym]
    cands = [s for s, (_, h2, b2, r2, _) in TABLE.items() if r2 == rnd and s != sym]
    if how == "lowered":
        cands = [s for s in cands if TABLE[s][1] > h]
        key = lambda s: 1.5 * (TABLE[s][1] - h) + 2 * abs(TABLE[s][2] - bk)
    elif how == "raised":
        cands = [s for s in cands if TABLE[s][1] < h]
        key = lambda s: 1.5 * (h - TABLE[s][1]) + 2 * abs(TABLE[s][2] - bk)
    elif how == "advanced":
        cands = [s for s in cands if TABLE[s][2] < bk and abs(TABLE[s][1] - h) <= 1]
        key = lambda s: (bk - TABLE[s][2]) + 2 * abs(TABLE[s][1] - h)
    elif how == "retracted":
        cands = [s for s in cands if TABLE[s][2] > bk and abs(TABLE[s][1] - h) <= 1]
        key = lambda s: (TABLE[s][2] - bk) + 2 * abs(TABLE[s][1] - h)
    else:   # centralised: same height, toward the middle of the chart
        cands = [s for s in cands if TABLE[s][1] == h and TABLE[s][2] != bk]
        key = lambda s: abs(TABLE[s][2] - 2.0) + 0.1 * abs(TABLE[s][2] - bk)
    return min(cands, key=key) if cands else None


def split_diacritics(sym):
    """'e_o_O' -> ('e', ['lowered', 'more rounded']).

    A blend diacritic followed by a strength digit ('a_o3') blends toward the
    neighbouring vowel at digit/8 instead of the default half: mods then hold
    (name, strength) tuples for those, plain names otherwise."""
    mods = []
    changed = True
    while changed:
        changed = False
        m = re.search(r"(_o|_r)([1-9])$", sym)
        if m and sym[:-len(m.group(0))]:
            sym = sym[:-len(m.group(0))]
            mods.insert(0, (SHAPE_MODS[m.group(1)], int(m.group(2)) / 8))
            changed = True
            continue
        for d in sorted(SHAPE_MODS, key=len, reverse=True):
            if sym.endswith(d) and sym[:-len(d)]:
                sym = sym[:-len(d)]
                mods.insert(0, SHAPE_MODS[d])
                changed = True
                break
    return sym, mods


def is_vowel(sym):
    base, _ = split_diacritics(ALIASES.get(sym, sym))
    return base in TABLE


def _bump(centre, length, taper=1.5):
    d = np.abs(tract.SECTION_POS - centre) - length / 2
    return np.where(d <= 0, 1.0, np.where(d < taper, 0.5 + 0.5 * np.cos(np.pi * d / taper), 0.0))


def _log_mix(A, B, w=0.5):
    return np.exp((1 - w) * np.log(np.maximum(A, 1e-4)) + w * np.log(np.maximum(B, 1e-4)))


PROFILE = {}           # voice profile vowel shapes: symbol -> params
PROFILE_VERSION = [0]  # bumped on every change, for caches


PROFILE_CONS = {}      # consonant adjustments: base symbol -> {shift, noise}
PROFILE_LAYERS = []    # [(log2 f0, {symbol: params})] fitted per pitch layer, sorted
_AT = {}


def set_layers(layers):
    """Per-pitch-layer vowel shapes of the active profile ([{f0, vowels}]),
    used by area(..., f0=...)."""
    new = sorted((float(np.log2(L["f0"])), dict(L.get("vowels") or {})) for L in (layers or []))
    if new == PROFILE_LAYERS:
        return
    PROFILE_LAYERS[:] = new
    _AT.clear()
    PROFILE_VERSION[0] += 1


def params_at(sym, f0):
    """Shape parameters of a profile vowel at pitch f0, interpolated (in the
    bounded fitting coordinates) between the pitch layers that have it,
    held at the nearest layer outside their range. None if no layer has it."""
    rows = [(lf, vs[sym]) for lf, vs in PROFILE_LAYERS if sym in vs]
    if not rows:
        return None
    lf0 = np.log2(max(f0, 1.0))
    key = (sym, round(lf0 * 48), PROFILE_VERSION[0])     # quarter-semitone cache
    if key in _AT:
        return _AT[key]
    if lf0 <= rows[0][0]:
        p = rows[0][1]
    elif lf0 >= rows[-1][0]:
        p = rows[-1][1]
    else:
        i = max(k for k in range(len(rows)) if rows[k][0] <= lf0)
        (la, pa), (lb, pb) = rows[i], rows[i + 1]
        w = (lf0 - la) / max(lb - la, 1e-9)
        p = _to_params((1 - w) * _from_params(pa) + w * _from_params(pb))
    _AT[key] = p
    return p


def set_profile(shapes, consonants=None):
    """Use a voice profile's fitted vowel shapes ({symbol: params}) in place
    of the generic ones; None or {} restores the generic shapes."""
    if dict(shapes or {}) == PROFILE and dict(consonants or {}) == PROFILE_CONS:
        return
    PROFILE.clear()
    PROFILE.update(shapes or {})
    PROFILE_CONS.clear()
    PROFILE_CONS.update(consonants or {})
    PROFILE_VERSION[0] += 1
    global _TRI
    _TRI = None


def _profile_base(sym):
    """Longest profile symbol that sym starts with, if the rest is diacritics."""
    for k in sorted(PROFILE, key=len, reverse=True):
        if sym.startswith(k):
            rest, mods = split_diacritics("a" + sym[len(k):])
            if rest == "a":
                return k, sym[len(k):]
    return None, None


def area(sym, epilarynx=0.5, f0=None):
    """Area function for an X-SAMPA vowel with optional quality diacritics:
    _o lowered, _r raised, _" centralised, _+ advanced, _- retracted
    (each blends halfway, in log-area, toward the neighbouring vowel),
    _x mid-centralised (halfway to schwa), _O / _c more / less lip rounding,
    _A / _q advanced / retracted tongue root (wider / narrower pharynx) and
    ` rhotic (r-coloured: bunched tongue + pharyngeal narrowing, low F3)."""
    sym = ALIASES.get(sym, sym)
    pk, extra = _profile_base(sym) if PROFILE else (None, None)
    if pk is not None:                      # a voice profile's own vowel
        p_at = params_at(pk, f0) if (f0 and PROFILE_LAYERS) else None
        P = p_at if p_at is not None else PROFILE[pk]
        A = shape(P, epilarynx)
        base, mods = split_diacritics(split_diacritics(pk)[0] + extra)
        if is_chart(P):
            # the position already holds pk's quality diacritics; its others
            # (rhotic, tongue root) still apply
            own = [m for m in split_diacritics(pk)[1] if m not in _BLEND
                   and m not in ("more rounded", "less rounded", "mid-centralised")]
            mods = own + list(mods)
    else:
        base, mods = split_diacritics(sym)
        p = fitted().get(base)
        if p is None:
            raise KeyError(f"no fitted shape for vowel {sym!r}")
        A = shape(p["params"], epilarynx)
    x = tract.SECTION_POS
    for mod in mods:
        how, w = mod if isinstance(mod, tuple) else (mod, 0.5)
        if how in _BLEND:
            nb = _neighbour(base, how)
            if nb is not None:
                A = _log_mix(A, shape(fitted()[nb]["params"], epilarynx), w)
        elif how == "mid-centralised":
            A = _log_mix(A, shape(fitted()["@"]["params"], epilarynx))
        elif how in ("more rounded", "less rounded"):
            lips = x > tract.TRACT_LEN - 1.2
            A = A.copy()
            A[lips] = np.clip(A[lips] * (0.45 if how == "more rounded" else 2.0), 0.1, 14.0)
        elif how in ("advanced tongue root", "retracted tongue root"):
            ph = (x > 3.2) & (x < 8.5)
            A = A.copy()
            A[ph] *= 1.45 if how == "advanced tongue root" else 0.65
        elif how == "rhotic":
            # fitted so schwa + rhotic = American [ɝ] 474/1379/1710 Hz
            for centre, amin, length in RHOTIC:
                g = _bump(centre, length)
                A = np.minimum(A, A * (1 - g) + g * amin)
    A[:8] = epilarynx
    return A


# --------------------------------------------------------------------------
# Continuous vowel space: blend shapes anywhere on the IPA chart
# --------------------------------------------------------------------------

def chart_xy(sym):
    """Position on the IPA vowel trapezoid (x 0..4.6 front->back, y 0..-6
    close->open). Rounded vowels sit just right of their unrounded partner."""
    _, h, bk, rnd, _ = TABLE[sym]
    x = 2.3 * h / 6 + bk / 4 * (4.6 - 2.3 * h / 6)
    x += 0.22 if rnd else -0.22
    if bk == 4.0 and not rnd:
        x = min(x, 4.6 - 0.45)
    if bk == 4.0 and rnd:
        x = min(x, 4.6)
    return x, -float(h)


_TRI = None


def _triangulation():
    global _TRI
    if _TRI is None:
        from scipy.spatial import Delaunay
        syms = list(TABLE)
        pts = np.array([chart_xy(s) for s in syms])
        _TRI = (syms, pts, Delaunay(pts))
    return _TRI


def blend_weights(x, y):
    """[(symbol, weight), ...] for a point on the chart: barycentric weights
    in the Delaunay triangle containing it (nearest triangle if outside)."""
    syms, pts, tri = _triangulation()
    p = np.array([x, y], float)
    k = int(tri.find_simplex(p))
    if k < 0:            # outside the chart: use the closest triangle
        cent = pts[tri.simplices].mean(1)
        k = int(np.argmin(np.sum((cent - p) ** 2, 1)))
    T = tri.transform[k]
    b = T[:2] @ (p - T[2])
    w = np.append(b, 1 - b.sum())
    w = np.clip(w, 0, None)
    w = w / w.sum()
    return [(syms[i], float(wi)) for i, wi in zip(tri.simplices[k], w) if wi > 1e-4]


def blend_area(x, y, epilarynx=0.5):
    """Tract shape for any point on the vowel chart (log-area blend)."""
    acc = None
    for sym, w in blend_weights(x, y):
        la = w * np.log(np.maximum(area(sym, epilarynx), 1e-4))
        acc = la if acc is None else acc + la
    A = np.exp(acc)
    A[:8] = epilarynx
    return A


# --------------------------------------------------------------------------
# Voice vowels as positions on the vowel chart
# --------------------------------------------------------------------------
# A voice profile's vowel is a point on the IPA chart plus a rounding amount:
#
#   front   0 = front .. 1 = back   (share of the chart's width at that height)
#   open    0 = close .. 1 = open
#   round   0 = spread .. 1 = rounded
#
# and its tract is always a blend of the canonical (generic) X-SAMPA shapes
# around that point: unrounded and rounded vowels are blended separately
# (barycentric, in log area, over the chart) and then mixed by `round`. A
# fitted voice can move its vowels anywhere on the chart, but the canonical
# shapes themselves are never changed, and every shape it can reach is a mix
# of plausible vowel articulations.
CHART_KEYS = ("front", "open", "round")
_CHART_TRI = {}
EDGE = 0.002           # chart coordinates stay this far inside 0..1 (logit-bounded)


def _chart_point(front, opn):
    h = 6.0 * opn
    left = 2.3 * h / 6
    return np.array([left + front * (4.6 - left), -h])


# chart moves of the quality diacritics (front, open, round)
_CHART_MODS = {"lowered": (0, 1 / 6, 0), "raised": (0, -1 / 6, 0), "advanced": (-0.125, 0, 0),
               "retracted": (0.125, 0, 0), "more rounded": (0, 0, 0.3), "less rounded": (0, 0, -0.3)}


def canonical_position(sym):
    """Chart position of a canonical vowel symbol, with its quality
    diacritics (_o _r _+ _- _O _c, and _" toward the centre)."""
    base, mods = split_diacritics(ALIASES.get(sym, sym))
    _, h, bk, rnd, _ = TABLE[base]
    f, o, r = bk / 4, h / 6, (1.0 if rnd else 0.0)
    for mod in mods:
        how, w = mod if isinstance(mod, tuple) else (mod, 1.0)
        if how == "centralised":
            f = 0.5 * (f + 0.5)
        elif how == "mid-centralised":
            f, o = 0.5 * (f + 0.5), 0.5 * (o + 0.5)
        elif how in _CHART_MODS:
            df, do, dr = (w * v for v in _CHART_MODS[how])
            f, o, r = f + df, o + do, r + dr
    c = lambda x: float(np.clip(x, EDGE, 1 - EDGE))  # noqa: E731
    return dict(front=c(f), open=c(o), round=c(r))


def _chart_tri(rounded):
    if rounded not in _CHART_TRI:
        from scipy.spatial import Delaunay
        syms = [s for s, row in TABLE.items() if row[3] == rounded]
        pts = np.array([_chart_point(row[2] / 4, row[1] / 6) for row in (TABLE[s] for s in syms)])
        logA = np.array([np.log(np.maximum(shape(fitted()[s]["params"], 0.5), 1e-4)) for s in syms])
        _CHART_TRI[rounded] = (syms, pts, Delaunay(pts), logA)
    return _CHART_TRI[rounded]


def _chart_log_area(rounded, pt):
    syms, pts, tri, logA = _chart_tri(rounded)
    k = int(tri.find_simplex(pt))
    if k < 0:
        cent = pts[tri.simplices].mean(1)
        k = int(np.argmin(np.sum((cent - pt) ** 2, 1)))
    T = tri.transform[k]
    b = T[:2] @ (pt - T[2])
    w = np.clip(np.append(b, 1 - b.sum()), 0, None)
    w = w / w.sum()
    return w @ logA[tri.simplices[k]]


def chart_shape(p, epilarynx=0.5):
    """Area function of a chart position (see CHART_KEYS)."""
    pt = _chart_point(float(p["front"]), float(p["open"]))
    r = float(p["round"])
    A = np.exp((1 - r) * _chart_log_area(False, pt) + r * _chart_log_area(True, pt))
    A[:8] = epilarynx
    return A


def is_chart(p):
    return isinstance(p, dict) and "front" in p
