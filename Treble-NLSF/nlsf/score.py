"""Plain-text score format and compiler: notes + lyrics -> control tracks.

Example (see examples/scores/*.txt):

    bpm 96
    voice scale=0.85 lung=1.0 lock=on
    vibrato depth=35 rate=5.5 delay=0.3
    port 70
    # pitch  beats  phones          options
    G4       1      a
    G4       1/2    v e
    A4       3/2    m a      vib=50
    r        1/2
    E4       2      4 i a    dyn=1.2

Lines
  bpm N                         tempo in beats per minute
  voice key=value ...           profile (a voiceprint, e.g. profile=kimodo_minty),
                                scale (tract length, 1 = male 17.5 cm, 0.85
                                female), lung (kPa), epilarynx (cm^2),
                                adduction (cm^2), lock (on/off), aspiration,
                                tune (on/off, default on: open vowels whose F1
                                falls below the sung pitch, as singers do,
                                while keeping F1 away from F0),
                                register (fitted, auto, chest, falsetto, or
                                0 to 1: 0 chest/modal, 1 falsetto; fitted,
                                the default, keeps the profile's register
                                except where it measurably cracks; auto
                                switches to falsetto above the passaggio),
                                passaggio (note or Hz where auto switches)
  vibrato depth=C rate=Hz delay=s   default vibrato, depth in cents
  port MS                       portamento time in ms
  <pitch> <beats> [phones] [opts]   a note
Pitch is a note name (C4, F#3, Bb4), a number in Hz (220), or r for a rest.
Beats may be fractions (3/2). Phones use the symbols in phonemes.py and may
carry durations (s:150). Phones before the first vowel are the onset and are
placed before the beat, as in UTAU, so the vowel lands on the beat. Phones
after the vowel are the coda and end the note. A lone "-" continues the
previous vowel at the new pitch (melisma). Options: dyn=1.2 (loudness),
port=ms, vib=cents, vibrate=Hz, vibstart=0.4 (fraction of the note before
vibrato starts), vibfade=0.3 and vibfadeout=0.1 (fractions of the vibrato
span), bend=-40:-50;0:-20;80:0 (pitch points: ms from the note start and
cents from the note's pitch, joined by S-curves), reg=0/1/0.5 (this
note's register, overriding voice register).

Register never changes inside a sung vowel: it is chosen once per vowel from
that vowel's median pitch, and a change ramps in over the syllable boundary.
"""
import re
from dataclasses import dataclass, field

import numpy as np

from .phonemes import _ramp, parse, phone, phone_tracks
from .stream import FRAME_RATE

NOTE = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
LEAD_IN, TAIL = 0.35, 0.4
ONSET_MAX = 0.45        # an onset may take at most this share of the previous segment


def pitch_hz(tok):
    tok = tok.strip()
    if re.fullmatch(r"[0-9.]+", tok):
        return float(tok)
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", tok)
    if not m:
        raise ValueError(f"bad pitch {tok!r}")
    n = NOTE[m.group(1).lower()] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    midi = n + 12 * (int(m.group(3)) + 1)
    return 440.0 * 2 ** ((midi - 69) / 12)


def _bend(text):
    """'-40:-50;0:-20;60:0' -> [(ms, cents), ...] relative to the note start."""
    pts = []
    for item in text.split(";"):
        if item:
            t, c = item.split(":")
            pts.append((float(t), float(c)))
    return pts


def _beats(tok):
    if "/" in tok:
        a, b = tok.split("/")
        return float(a) / float(b)
    return float(tok)


@dataclass
class Note:
    pitch: float            # Hz, or 0 for a rest
    beats: float
    phones: list            # [(symbol, seconds or None)]
    opts: dict
    start: float = 0.0      # seconds (beat position)
    end: float = 0.0


@dataclass
class Score:
    notes: list
    bpm: float = 100.0
    voice: dict = field(default_factory=dict)
    vibrato: dict = field(default_factory=lambda: dict(depth=30.0, rate=5.5, delay=0.3))
    port: float = 0.07      # s


def parse_score(text):
    sc = Score(notes=[])
    for raw in text.splitlines():
        # '#' starts a comment only at line start or after a space, so
        # sharps such as C#4 survive
        line = re.sub(r"(^|\s)#.*$", "", raw).strip()
        if not line:
            continue
        tok = line.split()
        head = tok[0].lower()
        kv = dict(t.split("=", 1) for t in tok[1:] if "=" in t)
        if head == "bpm":
            sc.bpm = float(tok[1])
        elif head == "voice":
            sc.voice.update(kv)
        elif head == "vibrato":
            sc.vibrato.update({k: float(v) for k, v in kv.items()})
        elif head == "port":
            sc.port = float(tok[1]) / 1000
        else:
            pitch = 0.0 if head in ("r", "rest") else pitch_hz(tok[0])
            if len(tok) < 2:
                raise ValueError(f"note needs a length: {raw!r}")
            phones = []
            for p in tok[2:]:
                if "=" in p:
                    continue
                if p == "-":
                    phones.append(("-", None))
                    continue
                # parse() validates, expands affricates and reads durations
                phones.extend(parse(p, defaults=False))
            sc.notes.append(Note(pitch, _beats(tok[1]), phones,
                                 {k: (_bend(v) if k == "bend" else float(v))
                                  for k, v in kv.items()}))
    return sc


@dataclass
class Compiled:
    ctrl: dict              # per-frame control arrays for stream.Voice
    duration: float
    segments: list          # [(phone, start, end)] for display
    notes: list             # Note objects with start/end set
    voice: dict             # Voice() keyword arguments
    owners: list = None     # per segment: (note index, phone index), see layout()


def _dur(sym, d):
    return d if d is not None else phone(sym).duration


def layout(sc):
    """Timed phones for a score: (clean [[sym, start, end]], owners, end_time).
    owners[k] = (note index, phone index) of clean[k]; phone index -1 for a
    rest or a held (melisma) vowel, note index -1 for the lead-in/tail.
    A note's opts may set "voff" (s): its vowel starts that much after (or,
    negative, before) the note; its consonants move with it."""
    spb = 60.0 / sc.bpm
    t = LEAD_IN
    for n in sc.notes:
        n.start, n.end = t, t + n.beats * spb
        t = n.end
    end_time = t

    segs = [["_", 0.0, LEAD_IN, (-1, -1)]]     # mutable [sym, start, end, owner]
    last_vowel = "@"
    for ni, n in enumerate(sc.notes):
        if n.pitch == 0 or not n.phones:
            segs[-1][2] = max(segs[-1][2], n.start)
            segs.append(["_", n.start, n.end, (ni, -1)])
            continue
        syms = [s for s, _ in n.phones]
        if syms == ["-"]:                  # melisma: extend previous vowel
            segs.append([last_vowel, n.start, n.end, (ni, -1)])
            continue
        vi = next((i for i, s in enumerate(syms) if phone(s).kind == "vowel"),
                  None)
        if vi is None:                     # no vowel: last phone is held
            vi = len(syms) - 1
        onset, nucleus, coda = n.phones[:vi], n.phones[vi], n.phones[vi + 1:]
        ns = n.start + float(np.clip(n.opts.get("voff", 0.0), -0.4 * max(n.start - segs[-1][1], 0.0),
                                     max(n.end - n.start - 0.05, 0.0)))
        d_on = sum(_dur(s, d) for s, d in onset)
        d_co = sum(_dur(s, d) for s, d in coda)
        # onset steals time from the previous segment, but at most ONSET_MAX
        # of it: in fast passages consonants shrink, as singers do
        on_start = max(ns - d_on,
                       ns - ONSET_MAX * (ns - segs[-1][1]),
                       segs[-1][1] + 0.02)
        scale = (ns - on_start) / d_on if d_on > 0 else 1.0
        segs[-1][2] = on_start
        tt = on_start
        for k, (s, d) in enumerate(onset):
            dd = _dur(s, d) * scale
            segs.append([s, tt, tt + dd, (ni, k)])
            tt += dd
        co_start = max(n.end - d_co, ns + 0.05)
        segs.append([nucleus[0], ns, co_start, (ni, vi)])
        tt = co_start
        cscale = (n.end - co_start) / d_co if d_co > 0 else 1.0
        for k, (s, d) in enumerate(coda):
            dd = _dur(s, d) * cscale
            segs.append([s, tt, tt + dd, (ni, vi + 1 + k)])
            tt += dd
        last_vowel = nucleus[0]
    segs[-1][2] = max(segs[-1][2], end_time)
    segs.append(["_", end_time, end_time + TAIL, (-1, -1)])
    # make contiguous and drop empty pieces
    clean, owners = [], []
    for s, a, b, o in segs:
        if clean:
            a = clean[-1][2]
        if b - a > 1e-4:
            clean.append([s, a, b])
            owners.append(o)
    return clean, owners, end_time


def compile_score(sc, default_profile=None):
    clean, owners, end_time = layout(sc)
    duration = clean[-1][2]
    phones = [(s, b - a) for s, a, b in clean]

    nf = int(np.ceil(duration * FRAME_RATE))
    tf = np.arange(nf) / FRAME_RATE
    # pitch: per-note log-frequency steps with raised-cosine portamento.
    # A note with bend= points instead follows those points (UTAU Mode2
    # style): an S-curve through (ms, cents) offsets from its own pitch,
    # starting before the note if the first time is negative.
    pitched = [n for n in sc.notes if n.pitch > 0]
    lf = np.full(nf, np.log2(pitched[0].pitch if pitched else 220.0))
    prev = None
    for n in pitched:
        port = n.opts.get("port", sc.port * 1000) / 1000
        if "bend" in n.opts:
            port = 0.0
        if prev is None:
            lf[:] = np.log2(n.pitch)
        elif port > 0:
            lf += (np.log2(n.pitch) - np.log2(prev)) * _ramp(
                tf, n.start - port / 2, n.start + port / 2)
        else:
            lf[tf >= n.start] += np.log2(n.pitch) - np.log2(prev)
        prev = n.pitch
    for n in pitched:
        pts = n.opts.get("bend")
        if not pts:
            continue
        hold = n.opts.get("bendhold", False)   # OpenUtau: flat to the note's ends, per-point shapes
        pts = sorted(pts, key=lambda p: p[0])
        shapes = [p[2] if len(p) > 2 else "io" for p in pts]
        pts = [(float(p[0]), float(p[1])) for p in pts]
        if hold:
            dur_ms = (n.end - n.start) * 1000
            if pts[0][0] > 0:
                pts.insert(0, (0.0, pts[0][1]))
                shapes.insert(0, "io")
            if pts[-1][0] < dur_ms:
                pts.append((dur_ms, pts[-1][1]))
                shapes.append("io")
        elif pts[-1][1] != 0:
            pts.append((pts[-1][0] + 50.0, 0.0))
            shapes.append("io")
        if len(pts) < 2:
            continue
        tt = n.start + np.array([p[0] for p in pts]) / 1000
        cc = np.array([p[1] for p in pts])
        m = (tf >= tt[0]) & (tf < tt[-1])
        if not m.any():
            continue
        x = tf[m]
        k = np.clip(np.searchsorted(tt, x, side="right") - 1, 0, len(tt) - 2)
        u = np.clip((x - tt[k]) / np.maximum(tt[k + 1] - tt[k], 1e-6), 0, 1)
        sh = np.array(shapes)[k]
        u = np.where(sh == "l", u, np.where(sh == "i", 1 - np.cos(u * np.pi / 2),
                     np.where(sh == "o", np.sin(u * np.pi / 2), 0.5 - 0.5 * np.cos(np.pi * u))))
        lf[m] = np.log2(n.pitch) + (cc[k] + (cc[k + 1] - cc[k]) * u) / 1200
    cents = np.zeros(nf)
    vib = sc.vibrato
    for n in pitched:
        depth = n.opts.get("vib", vib["depth"])
        rate = n.opts.get("vibrate", vib["rate"])
        if "vibstart" in n.opts:        # fraction of the note
            d0 = n.start + n.opts["vibstart"] * (n.end - n.start)
        else:
            d0 = n.start + vib["delay"]
        if n.end - d0 < 0.08 or depth <= 0:
            continue
        span = n.end - d0
        fin = n.opts.get("vibfade", 0.25 / max(span, 1e-3)) * span
        fout = max(n.opts.get("vibfadeout", 0.05 / max(span, 1e-3)) * span, 1e-3)
        w = _ramp(tf, d0, d0 + max(fin, 1e-3)) * (1 - _ramp(tf, n.end - fout, n.end))
        cents += depth * w * np.sin(2 * np.pi * rate * (tf - d0))
    f0 = 2 ** (lf + cents / 1200)

    # dynamics: per-note lung pressure multiplier, smoothed at note starts
    dyn = np.ones(nf)
    prev = 1.0
    for n in sc.notes:
        d = n.opts.get("dyn", 1.0)
        dyn += (d - prev) * _ramp(tf, n.start - 0.03, n.start + 0.03)
        prev = d
    reg = np.full(nf, np.nan)              # per-note register overrides
    for n in sc.notes:
        if "reg" in n.opts:
            reg[(tf >= n.start) & (tf < n.end)] = float(np.clip(n.opts["reg"], 0, 1))
    ctrl, voice, clean = segment_controls(clean, tf, f0, sc.voice,
                                          default_profile, dyn, register=reg)
    return Compiled(ctrl, duration, [tuple(x) for x in clean], sc.notes, voice,
                    owners if len(owners) == len(clean) else None)


def segment_controls(clean, tf, f0, voice_opts, default_profile=None, dyn=None,
                     register=None):
    """Per-frame Voice controls from timed phones [[sym, start, end]] and a
    pitch track f0 sampled at tf (FRAME_RATE). Applies the voice profile,
    formant tuning and glottal settings. Returns (ctrl, voice kwargs,
    segments after tuning). Shared by scores and the OpenUtau bridge.
    `register` is an optional per-frame override (NaN = use the voice's
    register setting)."""
    nf = len(tf)
    if dyn is None:
        dyn = np.ones(nf)
    v = dict(voice_opts)
    # a voice profile (python -m nlsf voiceprint) supplies vocal tract length,
    # the voice's own vowel shapes and its glottal settings; explicit voice
    # settings still win
    from . import voiceprint
    # the score's own profile line wins; otherwise the caller's (the UI's
    # current voice). Always applied, so no earlier profile leaks in.
    name = v.get("profile") or default_profile
    if isinstance(name, voiceprint.Profile):        # an in-memory profile
        prof = name
    else:
        prof = voiceprint.load(name) if name else None
    voiceprint.apply(prof)
    if prof:
        v.setdefault("scale", prof.tract_scale)
        v.setdefault("adduction", prof.source.get("adduction", 0.02))
        v.setdefault("aspiration", prof.source.get("aspiration", 1.0))
        v.setdefault("lung", prof.source.get("lung", 1.0))
    epi = float(v.get("epilarynx", 0.5))
    add = float(v.get("adduction", 0.02))

    lung = float(v.get("lung", 1.0))
    scale = float(v.get("scale", 1.0))
    if str(v.get("tune", "on")).lower() in ("on", "1", "true", "yes"):
        if prof and prof.layers and any("pharynx" in L.get("source", {}) for L in prof.layers):
            lay = sorted(prof.layers, key=lambda L: L["f0"])
            phx = lambda f: layer_source(lay, [f], prof.source)["pharynx"][0]  # noqa: E731
        else:
            phx = prof.source.get("pharynx", 1.0) if prof else 1.0
        clean = tune_vowels(clean, tf, f0, scale, fitted_pitches(prof), phx)
    phones = [(s, b - a) for s, a, b in clean]
    g = phone_tracks(phones, tf, epi, add, f0)
    lung_t = lung * dyn * g.pop("lung")
    if prof:
        lung_t = lung_t * voiceprint.pitch_pressure(f0, prof.f0)
    from .phonemes import RELEASE_HOLD
    ctrl = dict(f0=f0, lung_pressure=lung_t, q_scale=1.0 + RELEASE_HOLD * g.pop("release"), **g)
    # the voice's breath gain (fitted on sung vowels) applies while the folds
    # vibrate; it fades out as the glottis opens for voiceless phones (h, C,
    # p\, aspirated releases), which keep their own consonant aspiration
    from .phonemes import ABDUCTION
    opening = np.clip((ctrl["adduction"] - add) / max(ABDUCTION - add, 1e-3), 0.0, 1.0)
    ctrl["aspiration"] = ctrl["aspiration"] * float(v.get("aspiration", 1.0)) ** (1.0 - opening)
    # and its breath colour likewise (log-blended toward the generic corner)
    from .stream import ASP_CUTOFF
    from .phonemes import VOICELESS_ASP_CUTOFF
    fc = (prof.source.get("asp_cutoff") if prof else None) or ASP_CUTOFF
    # voiceless phones (h, aspiration after stops) are a jet through a wide
    # glottis: their own, brighter noise colour
    ctrl["asp_fc"] = np.exp((1 - opening) * np.log(fc) + opening * np.log(VOICELESS_ASP_CUTOFF))
    pas = passaggio(v, prof, scale)
    layers = sorted(prof.layers, key=lambda L: L["f0"]) if (prof and prof.layers) else []
    fitted_reg = prof.source.get("register", 0.0) if prof else 0.0
    if layers:                         # the nearest pitch layer's register
        lfs = np.log2([L["f0"] for L in layers])
        regs = [float(L.get("source", {}).get("register", fitted_reg)) for L in layers]
        fitted_reg = lambda f: regs[int(np.argmin(abs(lfs - np.log2(max(f, 1.0)))))]  # noqa: E731
    reg = register_track(clean, tf, f0, v.get("register", "fitted"), pas, register,
                         fitted=fitted_reg, stability=prof.stability if prof else None)
    ctrl["register"] = reg
    # chest settings suit the fitted pitch, or the passaggio if lower; with
    # per-pitch layers the layers carry the posture, and the closing-up rule
    # only applies above the highest one
    ref = max(L["f0"] for L in layers) if layers else min(prof.f0 if prof else REF_F0, pas)
    ctrl["adduction"] = ctrl["adduction"] + glottal_posture(
        add, f0, reg, ref, prof.source.get("falsetto_gap") if prof else None) - add
    if prof:
        ctrl["taper"] = np.full(nf, float(prof.source.get("taper", 0.002)))
    if layers and "adduction" not in voice_opts:
        src = layer_source(layers, f0, prof.source)
        ctrl["adduction"] = ctrl["adduction"] + (src["adduction"] - add)
        ctrl["taper"] = src["taper"]
        ctrl["lung_pressure"] = ctrl["lung_pressure"] * src["lung"] / max(lung, 1e-6)
        vo = 1.0 - opening                       # breath gain only while voicing
        ctrl["aspiration"] = ctrl["aspiration"] * (src["aspiration"] / max(float(v.get("aspiration", 1.0)), 1e-6)) ** vo
    # resting nasal coupling: the velum is never sealed while singing; it
    # closes for obstruents, which need the mouth's air pressure
    vel = layer_source(layers, f0, prof.source)["velum"] if layers else \
        np.full(nf, float(prof.source.get("velum", 0.0)) if prof else 0.0)
    if "nasality" in v:
        vel = np.full(nf, float(v["nasality"]))
    if np.any(vel > 0):
        ctrl["velum"] = np.maximum(ctrl["velum"], vel * oral_open(clean, tf))
    # the voice's epilarynx (twang): fitted on the profile unless the score sets one
    if prof and "epilarynx" not in voice_opts:
        epi_t = layer_source(layers, f0, prof.source)["epilarynx"] if layers else \
            np.full(nf, float(prof.source.get("epilarynx", np.nan)))
        if not np.all(np.isnan(epi_t)):
            ctrl["epilarynx"] = epi_t
    # twang toward the passaggio (chest share only); the profile's fitted
    # epilarynx, or the voice setting's, is the starting point
    # the pharynx proportion per pitch layer (larynx height), interpolated
    if layers and any("pharynx" in L.get("source", {}) for L in layers):
        ctrl["pharynx"] = layer_source(layers, f0, prof.source)["pharynx"]
    base_epi = ctrl.get("epilarynx")
    if base_epi is None:
        base_epi = np.full(nf, epi)
    ctrl["epilarynx"] = base_epi * twang(f0, reg, pas)
    voice = dict(tract_scale=float(v.get("scale", 1.0)),
                 hf_loss=prof.source.get("hf_loss") if prof else None,
                 wall_loss=prof.source.get("wall") if prof else None,
                 asp_cutoff=prof.source.get("asp_cutoff") if prof else None,
                 pharynx=prof.source.get("pharynx", 1.0) if prof else 1.0,
                 chain_eq=prof.source.get("chain_eq") if prof else None,
                 piriform=prof.source.get("piriform") if prof else None,
                 pitch_lock=str(v.get("lock", "on")).lower() in ("on", "1", "true", "yes"))
    return ctrl, voice, clean


VELUM_SEAL = 0.03     # s: the velum closes this long before an obstruent


def oral_open(clean, tf):
    """1 where resting nasal coupling is allowed, 0 through obstruents
    (stops, fricatives, h, glottal stops), with VELUM_SEAL ramps."""
    from .phonemes import _ramp
    m = np.ones(len(tf))
    for s, a, b in clean:
        if s == "_":
            continue
        k = phone(s).kind
        if k in ("stop", "fricative", "h", "glottal"):
            m = np.minimum(m, 1 - _ramp(tf, a - VELUM_SEAL, a) * (1 - _ramp(tf, b, b + VELUM_SEAL)))
    return m


# ---- register (chest / falsetto) ----------------------------------------
REF_F0 = 220.0          # pitch the generic voice's glottal settings suit
PASSAGGIO_MALE = 392.0  # G4: auto falsetto above this for a male-length tract
PASSAGGIO = 349.2       # F4: shorter tracts
PASSAGGIO_ABOVE_FIT = 1.25   # never below 1.25x the pitch a profile was fitted at
MIX_BELOW, MIX_ABOVE = 3.0, 4.0   # semitones: auto mode blends chest into falsetto
                                  # over this zone around the passaggio (mixed voice)
FITTED_MIX = 0.35       # fitted mode: a chest voice blends up to this much falsetto
                        # in above the passaggio (mix_grade), as singers do: full
                        # chest there wobbles as F1 drops under the pitch
FLIP_ABOVE = 5.0        # semitones past the mix zone (mix_grade's +MIX_ABOVE): a
                        # chest-fitted voice flips the rest of the way to falsetto
                        # here (a baritone's head voice; the sim's folds don't
                        # crack there on their own, so the map alone won't do it)
MIX_FLIP = 0.5          # fitted mode: a note whose chest voice would crack sings
                        # at least this much falsetto (a mix, not a flip)
TWANG_BELOW, TWANG_ABOVE = 5.0, 2.0   # semitones: chest voice narrows the epilarynx
TWANG_DEPTH = 0.25       # over this zone, by up to this share (keeps the folds
                        # closed higher up: the tract's inertance helps them)
REG_RAMP = 0.06         # s: register change across a syllable boundary
REST_RESET = 0.3        # s: after a pause this long the register is chosen afresh
MODAL_ADD_HIGH = 0.0    # cm^2: chest voice closes toward this an octave up
FALSETTO_ADD = (0.02, 0.06)  # cm^2: falsetto keeps a small glottal gap


def layer_source(layers, f0, base):
    """Per-frame glottal settings interpolated (over log pitch) between a
    profile's pitch layers; held at the nearest layer outside their range."""
    lf = np.log2([L["f0"] for L in layers])
    x = np.log2(np.maximum(np.asarray(f0, float), 1.0))
    out = {}
    for k, d in (("adduction", 0.02), ("taper", 0.002), ("lung", 1.0), ("aspiration", 1.0),
                 ("velum", 0.0), ("epilarynx", np.nan), ("pharynx", 1.0)):
        y = [float(L.get("source", {}).get(k, base.get(k, d))) for L in layers]
        out[k] = np.interp(x, lf, y)
    return out


def passaggio(opts, prof=None, scale=1.0):
    """Pitch (Hz) where register=auto goes to falsetto."""
    if opts.get("passaggio"):
        return pitch_hz(str(opts["passaggio"]))
    p = PASSAGGIO_MALE if scale >= 0.9 else PASSAGGIO
    if prof and prof.source.get("register", 0.0) >= 0.5:
        # recorded in falsetto / head voice: falsetto at its own pitch
        p = min(p, prof.f0 * 2 ** (-1 / 12))
    elif prof:
        p = max(p, PASSAGGIO_ABOVE_FIT * prof.f0)
    return p


def _register_mode(mode):
    m = str(mode).strip().lower()
    if m in ("auto", "fitted", ""):
        return None
    if m in ("chest", "modal", "m"):
        return 0.0
    if m in ("falsetto", "head", "f"):
        return 1.0
    return float(np.clip(float(m), 0.0, 1.0))


def _sung(sym, a, b):
    ph = phone(sym)
    return ph.kind == "vowel" or (ph.voiced and ph.kind in ("nasal", "approx")
                                  and b - a > 0.15)


def _stab_key(sym, table):
    """The stability-map vowel standing in for a sung vowel symbol."""
    from .vowels import chart_xy, split_diacritics
    if sym in table:
        return sym
    base = split_diacritics(sym.rstrip(":~"))[0]
    if base in table:
        return base
    try:
        xy = chart_xy(base)
    except Exception:
        return None
    best, d = None, 1e9
    for k in table:
        try:
            kxy = chart_xy(split_diacritics(k)[0])
        except Exception:
            continue
        dd = float(np.hypot(*np.subtract(xy, kxy)))
        if dd < d:
            best, d = k, dd
    return best


def _cracks(stability, reg, sym, f, margin=0):
    """Does this register crack on this vowel at this pitch (or within
    `margin` semitones, since unstable regions are contiguous)?"""
    if not stability:
        return False
    table = stability.get(str(int(reg)), {})
    keys = set(stability.get("0", {})) | set(stability.get("1", {})) | set(stability.get("vowels", []))
    k = _stab_key(sym, {x: None for x in keys}) if keys else None
    if k is None:
        return False
    midi = int(round(69 + 12 * np.log2(max(f, 1.0) / 440.0)))
    bad = table.get(k, [])
    return any(m in bad for m in range(midi - margin, midi + margin + 1))


def mix_grade(f, pas):
    """Falsetto share (0..1) of a mixed voice at pitch f: a smooth step over
    MIX_BELOW..MIX_ABOVE semitones around the passaggio."""
    st = 12 * np.log2(np.maximum(f, 1.0) / pas)
    x = np.clip((st + MIX_BELOW) / (MIX_BELOW + MIX_ABOVE), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def twang(f0, reg, pas):
    """Epilarynx multiplier per frame: chest voice narrows the epilarynx as it
    nears the passaggio; falsetto doesn't."""
    st = 12 * np.log2(np.maximum(f0, 1.0) / pas)
    x = np.clip((st + TWANG_BELOW) / (TWANG_BELOW + TWANG_ABOVE), 0.0, 1.0)
    return 1.0 - TWANG_DEPTH * x * x * (3 - 2 * x) * (1.0 - reg)


def register_track(clean, tf, f0, mode="fitted", pas=PASSAGGIO, override=None,
                   fitted=0.0, stability=None):
    """Per-frame register (0 chest .. 1 falsetto). Each sung vowel gets one
    register from its median pitch, so vibrato, bends and drift inside a held
    note never flip it. Changes ramp over the consonants between vowels, or
    across a direct vowel join.

    mode "fitted" (default) sings the profile's fitted register at every
    pitch, as a resampler keeps the recorded voice, except that a chest voice
    blends FITTED_MIX falsetto in above the passaggio and flips the rest of
    the way to falsetto over FLIP_ABOVE semitones past the mix zone, and
    where the profile's stability map says that register cracks on this vowel
    at this pitch and the other one doesn't (then it sings a mix, at least
    MIX_FLIP falsetto). "auto" blends chest into falsetto around the
    passaggio (mix_grade). "chest", "falsetto" or a number fix it."""
    m = str(mode).strip().lower()
    auto = m == "auto"
    fixed = _register_mode(mode)
    nf = len(tf)
    picks = []                          # (start, end, register)
    for s, a, b in clean:
        if s == "_" or not _sung(s, a, b):
            continue
        m = (tf >= a) & (tf < b)
        if not m.any():
            continue
        ov = override[m] if override is not None else np.array([np.nan])
        ov = ov[np.isfinite(ov)]
        f = float(np.median(f0[m]))
        if len(ov):
            r = float(np.median(ov))
        elif fixed is not None:
            r = fixed
        elif not auto:
            r = float(fitted(f) if callable(fitted) else fitted)
            if r < 0.5:
                r = max(r, FITTED_MIX * float(mix_grade(f, pas)))
                # past the mix zone, flip the rest of the way to head voice
                st = 12 * np.log2(max(f, 1.0) / pas)
                if st > MIX_ABOVE:
                    x = np.clip((st - MIX_ABOVE) / FLIP_ABOVE, 0.0, 1.0)
                    r = max(r, FITTED_MIX + (1.0 - FITTED_MIX) * x * x * (3 - 2 * x))
            other = 1.0 - round(r)
            if (_cracks(stability, round(r), s, f, margin=1)
                    and not _cracks(stability, other, s, f)):
                r = max(MIX_FLIP, float(mix_grade(f, pas))) if other == 1.0 else other
        else:
            r = float(mix_grade(f, pas))
        picks.append((a, b, r))
    if not picks:
        fr = float(fitted(float(np.median(f0)))) if callable(fitted) else float(fitted)
        return np.full(nf, (0.0 if auto else fr) if fixed is None else fixed)
    reg = np.full(nf, picks[0][2])
    prev_r, prev_end = picks[0][2], picks[0][1]
    for a, b, r in picks[1:]:
        if r != prev_r:
            # straddle the boundary: a ramp inside the previous vowel's tail
            # was heard as a "turn" at the end of a steady note
            lo, hi = max(prev_end, a - REG_RAMP / 2), a + REG_RAMP / 2
            reg += (r - prev_r) * _ramp(tf, lo, hi)
        prev_r, prev_end = r, b
    return np.clip(reg, 0.0, 1.0)


def glottal_posture(add, f0, reg, ref_f0, falsetto_gap=None):
    """Rest glottal area per frame for a voice whose rest area is `add` at
    ref_f0. Chest voice closes toward MODAL_ADD_HIGH over the octave above
    ref_f0 (singers add medial compression going up; a breathy gap left open
    at high pitch makes the folds flutter and crack). Falsetto keeps a small
    gap, inside FALSETTO_ADD."""
    up = np.clip(np.log2(np.maximum(f0, 1.0) / ref_f0), 0.0, 1.0)
    modal = add + (min(add, MODAL_ADD_HIGH) - add) * up
    # falsetto_gap: a voice's own minimum (0 = head voice: the thin-fold
    # vibration of falsetto with full closure, tarou's "kire" style)
    lo = FALSETTO_ADD[0] if falsetto_gap is None else float(falsetto_gap)
    fal = float(np.clip(add, lo, FALSETTO_ADD[1]))
    return (1 - reg) * modal + reg * fal


TUNE_ABOVE = 1.2       # tuned F1 must clear the highest sung pitch by 20%
TUNE_BELOW = 0.7       # or stay at least 30% under the lowest one (closer
                       # F1 under F0 makes the folds flutter and crack)
TUNE_LOCK = (0.86, 1.10)  # F1/F0 where the folds have no steady pitch: they jump across F1
                          # (sweeping tension on pjs e at G5: nothing from -265 to +221 cents),
                          # so notes there sag 40-130 cents (measured on every profile)
TUNE_LOCK_ROUND = 0.78   # its lower edge for o (narrow rounded lips): unstable down to ~0.78
TUNE_LOCK_SAFE = 0.03     # wanted margin outside it (log), for the F1 estimate's error
TUNE_FITTED_MARGIN = 2.0  # semitones above a vowel's recorded pitch left untuned
_F1 = {}


def vowel_f1(sym, scale=1.0, pharynx=1.0, f0=None):
    """F1 the simulator produces for a vowel (tube model on the simulator's
    grid, raised ~8% for wall and glottal loading; within ~8% of LPC
    measurements of synthesized vowels), on the voice's own anatomy: its
    pharynx proportion and its vowel shape at that pitch (pitch layers)."""
    from . import tract, vowels
    lf = None if f0 is None else round(float(np.log2(max(f0, 1.0))) * 48)
    key = (sym, round(scale, 3), round(pharynx, 3), lf, vowels.PROFILE_VERSION[0])
    if key not in _F1:
        r = vowels.resonances(tract.warp(tract.vowel(sym, 0.5, f0), pharynx), 1,
                              grid=vowels.sim_grid(scale))
        _F1[key] = float(r[0]) * 1.08 if len(r) else 1e9
    return _F1[key]


def fitted_pitches(prof):
    """{vowel: highest pitch (Hz) the profile has a recorded fit of it at}."""
    if not prof:
        return {}
    out = {}
    for L in prof.layers or []:
        for v in L.get("vowels") or {}:
            out[v] = max(out.get(v, 0.0), float(L["f0"]))
    for v in prof.model.get("anchors") or prof.measured or []:
        out.setdefault(v, float(prof.f0))
    return out


def _tune_cands(core, how):
    """`core` opened (how='lowered') or closed (how='raised') in 1/8 steps:
    'a', 'a_o1'..'a_o7', then one more step. Each appended diacritic blends
    the whole shape toward the base vowel's neighbour (so a diacriticised
    core like o_o compounds: o_o_o3 is 3/8 of the way from o_o to O), the
    same semantics the old whole-step chain had, only finer."""
    from .vowels import SHAPE_MODS, _neighbour, split_diacritics
    base, mods = split_diacritics(core)
    nb = _neighbour(base, how)
    d = "_o" if how == "lowered" else "_r"
    out = [core]
    if nb is None:
        return out
    out += [f"{core}{d}{j}" for j in range(1, 8)]
    name = SHAPE_MODS[d]
    if any(m == name or (isinstance(m, tuple) and m[0] == name) for m in mods):
        out.append(core + d)      # already partly lowered/raised: compound further
    else:
        out.append(nb)            # plain core: the neighbour itself
    return out


def tune_vowels(segments, tf, f0, scale, fitted=None, pharynx=None):
    """Formant tuning, as trained singers do (Sundberg 1977): when a note's
    pitch rises above F1 of its vowel, open the vowel (a continuous blend
    toward the lowered neighbour, X-SAMPA _o) so F1 clears the pitch by the
    smallest change that does it. F1 close to F0 is avoided: the folds then
    lock onto the resonance and go flat (the paper's "F0 pulled toward F1"),
    so a vowel is either opened until F1 is clearly above the pitch or left
    where F1 is clearly below it.

    Vowels a voice profile fitted from recordings (`fitted`: {vowel: highest
    recorded pitch}) are left alone up to TUNE_FITTED_MARGIN above that
    pitch: there the fitted shape already is what the singer does."""
    from .vowels import is_vowel
    fitted = fitted or {}
    out = []
    for s, a, b in segments:
        core = s.rstrip(":~")
        suffix = s[len(core):]
        m = (tf >= a) & (tf < b)
        if not is_vowel(core) or not m.any():
            out.append([s, a, b])
            continue
        # the note's own pitch: its middle 80%, so a portamento sliding in
        # from the last note doesn't count as range
        fm = f0[m][int(0.1 * m.sum()):max(int(0.9 * m.sum()), int(0.1 * m.sum()) + 1)]
        hi, lo = float(np.percentile(fm, 95)), float(np.percentile(fm, 5))
        mid = float(np.median(fm))
        ph = float(pharynx(mid)) if callable(pharynx) else float(pharynx or 1.0)
        if core in fitted and hi <= fitted[core] * 2 ** (TUNE_FITTED_MARGIN / 12):
            out.append([s, a, b])
            continue
        cands = _tune_cands(core, "lowered")
        f1 = [vowel_f1(c, scale, ph, mid) for c in cands]
        if f1[0] >= TUNE_ABOVE * hi:
            pick = core                                   # no problem
        else:
            above = next((c for c, f in zip(cands, f1) if f >= TUNE_ABOVE * hi), None)
            below = [c for c, f in zip(cands, f1) if f <= TUNE_BELOW * lo]
            if above:
                pick = above
            elif below:
                pick = below[-1]                          # loudest safe one
            else:
                # none clears comfortably. Within TUNE_LOCK of F1 the folds have no
                # steady pitch at all (they jump across F1, tools/f1_lock_map.py), so
                # take the smallest change, opened or raised (_r: F1 below the pitch,
                # the vowel modification sopranos use), that stays outside it
                edge = TUNE_LOCK_ROUND if core[0] in "oO" else TUNE_LOCK[0]

                def margin(f):
                    return max(np.log(edge * lo / f), np.log(f / (TUNE_LOCK[1] * hi)))
                raised = _tune_cands(core, "raised")
                fb = dict(zip(cands, f1))
                fb.update((c, vowel_f1(c, scale, ph, mid)) for c in raised[1:])
                both = [core]
                for j in range(1, len(cands)):
                    both.append(cands[j])
                    if j < len(raised):
                        both.append(raised[j])
                safe = [c for c in both if margin(fb[c]) >= TUNE_LOCK_SAFE]
                pick = safe[0] if safe else max(both, key=lambda c: margin(fb[c]))
        out.append([pick + suffix, a, b])
    return out


def render_score(text, seed=0):
    """Compile and render a score offline. Returns (audio, fs, Compiled)."""
    from .constants import FS_OUT
    from .stream import Voice
    comp = compile_score(parse_score(text))
    v = Voice(seed=seed, **comp.voice)
    nf = len(comp.ctrl["f0"])
    out = v.process(comp.ctrl, nf)
    return out["audio"], FS_OUT, comp
