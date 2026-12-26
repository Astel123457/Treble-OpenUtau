"""Minimal articulatory layer: a timed phone list -> simulator control tracks.

Each consonant is a constriction (place in cm above the glottis, target area,
length) laid over a background vowel shape. The background glides from one
vowel to the next, and consonants ride on that glide (Ohman 1966). Glottal
abduction and velum opening are separate timed gestures, so voicing,
aspiration and nasal coarticulation fall out of the physics.

Input is a string of space-separated phones with optional durations in ms:
    "_ h e l o U _"         or        "a:200 m:90 a:250"
Phone symbols (X-SAMPA-like):
    vowels      all 28 X-SAMPA vowels: i y 1 } M u I Y U e 2 @\\ 8 7 o @ E 9 3
                3\\ V O { 6 a & A Q, plus ':' (long) and '~' (nasalised)
    stops       p b t d k g        nasals  m n N
    fricatives  f v T D s z S Z h  affricates tS dZ ts dz
    approximants l r w j           tap 4 (Japanese r)   silence _
"""
from dataclasses import dataclass, field

import numpy as np

import dataclasses
import re

from . import tract
from .vowels import TABLE as VOWEL_TABLE
from .constants import N_SUPRA

# Places of articulation: cm above the glottis on the 17.46 cm reference tract
LIPS, LABIODENT, DENTAL, ALVEOLAR = 17.2, 17.0, 16.4, 15.6
POSTALV, RETRO, ALVPAL, PALATAL = 14.6, 14.9, 14.0, 13.2
VELAR, UVULAR, PHARYNX = 11.5, 9.6, 6.0
# raised jaw for coronal obstruents: the teeth and lips stay close whatever
# the vowel, which keeps the small front cavity that gives /s/ its hiss
JAW = (16.9, 2.0, 1.2)
SJAW = (16.9, 1.2, 1.0)          # tighter for sibilants


@dataclass
class Phone:
    kind: str          # vowel stop nasal fricative approx tap trill h glottal silence
    constrictions: list = field(default_factory=list)  # (centre_cm, area, len_cm)
    voiced: bool = True
    velum: float = 0.0
    vowel: str = None
    duration: float = 0.1              # default seconds
    noise: float = 1.0                 # turbulence gain: high with a teeth
                                       # obstacle (s, S), low without (f, T)
    target: str = None                 # glides move the whole tract toward
                                       # this vowel before constricting
    release: float = None              # opening time in s (overrides RAMPS)
    abduct: float = None               # peak glottal opening (cm^2) when
                                       # voiceless; None = ABDUCTION
    vot: float = None                  # voice onset delay after release, s
    adduct_delta: float = 0.0          # added to rest glottal area (cm^2):
                                       # + breathy, - pressed/creaky
    lung_mult: float = 1.0             # lung pressure factor during the phone
    asp: float = 1.0                   # glottal turbulence gain (breathiness)
    trill: float = 0.0                 # trill rate (Hz): the constriction
                                       # opens and closes this fast
    nasal_release: bool = False        # velum opens at the release (_n)
    expand: float = 1.0                # pharynx expansion factor (implosives)
    body: tuple = None                 # (vowel, weight): the tongue body moves this
                                       # share of the way to that vowel's shape
    lateral: float = 0.0               # a lateral's pocket (cm^2): the closed cavity
                                       # beside the tongue-tip contact, a side branch
                                       # of the tract (stream: lateral, lateral_pos)
    ipa: str = ""


LATERAL = 0.6          # cm^2: a lateral's pocket (side branch, stream.LATERAL_LEN long)


def _P(kind, cons=(), **kw):
    return Phone(kind, list(cons), **kw)


VOICELESS_ASP_CUTOFF = 2500.0   # Hz: noise colour of aspiration in voiceless phones
STOP_ASP = 1.6        # aspiration gain from a voiceless stop's release to its vowel
                      # (/h/ has its own; recorded k/t aspiration sits ~5-10 dB
                      # under the vowel above 2 kHz)
STOP_ABDUCT = 0.2    # cm^2: glottal opening of a voiceless stop
V, VL = dict(), dict(voiced=False)
PHONES = {
    "_": Phone("silence", voiced=False, duration=0.15),
    # every X-SAMPA vowel (shapes fitted in nlsf/vowels.py)
    **{v: Phone("vowel", vowel=v, duration=0.10 if v == "@" else 0.16,
                ipa=VOWEL_TABLE[v][0]) for v in VOWEL_TABLE},

    # ---- plosives: sung closures are short; voiceless ones open the
    # glottis only a little (unaspirated, as in Japanese and most singing)
    "p":   _P("stop", [(LIPS, 0.0, 0.8)], **VL, duration=0.085, noise=1.2, abduct=STOP_ABDUCT, ipa="p"),
    "b":   _P("stop", [(LIPS, 0.0, 0.8)], duration=0.055, noise=1.2, ipa="b"),
    "t":   _P("stop", [(ALVEOLAR, 0.0, 1.0), JAW], **VL, duration=0.095, noise=0.4, abduct=STOP_ABDUCT, ipa="t"),
    "d":   _P("stop", [(ALVEOLAR, 0.0, 1.0), JAW], duration=0.045, noise=0.4, ipa="d"),
    "t`":  _P("stop", [(RETRO, 0.0, 1.0)], **VL, duration=0.095, noise=0.6, abduct=STOP_ABDUCT, ipa="ʈ"),
    "d`":  _P("stop", [(RETRO, 0.0, 1.0)], duration=0.045, noise=0.6, ipa="ɖ"),
    "c":   _P("stop", [(PALATAL, 0.0, 2.5)], **VL, duration=0.095, noise=2.0, abduct=STOP_ABDUCT, ipa="c"),
    "J\\": _P("stop", [(PALATAL, 0.0, 2.5)], duration=0.06, noise=2.0, ipa="ɟ"),
    "k":   _P("stop", [(VELAR, 0.0, 1.6)], **VL, duration=0.095, noise=4.0, abduct=STOP_ABDUCT, ipa="k"),
    "g":   _P("stop", [(VELAR, 0.0, 1.6)], duration=0.06, noise=4.0, ipa="g"),
    "q":   _P("stop", [(UVULAR, 0.0, 1.6)], **VL, duration=0.095, noise=3.0, abduct=STOP_ABDUCT, ipa="q"),
    "G\\": _P("stop", [(UVULAR, 0.0, 1.6)], duration=0.06, noise=3.0, ipa="ɢ"),
    "?":   _P("glottal", duration=0.06, adduct_delta=-0.25, ipa="ʔ"),

    # ---- nasals: oral closure plus open velum
    "m":   _P("nasal", [(LIPS, 0.0, 0.8)], velum=0.8, duration=0.08, ipa="m"),
    "F":   _P("nasal", [(LABIODENT, 0.0, 0.6)], velum=0.8, duration=0.08, ipa="ɱ"),
    "n":   _P("nasal", [(ALVEOLAR, 0.0, 1.0)], velum=0.8, duration=0.07, ipa="n"),
    "n`":  _P("nasal", [(RETRO, 0.0, 1.0)], velum=0.8, duration=0.07, ipa="ɳ"),
    "J":   _P("nasal", [(PALATAL, 0.0, 2.5)], velum=0.8, duration=0.08, ipa="ɲ"),
    "N":   _P("nasal", [(VELAR - 0.5, 0.0, 1.6)], velum=0.8, duration=0.08, ipa="ŋ"),
    "N\\": _P("nasal", [(UVULAR, 0.0, 1.6)], velum=0.8, duration=0.08, ipa="ɴ"),

    # ---- trills: the articulator flutters open and closed (~2-3 contacts)
    "B\\": _P("trill", [(LIPS, 0.3, 0.8)], duration=0.09, trill=22.0, noise=0.2, ipa="ʙ"),
    "r":   _P("trill", [(ALVEOLAR, 0.3, 0.8)], duration=0.09, trill=26.0, noise=0.2, ipa="r"),
    "R\\": _P("trill", [(UVULAR, 0.35, 1.4)], duration=0.09, trill=28.0, noise=0.3, ipa="ʀ"),

    # ---- taps / flaps: one quick, nearly complete contact
    "4":   _P("tap", [(ALVEOLAR, 0.1, 0.8)], duration=0.035, noise=0.1, ipa="ɾ"),
    "r`":  _P("tap", [(RETRO, 0.1, 0.8)], duration=0.035, noise=0.1, ipa="ɽ"),
    "l\\": _P("tap", [(ALVEOLAR, 0.18, 0.8)], duration=0.035, noise=0.1, ipa="ɺ"),

    # ---- fricatives
    "p\\": _P("fricative", [(LIPS, 0.12, 0.8)], **VL, duration=0.10, noise=0.6, ipa="ɸ"),
    "B":   _P("fricative", [(LIPS, 0.18, 0.8)], duration=0.07, noise=0.5, ipa="β"),
    "f":   _P("fricative", [(LABIODENT, 0.1, 0.6)], **VL, duration=0.11, noise=0.7, ipa="f"),
    "v":   _P("fricative", [(LABIODENT, 0.2, 0.6)], duration=0.09, noise=0.7, ipa="v"),
    "T":   _P("fricative", [(DENTAL, 0.12, 0.8), JAW], **VL, duration=0.11, noise=0.07, ipa="θ"),
    "D":   _P("fricative", [(DENTAL, 0.12, 0.8), JAW], duration=0.07, noise=0.07, ipa="ð"),
    # /s z/: groove just behind the teeth, jaw high, so the small front
    # cavity puts the hiss at 5-8 kHz (checked against recorded /s/)
    "s":   _P("fricative", [(ALVEOLAR + 0.3, 0.05, 0.6), SJAW], **VL, duration=0.12, noise=1.3, ipa="s"),
    "z":   _P("fricative", [(ALVEOLAR + 0.3, 0.05, 0.6), SJAW], duration=0.09, noise=1.3, ipa="z"),
    "S":   _P("fricative", [(POSTALV, 0.12, 1.6), (LIPS, 1.2, 1.0)], **VL, duration=0.12, ipa="ʃ"),
    "Z":   _P("fricative", [(POSTALV, 0.12, 1.6), (LIPS, 1.2, 1.0)], duration=0.09, ipa="ʒ"),
    "s`":  _P("fricative", [(RETRO, 0.08, 0.8), (LIPS, 1.5, 1.0)], **VL, duration=0.12, noise=1.0, ipa="ʂ"),
    "z`":  _P("fricative", [(RETRO, 0.08, 0.8), (LIPS, 1.5, 1.0)], duration=0.09, noise=1.0, ipa="ʐ"),
    "s\\": _P("fricative", [(ALVPAL + 0.8, 0.08, 1.2), SJAW], **VL, duration=0.12, noise=1.1, ipa="ɕ"),
    "z\\": _P("fricative", [(ALVPAL + 0.8, 0.08, 1.2), SJAW], duration=0.09, noise=1.1, ipa="ʑ"),
    "C":   _P("fricative", [(PALATAL + 1.0, 0.1, 1.2)], **VL, duration=0.11, noise=1.0, ipa="ç"),
    "j\\": _P("fricative", [(PALATAL + 1.0, 0.14, 1.2)], duration=0.08, noise=0.6, ipa="ʝ"),
    "x":   _P("fricative", [(VELAR, 0.12, 1.6)], **VL, duration=0.11, noise=1.5, ipa="x"),
    "G":   _P("fricative", [(VELAR, 0.16, 1.6)], duration=0.08, noise=0.8, ipa="ɣ"),
    "X":   _P("fricative", [(UVULAR, 0.12, 1.6)], **VL, duration=0.11, noise=1.5, ipa="χ"),
    "R":   _P("fricative", [(UVULAR, 0.18, 1.6)], duration=0.08, noise=0.6, ipa="ʁ"),
    "X\\": _P("fricative", [(PHARYNX, 0.15, 2.0)], **VL, duration=0.11, noise=1.2, ipa="ħ"),
    "?\\": _P("fricative", [(PHARYNX, 0.25, 2.0)], duration=0.08, noise=0.3, ipa="ʕ"),
    "K":   _P("fricative", [(ALVEOLAR, 0.08, 1.0)], **VL, duration=0.11, noise=0.8, ipa="ɬ"),
    "K\\": _P("fricative", [(ALVEOLAR, 0.1, 1.0)], duration=0.08, noise=0.5, ipa="ɮ"),
    "x\\": _P("fricative", [(POSTALV, 0.15, 1.6), (VELAR, 0.2, 1.6)], **VL, duration=0.11, noise=1.0, ipa="ɧ"),
    # /h/ between vowels is breathy voice: the folds keep vibrating
    "h":   _P("h", **VL, duration=0.08, abduct=0.10, noise=3.0, ipa="h"),
    "h\\": _P("h", duration=0.08, adduct_delta=0.06, noise=2.5, ipa="ɦ"),

    # ---- approximants (laterals: the tube model has no side channels, so a
    # lateral is an equivalent central narrowing)
    "v\\": _P("approx", [(LABIODENT, 0.3, 0.6)], duration=0.07, noise=0.1, ipa="ʋ"),
    # English r: bunched tongue + pharyngeal narrowing + slight rounding
    # (the r-colouring shape fitted to [ɝ], tightened), F3 well below 2 kHz
    "r\\": _P("approx", [(12.2, 0.3, 1.0), (6.0, 0.9, 3.0), (LIPS, 1.6, 1.0)],
              duration=0.08, noise=0.1, ipa="ɹ"),
    "r\\`": _P("approx", [(RETRO, 0.3, 1.0), (6.0, 1.2, 3.0)], duration=0.08, noise=0.1, ipa="ɻ"),
    "j":   _P("approx", [(PALATAL, 0.18, 4.0)], duration=0.08, target="i", noise=0.1, ipa="j"),
    "M\\": _P("approx", [(VELAR, 0.35, 2.5)], duration=0.08, target="M", noise=0.1, ipa="ɰ"),
    "w":   _P("approx", [(LIPS, 0.12, 0.8)], duration=0.08, target="u", noise=0.1, ipa="w"),
    "W":   _P("approx", [(LIPS, 0.12, 0.8)], **VL, duration=0.09, target="u", noise=0.6, abduct=0.2, ipa="ʍ"),
    "H":   _P("approx", [(LIPS, 0.15, 0.8)], duration=0.08, target="y", noise=0.1, ipa="ɥ"),
    "l":   _P("approx", [(ALVEOLAR, 0.25, 1.0)], duration=0.07, noise=0.1, lateral=LATERAL, ipa="l"),
    "l`":  _P("approx", [(RETRO, 0.25, 1.0)], duration=0.07, noise=0.1, ipa="ɭ"),
    "L":   _P("approx", [(PALATAL, 0.22, 2.5)], duration=0.07, noise=0.1, ipa="ʎ"),
    "L\\": _P("approx", [(VELAR, 0.25, 1.6)], duration=0.07, noise=0.1, ipa="ʟ"),
    "5":   _P("approx", [(ALVEOLAR, 0.25, 1.0), (VELAR, 0.8, 2.5)], duration=0.07, noise=0.1,
               lateral=LATERAL, ipa="ɫ"),
}
# tongue-body coarticulation: a coronal or dorsal closure brings the whole
# tongue with it (forward for t d n s l, up and forward for k g ng), so
# F2/F3 start from the consonant's locus and move into the vowel; without it
# every closure was only a local pinch on the vowel-to-vowel path, the vowel
# after it already in place at the release, and all places sounded labial
# (adair's recordings: /M/ F2 ~1800 Hz just after d g n, ~1420 after b;
# the synthesis gave 1300 after every one)
BODY = {**{c: ("e", 0.5) for c in ("t", "d", "n", "s", "z", "l", "4", "ts", "dz", "t`", "d`", "n`")},
        **{c: ("i", 0.5) for c in ("S", "Z", "s\\", "z\\", "J", "c", "J\\", "C", "j\\")},
        **{c: ("i", 0.4) for c in ("k", "g", "N", "x", "G")}}
for _c, _b in BODY.items():
    if _c in PHONES:
        PHONES[_c] = dataclasses.replace(PHONES[_c], body=_b)
BODY_IN = 0.06       # s: the tongue body gets there by the closure
BODY_CARRY = 0.08    # s: and returns to the vowel over this long after the release

AFFRICATES = {"tS": ("t", "S"), "dZ": ("d", "Z"), "ts": ("t", "s"), "dz": ("d", "z"),
              "ts\\": ("t", "s\\"), "dz\\": ("d", "z\\"), "pf": ("p", "f"),
              "tK": ("t", "K"), "dK\\": ("d", "K\\"), "kx": ("k", "x"),
              "t`s`": ("t`", "s`"), "d`z`": ("d`", "z`")}
AFFRICATE_DUR = 0.12        # s: default length of an affricate (ts, ch, j ...)
AFFRICATE_STOP_SHARE = 0.35 # of which the stop's closure; the fricative gets the rest


def is_affricate_pair(a, b):
    """True if symbols a, b are the stop and fricative halves of an affricate."""
    try:
        pa, pb = phone(a), phone(b)
    except ValueError:
        return False
    return pa.kind == "stop" and pb.kind == "fricative"


UNSUPPORTED = {"O\\": "ʘ", "|\\": "ǀ", "!\\": "ǃ", "=\\": "ǂ", "|\\|\\": "ǁ"}

# ramp times (onset, release) in seconds, per manner
STOP_RELEASE = 0.04   # default stop opening time, s
RAMPS = {"tap": (0.012, 0.012), "stop": (0.02, STOP_RELEASE), "nasal": (0.025, 0.02),
         "fricative": (0.03, 0.03), "approx": (0.06, 0.06), "trill": (0.02, 0.02)}
ABDUCTION = 0.25      # cm^2, voiceless glottal opening
VOICED_FRIC_NOISE = 4.0  # frication gain of voiced fricatives: the Re^2 noise law
                         # makes their ~3x lower airflow ~20 dB quieter than /s/,
                         # recordings show ~10 dB
FRIC_EXPANSION = 0.0   # share of a voiced stop's pharynx expansion in voiced fricatives
VOICED_FRIC_ADD = 0.08  # cm^2: glottal rest area during a voiced fricative, at least
VOICED_FRIC_OPEN = 0.05  # cm^2 extra glottal opening in voiced fricatives,
                         # so enough air reaches the constriction to hiss
EXPANSION = 3.0       # active pharynx expansion during voiced stop closure
VOT = 0.03            # aspiration after a voiceless stop release, s
                      # (English is longer, ~0.05-0.07; Japanese ~0.02-0.04)
VELUM_LEAD, VELUM_LAG = 0.06, 0.05
# sections a nasal's oral closure may narrow: those above the velum port
from .constants import SECTION_LEN as _SL, VELUM_JUNCTION as _VJ  # noqa: E402
NASAL_PATH = np.clip((tract.SECTION_POS - (_VJ + 1) * _SL) / (2 * _SL), 0.0, 1.0)
# nasal coarticulation: the velum starts opening during a vowel before a
# nasal (anticipatory, from NASAL_ANTICIPATE of the way through the vowel, at
# most NASAL_ANTICIPATE_MAX s ahead) and closes gradually in a vowel after one
# (carryover, NASAL_CARRY s), to NASAL_COART x the nasal's own opening
NASAL_COART = 0.3
NASAL_ANTICIPATE, NASAL_ANTICIPATE_MAX = 0.4, 0.25
NASAL_CARRY = 0.1
APPROX_GLIDE_IN, APPROX_GLIDE_OUT = 0.03, 0.09   # s: an approximant's release
                       # before / into the next vowel (at most 40% of the vowel)
NASAL_APPROACH = 0.12  # s: closing movement into a nasal after a vowel (at most half
                       # the vowel); recognizer hears ng 60-75% (0% with none), n 70-90%
RELEASE = 0.18        # s: a voiced phone ending in a rest fades over this long
                      # (recorded notes: median 100-175 ms from 90% to 10%)
RELEASE_LEAD = 0.3    # share of the release before the note's end
RELEASE_OPEN_TIME = 1.0  # share of the release over which the glottis opens
RELEASE_HOLD = 0.4    # fold tension raised by up to this share as a release opens
                      # the glottis: the opening lowers the folds' own frequency
                      # faster than the pitch lock follows (a 1-2 semitone sag
                      # at every phrase end). Feed-forward, so the lock stays calm
RELEASE_OPEN = 0.2    # cm^2: the glottis opens toward this as a note ends, so
                      # the voice thins into breath instead of stopping like a
                      # glottal stop (heard as a click or "k"); it stays open
                      # (breathing) through the rest until the next voiced phone
VOWEL_REACH = 0.11    # s: a vowel's shape is reached at most this long after
                      # it starts (and left at most this long before its end);
                      # also the cap on half of a vowel-to-vowel glide window
VOWEL_SPEED = 5.6     # log-area units/s: articulator speed for vowel glides.
                      # The glide window scales with how far apart the two
                      # vowel shapes are (RMS log-area distance; median pair
                      # 1.23 -> the 0.22 s window long notes always had), not
                      # with the note length: the same pair used to move at
                      # half speed in long notes. Calibrated so a median pair
                      # keeps the recorded ~105 ms 10-90% move
                      # (tools/transition_speed.py)
VOWEL_REACH_MIN = 0.03  # s: floor on half a glide window (tiny moves don't snap)
CONSTRICT_POWER = 4.0 # passage area ~ (1 - closure weight)^p: opens slowly at first
RELEASE_MIN = 0.015    # s: shortest constriction release (faster ones burst
                      # far louder than real consonants)
ONSET_ADD = 0.0       # cm^2: a voiced sound starting after a rest or a voiceless
                      # consonant begins with the folds brought this close, then
                      # relaxes to the voice's own (possibly breathy) setting.
                      # A breathy glottis near threshold otherwise takes ~90 ms
                      # to start vibrating, so vowels began late
ONSET_HOLD, ONSET_RELAX = 0.03, 0.06   # s after the onset: hold, then relax
GLOTTAL_CLOSE = 0.008 # s: the glottis closes this fast for the vowel after aspiration
ONSET_LEAD = 0.02    # s: before a vowel, a voiceless consonant's glottis is
                      # closed this early, so the folds are vibrating at the
                      # vowel onset. With 0 the frication / aspiration faded
                      # before voicing started: a 10-20 ms silent notch between
                      # s, sh, ts, k... and the vowel, 20-30 dB under both
                      # (heard as a gap; tools/cv_gap.py against the singer's
                      # CV recordings: 0.02 brings it within their spread)
REST_BREATH = 0.06    # s: breath pressure is up by the end of a rest
ONSET_REACH = 0.02    # s: after a rest, a vowel is on target this soon after
                      # its onset (the rest of the move happens in the rest)
VOWEL_FRICATION = 0.1 # residual turbulence gain outside consonants: the fitted
                      # /i u/ shapes are narrower than real ones and would hiss
LONG = 1.7             # duration factor for the X-SAMPA length mark ":"
NASAL_VOWEL = 0.45     # velum opening (cm^2) for a nasalised phone "~"

# ---------------------------------------------------------------------------
# X-SAMPA diacritics. Vowel-quality ones change the vowel's shape (handled in
# vowels.area); the rest change how a phone is produced.
# ---------------------------------------------------------------------------
from .vowels import SHAPE_MODS  # noqa: E402  (_o _r _" _+ _- _x _O _c _A _q `)

PHONE_MODS = {
    "_0": "voiceless", "_v": "voiced", "_h": "aspirated", "_w": "labialised",
    "_j": "palatalised", "_G": "velarised", "_?\\": "pharyngealised",
    "_e": "velarised", "_~": "nasalised", "~": "nasalised", "_n": "nasal release",
    "_l": "lateral release", "_}": "unreleased", "_t": "breathy voice",
    "_k": "creaky voice", "_=": "syllabic", "=": "syllabic", "_^": "non-syllabic",
    "_X": "extra short", ":\\": "half long", ":": "long", "_d": "dental",
    "_a": "apical", "_m": "laminal", "_N": "linguolabial", "_>": "ejective",
    "_<": "implosive", "_+": "advanced", "_-": "retracted", "_O": "more rounded",
    "_c": "less rounded",
}
IGNORED = ("_H", "_M", "_L", "_F", "_R", "_T", "_B", "<F>", "<R>")  # tones
_MODS = sorted(set(PHONE_MODS) | set(SHAPE_MODS), key=len, reverse=True)


def _shift(cons, dx):
    return [(c + dx, a, l) for c, a, l in cons]


def _apply(ph, mod, sym):
    """Return a copy of phone ph with one diacritic applied."""
    r = dataclasses.replace
    if mod not in PHONE_MODS:          # vowel-quality mark on a consonant
        return ph
    how = PHONE_MODS[mod]
    cons = list(ph.constrictions)
    if how == "voiceless":
        if ph.kind == "vowel" or ph.kind in ("nasal", "approx", "tap", "trill"):
            return r(ph, voiced=False, abduct=0.3, asp=2.5)   # whispered
        return r(ph, voiced=False, abduct=ph.abduct or (0.14 if ph.kind == "stop" else None))
    if how == "voiced":
        return r(ph, voiced=True, abduct=None)
    if how == "aspirated":
        # the aspiration sits before the vowel onset, so the stop is long
        # enough for a closure plus its VOT
        return r(ph, abduct=0.25, vot=0.065, duration=max(ph.duration, 0.045 + 0.065))
    if how == "labialised":
        return r(ph, constrictions=cons + [(17.35, 0.5, 0.3)])   # rounded lip edge
    if how == "palatalised":
        return r(ph, constrictions=cons + [(PALATAL, 0.45, 3.0)])
    if how == "velarised":
        return r(ph, constrictions=cons + [(VELAR, 0.7, 2.5)])
    if how == "pharyngealised":
        return r(ph, constrictions=cons + [(PHARYNX, 0.6, 2.5)])
    if how == "nasalised":
        return r(ph, velum=max(ph.velum, NASAL_VOWEL))
    if how == "nasal release":
        return r(ph, nasal_release=True, noise=ph.noise * 0.3)
    if how == "lateral release":
        return r(ph, noise=ph.noise * 0.4, release=0.03)
    if how == "unreleased":
        return r(ph, noise=0.0, release=0.09, vot=0.0)
    if how == "breathy voice":
        return r(ph, adduct_delta=ph.adduct_delta + 0.06, asp=ph.asp * 3.0)
    if how == "creaky voice":
        return r(ph, adduct_delta=ph.adduct_delta - 0.035, lung_mult=ph.lung_mult * 0.75)
    if how == "syllabic":
        return r(ph, duration=max(ph.duration * 1.8, 0.14))
    if how == "non-syllabic":
        return r(ph, duration=ph.duration * 0.5)
    if how == "extra short":
        return r(ph, duration=ph.duration * 0.5)
    if how == "half long":
        return r(ph, duration=ph.duration * 1.3)
    if how == "long":
        return r(ph, duration=ph.duration * LONG)
    if how == "dental":
        return r(ph, constrictions=[(DENTAL if abs(c - ALVEOLAR) < 1.2 else c, a, l)
                                    for c, a, l in cons])
    if how in ("apical", "laminal"):
        return r(ph, constrictions=_shift(cons, 0.3 if how == "apical" else -0.3))
    if how == "linguolabial":
        return r(ph, constrictions=[(16.9 if c > 14 else c, a, l) for c, a, l in cons])
    if how == "advanced":
        return r(ph, constrictions=_shift(cons, 0.6))
    if how == "retracted":
        return r(ph, constrictions=_shift(cons, -0.6))
    if how == "more rounded":
        return r(ph, constrictions=cons + [(LIPS, 0.4, 1.0)])
    if how == "less rounded":
        return r(ph, constrictions=[(c, a * (2.0 if c > 16.5 else 1.0), l) for c, a, l in cons],
                 target=None if ph.target in ("u", "y") else ph.target)
    if how == "ejective":        # glottis shut during the closure, sharp burst
        return r(ph, voiced=False, adduct_delta=-0.25, abduct=0.0, noise=ph.noise * 2,
                 vot=0.06)
    if how == "implosive":       # larynx lowering: strong cavity expansion
        return r(ph, voiced=True, expand=3.0, noise=ph.noise * 0.5)
    raise ValueError(f"diacritic {mod!r} not handled")


def _split(sym):
    """Longest known base symbol, then a list of diacritics."""
    from .vowels import TABLE
    for n in range(len(sym), 0, -1):
        base = sym[:n]
        if base in PHONES or base in TABLE or base in AFFRICATES:
            rest, mods = sym[n:], []
            while rest:
                for m in _MODS:
                    if rest.startswith(m):
                        # a blend diacritic may carry a strength digit ('a_o3')
                        k = len(m) + 1 if m in ("_o", "_r") and len(rest) > len(m) \
                            and rest[len(m)].isdigit() and rest[len(m)] != "0" else len(m)
                        mods.append(rest[:k])
                        rest = rest[k:]
                        break
                else:
                    for t in IGNORED:
                        if rest.startswith(t):
                            rest = rest[len(t):]
                            break
                    else:
                        mods = None
                        break
            if mods is not None:
                return base, mods
    return None, None


_ADJUSTED = {}      # (symbol, profile version) -> phone with profile adjustments


def phone(sym):
    """Look up a phone. Diacritics are applied on demand: e_o, a~:, k_w_h,
    n_0, i_0 (whispered), @` (rhotic), t_d, s_j, p_>, b_<, ... Leading
    stress marks (" %) are ignored, as are tone marks. A voice profile's
    consonant fit (vowels.PROFILE_CONS) is applied on top."""
    from .vowels import PROFILE_CONS, PROFILE_VERSION
    if not PROFILE_CONS:
        return _phone(sym)
    key = (sym, PROFILE_VERSION[0])
    if key not in _ADJUSTED:
        ph = _phone(sym)
        key0 = sym if sym in PROFILE_CONS else _cons_base(sym.lstrip('"%\''), PROFILE_CONS)
        adj = PROFILE_CONS.get(key0) if key0 else None
        if adj and key0 != sym and adj.get("vot") is not None \
                and ph.vot != _phone(key0).vot:
            adj = {k: v for k, v in adj.items() if k != "vot"}   # e.g. k_h: own VOT
        _ADJUSTED[key] = adjust(ph, adj) if adj and ph.kind != "vowel" else ph
    return _ADJUSTED[key]


def _cons_base(sym, keys):
    """Longest key that sym starts with when the rest is only diacritics
    (k_j, k_h -> k)."""
    for k in sorted(keys, key=len, reverse=True):
        if not sym.startswith(k):
            continue
        rest = sym[len(k):]
        while rest:
            m = next((m for m in _MODS if rest.startswith(m)), None)
            if m is None:
                break
            rest = rest[len(m):]
        if not rest:
            return k
    return None


def primary(ph):
    """Index of a phone's main constriction (the narrowest one)."""
    if not ph.constrictions:
        return None
    return min(range(len(ph.constrictions)), key=lambda i: ph.constrictions[i][1])


def adjust(ph, adj):
    """Apply a consonant fit: shift (cm, the main constriction's place on the
    reference tract), noise (turbulence gain factor), vot (s), and from the
    frame fit (framefit.py) area (factor on the main constriction's area;
    nothing for a full closure) and velum (factor on the velum opening)."""
    cons = list(ph.constrictions)
    i = primary(ph)
    if i is not None and adj.get("shift"):
        c, a, l = cons[i]
        cons[i] = (min(max(c + adj["shift"], 2.0), 17.4), a, l)
    if i is not None and adj.get("area") not in (None, 1.0):
        c, a, l = cons[i]
        cons[i] = (c, float(np.clip(a * adj["area"], 0.0, 4.0)), l)
    kw = dict(constrictions=cons, noise=ph.noise * float(adj.get("noise", 1.0)))
    if adj.get("lateral") not in (None, 1.0) and ph.lateral:
        kw["lateral"] = float(np.clip(ph.lateral * adj["lateral"], 0.0, 3.0))
    if adj.get("velum") not in (None, 1.0) and ph.velum:
        kw["velum"] = float(np.clip(ph.velum * adj["velum"], 0.0, 1.5))
    if adj.get("vot") is not None and ph.kind == "stop" and not ph.voiced:
        kw["vot"] = float(adj["vot"])
    return dataclasses.replace(ph, **kw)


def _phone(sym):
    if sym in PHONES:
        return PHONES[sym]
    clean = sym.lstrip('"%\'')
    if clean != sym:
        ph = _phone(clean)
        PHONES[sym] = ph
        return ph
    if sym in UNSUPPORTED:
        raise ValueError(f"{sym!r} ({UNSUPPORTED[sym]}) is a click; clicks need a "
                         "velaric airstream, which this model does not have")
    base, mods = _split(sym)
    if base is None or base in AFFRICATES:
        raise ValueError(f"unknown phone {sym!r}")
    if base in PHONES:
        ph = PHONES[base]
    else:
        ph = Phone("vowel", vowel=base, duration=0.16)
    # vowel-quality diacritics go into the vowel's shape name (a blend
    # diacritic's strength digit stays: vowels.area reads it)
    def _mod_base(m):
        return m[:-1] if len(m) == 3 and m[:2] in ("_o", "_r") and m[2].isdigit() else m
    shape = [m for m in mods if _mod_base(m) in SHAPE_MODS and (ph.kind == "vowel" or m == "`")]
    if ph.kind == "vowel" and shape:
        ph = dataclasses.replace(ph, vowel=ph.vowel + "".join(shape))
    for m in mods:
        if ph.kind == "vowel" and _mod_base(m) in SHAPE_MODS:
            continue
        if m == "`" and ph.kind != "vowel":
            ph = dataclasses.replace(ph, constrictions=ph.constrictions + [(RETRO, 0.5, 1.0)])
            continue
        ph = _apply(ph, m, sym)
    PHONES[sym] = ph
    return ph


_TOKEN = re.compile(r"(.+?)(?::(\d+(?:\.\d+)?))?")


def parse(text, defaults=True):
    """'a:200 m a' -> [(symbol, seconds), ...] with affricates expanded.

    Digits after the last colon are a duration in ms. Otherwise a trailing
    colon is the X-SAMPA length mark, so 'i:' is a long i and 'i::200' a
    long i lasting 200 ms. A trailing '~' nasalises a vowel. With
    defaults=False, phones without an explicit duration get None.
    """
    out = []
    for tok in text.split():
        m = _TOKEN.fullmatch(tok)
        sym, ms = m.group(1), m.group(2)
        base, mods = _split(sym.lstrip('"%\''))
        if base in AFFRICATES:
            dur = float(ms) / 1000 if ms else AFFRICATE_DUR
            half = None
            suffix = "".join(mods or [])
            out += [(AFFRICATES[base][0] + suffix, dur * AFFRICATE_STOP_SHARE),
                    (AFFRICATES[base][1] + suffix, dur * (1 - AFFRICATE_STOP_SHARE))]
            for x in (AFFRICATES[base][0] + suffix, AFFRICATES[base][1] + suffix):
                phone(x)
            continue
        ph = phone(sym)
        out.append((sym, float(ms) / 1000 if ms else
                    (ph.duration if defaults else None)))
    return out


def _ramp(t, a, b):
    """0 before a, 1 after b, raised-cosine in between."""
    x = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def _trapezoid(t, start, end, r_in, r_out):
    return (_ramp(t, start - r_in / 2, start + r_in / 2)
            * (1 - _ramp(t, end - r_out / 2, end + r_out / 2)))


def _profile(centre, length, taper=1.5):
    """Spatial weight: 1 over the constriction, cosine taper either side."""
    d = np.abs(tract.SECTION_POS - centre) - length / 2
    return np.where(d <= 0, 1.0, np.where(d < taper,
                                          0.5 + 0.5 * np.cos(np.pi * d / taper), 0.0))


def gestures(phones, t, epilarynx=0.5, adduction=0.02, f0=None):
    """Build area, velum, adduction and lung-pressure-envelope tracks."""
    starts = np.cumsum([0.0] + [d for _, d in phones])
    # background: each vowel holds its shape from shortly after its start to
    # shortly before its end; consonants ride on the glide between vowels.
    # The approach time is capped (VOWEL_REACH) so a long note does not spend
    # a quarter of a second drifting out of the previous vowel.
    # Across a rest the move to the next vowel happens inside the rest (and
    # the consonants after it): a note sung on its own holds its vowel from
    # start to end instead of sliding out of the last note's vowel and into
    # the next one.
    kinds = [phone(sym).kind for sym, _ in phones]

    def rest_between(i, step):
        j = i + step
        while 0 <= j < len(kinds) and kinds[j] != "vowel":
            if kinds[j] == "silence":
                return True
            j += step
        return j < 0 or j >= len(kinds)          # phrase edge counts as a rest
    keys = []
    vseq = []                 # (i, s, dur, shape) of each vowel, in phone order
    for i, ((sym, dur), s) in enumerate(zip(phones, starts)):
        ph = phone(sym)
        if ph.kind == "vowel":
            pf = None
            if f0 is not None:                  # the vowel's pitch (per-pitch layers)
                m = (t >= s) & (t < s + dur)
                pf = float(np.median(f0[m])) if m.any() else None
            shape = tract.vowel(ph.vowel, epilarynx, pf)
            vseq.append((i, s, dur, shape))

    def glide_time(shape_a, shape_b):
        """Glide window for two vowel shapes: fixed articulator speed."""
        d = float(np.sqrt(np.mean((np.log(np.maximum(shape_b, 1e-3))
                                   - np.log(np.maximum(shape_a, 1e-3))) ** 2)))
        return float(np.clip(d / VOWEL_SPEED, 2 * VOWEL_REACH_MIN, 2 * VOWEL_REACH))

    for j, (i, s, dur, shape) in enumerate(vseq):
        t_in = None if (j == 0 or rest_between(i, -1)) else glide_time(vseq[j - 1][3], shape)
        t_out = None if (j + 1 == len(vseq) or rest_between(i, 1)) else glide_time(shape, vseq[j + 1][3])
        # split the window across the boundary; notes too short for their half
        # give what they have (the transition is then as fast as possible)
        r_in = min(0.45 * dur, t_in / 2) if t_in is not None else min(0.3 * dur, ONSET_REACH)
        r_out = min(0.45 * dur, t_out / 2) if t_out is not None else 0.0
        keys += [(s + r_in, shape), (s + dur - r_out, shape)]

    # a full closure (stop, nasal) masks the glide acoustically: hold the
    # background at the previous vowel until the release begins, so the
    # formant move happens in the release and the vowel instead of hiding
    # behind the closure (the burst then opened onto a tract already shaped
    # for the next vowel: a splice, not a glide)
    for k, ((sym, dur), s) in enumerate(zip(phones, starts)):
        ph = phone(sym)
        e = s + dur
        nk = kinds[k + 1] if k + 1 < len(kinds) else "silence"
        if not (ph.kind in ("stop", "nasal") and nk == "vowel"
                and ph.constrictions and min(c[1] for c in ph.constrictions) == 0.0):
            continue
        vot = VOT if ph.vot is None else ph.vot
        vot_eff = min(vot, max(0.4 * dur, dur - 0.045)) if (ph.kind == "stop" and not ph.voiced) else 0.0
        _, r_out_c = RAMPS[ph.kind]
        if ph.release is not None:
            r_out_c = ph.release
        rel_t = e - vot_eff
        r_out_c = min(r_out_c, max(0.5 * (rel_t - s), RELEASE_MIN))
        rel_lo = rel_t - r_out_c
        # hold the shape active just before the closure (the previous
        # vowel's out-key) -- keys[-1] is the NEXT vowel's in-key here
        prev = max((kv for kv in keys if kv[0] <= s), default=None)
        if prev is not None and rel_lo > prev[0]:
            keys.append((rel_lo, prev[1]))
    keys.sort(key=lambda kv: kv[0])
    if not keys:
        keys = [(0.0, tract.vowel("@", epilarynx))]
    kt = np.array([k[0] for k in keys])
    ks = np.stack([k[1] for k in keys])
    idx = np.clip(np.searchsorted(kt, t) - 1, 0, len(kt) - 1)
    nxt = np.clip(idx + 1, 0, len(kt) - 1)
    span = np.maximum(kt[nxt] - kt[idx], 1e-6)
    a = np.where(nxt > idx, np.clip((t - kt[idx]) / span, 0, 1), 0.0)
    a = 0.5 - 0.5 * np.cos(np.pi * a)
    # blend in log area: a narrow constriction (u, i) then opens at an even
    # acoustic pace instead of jumping open in the first few milliseconds
    lk = np.log(np.maximum(ks, 1e-3))
    area = np.exp((1 - a)[:, None] * lk[idx] + a[:, None] * lk[nxt])

    velum = np.zeros(len(t))
    lateral = np.zeros(len(t))
    lateral_pos = np.full(len(t), np.nan)
    abduct = np.zeros(len(t))
    release = np.zeros(len(t))      # 0..1 progress of a note's release into a rest
    expand = np.zeros(len(t))
    vfric = np.zeros(len(t))
    fric = np.full(len(t), VOWEL_FRICATION)
    asp = np.ones(len(t))           # glottal turbulence gain (breathy /h/)
    adelta = np.zeros(len(t))       # glottal setting: + breathy, - pressed
    lung = np.ones(len(t))
    last = len(phones) - 1
    for k, ((sym, dur), s) in enumerate(zip(phones, starts)):
        ph = phone(sym)
        e = s + dur
        if ph.kind == "silence":
            prev_voiced = k > 0 and phone(phones[k - 1][0]).voiced
            # a note ending into a rest is released (abductory offset): the
            # glottis opens over the first half of RELEASE while breath still
            # flows, so the voice thins into a breathy tail; breath pressure
            # decays over all of it (shorter for short rests)
            rel = min(RELEASE, 0.9 * dur) if prev_voiced else 0.05
            # the fade straddles the note end (it used to start there, so
            # the voice audibly outlasted its note)
            r0 = s - RELEASE_LEAD * rel if prev_voiced else s - 0.01
            fall = _ramp(t, r0, r0 + rel)
            if k == last:      # trailing silence: stay silent to the end
                lung *= 1 - fall
            elif k == 0:       # leading silence: silent from the start
                lung *= _ramp(t, e - REST_BREATH, e)
            else:
                lung *= 1 - fall * (1 - _ramp(t, e - REST_BREATH, e))
            # breathing posture: open from the release (or the start) until
            # the next voiced phone, so a voiceless consonant after a rest
            # isn't preceded by a blip of voice
            nxt_v = next((st for (sy, _), st in zip(phones[k + 1:], starts[k + 1:])
                          if phone(sy).voiced and phone(sy).kind != "silence"), None)
            opening = _ramp(t, r0 - 0.02, r0 - 0.02 + RELEASE_OPEN_TIME * rel) if k > 0 else np.ones(len(t))
            if nxt_v is not None:
                # closed before breath pressure arrives when the rest is
                # followed straight away by a voiced sound with an open tract
                early = REST_BREATH if (k + 1 < len(kinds) and kinds[k + 1] in
                                        ("vowel", "approx")) else 0.0
                opening = opening * (1 - _ramp(t, nxt_v - early - 0.04, nxt_v - early - 0.005))
            abduct = np.maximum(abduct, max(RELEASE_OPEN - adduction, 0.0) * opening)
            if prev_voiced:
                release = np.maximum(release, opening)
            continue
        nk = kinds[k + 1] if k + 1 < len(kinds) else "silence"
        # (into another consonant, nasal or not, the release overlaps the next
        # closure instead: a nasal opening early before /n/ left the mouth
        # and nose open at once, a loud swell)
        before_vowel = nk in ("vowel", "approx")
        # consonants finish by their end, where (UTAU-style) the next phone
        # starts sounding: a voiceless stop before a vowel releases VOT early
        # so its aspiration lies inside the consonant
        vot = VOT if ph.vot is None else ph.vot
        vot_eff = min(vot, max(0.4 * dur, dur - 0.045)) if (
            ph.kind == "stop" and not ph.voiced and before_vowel) else 0.0
        after_rest = k == 0 or kinds[k - 1] == "silence"
        rel_t = e - vot_eff
        if ph.constrictions:
            r_in, r_out = RAMPS[ph.kind]
            if ph.release is not None:
                r_out = ph.release
            if before_vowel and ph.kind == "approx" and nk == "vowel":
                # glides and liquids keep moving into the vowel: their
                # formant transitions run ~60-120 ms, most of it in the vowel
                nd = phones[k + 1][1]
                rel_lo, rel_hi = e - APPROX_GLIDE_IN, e + min(APPROX_GLIDE_OUT, 0.4 * nd)
            elif before_vowel:
                # finish by the vowel onset (VOT early for voiceless stops)
                r_out = min(r_out, max(0.5 * (rel_t - s), RELEASE_MIN))
                rel_lo, rel_hi = rel_t - r_out, rel_t
            elif nk == "fricative" and ph.kind == "stop":
                # an affricate (t s, t s\): the stop releases straight into
                # its fricative, which is already narrowed
                rel_lo, rel_hi = e - 0.005, e + RELEASE_MIN
            elif k + 1 < len(phones) and phone(phones[k + 1][0]).constrictions:
                # into another consonant (the t of ch into its fricative,
                # ん into n): the next closure is complete before this one
                # lets go, so the mouth never opens in between
                rel_lo, rel_hi = e, e + r_out
            else:
                rel_lo, rel_hi = e - r_out / 2, e + r_out / 2
            if after_rest:
                # from a rest the articulators are in place first and breath
                # pressure builds behind them (no "h" of open-tract breath)
                w_in = _ramp(t, s - REST_BREATH - r_in, s - REST_BREATH + 0.005)
            elif k > 0 and phone(phones[k - 1][0]).constrictions:
                # after another consonant: closed by this one's start
                w_in = _ramp(t, s - r_in, s)
            elif before_vowel and ph.kind in ("stop", "fricative"):
                # obstruents are closed by the consonant's start (the closing movement ends
                # the previous vowel), so a short consonant keeps a real
                # closure ahead of its release
                w_in = _ramp(t, s - r_in, s)
            elif ph.kind == "nasal" and k > 0 and kinds[k - 1] == "vowel":
                # the tongue (or lips) travel into a nasal's closure during
                # the vowel: its formants bend toward the place (the main
                # cue that tells ng from n from m), closed by the nasal's start
                w_in = _ramp(t, s - min(NASAL_APPROACH, 0.5 * phones[k - 1][1]), s)
            else:
                w_in = _ramp(t, s - r_in / 2, s + r_in / 2)
            w = w_in * (1 - _ramp(t, rel_lo, rel_hi))
            if ph.body:
                bv, bwt = ph.body
                bw = bwt * _ramp(t, s - BODY_IN, s) * (1 - _ramp(t, rel_lo, rel_hi + BODY_CARRY))
                tgt = np.log(np.maximum(tract.vowel(bv, epilarynx), 1e-3))[None, :]
                area = np.exp((1 - bw[:, None]) * np.log(np.maximum(area, 1e-3)) + bw[:, None] * tgt)
            if ph.target:
                # glide targets blend in log area like the vowel glide and
                # the body path above: a linear blend opened a narrow
                # constriction (w's rounded lips) almost at once, so the
                # formant move was front-loaded
                tgt = np.log(np.maximum(tract.vowel(ph.target, epilarynx), 1e-3))[None, :]
                la = np.log(np.maximum(area, 1e-3))
                area = np.exp((1 - w[:, None]) * la + w[:, None] * tgt)
            if ph.trill > 0:     # flutter: contact (0) <-> open, ~2-3 cycles
                c = 0.5 + 0.5 * np.cos(2 * np.pi * ph.trill * (t - s))
                open_ = 1.0 - c
            for i, (centre, amin, length) in enumerate(ph.constrictions):
                g = _profile(centre, length)[None, :] * w[:, None]
                if ph.kind == "nasal":
                    # a nasal's oral closure must stay above the velum port,
                    # or it also blocks the path from the glottis to the nose
                    # (a uvular nasal's taper used to: N\\ barely phonated)
                    g = g * NASAL_PATH[None, :]
                a_t = amin * open_[:, None] if (ph.trill > 0 and i == 0) else amin
                # the passage opens on a power curve: a linear blend from
                # closed to the vowel's area (~4 cm^2) made it ~1 cm^2 wide
                # when the articulator was only 30% open, so the release was
                # over in ~5 ms and the air left as a snap (clicks)
                pw = CONSTRICT_POWER if (np.isscalar(a_t) and a_t == 0.0) else 1.0   # full closures only
                area = np.minimum(area, a_t + (area - a_t) * (1 - g) ** pw)
            gain = ph.noise * (VOICED_FRIC_NOISE if (ph.voiced and ph.kind == "fricative") else 1.0)
            fric = np.maximum(fric, gain * _ramp(t, s - 0.015, s + 0.015)
                              * (1 - _ramp(t, rel_t - 0.03, rel_t + 0.01)))
            if ph.voiced and ph.kind == "fricative":
                vfric = np.maximum(vfric, _trapezoid(t, s, e, 0.04, 0.04))
            if ph.voiced and ph.kind in ("stop", "fricative"):
                amount = (EXPANSION if ph.kind == "stop" else FRIC_EXPANSION * EXPANSION) * ph.expand
                # expansion eases off late in the closure so pressure builds
                # and the release still has a burst
                expand = np.maximum(expand, amount * _trapezoid(
                    t, s - 0.02, e - 0.35 * dur, 0.04, 0.3 * dur))
        if ph.lateral > 0 and ph.constrictions:
            lw = ph.lateral * _trapezoid(t, s, s + dur, 0.03, 0.03)
            on = lw > 0
            lateral_pos[on] = ph.constrictions[primary(ph)][0]
            lateral = np.maximum(lateral, lw)
        if ph.velum > 0:
            if nk in ("stop", "fricative", "h"):   # no nasal air into an obstruent
                v_end = _ramp(t, e - VELUM_LAG, e)
            else:
                v_end = _ramp(t, e, e + VELUM_LAG)
            velum = np.maximum(velum, ph.velum * _ramp(t, s - VELUM_LEAD, s) * (1 - v_end))
        if ph.kind == "nasal" and ph.velum > 0:
            co = NASAL_COART * ph.velum
            if k > 0 and kinds[k - 1] == "vowel":
                ps, pd = starts[k - 1], phones[k - 1][1]
                a0 = max(ps + NASAL_ANTICIPATE * pd, s - NASAL_ANTICIPATE_MAX)
                velum = np.maximum(velum, co * _ramp(t, a0, s - VELUM_LEAD) * (1 - _ramp(t, e, e + 0.01)))
            if nk == "vowel":
                velum = np.maximum(velum, co * _ramp(t, s, s + 0.01)
                                   * (1 - _ramp(t, e + VELUM_LAG, e + VELUM_LAG + NASAL_CARRY)))
        if ph.nasal_release:     # the stop releases through the nose
            velum = np.maximum(velum, 0.6 * _trapezoid(t, e - 0.35 * dur, e + 0.05, 0.02, 0.04))
        if ph.adduct_delta:      # breathy (+), creaky / pressed / glottal stop (-)
            rr = 0.012 if ph.kind == "glottal" else 0.03
            adelta = adelta + ph.adduct_delta * _trapezoid(t, s, e, rr, rr)
        if ph.lung_mult != 1.0:
            lung = lung * (1 - (1 - ph.lung_mult) * _trapezoid(t, s, e, 0.03, 0.03))
        if ph.asp != 1.0:
            asp = np.maximum(asp, ph.asp * _trapezoid(t, s, e, 0.03, 0.03))
        if ph.kind == "h":
            asp = np.maximum(asp, ph.noise * _trapezoid(t, s, e, 0.03, 0.03))
        if ph.kind == "stop" and not ph.voiced and vot_eff > 0:
            asp = np.maximum(asp, STOP_ASP * _ramp(t, rel_t - 0.005, rel_t + 0.005)
                             * (1 - _ramp(t, e - 0.004, e + 0.004)))
        if not ph.voiced:
            lead_end = e - ONSET_LEAD if before_vowel else e + 0.005
            if ph.kind == "stop":
                # voicing carries briefly into the closure; the glottis opens
                # in it, stays open through the release and closes during
                # the aspiration, by the vowel onset
                # voicing dies within ~10-20 ms of the closure (it used to
                # run on through it, e.g. a nasal voicing into ch)
                o0 = s - 0.005
                o1 = s + max(min(0.03, 0.5 * (rel_t - s)), 0.008)
                # aspiration keeps an open glottis; it closes in a short last
                # step just before the vowel
                c0 = max(rel_t, lead_end - GLOTTAL_CLOSE) if before_vowel else e - 0.01
                c1 = lead_end if before_vowel else e + max(vot, 0.005)
                g = _ramp(t, o0, o1) * (1 - _ramp(t, c0, max(c1, c0 + 0.005)))
            else:
                g = _ramp(t, s - 0.02, s + 0.02) * (1 - _ramp(t, lead_end - 0.04, lead_end))
            peak = ABDUCTION if ph.abduct is None else ph.abduct
            abduct = np.maximum(abduct, (peak - adduction) * g)
    # voiced onsets after silence or a voiceless phone: a brief firmer closure
    if adduction > ONSET_ADD:
        press = np.zeros(len(t))
        for k, ((sym, dur), s) in enumerate(zip(phones, starts)):
            ph = phone(sym)
            if not ph.voiced or ph.kind == "silence":
                continue
            prev = phone(phones[k - 1][0]) if k > 0 else None
            if prev is None or not prev.voiced or prev.kind == "silence":
                # after a rest the folds come together ahead of the sound;
                # after a voiceless consonant only at the vowel onset, so the
                # aspiration before it keeps an open glottis
                after_cons = prev is not None and prev.kind != "silence"
                p0, p1 = (s - 0.008, s + 0.004) if after_cons else (s - 0.04, s - 0.01)
                press = np.maximum(press, _ramp(t, p0, p1)
                                   * (1 - _ramp(t, s + ONSET_HOLD, s + ONSET_HOLD + ONSET_RELAX)))
        adelta = adelta - (adduction - ONSET_ADD) * press
    # voiced fricatives open the glottis to at least VOICED_FRIC_ADD so enough
    # air reaches the constriction to hiss (a pressed voice + a fixed 0.05
    # left mint's じ/ず at 0.02 cm^2: a hum with almost no frication)
    fric_open = max(VOICED_FRIC_ADD - adduction, VOICED_FRIC_OPEN)
    add = adduction + abduct + fric_open * vfric + adelta
    return dict(release=release, area=area, velum=velum, adduction=add, expansion=expand,
                frication=fric, aspiration=asp, lung=lung, lateral=lateral, lateral_pos=lateral_pos)


CHUNK_MIN = 6.0        # s: longer phone lists are built in chunks split at rests
CHUNK_REST = 0.3       # s: a rest this long is cut at its middle
CHUNK_PAD = 1.5        # s of neighbouring phones each chunk sees (gestures reach < 0.5 s)
CHUNK_PHONES = 8       # ... and at least this many phones
CHUNK_LEN = 2.0        # s: shortest chunk


def _gestures_chunked(phones, t, epilarynx, adduction, f0):
    """gestures() for a long song: every phone's ramps are evaluated over
    the whole time axis, so the cost grows with the square of the length
    (60 s for a 2-minute song). Each ~CHUNK_LEN chunk is built from its own
    phones plus CHUNK_PAD / CHUNK_PHONES of context on both sides and kept
    on its own frames; the result matches the whole-song build to rounding
    (tools/chunk_check.py)."""
    starts = np.cumsum([0.0] + [d for _, d in phones])
    total = starts[-1]
    cuts = [0.0]
    for (sym, d), s in zip(phones, starts):
        # cut at a phone's start (or a long rest's middle) every CHUNK_LEN
        c = s + d / 2 if (sym == "_" and d >= CHUNK_REST) else s
        if c - cuts[-1] >= CHUNK_LEN and total - c >= 1.0:
            cuts.append(c)
    if len(cuts) < 2:
        return gestures(phones, t, epilarynx, adduction, f0)
    cuts.append(np.inf)
    out = None
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        m = (t >= c0) & (t < c1)
        if not m.any():
            continue
        # context: CHUNK_PAD seconds and at least CHUNK_PHONES phones each side
        # (a long rest is one phone; the vowels beyond it shape it)
        a0 = int(np.searchsorted(starts, c0, side="right") - 1)
        a1 = int(np.searchsorted(starts, min(c1, total), side="left"))
        i0 = int(np.searchsorted(starts, c0 - CHUNK_PAD, side="right") - 1)
        i0 = max(min(i0, a0 - CHUNK_PHONES), 0)
        i1 = int(np.searchsorted(starts, min(c1, total) + CHUNK_PAD, side="left"))
        i1 = min(max(i1, a1 + CHUNK_PHONES, i0 + 1), len(phones))
        off = starts[i0]
        sub = phones[i0:i1]
        # built on all the context's frames (a vowel's shape reads its own
        # pitch from them), kept on the chunk's own
        ctx = (t >= starts[i0]) & (t < starts[i1] if i1 < len(starts) else True)
        ctx |= m
        f0s = f0[ctx] if (f0 is not None and np.ndim(f0) and len(f0) == len(t)) else f0
        g = gestures(sub, t[ctx] - off, epilarynx, adduction, f0s)
        keep = m[ctx]
        if out is None:
            out = {}
            for k, v in g.items():
                v = np.asarray(v)
                out[k] = np.zeros((len(t),) + v.shape[1:], v.dtype) if v.ndim and len(v) == ctx.sum() else v
        for k, v in g.items():
            if np.ndim(v) and len(v) == ctx.sum():
                out[k][m] = np.asarray(v)[keep]
    return out


def phone_tracks(phones, t, epilarynx=0.5, adduction=0.02, f0=None):
    """Gesture tracks for a [(phone, seconds), ...] list on frame times t.
    'lung' is a 0..1 envelope: silences, a breath-in at the start and a
    release after the last phone."""
    if sum(d for _, d in phones) > CHUNK_MIN:
        g = _gestures_chunked(phones, t, epilarynx, adduction, f0)
    else:
        g = gestures(phones, t, epilarynx, adduction, f0)
    end = sum(d for _, d in phones)
    g["lung"] = _ramp(t, 0.0, 0.04) * (1 - _ramp(t, end - 0.03, end + 0.02)) \
        * g["lung"]
    return g


def controls(text, f0=120.0, lung_pressure=0.8, epilarynx=0.5, adduction=0.02,
             **kw):
    """Return (Controls, duration) for a phone string. Extra keyword
    arguments go to Controls (f0 may be a function of time)."""
    from .synth import FS_SIM, HOP, Controls
    phones = parse(text)
    total = sum(d for _, d in phones) + 0.05
    t = np.arange(int(np.ceil(total * FS_SIM / HOP))) * HOP / FS_SIM
    g = phone_tracks(phones, t, epilarynx, adduction)
    env = g.pop("lung")
    g.pop("release")            # (scores turn it into q_scale; speech has no phrase-end hold)
    if callable(lung_pressure):
        pl = lung_pressure(t) * env
    else:
        pl = lung_pressure * env
    f0_track = f0(t) if callable(f0) else np.full(len(t), float(f0))
    g["aspiration"] = g["aspiration"] * kw.pop("aspiration", 1.0)
    g["frication"] = g["frication"] * kw.pop("frication", 1.0)
    c = Controls(f0=f0_track, lung_pressure=pl, **g, **kw)
    return c, total


def speak(text, **kw):
    """Render a phone string. See controls() for arguments."""
    from .synth import render
    c, total = controls(text, **kw)
    return render(total, c)
