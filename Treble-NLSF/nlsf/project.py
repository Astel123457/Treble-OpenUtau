"""Editor projects: tracks of notes with lyrics, a language per note, and
expression curves, rendered straight through the score compiler (no
OpenUtau, no server).

Times are in ticks (RESOLUTION per beat) with a tempo map, as in OpenUtau,
so .ustx parts import as they are: notes (position, duration, tone, lyric,
pitch points, vibrato) and curves.

Lyrics
  ja    kana or romaji (か, ka, きゃ, ん), as UTAU lyrics
  en    English words through espeak-ng (en-us); a word sung over several
        notes is written once, the following notes "+" (OpenUtau style):
        its syllables are spread over them
  any   [phones] in brackets: ARPAbet ("[hh ah l ow]") or X-SAMPA
        ("[s a_\"]"); "+", "-", "ー" hold the previous vowel; R, r, sil, pau,
        "" are rests

Expressions (OpenUtau's abbreviations where they exist)
  dyn   dynamics, dB              -> breath pressure (about 9 dB per doubling)
  pitd  pitch deviation, cents    -> pitch
  tenc  tension -100..100         -> fold closure, closing speed, pressure,
                                     epilarynx narrowing (twang) when pressed
  brec  breathiness -100..100     -> glottal gap and breath noise
  genc  gender -100..100          -> + = masculine: a longer vocal tract (up to
                                     x1.1, per frame: engine_vl's stretchable
                                     sections) and a longer pharynx (lower larynx)
  reg   falsetto 0..100           -> register (chest -> falsetto mix)
  voic  voicing 0..100            -> the folds open toward a whisper below 100
  fry   vocal fry 0..100          -> slack, unequal, pressed folds: the pitch lets
                                     go into slow pulses, irregular (double pulses)
                                     toward 100
  growl growl 0..100              -> the ventricular (false) folds close every
                                     second glottal cycle: subharmonics at f0/2
  screm fry scream 0..100         -> the ventricular folds closing hard every
                                     second cycle with a turbulent jet through
                                     them, uneven folds and much more breath
                                     (the pitch stays: a distorted, noisy voice)

    python -m nlsf.project import SONG.ustx [OUT.tnp.json]
    python -m nlsf.project render PROJECT [TRACK] -o out.wav
"""
import copy
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

RESOLUTION = 480

EXPRESSIONS = {
    # abbr: (name, min, max, default, unit)
    "dyn": ("dynamics", -24.0, 12.0, 0.0, "dB"),
    "pitd": ("pitch deviation", -1200.0, 1200.0, 0.0, "cents"),
    "tenc": ("tension", -100.0, 100.0, 0.0, ""),
    "brec": ("breathiness", -100.0, 100.0, 0.0, ""),
    "genc": ("gender", -100.0, 100.0, 0.0, ""),
    "reg": ("falsetto", 0.0, 100.0, 0.0, "%"),
    "voic": ("voicing", 0.0, 100.0, 100.0, "%"),
    "fry": ("vocal fry", 0.0, 100.0, 0.0, "%"),
    "growl": ("growl", 0.0, 100.0, 0.0, "%"),
    "screm": ("fry scream", 0.0, 100.0, 0.0, "%"),
}
EXTEND = {"+", "-", "ー", "+~", "+*"}
RESTS = {"", "r", "R", "sil", "pau", "sp", "SP", "AP", "br"}
# language -> espeak-ng voice (ja is read natively: kana / romaji)
LANGS = {"ja": None, "en": "en-us", "zh": "cmn", "yue": "yue", "ko": "ko", "de": "de", "fr": "fr-fr",
         "es": "es", "it": "it", "pt": "pt", "ru": "ru"}
LANG_NAMES = {"ja": "Japanese", "en": "English", "zh": "Mandarin", "yue": "Cantonese", "ko": "Korean",
              "de": "German", "fr": "French", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
              "ru": "Russian"}


@dataclass
class PNote:
    pos: int                     # ticks
    dur: int
    tone: int                    # MIDI
    lyric: str = "a"
    lang: str = ""               # "" = the track's language
    pitch: list = field(default_factory=list)      # [[ms from start, cents re tone], ...]
    vibrato: dict = field(default_factory=dict)    # length %, period ms, depth cents, in %, out %
    phones: list = None          # X-SAMPA override; None = from the lyric
    ph_len: list = None          # per phone: seconds or None (default), for the phones sung
    voff: float = 0.0            # s: the vowel starts this much after the note start
    snap: bool = True            # OpenUtau snap_first: the first pitch point starts at the previous note's pitch

    @property
    def end(self):
        return self.pos + self.dur


@dataclass
class Track:
    name: str = "Track"
    profile: str = ""            # voice profile; "" = generic
    lang: str = "ja"
    notes: list = field(default_factory=list)
    curves: dict = field(default_factory=dict)     # abbr -> [[tick, value], ...] sorted

    def sort(self):
        self.notes.sort(key=lambda n: (n.pos, n.tone))


@dataclass
class Project:
    tracks: list = field(default_factory=lambda: [Track()])
    tempos: list = field(default_factory=lambda: [[0, 120.0]])   # [[tick, bpm], ...]
    resolution: int = RESOLUTION
    name: str = "untitled"

    # -- time -----------------------------------------------------------
    def seconds(self, tick):
        """Tick -> seconds through the tempo map (array or scalar)."""
        t = np.asarray(tick, float)
        out = np.zeros_like(t)
        tempos = sorted(self.tempos)
        acc = 0.0
        for i, (tk, bpm) in enumerate(tempos):
            nxt = tempos[i + 1][0] if i + 1 < len(tempos) else np.inf
            spt = 60.0 / bpm / self.resolution
            inside = (t >= tk) & (t < nxt)
            out = np.where(inside, acc + (t - tk) * spt, out)
            if np.isfinite(nxt):
                acc += (nxt - tk) * spt
        before = t < tempos[0][0]
        out = np.where(before, (t - tempos[0][0]) * 60.0 / tempos[0][1] / self.resolution, out)
        return float(out) if np.ndim(out) == 0 else out

    def ticks(self, sec):
        """Seconds -> tick (scalar)."""
        tempos = sorted(self.tempos)
        acc = 0.0
        for i, (tk, bpm) in enumerate(tempos):
            spt = 60.0 / bpm / self.resolution
            nxt = tempos[i + 1][0] if i + 1 < len(tempos) else None
            span = (nxt - tk) * spt if nxt is not None else np.inf
            if sec < acc + span:
                return tk + (sec - acc) / spt
            acc += span
        return tempos[-1][0]

    # -- files ------------------------------------------------------------
    def to_json(self):
        return dict(format="treble-project", version=1, name=self.name, resolution=self.resolution,
                    tempos=self.tempos,
                    tracks=[dict(name=t.name, profile=t.profile, lang=t.lang, curves=t.curves,
                                 notes=[asdict(n) for n in t.notes]) for t in self.tracks])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, ensure_ascii=False, indent=1)

    @staticmethod
    def load(path):
        if path.lower().endswith(".ustx"):
            return import_ustx(path)
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        tracks = [Track(t["name"], t.get("profile", ""), t.get("lang", "ja"),
                        [PNote(**n) for n in t["notes"]], t.get("curves", {})) for t in d["tracks"]]
        return Project(tracks, d.get("tempos", [[0, 120.0]]), d.get("resolution", RESOLUTION),
                       d.get("name", os.path.splitext(os.path.basename(path))[0]))


# --------------------------------------------------------------------------
# USTX import

def _ustx_lang(track):
    ph = (track.get("phonemizer") or "").lower()
    if any(k in ph for k in ("en", "arpa", "english")) and "enunu" not in ph.replace("enunuen", ""):
        return "en"
    return "ja"


_KANA = re.compile(r"[\u3040-\u30ff]")


def note_lang(lyric):
    """'ja' for kana, 'en' for a Latin word that isn't a romaji syllable,
    None when it could be either (romaji, rests, "+")."""
    from .ust import lyric_to_phones
    if _KANA.search(lyric):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", lyric):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", lyric):
        return "zh"
    if re.fullmatch(r"[A-Za-z']+", lyric) and lyric not in RESTS:
        return None if lyric_to_phones(lyric)[0] == "sing" else "en"
    return None


# a few frequent words: enough to tell a Latin-script track's language
_WORDS = {
    "en": {"the", "and", "you", "i", "to", "a", "of", "my", "in", "is", "it", "me", "your", "we", "be", "that", "so", "for", "oh"},
    "de": {"ich", "und", "nicht", "die", "der", "das", "du", "mich", "mein", "ist", "ein", "auch", "wenn", "doch", "wie", "was", "dich", "mir", "noch"},
    "es": {"que", "el", "la", "y", "de", "no", "mi", "tu", "en", "yo", "es", "por", "con", "una", "me", "te", "amor"},
    "fr": {"je", "et", "le", "la", "de", "les", "tu", "pas", "est", "un", "une", "moi", "toi", "mon", "que", "qui", "dans"},
    "it": {"che", "e", "il", "di", "non", "la", "un", "mi", "ti", "per", "sono", "io", "tu", "amore", "con", "del"},
}


def _latin_lang(lyrics):
    """en/de/es/fr/it by frequent words and letters, or None."""
    words = [re.sub(r"[^\w]", "", l.lower()) for l in lyrics]
    score = {k: sum(w in v for w in words) for k, v in _WORDS.items()}
    text = "".join(words)
    score["de"] += 3 * sum(text.count(c) for c in "äöüß")
    score["es"] += 3 * sum(text.count(c) for c in "ñ¿¡")
    score["fr"] += 2 * sum(text.count(c) for c in "çêèàù")
    best = max(score, key=score.get)
    return best if score[best] >= 3 else None


def _guess_lang(lyrics, default):
    """The track's language: whichever of kana / English words is commoner."""
    from collections import Counter
    votes = Counter(v for v in (note_lang(l) for l in lyrics) if v)
    lang = votes.most_common(1)[0][0] if votes else default
    if lang == "en":                                   # Latin script: which language?
        lang = _latin_lang(lyrics) or "en"
    return lang


def import_ustx(path):
    import yaml
    with open(path, encoding="utf-8") as fh:
        d = yaml.safe_load(fh)
    res = int(d.get("resolution") or RESOLUTION)
    tempos = [[int(t["position"]), float(t["bpm"])] for t in d.get("tempos") or []] or [[0, float(d.get("bpm", 120))]]
    tracks_meta = d.get("tracks") or []
    by_track = {}
    for part in d.get("voice_parts") or []:
        by_track.setdefault(part["track_no"], []).append(part)
    tracks = []
    for no, parts in sorted(by_track.items()):
        meta = tracks_meta[no] if no < len(tracks_meta) else {}
        notes, curves = [], {}
        for part in parts:
            off = int(part.get("position", 0))
            for n in part.get("notes") or []:
                pitch = n.get("pitch") or {}
                pts = [[float(p["x"]), float(p["y"]) * 10.0, str(p.get("shape", "io"))]
                       for p in pitch.get("data", [])]
                v = n.get("vibrato") or {}
                vib = {k: float(v[k]) for k in ("length", "period", "depth", "in", "out") if k in v}
                notes.append(PNote(off + int(n["position"]), int(n["duration"]), int(n["tone"]),
                                   str(n.get("lyric", "a")), "", pts, vib,
                                   snap=bool(pitch.get("snap_first", True))))
            for c in part.get("curves") or []:
                ab = c.get("abbr")
                if ab in EXPRESSIONS and c.get("xs"):
                    curves.setdefault(ab, []).extend([[off + int(x), float(y)] for x, y in zip(c["xs"], c["ys"])])
        if not notes:
            continue
        lang = _guess_lang([n.lyric for n in notes], _ustx_lang(meta))
        for n in notes:                                  # mixed tracks: per-note language
            nl = note_lang(n.lyric)
            if nl == "en" and lang not in ("ja", "zh", "yue", "ko"):
                nl = None                                # Latin word in a Latin-script track
            if nl and nl != lang:
                n.lang = nl
        name = meta.get("track_name") or f"Track {no + 1}"
        t = Track(name, "", lang, notes, {k: sorted(v) for k, v in curves.items()})
        t.sort()
        tracks.append(t)
    return Project(tracks or [Track()], tempos, res, os.path.splitext(os.path.basename(path))[0])


# --------------------------------------------------------------------------
# lyrics -> phones

@lru_cache(maxsize=8192)
def _espeak_ipa(word, voice="en-us"):
    try:
        out = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", voice, word], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.strip().replace("ˈ", "").replace("ˌ", "").replace("‍", "")


def english_phones(word):
    """X-SAMPA phones of an English word (espeak-ng IPA -> ARPAbet -> X-SAMPA)."""
    from .enunu import ARPA, en_allophone
    from .labels import IPA2ARPA
    ipa = _espeak_ipa(word.lower())
    keys = sorted(IPA2ARPA, key=len, reverse=True)
    arpa, i = [], 0
    while i < len(ipa):
        if ipa[i] in " _-":
            i += 1
            continue
        for k in keys:
            if ipa.startswith(k, i):
                arpa += IPA2ARPA[k]
                i += len(k)
                break
        else:
            i += 1                                     # unknown mark (ː on its own, ...)
    syms = [s for a in arpa if a in ARPA for s in ARPA[a]]
    for k in range(len(syms) - 1):                     # ɪ before ŋ, æ before nasals
        syms[k] = en_allophone(syms[k], syms[k + 1])
    return syms


def word_phones(word, lang):
    """X-SAMPA phones of one lyric word in a language read by espeak-ng."""
    if lang == "en":
        return english_phones(word)
    if lang == "zh" and re.fullmatch(r"[A-Za-züÜ:]+[1-5]?", word):     # pinyin (tone number optional)
        ph = _pinyin_phones(word)
        if ph:
            return ph
    if lang == "zh" and _HANZI.search(word):                          # hanzi -> pinyin -> phones
        ph = hanzi_phones(word)
        if ph:
            return ph
    from .ipa import from_ipa
    return from_ipa(_espeak_ipa(word.strip(), LANGS.get(lang) or lang))


# espeak-ng's Mandarin is unusable here (tone letters such as ɜ read as
# vowels, retroflex dots dropped, aspiration read as an extra h), so hanzi
# go through pinyin and the DiffSinger pinyin table instead.
_HANZI = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
HANZI_TABLES = ["/usr/share/ibus-table/data/pinyin_table.txt.bz2"]   # ibus-table (LGPL-2.1)
# characters whose most frequent reading in the table is not the usual sung one
HANZI_READING = {"着": "zhe", "还": "hai", "都": "dou", "地": "de", "得": "de", "了": "le", "的": "de",
                 "么": "me", "和": "he", "长": "chang", "行": "xing", "重": "zhong", "只": "zhi",
                 "为": "wei", "觉": "jue", "发": "fa", "说": "shuo", "乐": "le", "看": "kan",
                 "便": "bian", "朝": "chao", "空": "kong", "曲": "qu", "落": "luo", "似": "si",
                 "藏": "cang", "降": "jiang", "差": "cha", "传": "chuan", "倒": "dao", "调": "diao",
                 "背": "bei", "薄": "bao", "相": "xiang", "当": "dang", "少": "shao", "要": "yao",
                 "种": "zhong", "数": "shu", "哪": "na", "那": "na", "呢": "ne", "吧": "ba", "啊": "a",
                 "一": "yi", "不": "bu", "大": "da", "思": "si", "期": "qi", "露": "lu", "血": "xue"}


@lru_cache(maxsize=1)
def _hanzi_table():
    import bz2
    table = {}
    for path in HANZI_TABLES:
        if not os.path.exists(path):
            continue
        with bz2.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and len(parts[0]) == 1 and parts[1]:
                    table.setdefault(parts[0], parts[1].split()[0])
    return table


def hanzi_pinyin(ch):
    """Toneless pinyin of one hanzi ('' when unknown)."""
    if ch in HANZI_READING:
        return HANZI_READING[ch]
    return re.sub(r"[1-5]$", "", _hanzi_table().get(ch, ""))


def hanzi_phones(word):
    """Phones of a hanzi lyric (one syllable per character); [] if any
    character is unknown, so the caller can fall back."""
    out = []
    for ch in word:
        if not _HANZI.match(ch):
            continue
        py = hanzi_pinyin(ch)
        ph = _pinyin_phones(py) if py else []
        if not ph:
            return []
        out += ph
    return out


@lru_cache(maxsize=1)
def _pinyin_table():
    from .dsdur import pinyin_entries
    return pinyin_entries()


def _pinyin_phones(word):
    from .dsdur import lookup
    syl = re.sub(r"[1-5]$", "", word.lower()).replace("u:", "v").replace("ü", "v")
    toks = _pinyin_table().get(syl)
    if not toks:
        return []
    out = []
    for t in toks:
        out += lookup(t) or []
    from .enunu import _syms
    return _syms(out)


def _bracket_phones(text):
    from .enunu import ARPA
    from .phonemes import parse
    toks = text.split()
    if toks and all(t.lower() in ARPA for t in toks):
        return [s for t in toks for s in ARPA[t.lower()]]
    return [s for s, _ in parse(" ".join(toks), defaults=False)]


def _is_vowel(s):
    from .enunu import is_vowel_sym
    return is_vowel_sym(s)


def syllables(phones):
    """Split phones into syllables at vowels: consonants between two vowels
    go to the next syllable except the first of a cluster (cat|ty, sing|ing)."""
    vi = [i for i, s in enumerate(phones) if _is_vowel(s)]
    if len(vi) <= 1:
        return [phones]
    # a vowel right after a vowel is that vowel's offglide (o U, a I)
    nuclei = [i for i in vi if not (i > 0 and _is_vowel(phones[i - 1]))]
    if len(nuclei) == 1:
        return [phones]
    out, start = [], 0
    for a, b in zip(nuclei, nuclei[1:]):
        k = a + 1
        while k < b and _is_vowel(phones[k]):          # the vowel's offglide stays
            k += 1
        cons = b - k
        cut = k + (1 if cons >= 2 else 0)
        out.append(phones[start:cut])
        start = cut
    out.append(phones[start:])
    return out


def phonemize(track):
    """Per note: ("sing", [X-SAMPA]), ("extend", []) or ("rest", [])."""
    from .ust import lyric_to_phones
    out = [None] * len(track.notes)
    i = 0
    notes = track.notes
    while i < len(notes):
        n = notes[i]
        lang = n.lang or track.lang
        lyr = n.lyric.strip()
        if n.phones is not None:                        # phonemes set by hand
            out[i] = ("sing", list(n.phones)) if n.phones else ("rest", [])
        elif lyr in RESTS:
            out[i] = ("rest", [])
        elif lyr in EXTEND:
            out[i] = ("extend", [])
        elif lyr.startswith("[") and lyr.endswith("]"):
            try:
                out[i] = ("sing", _bracket_phones(lyr[1:-1]))
            except ValueError:
                out[i] = ("rest", [])
        elif lang != "ja":
            word = re.sub(r"[^A-Za-z']", "", lyr) if lang == "en" else lyr.strip("+-~*")
            ph = word_phones(word, lang)
            k = i + 1                                   # following "+" notes share the word
            while k < len(notes) and notes[k].lyric.strip() in ("+", "+~", "+*") and notes[k].pos <= notes[k - 1].end:
                k += 1
            syl = syllables(ph) if ph else []
            n_notes = k - i
            if not syl:
                out[i] = ("rest", [])
            else:
                while len(syl) > n_notes:               # more syllables than notes: merge the last
                    syl[-2:] = [syl[-2] + syl[-1]]
                for j in range(n_notes):
                    out[i + j] = ("sing", syl[j]) if j < len(syl) else ("extend", [])
            i = k
            continue
        else:
            kind, ph = lyric_to_phones(lyr)
            out[i] = (kind, ph)
        i += 1
    from .enunu import N_FINAL, N_PLACE, _syms        # affricates -> stop + fricative (tS -> t S)
    out = [(k, _syms(ph) if ph else ph) for k, ph in out]
    for i, (k, ph) in enumerate(out):                 # ん takes the next consonant's place (as the bridge)
        n = notes[i]
        if k == "sing" and ph == ["N"] and n.phones is None and (n.lang or track.lang) == "ja":
            nxt = out[i + 1][1] if i + 1 < len(out) and out[i + 1][0] == "sing" else []
            first = nxt[0] if nxt else None
            out[i] = (k, [next((s for g, s in N_PLACE if first in g), N_FINAL)])
    return out


# --------------------------------------------------------------------------
# rendering

def _curve_at(points, ticks, default):
    if not points:
        return np.full(len(ticks), default)
    x = np.array([p[0] for p in points], float)
    y = np.array([p[1] for p in points], float)
    return np.interp(ticks, x, y, left=default, right=default)   # undrawn = default


def to_score(project, track, start_tick=0):
    """A score.Score (bpm 60: one beat = one second) for one track, from
    start_tick on (notes starting earlier are left out)."""
    from .score import Note, Score
    ph = phonemize(track)
    sc = Score(notes=[], bpm=60.0)
    sc.vibrato = dict(depth=0.0, rate=5.5, delay=0.3)
    sc.port = 0.06
    t0 = project.seconds(start_tick)
    t = 0.0
    starts = []
    sc.src = []                                        # score note -> track note index (None: a gap)
    for ni, (n, (kind, phones)) in enumerate(zip(track.notes, ph)):
        if n.pos < start_tick:
            continue
        a, b = project.seconds(n.pos) - t0, project.seconds(n.end) - t0
        if b <= t + 1e-4:
            continue                                   # overlapping note: skip
        a = max(a, t)
        if a - t > 1e-4:
            sc.notes.append(Note(0.0, a - t, [], {}))
            sc.src.append(None)
        hz = 440.0 * 2 ** ((n.tone - 69) / 12)
        opts = {}
        if n.pitch:
            pts = [(float(p[0]), float(p[1]), str(p[2]) if len(p) > 2 else "io") for p in n.pitch]
            prev = track.notes[ni - 1] if ni > 0 else None
            if n.snap:                                 # OpenUtau: start from the previous note's pitch
                c0 = (prev.tone - n.tone) * 100.0 if prev is not None and prev.end == n.pos else 0.0
                pts[0] = (pts[0][0], c0, pts[0][2])
            opts["bend"] = pts
            opts["bendhold"] = True
        v = n.vibrato or {}
        if v.get("length", 0) > 0 and v.get("depth", 0) > 0:
            opts.update(vib=v["depth"], vibrate=1000.0 / max(v.get("period", 175.0), 1.0),
                        vibstart=1 - v["length"] / 100, vibfade=v.get("in", 10) / 100,
                        vibfadeout=v.get("out", 10) / 100)
        else:
            opts["vib"] = 0.0
        lens = n.ph_len if (n.ph_len and len(n.ph_len) == len(phones)) else [None] * len(phones)
        if n.voff:
            opts["voff"] = float(n.voff)
        if kind == "sing" and phones:
            sc.notes.append(Note(hz, b - a, [(s, d) for s, d in zip(phones, lens)], opts))
        elif kind == "extend" and sc.notes and sc.notes[-1].pitch > 0:
            sc.notes.append(Note(hz, b - a, [("-", None)], opts))
        else:
            sc.notes.append(Note(0.0, b - a, [], {}))
        sc.src.append(ni)
        starts.append(a)
        t = b
    return sc


def timing(project, track, phonemes=None):
    """The phones as they will be sung: [(note index, phone index, sym,
    start tick, end tick)] (phone index -1: rest / held vowel). Fast: the
    score's layout only, no controls."""
    from .score import LEAD_IN, layout
    sc = to_score(project, track)
    if not sc.notes:
        return []
    clean, owners, _ = layout(sc)
    out = []
    for (sym, a, b), (sni, k) in zip(clean, owners):
        if sni < 0 or sym == "_":
            continue
        ni = sc.src[sni]
        if ni is None:
            continue
        ta = project.ticks(a - LEAD_IN)
        tb = project.ticks(b - LEAD_IN)
        out.append((ni, k, sym, ta, tb))
    return out


def compile_track(project, track, profile=None, start_tick=0):
    """score.Compiled for one track, expression curves applied. `profile` is
    a Profile object or name (default: the track's)."""
    from .live import DT
    from .score import compile_score
    from . import voiceprint
    sc = to_score(project, track, start_tick)
    if not any(n.pitch > 0 for n in sc.notes):
        raise ValueError("nothing to sing: no notes with lyrics")
    prof = profile if profile is not None else (track.profile or None)
    if isinstance(prof, str):                          # "" = the generic voice
        prof = voiceprint.load(prof) if prof else None
    comp = compile_score(sc, default_profile=prof)
    c = comp.ctrl
    nf = len(c["f0"])
    from .score import LEAD_IN
    tsec = np.arange(nf) * DT + project.seconds(start_tick) - LEAD_IN   # score t=0 is LEAD_IN early
    grid = np.arange(0, project.ticks(tsec[-1]) + 2 * project.resolution, 5.0)
    ticks = np.interp(tsec, project.seconds(grid), grid)
    cv = {ab: _curve_at(track.curves.get(ab), ticks, EXPRESSIONS[ab][3]) for ab in EXPRESSIONS}
    apply_curves(c, cv, comp.voice.get("pharynx", 1.0), comp.voice)
    comp.ctrl = c
    return comp


WHISPER_ADD = 0.25     # cm^2: the glottal opening voicing 0 reaches (folds no longer close)
WHISPER_ASP = 1.0      # breath noise gain added at voicing 0 (x the voice's)
# tension: pressed (+) closes the glottis only this much (deeper pressing stops the
# folds at high notes: margins of 0.02-0.03 cm^2 measured on mint and the generic
# voice at G4-E5) and narrows the epilarynx (twang); lax (-) opens it. +100 brightens
# ~2.6 dB (1-5 kHz vs 0-1 kHz, mint), against 3.7 dB from mint's normal to POWER
# recordings (which also open the jaw); tools/curve_check.py
TENSE_PRESS, TENSE_LAX = 0.015, 0.045   # cm^2 at +100 / -100
TENSE_LUNG = 0.2       # breath pressure x(1 + this) at +100
TENSE_TAPER = 1.2      # closing taper x exp(-this) at +100
TENSE_EPI = 0.5        # epilarynx x exp(-this) at +100 (pressed only)
# vocal fry: the folds slacken (tension x (1 - FRY_SLACK f)), turn unequal (asym FRY_ASYM f:
# Steinecke & Herzel's period doubling and chaos), settle toward FRY_ADD and get FRY_LUNG more
# breath. Below f ~0.6 the pitch lock still holds the note, so the curve starts there: from
# slow regular pulses (~100 Hz) to irregular fry. At f = 1, on shizuma, mint and the generic
# voice: 73-92 Hz pulses, jitter 0.36-0.42, 0-50% double pulses, 0..-4 dB re the vowel;
# Shizuma's and Teto's edge (fry) recordings: 78-84 Hz, 0.43-0.51, 40-50%, -4/-12 dB
# (tools/fry_check.py). (Pressed to -0.03 with +40% breath it measured -11/-12 dB: too soft.)
FRY_FROM, FRY_SLACK, FRY_ASYM, FRY_ADD, FRY_LUNG = 0.6, 0.85, 0.4, 0.0, 1.2
# growl: ventricular closure depth (engine growl, locked to the glottal cycles, over ~2 cm);
# at 100 the subharmonics come within -7..-11 dB of the harmonics at C4, -16 at C5, clean
# period doubling (tools/growl_check.py; recorded growl: ~-10..-20 dB, Sakakibara 2004)
# fry scream: growl closure SCREAM_GROWL with a turbulent jet through the narrowed folds
# (SCREAM_NOISE), uneven true folds and more breath. At 100 on mint, generic, shizuma: the
# pitch kept (periodicity over two cycles 7.5-18 dB), 2-5 kHz flatness -5.6..-9.8 dB,
# subharmonics -14..-18 dB, +9/+10 dB. (Self-oscillating ventricular folds, `vent`, went
# chaotic and lost the pitch: heard as odd.)
SCREAM_GROWL, SCREAM_NOISE, SCREAM_LUNG, SCREAM_ASYM = 0.8, 30.0, 1.0, 0.15
GENDER_LENGTH = 1.1    # vocal tract length factor at gender +100 (1 / 1.1 at -100): adult
                       # male and female tracts differ by ~15-20%
GENDER_PHARYNX = 0.12  # pharynx proportion change at gender +100 (larynx height)


def apply_curves(c, cv, voice_pharynx=1.0, voice=None):
    """Expression curves on Voice controls (in place). cv: {abbr: per-frame
    values}, missing curves at their defaults. With `voice` (the Voice kwargs)
    gender also sets the tract length: tract_scale x the shortest the phrase
    needs, and when it varies the `length` control (>= 1) stretches the tract
    from there per frame (Voice variable_length). Shared with the OpenUtau
    renderer (csharp/Nlsf.Engine Curves.Apply, checked against this)."""
    nf = len(c["f0"])
    cv = {ab: (np.asarray(cv[ab], float) if ab in cv else np.full(nf, EXPRESSIONS[ab][3])) for ab in EXPRESSIONS}
    c["f0"] = c["f0"] * 2 ** (cv["pitd"] / 1200)
    c["lung_pressure"] = c["lung_pressure"] * 2 ** (np.clip(cv["dyn"], -24, 12) / 9.0)
    t = np.clip(cv["tenc"] / 100, -1, 1)
    c["adduction"] = c["adduction"] - np.where(t > 0, TENSE_PRESS, TENSE_LAX) * t
    c["lung_pressure"] = c["lung_pressure"] * (1 + TENSE_LUNG * t)
    taper = c.get("taper")
    base_taper = taper if taper is not None else np.full(nf, 0.002)
    c["taper"] = np.asarray(base_taper, float) * np.exp(-TENSE_TAPER * t)
    if c.get("epilarynx") is not None:
        c["epilarynx"] = np.asarray(c["epilarynx"], float) * np.exp(-TENSE_EPI * np.clip(t, 0, 1))
    b = cv["brec"] / 100
    c["aspiration"] = c["aspiration"] * np.exp(1.2 * b)
    c["adduction"] = c["adduction"] + 0.03 * np.clip(b, 0, 1)
    g = cv["genc"] / 100
    if np.any(g != 0):
        vp = voice_pharynx or 1.0
        base = c.get("pharynx")
        base = np.asarray(base, float) if base is not None else np.full(nf, vp)
        base = np.where(np.isfinite(base), base, vp)
        c["pharynx"] = np.clip(base + GENDER_PHARYNX * g, 0.6, 1.3)
        if voice is not None:
            lam = GENDER_LENGTH ** g
            lo = float(np.min(lam))
            voice["tract_scale"] = float(voice.get("tract_scale", 1.0)) * lo
            if float(np.max(lam)) > lo * (1 + 1e-9):
                c["length"] = lam / lo
                voice["variable_length"] = True
    r = cv["reg"] / 100
    if np.any(r > 0):
        c["register"] = np.clip(np.maximum(c["register"], r), 0, 1)
    fr = np.clip(cv["fry"] / 100, 0, 1)
    if np.any(fr > 0):
        f = np.where(fr > 0, FRY_FROM + (1 - FRY_FROM) * fr, 0.0)
        qs = c.get("q_scale")
        c["q_scale"] = (np.asarray(qs, float) if qs is not None else np.ones(nf)) * (1 - FRY_SLACK * f)
        c["asym"] = FRY_ASYM * f
        c["adduction"] = c["adduction"] + f * (FRY_ADD - float(np.median(c["adduction"])))
        c["lung_pressure"] = c["lung_pressure"] * (1 + FRY_LUNG * f)
    gr = np.clip(cv["growl"] / 100, 0, 1)
    sc = np.clip(cv["screm"] / 100, 0, 1)
    if np.any(gr > 0) or np.any(sc > 0):
        c["growl"] = np.maximum(gr, SCREAM_GROWL * sc)
    if np.any(sc > 0):
        c["vent_noise"] = SCREAM_NOISE * sc
        c["lung_pressure"] = c["lung_pressure"] * (1 + SCREAM_LUNG * sc)
        base_asym = c.get("asym")
        c["asym"] = np.maximum(np.asarray(base_asym, float) if base_asym is not None else np.zeros(nf), SCREAM_ASYM * sc)
    # voicing below 100: the glottis opens toward a whisper (the folds stop
    # closing, the breath through them is turbulent); voiceless phones, already
    # open, stay as they are
    w = 1 - np.clip(cv["voic"] / 100, 0, 1)
    if np.any(w > 0):
        c["adduction"] = np.maximum(c["adduction"], (1 - w) * c["adduction"] + w * WHISPER_ADD)
        c["aspiration"] = c["aspiration"] * (1 + WHISPER_ASP * w)
    return c


PHRASE_GAP = 0.3       # s: a rest at least this long splits phrases (rendered separately)


def phrases(project, track):
    """Note-index groups rendered separately (like OpenUtau's phrases): split
    at rests >= PHRASE_GAP and at notes with nothing to sing."""
    ph = phonemize(track)
    groups, cur, end = [], [], None
    for i, (n, (kind, phones)) in enumerate(zip(track.notes, ph)):
        sings = (kind == "sing" and phones) or (kind == "extend" and cur)
        if not sings:
            if cur:
                groups.append(cur)
            cur, end = [], None
            continue
        if cur and project.seconds(n.pos) - project.seconds(end) >= PHRASE_GAP:
            groups.append(cur)
            cur = []
        cur.append(i)
        end = n.end if end is None else max(end, n.end)
    if cur:
        groups.append(cur)
    return groups


def phrase_job(project, track, idxs, profile=None):
    """(key, args) for one phrase: the key changes whenever anything the
    phrase's sound depends on does."""
    import hashlib
    import json
    from dataclasses import asdict
    from .score import LEAD_IN, TAIL
    notes = [track.notes[i] for i in idxs]
    a = project.seconds(notes[0].pos) - LEAD_IN - 0.1
    b = project.seconds(max(n.end for n in notes)) + TAIL + 0.1
    ta, tb = project.ticks(a), project.ticks(b)
    curves = {}
    for ab, pts in track.curves.items():
        pts = [p for p in pts if ta <= p[0] <= tb]
        if pts:
            curves[ab] = pts
    sub = Track(name=track.name, profile=track.profile, lang=track.lang,
                notes=[copy.deepcopy(n) for n in notes], curves=copy.deepcopy(track.curves))
    prof = track.profile if profile is None else profile
    stamp = None                                     # a re-fitted voice must not reuse old renders
    if isinstance(prof, str) and prof:
        from .voiceprint import VOICES
        path = prof if prof.endswith(".json") else os.path.join(VOICES, f"{prof}.json")
        stamp = os.path.getmtime(path) if os.path.exists(path) else None
    blob = json.dumps([[asdict(n) for n in notes], curves, track.lang, prof, stamp,
                       project.tempos, project.resolution], sort_keys=True, default=str)
    key = hashlib.sha1(blob.encode()).hexdigest()
    slim = Project(tracks=[], tempos=copy.deepcopy(project.tempos),
                   resolution=project.resolution, name=project.name)
    return key, (slim, sub, prof)


def render_phrase(project, sub, profile, seed=0):
    """Render one phrase track: (start seconds, audio at FS_OUT float32,
    control frames for displays (f0, area) at DT)."""
    from .score import LEAD_IN
    from .stream import Voice
    comp = compile_track(project, sub, profile, sub.notes[0].pos)
    n = len(comp.ctrl["f0"])
    out = Voice(seed=seed, **comp.voice).process(comp.ctrl, n)
    # limit each phrase as it is rendered: phrases used to be mixed raw, so
    # one loud burst set the whole mix's headroom (and tanh distorted it
    # on playback). The OpenUtau bridge has limited its output all along.
    from .dynamics import limit
    audio = limit(np.asarray(out["audio"], np.float64))
    t0 = project.seconds(sub.notes[0].pos) - LEAD_IN
    return t0, np.asarray(audio, np.float32), display_frames(comp.ctrl, n)


DISPLAY_STEP = 32           # control frames per display frame (~86 per second)


def display_frames(ctrl, n):
    """Decimated control frames for the main window's tract/fold displays."""
    from .live import DT
    keep = {}
    for k, v in ctrl.items():
        v = np.asarray(v)
        if v.ndim >= 1 and len(v) == n and v.dtype.kind in "fiub":
            keep[k] = v[::DISPLAY_STEP].astype(np.float32)
    keep["rate"] = 1.0 / (DT * DISPLAY_STEP)
    keep["n"] = len(keep.get("f0", ()))
    return keep


def render_track(project, track, profile=None, seed=0):
    from .constants import FS_OUT
    from .stream import Voice
    comp = compile_track(project, track, profile)
    out = Voice(seed=seed, **comp.voice).process(comp.ctrl, len(comp.ctrl["f0"]))
    return out["audio"], FS_OUT, comp


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "import":
        p = import_ustx(argv[1])
        out = argv[2] if len(argv) > 2 else os.path.splitext(argv[1])[0] + ".tnp.json"
        p.save(out)
        for t in p.tracks:
            print(f"  {t.name}: {len(t.notes)} notes, {t.lang}, curves {sorted(t.curves)}")
        print(f"wrote {out}")
    elif argv[0] == "render":
        import soundfile as sf
        out = argv[argv.index("-o") + 1] if "-o" in argv else "out/project.wav"
        args = [a for a in argv[1:] if a != "-o" and a != out]
        p = Project.load(args[0])
        tr = p.tracks[int(args[1]) if len(args) > 1 else 0]
        audio, fs, comp = render_track(p, tr)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        sf.write(out, audio / (np.max(np.abs(audio)) or 1) * 0.9, fs)
        print(f"wrote {out} ({comp.duration:.1f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
