"""OpenUtau bridge: an ENUNU-compatible server around the nlsf engine.

OpenUtau talks to ENUNU voicebanks through a ZeroMQ server on localhost
(port 15556, or 15555 for older servers). This module plays that server,
so an nlsf voice can be installed as an ENUNU "voicebank" and sung from
OpenUtau without changing OpenUtau:

    nlsf openutau install --profile mint     # writes the bank folder
    nlsf openutau serve                      # keep running while you work

Protocol (OpenUtau.Core/Enunu): each request is a JSON array
[command, ust_path, wav_path, voicebank_hash, lifetime, style_shift, ...].
OpenUtau writes a temporary UST (Shift-JIS) and the server writes its
results next to it, in "<ust without .tmp>_enutemp/":

  ver_check    -> name, version and supported commands
  timing       -> score.lab / timing.lab (HTK labels, 100 ns units): the
                  ENUNU phonemizers' phoneme placement. The UST has one
                  note per sung note; lyrics are kana / romaji (table keys)
                  or space-separated phonemes (ENUNU EN: ARPAbet).
  pitch        -> f0.npy: our default pitch for the notes
  acoustic     -> f0.npy (+ placeholder mel.npy / vuv.npy). Cheap: nlsf
                  has no acoustic model, the work happens in synthe.
  acoustic_f0  -> as acoustic; the editor pitch arrives as an argument
  synthe       -> the wav. The UST then has one note per phoneme, with
                  OpenUtau's exact timing, and editorf0.npy holds the
                  editor's pitch curve (portamento, vibrato, PITD) per frame.

Phonemes: ENUNU Japanese (a i u e o, A I U E O devoiced, N, cl, ky, sh,
ch, ts, j ...) and ARPAbet (ENUNU EN phonemizer) are mapped to X-SAMPA;
anything else is tried as kana / romaji, then as an nlsf X-SAMPA string.
The language of a phrase is guessed from its phonemes (ARPAbet has
symbols Japanese does not), or set in enuconfig.yaml (nlsf: language).

OpenUtau applies its curves for gender, tension, breathiness and voicing
only in its own WORLD synthesis, so they do not reach this server; DYN
(loudness) and pitch do.
"""
import json
import os
import re
import sys
import time
import traceback

import numpy as np

from .phonemes import parse, phone

VERSION = "0.1"
DEFAULT_PORTS = ("15556", "15555")
FRAME_PERIOD = 5.0          # ms, enuconfig frame_period
TICKS_PER_BEAT = 480
UNIT = 1e7                  # HTK label time unit: 100 ns
OFFGLIDE = (0.12, 0.3)      # diphthong offglide: at most 0.12 s or 30%
CONS_SHARE = 0.6            # consonants may fill at most this share of a phone
ONSET_MAX = 0.45            # as score.ONSET_MAX
GAIN = 0.5                  # output gain: high notes with a profile's pitch-
                            # dependent breath pressure reach ~1.2 raw

# --------------------------------------------------------------------------
# phoneme sets

JA_VOWELS = {"a": 'a_"', "i": "i", "u": "M", "e": "e_o", "o": "o_o"}
JA = {
    **{v: [x] for v, x in JA_VOWELS.items()},
    **{v.upper(): [x + "_0"] for v, x in JA_VOWELS.items()},   # devoiced
    "k": ["k"], "g": ["g"], "s": ["s"], "sh": ["s\\"], "z": ["dz"],
    "j": ["dz\\"], "t": ["t"], "ch": ["ts\\"], "ts": ["ts"], "d": ["d"],
    "n": ["n"], "h": ["h"], "f": ["p\\"], "b": ["b"], "p": ["p"], "m": ["m"],
    "y": ["j"], "r": ["4"], "w": ["M\\"], "v": ["v"], "l": ["l"],
    "ky": ["k_j"], "gy": ["g_j"], "ny": ["J"], "hy": ["C"], "by": ["b_j"],
    "py": ["p_j"], "my": ["m_j"], "ry": ["4_j"], "ty": ["t_j"], "dy": ["d_j"],
    "br": ["h"],
}
ARPA = {
    "aa": ["A"], "ae": ["{"], "ah": ["V"], "ax": ["@"], "ao": ["O"],
    "aw": ["a", "U"], "ay": ["a", "I"], "eh": ["E"], "er": ["3`"],
    "ey": ["e", "I"], "ih": ["I"], "iy": ["i"], "ow": ["o", "U"],
    "oy": ["O", "I"], "uh": ["U"], "uw": ["u"],
    "b": ["b"], "ch": ["tS"], "d": ["d"], "dh": ["D"], "dx": ["4"],
    "el": ["l="], "em": ["m="], "en": ["n="], "f": ["f"], "g": ["g"],
    "hh": ["h"], "jh": ["dZ"], "k": ["k"], "l": ["l"], "m": ["m"],
    "n": ["n"], "ng": ["N"], "p": ["p"], "q": ["?"], "r": ["r\\"],
    "s": ["s"], "sh": ["S"], "t": ["t"], "th": ["T"], "v": ["v"],
    "w": ["w"], "y": ["j"], "z": ["z"], "zh": ["Z"],
}
ARPA_ONLY = set(ARPA) - set(JA)
# English allophones ARPAbet leaves to context, measured in the singer's
# labelled singing: /ɪ/ before /ŋ/ is raised with F2 and F3 pinched together
# ("sing", VCCV's 1[ng]), /æ/ before a nasal is raised and fronted, F1 down
# and F2 up ("band", VCCV's &[m/n]). Each gets its own profile vowel, so a
# voiceprint fits it apart from the plain vowel; a profile without one
# falls back to the plain vowel with the raised diacritic.
EN_ALLOPHONES = {("I", "N"): "I_r", ("{", "n"): "{_r", ("{", "m"): "{_r", ("{", "N"): "{_r"}


def en_allophone(sym, next_sym):
    """The English allophone of vowel `sym` before `next_sym` (X-SAMPA)."""
    return EN_ALLOPHONES.get((sym, next_sym), sym)
RESTS = {"R", "r", "pau", "sil", "", "SP", "AP"}
# as a phoneme (OpenUtau's synthe UST: one note per phoneme, rests written "R"),
# lowercase "r" is the consonant of ら..ろ, not a rest
PHONEME_RESTS = RESTS - {"r"}
# moraic nasal ん takes the place of the next consonant
N_PLACE = [({"p", "b", "m", "p\\", "p_j", "b_j", "m_j", "f", "v"}, "m"),
           ({"t", "d", "n", "s", "z", "4", "l", "ts", "dz", "t_j", "d_j",
             "4_j"}, "n"),
           ({"k", "g", "N", "k_j", "g_j", "x"}, "N"),
           ({"J", "C", "s\\", "z\\", "j", "ts\\", "dz\\"}, "J")]
N_FINAL = "N\\"
MORAIC = "N:"     # internal marker for ん (OpenUtau's "N"); X-SAMPA "N" is velar ng


def guess_language(phonemes, setting="auto"):
    if setting in ("ja", "en"):
        return setting
    return "en" if any(p.lower() in ARPA_ONLY for p in phonemes) else "ja"


def _syms(seq):
    """Expand X-SAMPA strings (affricates etc.) into phone symbols."""
    out = []
    for s in seq:
        out += [x for x, _ in parse(s, defaults=False)]
    return out


def user_table(opts):
    """A voice's user phoneme table (the profile's source.phoneme_table.map:
    user symbol -> X-SAMPA string), or None. Cached per profile file."""
    name = opts.get("profile")
    if not name:
        return None
    from . import voiceprint as VP
    path = name if name.endswith(".json") else os.path.join(VP.VOICES, name + ".json")
    key = (name, os.path.getmtime(path) if os.path.exists(path) else 0)
    if key not in _PTABLE:
        t = None
        try:
            src = VP.load(name).source.get("phoneme_table") or {}
            m = src.get("map") if isinstance(src, dict) else None
            if isinstance(m, dict) and m:
                t = {str(k): str(v) for k, v in m.items()}
        except Exception:
            t = None
        _PTABLE[key] = t
    return _PTABLE[key]


_PTABLE = {}


def to_xsampa(ph, lang, table=None):
    """One OpenUtau phoneme -> list of X-SAMPA symbols, None for a rest.
    'cl' and 'N' are returned as markers and resolved in context. `table`
    (a voice's user phoneme table, enunu.user_table) is consulted first:
    a user's own symbols override the built-in systems, but rests and the
    'cl' marker stay reserved, and anything unmapped falls through to
    ARPAbet / romaji / kana / canonical X-SAMPA as before."""
    if ph in PHONEME_RESTS:
        return None
    if table:
        x = table.get(ph) or table.get(ph.lower())
        if x is not None:
            return _syms(x)
    if "/" in ph:                       # DiffSinger phonemizers: "en/aa"
        from .dsdur import lookup
        x = lookup(ph)
        if x is not None:
            if x == ["cl"]:
                return x
            if x == ["N"] and ph.split("/")[0] == "ja":
                return [MORAIC]
            return _syms(x)
    if ph == "cl":
        return [ph]
    if ph == "N":
        return [MORAIC] if lang == "ja" else _syms(ARPA.get("n"))
    table = ARPA if lang == "en" else JA
    key = ph if ph in table else ph.lower()
    if key in table:
        return _syms(table[key])
    other = JA if lang == "en" else ARPA
    if ph in other:
        return _syms(other[ph])
    from .ust import lyric_to_phones
    kind, phones = lyric_to_phones(ph, table)     # kana, romaji, X-SAMPA
    if kind == "sing" and phones:
        return _syms(phones)               # じ -> d z\ i (affricates expanded)
    if kind == "rest":
        return None
    raise ValueError(f"unknown phoneme {ph!r}")


def is_vowel_sym(s):
    try:
        return phone(s).kind == "vowel"
    except ValueError:
        return False


def default_dur(s):
    try:
        return phone(s).duration
    except ValueError:
        return 0.08


def layout(syms, a, b):
    """Spread X-SAMPA symbols over [a, b]: consonants get their default
    length (all together at most CONS_SHARE of the span), the first vowel
    takes what is left and later vowels are short offglides."""
    span = b - a
    if len(syms) == 1:
        return [[syms[0], a, b]]
    from .phonemes import AFFRICATE_DUR, AFFRICATE_STOP_SHARE, is_affricate_pair
    vi = next((i for i, s in enumerate(syms) if is_vowel_sym(s)), None)
    durs = []
    for i, s in enumerate(syms):
        if vi is not None and i > vi and is_vowel_sym(s):
            durs.append(min(OFFGLIDE[0], OFFGLIDE[1] * span))
        elif i + 1 < len(syms) and is_affricate_pair(s, syms[i + 1]):
            durs.append(AFFRICATE_DUR * AFFRICATE_STOP_SHARE)
        elif i > 0 and is_affricate_pair(syms[i - 1], s):
            durs.append(AFFRICATE_DUR * (1 - AFFRICATE_STOP_SHARE))
        else:
            durs.append(default_dur(s))
    hold = vi if vi is not None else len(syms) - 1
    if vi is None and len(syms) == 2 and is_affricate_pair(*syms):
        # a lone affricate phoneme (ja/ts): split it, the stop's share first
        st = AFFRICATE_STOP_SHARE * span
        return [[syms[0], a, a + st], [syms[1], a + st, b]]
    fixed = sum(d for i, d in enumerate(durs) if i != hold)
    limit = CONS_SHARE * span
    k = min(1.0, limit / fixed) if fixed > 0 else 1.0
    durs = [d * k for d in durs]
    durs[hold] = max(span - sum(d for i, d in enumerate(durs) if i != hold), 0.0)
    out, t = [], a
    for s, d in zip(syms, durs):
        out.append([s, t, t + d])
        t += d
    out[-1][2] = b
    return out


# --------------------------------------------------------------------------
# UST

def read_ust(path):
    raw = open(path, "rb").read()
    for enc in ("shift_jis", "utf-8", "cp932"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", "replace")
    setting, notes, cur = {}, [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[#"):
            tag = line[2:-1]
            if tag == "SETTING":
                cur = setting
            elif tag.isdigit():
                cur = {}
                notes.append(cur)
            else:
                cur = None
        elif cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v
    tempo = float(setting.get("Tempo", 120))
    spt = 60.0 / tempo / TICKS_PER_BEAT
    t, out = 0.0, []
    for n in notes:
        d = int(n.get("Length", 0)) * spt
        out.append(dict(lyric=n.get("Lyric", "R"), start=t, end=t + d,
                        tone=int(n.get("NoteNum", 60)),
                        velocity=int(n.get("Velocity", 100) or 100),
                        flags=n.get("Flags", "")))
        t += d
    return dict(tempo=tempo, notes=out, voice_dir=setting.get("VoiceDir"),
                duration=t)


def work_dir(ust_path):
    base = ust_path[:-4] if ust_path.endswith(".tmp") else ust_path
    d = base + "_enutemp"
    os.makedirs(d, exist_ok=True)
    return d


# --------------------------------------------------------------------------
# bank settings

def load_bank(voice_dir):
    """The bank's voice settings: treble.yaml, else the nlsf block of its
    enuconfig.yaml (banks made before treble.yaml)."""
    cfg = dict(frame_period=FRAME_PERIOD, nlsf={})
    if not voice_dir:
        return cfg
    path = os.path.join(voice_dir, "enuconfig.yaml")
    settings = os.path.join(voice_dir, BANK_SETTINGS)
    if os.path.exists(settings):
        cfg["nlsf"] = _mini_yaml(open(settings, encoding="utf-8").read())
        cfg["frame_period"] = float(cfg["nlsf"].pop("frame_period", FRAME_PERIOD))
    elif os.path.exists(path):
        try:
            import yaml
            data = yaml.safe_load(open(path, encoding="utf-8")) or {}
        except ImportError:
            data = _mini_yaml(open(path, encoding="utf-8").read())
        cfg["frame_period"] = float(data.get("frame_period", FRAME_PERIOD))
        cfg["nlsf"] = data.get("nlsf") or {}
    own = os.path.join(voice_dir, BANK_PROFILE)
    if cfg["nlsf"].get("profile") and os.path.exists(own):
        cfg["nlsf"]["profile"] = own                  # the bank's own copy wins
    tpath = os.path.join(voice_dir, "dic", "nlsf.table")
    cfg["table"] = read_table(tpath) if os.path.exists(tpath) else kana_table()
    return cfg


def _mini_yaml(text):
    """Enough YAML for our own enuconfig.yaml (two levels of key: value)."""
    out, block = {}, None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"^(\s*)([\w-]+):\s*(.*?)\s*$", line)
        if not m:
            continue
        ind, k, v = m.groups()
        v = re.sub(r"\s+#.*$", "", v).strip("'\"")
        if not ind:
            if v == "":
                block = out.setdefault(k, {})
            else:
                out[k], block = v, None
        elif block is not None:
            block[k] = v
    return out


# --------------------------------------------------------------------------
# kana table (lyric -> ENUNU phonemes), for the ENUNU phonemizer

def _romaji_split(r):
    if r == "n":
        return ["N"]
    m = re.fullmatch(r"([a-z]*?)([aiueo])", r)
    if not m:
        return None
    c, v = m.groups()
    if c == "si":                      # ust.kana_to_romaji's spelling of すぃ
        c = "s"
    if c == "chy":
        c = "ch"
    if c in ("ty", "dy") and v in "aiueo":
        pass
    return ([c] if c else []) + [v]


def kana_table():
    from .ust import KANA, SMALL_Y, SMALL_V, kana_to_romaji
    keys = set(KANA)
    for k in list(KANA):
        for s in SMALL_Y:
            keys.add(k + s)
        for s in SMALL_V:
            keys.add(k + s)
    table = {}
    for k in sorted(keys):
        syl = kana_to_romaji(k)
        if len(syl) != 1:
            continue
        ph = _romaji_split(syl[0])
        if not ph or any(p not in JA and p != "N" for p in ph):
            continue
        if len(k) == 2 and k[1] in SMALL_Y and k[0] not in "きぎしじちにひびぴみりてで":
            continue
        if len(k) == 2 and k[1] in SMALL_V and k[0] not in "うすずつてでとどふゔちしじ":
            continue
        table[k] = ph
        kata = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in k)
        table[kata] = ph
        table.setdefault(syl[0], ph)        # romaji
    for k in ("っ", "ッ"):
        table[k] = ["cl"]
    table["を"] = table["ヲ"] = ["o"]
    table["ん"] = table["ン"] = ["N"]
    for p in ("R", "pau", "sil", "br"):
        table.setdefault(p, [p] if p != "R" else ["pau"])
    return table


def read_table(path):
    table = {}
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if parts and not line.lstrip().startswith("#"):
            table[parts[0]] = parts[1:]
    return table


def lyric_phonemes(lyric, table):
    """Phonemes of one timing-UST note: a table key, or space-separated
    keys / phonemes ('hh ax l')."""
    text = lyric.strip()
    if not text or text in RESTS:
        return []
    if text in table:
        return [p for p in table[text] if p != "pau"]
    out = []
    for part in text.replace("っ", " っ ").split():
        if part in table:
            out += [p for p in table[part] if p != "pau"]
        else:
            out.append(part)
    return out


# --------------------------------------------------------------------------
# commands

def _is_vowel_phoneme(p, lang, table=None):
    try:
        x = to_xsampa(p, lang, table)
    except ValueError:
        return False
    return bool(x) and any(is_vowel_sym(s) for s in x)


def _phone_len(p, lang, table=None):
    try:
        x = to_xsampa(p, lang, table)
    except ValueError:
        return 0.08
    if not x:
        return 0.08
    if x == ["cl"]:
        return 0.06
    if x == [MORAIC]:
        return 0.08
    return sum(default_dur(s) for s in x)


def cmd_timing(ust_path, cfg):
    """Write score.lab and timing.lab. Every note gets at least one line
    (rests 'pau'), all at the note start in score.lab: OpenUtau maps lines
    back to notes by their score.lab start times."""
    u = read_ust(ust_path)
    table = cfg["table"]
    ut = user_table(cfg["nlsf"])
    notes = u["notes"]
    per = [lyric_phonemes(n["lyric"], table) for n in notes]
    lang = guess_language([p for ps in per for p in ps],
                          cfg["nlsf"].get("language", "auto"))
    # each note's onset length, so the previous note's phones can end where it begins
    # (OpenUtau gives every phoneme the span up to the next phoneme: an overlap with
    # the next note's onset would crush this note's coda phones)
    d_ons = []
    for ps in per:
        if not ps:
            d_ons.append(0.0)
            continue
        vowels = [i for i, p in enumerate(ps) if _is_vowel_phoneme(p, lang, ut)]
        vi = vowels[0] if vowels else len(ps) - 1
        d_ons.append(sum(_phone_len(p, lang, ut) for p in ps[:vi]))
    score, timing = [], []
    prev_start = 0.0
    for ni, (n, ps) in enumerate(zip(notes, per)):
        s, e = n["start"], n["end"]
        if not ps:
            score.append((s, e, "pau"))
            timing.append([s, e, "pau"])
            prev_start = s
            continue
        for p in ps:
            score.append((s, e, p))
        vowels = [i for i, p in enumerate(ps) if _is_vowel_phoneme(p, lang, ut)]
        vi = vowels[0] if vowels else len(ps) - 1
        onset = ps[:vi]
        d_on = sum(_phone_len(p, lang, ut) for p in onset)
        floor = timing[-1][0] + 0.01 if timing else 0.0
        on_start = max(s - d_on, s - ONSET_MAX * (s - prev_start), floor, 0.0)
        k = (s - on_start) / d_on if d_on > 0 else 1.0
        t = on_start
        for p in onset:
            d = _phone_len(p, lang, ut) * k
            timing.append([t, t + d, p])
            t += d
        # nucleus and the rest: consonants keep their length, vowels share
        rest = ps[vi:]
        L = e - s
        if ni + 1 < len(notes) and per[ni + 1] and notes[ni + 1]["start"] <= e:
            ns = notes[ni + 1]["start"]
            cap = ns - min(d_ons[ni + 1], ONSET_MAX * (ns - s))
            if s < cap < e:
                L = cap - s
        cons = [(_phone_len(p, lang, ut) if (i > 0 and not _is_vowel_phoneme(p, lang, ut))
                 else 0.0) for i, p in enumerate(rest)]
        k = min(1.0, CONS_SHARE * L / sum(cons)) if sum(cons) > 0 else 1.0
        cons = [c * k for c in cons]
        nv = sum(1 for c in cons if c == 0.0)
        share = (L - sum(cons)) / max(nv, 1)
        t = s
        for p, c in zip(rest, cons):
            d = c if c > 0 else share
            timing.append([t, t + d, p])
            t += d
        prev_start = s
    for i in range(len(timing) - 1):
        timing[i][1] = timing[i + 1][0]
    d = work_dir(ust_path)
    _write_lab(os.path.join(d, "score.lab"), score)
    _write_lab(os.path.join(d, "timing.lab"), timing)
    mono = os.path.join(d, "timing.lab")
    return dict(path_full_timing=mono, path_mono_timing=mono)


def _write_lab(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for a, b, p in rows:
            f.write(f"{int(round(a * UNIT))} {int(round(b * UNIT))} {p}\n")


def note_f0(u, frame_period, port=0.07):
    """Default pitch per frame: note pitches with raised-cosine glides,
    0 in rests (as an acoustic model's f0)."""
    n = int(np.ceil(u["duration"] * 1000 / frame_period)) + 1
    t = np.arange(n) * frame_period / 1000
    sung = [x for x in u["notes"] if x["lyric"].strip() not in PHONEME_RESTS]
    f0 = np.zeros(n)
    if not sung:
        return f0
    lf = np.full(n, sung[0]["tone"], float)
    for a, b in zip(sung, sung[1:]):
        x = np.clip((t - (b["start"] - port / 2)) / port, 0, 1)
        lf += (b["tone"] - a["tone"]) * (0.5 - 0.5 * np.cos(np.pi * x))
    voiced = np.zeros(n, bool)
    for x in sung:
        voiced |= (t >= x["start"]) & (t < x["end"])
    f0[voiced] = 440.0 * 2 ** ((lf[voiced] - 69) / 12)
    return f0


def cmd_pitch(ust_path, cfg):
    u = read_ust(ust_path)
    f0 = note_f0(u, cfg["frame_period"])
    path = os.path.join(work_dir(ust_path), "f0.npy")
    np.save(path, f0)
    return dict(path_f0=path, lf0_conditioning=False, n_frames=len(f0))


def cmd_acoustic(ust_path, cfg, editor_f0=None):
    u = read_ust(ust_path)
    d = work_dir(ust_path)
    f0 = note_f0(u, cfg["frame_period"])
    paths = dict(path_f0=os.path.join(d, "f0.npy"),
                 path_mel=os.path.join(d, "mel.npy"),
                 path_vuv=os.path.join(d, "vuv.npy"),
                 path_spectrogram="", path_aperiodicity="")
    np.save(paths["path_f0"], f0)
    np.save(paths["path_mel"], np.zeros((len(f0), 1)))
    np.save(paths["path_vuv"], (f0 > 0).astype(np.float64))
    if editor_f0 is not None:
        np.save(os.path.join(d, "editorf0.npy"), np.asarray(editor_f0, float))
        paths["lf0_conditioning"] = False
    return paths


def segments(u, lang_setting="auto", table=None):
    """Timed X-SAMPA segments [[sym, start, end]] from a synthe UST (one
    note per phoneme). Rests become '_'. `table` is the voice's user
    phoneme table (enunu.user_table)."""
    notes = u["notes"]
    lang = guess_language([n["lyric"].strip() for n in notes], lang_setting)
    mapped = []
    for n in notes:
        ph = n["lyric"].strip()
        try:
            x = to_xsampa(ph, lang, table)
        except ValueError:
            print(f"nlsf: unknown phoneme {ph!r}, sung as a rest", file=sys.stderr)
            x = None
        mapped.append(x)
    for i in range(len(mapped) - 1):              # English allophones (ɪ before ŋ, æ before nasals)
        x, y = mapped[i], mapped[i + 1]
        en = lang == "en" or notes[i]["lyric"].strip().startswith("en/")
        if en and x and y and len(x) == 1 and y[0] not in ("cl",):
            mapped[i] = [en_allophone(x[0], y[0])]
    segs = []
    for i, (n, x) in enumerate(zip(notes, mapped)):
        a, b = n["start"], n["end"]
        if b - a <= 0:
            continue
        if x is None:
            segs.append(["_", a, b])
            continue
        nxt = next((m for m in mapped[i + 1:] if m), None)
        nxt_sym = nxt[0] if nxt else None
        if x == ["cl"]:                       # geminate: hold the next closure
            if nxt and nxt_sym not in ("cl", MORAIC) and not is_vowel_sym(nxt_sym) \
                    and mapped[i + 1] is nxt:
                mapped[i + 1] = list(nxt)
                notes[i + 1] = dict(notes[i + 1], start=a)
                continue
            x = ["?"]
        if x == [MORAIC]:
            sym = N_FINAL
            for group, s in N_PLACE:
                if nxt_sym in group:
                    sym = s
                    break
            x = [sym]
        segs += layout(x, a, b)
    # contiguous, no empty pieces
    clean = []
    for s, a, b in segs:
        if clean:
            a = clean[-1][2]
        if b - a > 1e-4:
            clean.append([s, a, b])
    if not clean or clean[0][1] > 0:
        clean.insert(0, ["_", 0.0, clean[0][1] if clean else u["duration"]])
    return clean, lang


def editor_pitch(ust_path, u, frame_period, tf):
    """Editor pitch (editorf0.npy) resampled to the control frames; unvoiced
    frames hold the nearest pitch. Falls back to the note pitch."""
    path = os.path.join(work_dir(ust_path), "editorf0.npy")
    return pitch_frames(np.load(path) if os.path.exists(path) else None, u, frame_period, tf)


def pitch_frames(f0, u, frame_period, tf):
    """An editor pitch track (Hz at frame_period; None: the notes') at the
    control frames tf; unvoiced frames hold the nearest pitch."""
    f0 = note_f0(u, frame_period) if f0 is None else f0
    f0 = np.asarray(f0, float).ravel()
    tt = np.arange(len(f0)) * frame_period / 1000
    ok = f0 > 20
    if not ok.any():
        f0 = note_f0(u, frame_period)
        ok = f0 > 20
        if not ok.any():
            return np.full(len(tf), 220.0)
    lf = np.interp(tf, tt[ok], np.log2(f0[ok]))
    return 2 ** lf


VOICE_KEYS = ("profile", "scale", "lung", "lock", "tune", "aspiration",
              "epilarynx", "adduction", "register", "passaggio", "nasality")


_LEVEL = {}


LEVEL_VOWELS = ('a_"', "i", "o_o")


def _sung_rms(prof, pitches):
    """RMS of held vowels sung through the normal score path."""
    from .score import compile_score, parse_score
    from .stream import Voice
    lines = ["bpm 60", "voice tune=off", "vibrato depth=0"]
    for f in pitches:
        for v in LEVEL_VOWELS:
            lines += [f"{f:.2f} 1 {v}", "r 1/2"]
    comp = compile_score(parse_score("\n".join(lines) + "\n"), default_profile=prof)
    a = Voice(seed=1, **comp.voice).process(comp.ctrl, len(comp.ctrl["f0"]))["audio"]
    fs = 44100
    seg = [a[int((n.start + 0.3) * fs):int((n.end - 0.15) * fs)] for n in comp.notes if n.end - n.start > 0.5]
    return float(np.sqrt(np.mean(np.concatenate(seg) ** 2)))


def profile_level(name):
    """Output gain that puts a profile at the generic voice's loudness:
    a, i, o held across the voice's own range (its pitch layers, or a
    major third either side of its pitch), sung through the score path, so
    layers, register, nasal coupling and the chain EQ all count. Refitting a
    voice can't push the bridge's output into the limiter or make it faint.
    Recomputed when the profile file changes."""
    if not name:
        return 1.0
    from . import voiceprint as VP
    path = name if name.endswith(".json") else os.path.join(VP.VOICES, name + ".json")
    key = (name, os.path.getmtime(path) if path and os.path.exists(path) else 0)
    if key not in _LEVEL:
        try:
            prof = VP.load(name)
            fs_ = sorted(L["f0"] for L in prof.layers) if prof.layers else \
                [prof.f0 * 2 ** (-4 / 12), prof.f0, prof.f0 * 2 ** (4 / 12)]
            if len(fs_) > 4:
                fs_ = [fs_[i] for i in np.linspace(0, len(fs_) - 1, 4).round().astype(int)]
            ref, own = _sung_rms(None, fs_), _sung_rms(prof, fs_)
            _LEVEL[key] = float(np.clip(ref / own, 0.1, 10.0)) if own > 0 else 1.0
        except Exception:
            _LEVEL[key] = 1.0
        finally:
            VP.apply(None)
    return _LEVEL[key]


def phrase_controls(u, cfg, editor_f0=None, seed=0):
    """Control frames for one phrase (u as read_ust gives it; editor_f0 at
    cfg frame_period, None: the notes' pitch). The C# renderer's
    Phrase.Controls (csharp/Nlsf.Engine) is a port, checked by tools/cs_ref_controls.py.
    Returns ctrl, voice kwargs, frame count, seed and output gain."""
    from .score import segment_controls
    from .stream import FRAME_RATE
    opts = cfg["nlsf"]
    clean, _ = segments(u, opts.get("language", "auto"), user_table(opts))
    duration = max(clean[-1][2], u["duration"])
    clean[-1][2] = duration
    nf = int(np.ceil(duration * FRAME_RATE))
    tf = np.arange(nf) / FRAME_RATE
    f0 = pitch_frames(editor_f0, u, cfg["frame_period"], tf)
    voice_opts = {k: opts[k] for k in VOICE_KEYS if k in opts}
    ctrl, voice, _ = segment_controls(clean, tf, f0, voice_opts)
    gain = float(opts.get("gain", GAIN)) * profile_level(opts.get("profile"))
    return ctrl, voice, nf, int(opts.get("seed", seed)), gain


def render_ust(ust_path, cfg, seed=0):
    """Render a synthe UST to audio at FS_OUT."""
    from .constants import FS_OUT
    from .stream import Voice
    u = read_ust(ust_path)
    path = os.path.join(work_dir(ust_path), "editorf0.npy")
    ctrl, voice, nf, seed, gain = phrase_controls(u, cfg, np.load(path) if os.path.exists(path) else None, seed)
    v = Voice(seed=seed, **voice)
    audio = v.process(ctrl, nf)["audio"]
    audio = limit(audio * gain)
    n = int(round(u["duration"] * FS_OUT))
    if len(audio) < n:
        audio = np.pad(audio, (0, n - len(audio)))
    return audio, FS_OUT


from .dynamics import limit, soft_limit, LIMIT_CEIL, LIMIT_LOOKAHEAD, LIMIT_RELEASE


def write_wav(path, audio, fs):
    import wave
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    tmp = path + ".part"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm.tobytes())
    with open(tmp, "rb+") as f:  # on disk before the rename: a crash must not leave an
        os.fsync(f.fileno())     # empty .wav that OpenUtau then treats as cached
    os.replace(tmp, path)        # OpenUtau never sees a half-written file


def cmd_synthe(ust_path, wav_path, cfg):
    audio, fs = render_ust(ust_path, cfg)
    write_wav(wav_path, audio, fs)
    return dict(path_wav=wav_path)


COMMANDS = ("ver_check", "timing", "pitch", "acoustic", "acoustic_f0", "synthe")


def handle(req, log=print):
    """One request (decoded JSON array) -> response dict."""
    if not isinstance(req, list) or not req:
        return dict(error="request must be a JSON array")
    cmd = req[0]
    if cmd == "ver_check":
        info = dict(name="nlsf", version=VERSION, author="Treble NLSF Synthesizer",
                    features=dict(commands=list(COMMANDS), style_shift=False,
                                  pitch_n_frames=True))
        return dict(result=info, **{k: info[k] for k in ("name", "version", "author")})
    if cmd not in COMMANDS:
        return dict(error=f"nlsf: unsupported command {cmd!r}")
    ust = req[1] if len(req) > 1 else ""
    wav = req[2] if len(req) > 2 else ""
    if not ust or not os.path.exists(ust):
        return dict(error=f"nlsf: UST not found: {ust!r}")
    cfg = load_bank(read_ust(ust)["voice_dir"])
    t0 = time.time()
    if cmd == "timing":
        res = cmd_timing(ust, cfg)
    elif cmd == "pitch":
        res = cmd_pitch(ust, cfg)
    elif cmd == "acoustic":
        res = cmd_acoustic(ust, cfg)
    elif cmd == "acoustic_f0":
        res = cmd_acoustic(ust, cfg, req[6] if len(req) > 6 else None)
    else:
        res = cmd_synthe(ust, wav, cfg)
    log(f"{cmd} {os.path.basename(ust)} {time.time() - t0:.2f}s")
    return dict(result=res)


def warm_up():
    """Load the compiled kernel before the first request (OpenUtau's
    ver_check waits only one second)."""
    from .stream import Voice, DEFAULTS
    v = Voice()
    v.process({k: np.full(64, val) for k, val in DEFAULTS.items()}, 64)


def _log(*a):
    print(*a, flush=True)


def serve(ports=DEFAULT_PORTS, log=_log):
    import zmq
    try:
        sync_banks(log, refresh=True)    # a bank for every voice profile
    except Exception as e:               # never stop the server for this
        log(f"bank sync failed: {e}")
    warm_up()
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    bound = []
    for p in ports:
        try:
            sock.bind(f"tcp://127.0.0.1:{p}")
            bound.append(p)
        except zmq.ZMQError as e:
            log(f"port {p}: {e} (skipped)")
    if not bound:
        raise SystemExit("no port available")
    log(f"nlsf ENUNU server {VERSION} listening on {', '.join(bound)}  (Ctrl+C to stop)")
    try:
        while True:
            msg = sock.recv_string()
            try:
                req = json.loads(msg)
                res = handle(req, log)
            except Exception as e:      # report to OpenUtau, keep serving
                traceback.print_exc()
                res = dict(error=f"nlsf: {type(e).__name__}: {e}")
            sock.send_string(json.dumps(res))
    except KeyboardInterrupt:
        log("stopped")
    finally:
        sock.close(0)
        ctx.term()


# --------------------------------------------------------------------------
# voicebank folder

SINGERS_PREF = os.path.join(os.path.dirname(__file__), "data", "singers_folder.txt")


def openutau_dirs():
    """OpenUtau data folders to check, most likely first. Mirrors
    OpenUtau's PathManager: a portable install keeps its data next to
    OpenUtau.exe, and Treble usually sits in the same unzipped folder."""
    home = os.path.expanduser("~")
    treble_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs = []
    if os.name == "nt":
        dirs.append(os.path.dirname(treble_dir))
        appdata = os.environ.get("APPDATA")
        if appdata:
            dirs.append(os.path.join(appdata, "OpenUtau"))
        dirs.append(os.path.join(home, "Documents", "OpenUtau"))
    elif sys.platform == "darwin":
        dirs.append(os.path.join(home, "Library", "OpenUtau"))
    else:
        data_home = os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
        dirs.append(os.path.join(data_home, "OpenUtau"))
    return dirs


def singers_candidates():
    """OpenUtau Singers folders to check, most likely first."""
    return [os.path.join(d, "Singers") for d in openutau_dirs()]


def singers_dir():
    """The OpenUtau Singers folder: a saved manual choice, else the first
    candidate that exists, else the platform default (created on install)."""
    saved = ""
    if os.path.exists(SINGERS_PREF):
        saved = open(SINGERS_PREF, encoding="utf-8").read().strip()
    if saved and os.path.isdir(saved):
        return saved
    for c in singers_candidates():
        if os.path.isdir(c):
            return c
    return saved or singers_candidates()[0]


def save_singers_dir(path):
    """Remember a manually chosen Singers folder (UI Browse…)."""
    with open(SINGERS_PREF, "w", encoding="utf-8") as fh:
        fh.write(path + "\n")


def hed_text():
    from .dsdur import tokens
    phones = sorted(set(JA) | set(ARPA) | {"N", "cl", "pau", "sil"} | set(tokens()))
    lines = [f'QS "C-Phone_{p}" {{*-{p}+*}}' for p in phones]
    return "\n".join(lines) + "\n"


# built-in voices without a voiceprint: bank name -> enuconfig settings
PRESETS = {"generic female": {"scale": 0.85}}


def install(profile=None, name=None, dest=None, language="ja", force=False,
            keep_config=False, preset=None):
    """Write an ENUNU-style voicebank folder that routes to this server.
    keep_config: leave an existing enuconfig.yaml (the user's voice settings)
    and character files alone, only refresh tables, hed and dsdur."""
    name = name or ("NLSF " + (profile or "generic"))
    dest = dest or os.path.join(singers_dir(), name)
    if os.path.exists(dest) and not force:
        if not os.path.exists(os.path.join(dest, "nlsf.txt")):
            raise SystemExit(f"{dest} exists and is not an nlsf bank")
    os.makedirs(os.path.join(dest, "dic"), exist_ok=True)
    os.makedirs(os.path.join(dest, "hed"), exist_ok=True)
    table = kana_table()
    with open(os.path.join(dest, "dic", "nlsf.table"), "w", encoding="utf-8") as f:
        for k, v in table.items():
            f.write(f"{k} {' '.join(v)}\n")
    with open(os.path.join(dest, "hed", "nlsf.hed"), "w", encoding="utf-8") as f:
        f.write(hed_text())
    from . import dsdur
    dsdur.write(dest)
    copy_profile(profile, dest)
    if keep_config and (os.path.exists(os.path.join(dest, BANK_SETTINGS))
                        or os.path.exists(os.path.join(dest, "enuconfig.yaml"))):
        set_singer_type(dest)
        migrate_settings(dest)
        return dest                     # the user's settings stay as they are
    phonemizer = PHONEMIZERS["en" if language == "en" else "ja"]
    with open(os.path.join(dest, "character.yaml"), "w", encoding="utf-8") as f:
        f.write(f"text_file_encoding: utf-8\nsinger_type: {SINGER_TYPE}\n"
                f"default_phonemizer: {phonemizer}\n")
    with open(os.path.join(dest, "character.txt"), "w", encoding="utf-8") as f:
        f.write(f"name={display_name(name)}\nauthor=Treble\n")
    prof = f"  profile: {profile}\n" if profile else "  # profile: kimodo_minty  (none: the generic voice)\n"
    preset_opts = PRESETS.get(preset, {})
    prof += "".join(f"  {k}: {v}\n" for k, v in preset_opts.items())
    with open(os.path.join(dest, "enuconfig.yaml"), "w", encoding="utf-8") as f:
        f.write(ENUCONFIG)
    with open(os.path.join(dest, BANK_SETTINGS), "w", encoding="utf-8") as f:
        f.write(
            "# Treble voice settings (read on every render)\n" + prof.replace("\n  ", "\n").lstrip(" ") +
            "gain: 0.5\n"
            "# lung: 1.0          # breath pressure multiplier\n"
            "# tune: on           # formant tuning on high notes\n"
            "# register: auto     # auto, chest, falsetto, or 0..1 (mix)\n"
            "# passaggio: G4      # where auto switches to falsetto\n"
            "# aspiration: 1.0\n"
            "# adduction: 0.02\n"
            "# nasality: 0.1      # resting velum opening, cm^2 (profile sets it)\n"
            "# epilarynx: 0.5     # cm^2, narrower = twangier (profile sets it)\n"
            + ("" if "scale" in preset_opts else
               "# scale: 1.0         # vocal tract length (profile sets it)\n"))
    with open(os.path.join(dest, "nlsf.txt"), "w", encoding="utf-8") as f:
        f.write("Made by `nlsf openutau install`. OpenUtau with Treble renders it natively\n"
                "(singer type treble); in stock OpenUtau start `nlsf openutau serve` first.\n"
                "Phonemizers: TREBLE JA / EN / ZH / KO (X-SAMPA phones, hints in [...]),\n"
                "ENUNU (Japanese kana / romaji), ENUNU EN, and the\n"
                "DiffSinger ones (DIFFS EN, JA, ZH, ZH-YUE, KO, DE, FR, IT, ES,\n"
                "PT, RU, UK, FI, FIL), via the rule-based models in dsdur/.\n")
    return dest


BANK_PROFILE = "profile.json"     # the voice travels with its bank (the C# renderer reads only this)
BANK_LEVEL = "level.json"         # its output level (profile_level), for the C# renderer
BANK_SETTINGS = "treble.yaml"     # the voice settings (profile, gain, lung, register ...)
# enuconfig.yaml only routes stock OpenUtau's ENUNU renderer to `nlsf openutau serve`
ENUCONFIG = ("# Stock OpenUtau renders this bank through `nlsf openutau serve` (ENUNU).\n"
             "# OpenUtau with Treble renders it natively. Voice settings: treble.yaml\n"
             "table_path: dic/nlsf.table\n"
             "question_path: hed/nlsf.hed\n"
             "sample_rate: 44100\n"
             f"frame_period: {FRAME_PERIOD:g}\n"
             "feature_type: melf0\n"
             "extensions:\n"
             "  wav_synthesizer: synthe\n")


def migrate_settings(dest):
    """Banks made before treble.yaml keep their voice settings in an nlsf block
    of enuconfig.yaml: move that block (the user's lines and comments as they
    are) into treble.yaml, and leave enuconfig.yaml routing the bridge only."""
    settings = os.path.join(dest, BANK_SETTINGS)
    path = os.path.join(dest, "enuconfig.yaml")
    if os.path.exists(settings) or not os.path.exists(path):
        return
    lines = open(path, encoding="utf-8").read().splitlines()
    try:
        k = next(i for i, ln in enumerate(lines) if re.match(r"^nlsf:\s*(#.*)?$", ln))
    except StopIteration:
        return
    block = []
    for ln in lines[k + 1:]:
        if ln.strip() and not ln.startswith((" ", "\t")):
            break
        block.append(ln)
    while block and not block[-1].strip():
        block.pop()
    body = "\n".join(ln[2:] if ln.startswith("  ") else ln.lstrip() for ln in block)
    tmp = settings + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("# Treble voice settings (read on every render)\n" + body + "\n")
    os.replace(tmp, settings)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(ENUCONFIG)
    os.replace(tmp, path)
SINGER_TYPE = "treble"            # the Treble singer type; stock OpenUtau falls back to ENUNU
OLD_PHONEMIZERS = {"OpenUtau.Core.Enunu.EnunuPhonemizer": "ja",
                   "OpenUtau.Core.Enunu.EnunuEnglishPhonemizer": "en"}
PHONEMIZERS = {"ja": "OpenUtau.Core.Treble.TrebleJapanesePhonemizer",
               "en": "OpenUtau.Core.Treble.TrebleEnglishPhonemizer"}


def display_name(name):
    """The singer's name in OpenUtau: the bank name without the old 'NLSF ' prefix."""
    return name[5:] if name.startswith("NLSF ") else name


def _rewrite(path, fn):
    if not os.path.exists(path):
        return
    text = open(path, encoding="utf-8").read()
    new = fn(text)
    if new != text:
        tmp = path + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(new)
        os.replace(tmp, path)


def set_singer_type(dest):
    """Bring an existing bank's character files up to date, changing only what
    this installer wrote: singer_type enunu / nlsf -> treble, the ENUNU default
    phonemizer it chose -> the Treble one, the name 'NLSF x' -> 'x'. Settings
    the user changed stay."""
    def yaml(text):
        text = re.sub(r"(?m)^singer_type:\s*(enunu|nlsf)\s*$", f"singer_type: {SINGER_TYPE}", text)
        return re.sub(r"(?m)^default_phonemizer:\s*(\S+)\s*$",
                      lambda m: f"default_phonemizer: {PHONEMIZERS[OLD_PHONEMIZERS[m.group(1)]]}"
                      if m.group(1) in OLD_PHONEMIZERS else m.group(0), text)
    _rewrite(os.path.join(dest, "character.yaml"), yaml)
    _rewrite(os.path.join(dest, "character.txt"),
             lambda t: re.sub(r"(?m)^name=NLSF (.+)$", r"name=\1", t).replace(
                 "author=Treble NLSF Synthesizer", "author=Treble"))


def copy_profile(profile, dest):
    """Put the voice profile into the bank folder (refreshed on every sync,
    so a re-fitted voice reaches its bank), with its output level."""
    if not profile:
        return
    import shutil
    from .voiceprint import VOICES
    src = profile if profile.endswith(".json") else os.path.join(VOICES, f"{profile}.json")
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(dest, BANK_PROFILE))
        write_level(dest)


def write_level(dest):
    """level.json: profile_level of the bank's profile.json and that file's
    SHA-1, so the C# renderer knows when it is stale. Recomputed only when
    the profile changed."""
    import hashlib
    import json
    own = os.path.join(dest, BANK_PROFILE)
    if not os.path.exists(own):
        return
    sha = hashlib.sha1(open(own, "rb").read()).hexdigest()
    path = os.path.join(dest, BANK_LEVEL)
    try:
        with open(path, encoding="utf-8") as fh:
            if json.load(fh).get("profile_sha1") == sha:
                return
    except (OSError, ValueError):
        pass
    level = profile_level(own)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(profile_sha1=sha, level=level), fh)
    os.replace(tmp, path)


def bank_dir(profile):
    return os.path.join(singers_dir(), "NLSF " + (profile or "generic"))


def profile_language(profile):
    """'en' when a profile was fitted on English (ARPAbet / X-SAMPA) vowels."""
    if not profile:
        return "ja"
    from .voiceprint import load
    try:
        anchors = load(profile).model.get("anchors") or []
    except (OSError, ValueError):
        return "ja"
    return "en" if len(anchors) > 6 else "ja"


BANK_LIST = os.path.join(os.path.dirname(__file__), "data", "banks.txt")
RETIRED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backups", "openutau_banks")


def read_bank_list():
    """Profile names in data/banks.txt (None when there is no list)."""
    if not os.path.exists(BANK_LIST):
        return None
    names = [ln.split("#")[0].strip() for ln in open(BANK_LIST, encoding="utf-8")]
    return [n for n in names if n]


def write_bank_list(names):
    """Rewrite data/banks.txt with these profiles, keeping its header comments."""
    head = []
    if os.path.exists(BANK_LIST):
        for ln in open(BANK_LIST, encoding="utf-8"):
            if not ln.startswith("#"):
                break
            head.append(ln.rstrip("\n"))
    seen = []
    for n in names:
        if n and n not in seen:
            seen.append(n)
    with open(BANK_LIST, "w", encoding="utf-8") as fh:
        fh.write("\n".join(head + seen) + "\n")


def add_to_bank_list(name):
    names = read_bank_list() or []
    if name not in names:
        write_bank_list(names + [name])


def bank_profiles():
    """Profiles that get an OpenUtau bank: data/banks.txt (every profile
    when there is no list)."""
    from .voiceprint import available
    names = read_bank_list()
    if names is None:
        return available()
    have = set(available())
    return [n for n in names if n in have]


def sync_banks(log=print, refresh=False):
    """Make sure every listed voice profile (bank_profiles), and the generic
    voices, have a bank in OpenUtau's Singers folder. New banks are created;
    with refresh, existing ones get current tables, hed and dsdur but keep
    their enuconfig.yaml. Banks this program made for profiles no longer
    listed are moved out to backups/openutau_banks/ (never deleted).
    Returns the banks created. Does nothing without an OpenUtau folder."""
    if not os.path.isdir(singers_dir()):
        return []
    made = []
    keep = {os.path.basename(bank_dir(p)) for p in [None] + bank_profiles()}
    keep |= {"NLSF " + p for p in PRESETS}
    for d in sorted(os.listdir(singers_dir())):
        full = os.path.join(singers_dir(), d)
        if d.startswith("NLSF ") and d not in keep and os.path.exists(os.path.join(full, "nlsf.txt")):
            os.makedirs(RETIRED, exist_ok=True)
            dest, k = os.path.join(RETIRED, d), 1
            while os.path.exists(dest):
                dest, k = os.path.join(RETIRED, f"{d} ({k})"), k + 1
            import shutil
            shutil.move(full, dest)
            log(f"retired OpenUtau bank {d} (moved to {dest})")
    for prof in [None] + bank_profiles():
        dest = bank_dir(prof)
        if os.path.exists(dest) and not os.path.exists(os.path.join(dest, "nlsf.txt")):
            continue                     # someone else's folder of that name
        old = os.path.join(RETIRED, os.path.basename(dest))
        if not os.path.exists(dest) and os.path.exists(os.path.join(old, "nlsf.txt")):
            import shutil                # a retired bank comes back with its settings
            shutil.move(old, dest)
            install(prof, dest=dest, keep_config=True)
            made.append(dest)
            log(f"restored OpenUtau bank {os.path.basename(dest)} (with its settings)")
        elif not os.path.exists(dest):
            install(prof, dest=dest, language=profile_language(prof))
            made.append(dest)
            log(f"created OpenUtau bank {os.path.basename(dest)}")
        elif refresh:
            install(prof, dest=dest, keep_config=True)
    for preset in PRESETS:
        dest = os.path.join(singers_dir(), "NLSF " + preset)
        if os.path.exists(dest) and not os.path.exists(os.path.join(dest, "nlsf.txt")):
            continue
        if not os.path.exists(dest):
            install(None, name="NLSF " + preset, dest=dest, preset=preset)
            made.append(dest)
            log(f"created OpenUtau bank {os.path.basename(dest)}")
        elif refresh:
            install(None, dest=dest, keep_config=True)
    return made
