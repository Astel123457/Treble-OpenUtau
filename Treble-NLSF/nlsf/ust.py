"""UTAU .ust import: notes, lyrics, tempo, intensity, Mode2 pitch bends and
vibrato -> a score in nlsf's text format (see score.py).

Lyrics: Japanese kana (hiragana or katakana, including small ゃゅょぁぃぅぇぉ),
romaji, CV / VCV ("a か", "- か") / CVVC ("a k") forms, pitch or voice-colour
suffixes ("かD4", "か強"), rests (R), extenders (-, +, ー). Lyrics that are
already nlsf X-SAMPA phone strings are used as they are.

Japanese vowels sit between the cardinal ones, so they map to diacritic
vowels: a -> a_" (centralised), e -> e_o, o -> o_o (lowered), u -> M (ɯ).
"""
import re
from dataclasses import dataclass, field

TICKS_PER_BEAT = 480
JA_VOWEL = {"a": 'a_"', "i": "i", "u": "M", "e": "e_o", "o": "o_o"}
# Japanese consonants in narrow X-SAMPA: し [ɕ], じ [dʑ], ち [tɕ], ふ [ɸ],
# わ [ɰ], ら-row tap [ɾ]; ひ [ç] and に [ɲ] are handled in romaji_to_phones
CONSONANT = {
    "k": "k", "g": "g", "s": "s", "sh": "s\\", "z": "dz", "j": "dz\\", "t": "t",
    "ch": "ts\\", "ts": "ts", "d": "d", "n": "n", "h": "h", "f": "p\\", "b": "b",
    "p": "p", "m": "m", "y": "j", "r": "4", "w": "M\\", "v": "v", "l": "l",
}
PALATAL_BEFORE_I = {"h": "C", "n": "J"}   # ひ [çi], に [ɲi]
_KANA = ("あa いi うu えe おo かka きki くku けke こko がga ぎgi ぐgu げge ごgo "
         "さsa しshi すsu せse そso ざza じji ずzu ぜze ぞzo たta ちchi つtsu "
         "てte とto だda ぢji づzu でde どdo なna にni ぬnu ねne のno はha ひhi "
         "ふfu へhe ほho ばba びbi ぶbu べbe ぼbo ぱpa ぴpi ぷpu ぺpe ぽpo まma "
         "みmi むmu めme もmo やya ゆyu よyo らra りri るru れre ろro わwa をo "
         "んn ゔvu")
KANA = {item[0]: item[1:] for item in _KANA.split()}
SMALL_Y = {"ゃ": "a", "ゅ": "u", "ょ": "o"}
SMALL_V = {"ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o"}
RESTS = {"r", "", "pau", "sil", "br", "息", "吸", "breath", "っ", "ッ"}
EXTEND = {"-", "+", "+~", "ー", "~"}


def to_hiragana(text):
    out = []
    for ch in text:
        o = ord(ch)
        if 0x30A1 <= o <= 0x30F6:          # katakana -> hiragana
            ch = chr(o - 0x60)
        out.append(ch)
    return "".join(out)


def kana_to_romaji(kana):
    """'きゃ' -> 'kya', 'ふぁ' -> 'fa'. Returns a list of syllables."""
    kana = to_hiragana(kana)
    syl = []
    for ch in kana:
        if ch in KANA:
            syl.append(KANA[ch])
        elif ch in SMALL_Y and syl:
            base = syl.pop()
            stem = base[:-1]
            if stem in ("sh", "ch", "j"):
                syl.append(stem + SMALL_Y[ch])
            else:
                syl.append(stem + "y" + SMALL_Y[ch])
        elif ch in SMALL_V and syl:
            base = syl.pop()
            stem = base.rstrip("aiueo")
            if base in ("u",):
                stem = "w"
            if stem == "ch":
                stem = "ch"
            syl.append(stem + SMALL_V[ch])
        elif ch in SMALL_V:
            syl.append(SMALL_V[ch])
        # っ, ー and anything else inside a kana run are dropped here
    return syl


def romaji_to_phones(r):
    r = r.lower()
    if r in ("n", "nn", "n'"):
        return ["N"]
    m = re.fullmatch(r"([bcdfghjklmnprstvwyz]*)([aiueo])", r)
    if not m:
        return None
    c, v = m.groups()
    out = []
    if c and (v == "i" or c.endswith("y")) and c.rstrip("y") in PALATAL_BEFORE_I:
        out.append(PALATAL_BEFORE_I[c.rstrip("y")])        # ひ ひゃ に にゃ
        out.append(JA_VOWEL[v])
        return out
    if c:
        if c in CONSONANT:
            out += CONSONANT[c].split()
        elif c.endswith("y") and c[:-1] in CONSONANT:
            out += CONSONANT[c[:-1]].split() + ["j"]
        elif c == "si":
            out.append("S")
        else:
            return None
    out.append(JA_VOWEL[v])
    return out


_KANA_RUN = re.compile(r"[ぁ-ゖァ-ヺーー]+")


def lyric_to_phones(lyric, table=None):
    """Return (kind, phones): kind is 'rest', 'extend' or 'sing'. `table`
    (a voice's user phoneme table: token -> X-SAMPA string) is tried first:
    if every whitespace token of the lyric is in it, the expansions are the
    phones. Unmapped lyrics go through kana / romaji / X-SAMPA as before."""
    from .phonemes import parse
    text = lyric.strip()
    if text.lower() in RESTS:
        return "rest", []
    if text in EXTEND:
        return "extend", []
    if table:
        toks = [t for t in text.split() if t]
        if toks and all(t in table or t.lower() in table for t in toks):
            phones = []
            for t in toks:
                x = table.get(t) or table.get(t.lower())
                phones += [s for s, _ in parse(x, defaults=False)]
            return "sing", phones
    toks = text.split()
    last = toks[-1] if toks else ""
    if len(toks) > 1:
        if last.lower() in ("r", "-"):
            return "extend", []              # VCV release into silence
        if not _KANA_RUN.search(last) and re.fullmatch(r"[a-zA-Z]{1,3}", last) \
                and last.lower() not in ("n",) and not re.search(r"[aiueo]", last.lower()):
            return "extend", []              # CVVC "a k" transition note
    m = _KANA_RUN.search(last)
    if m:
        kana = m.group(0)
        if set(kana) <= {"ー"}:
            return "extend", []
        phones = []
        for syl in kana_to_romaji(kana):
            p = romaji_to_phones(syl)
            if p:
                phones += p
        return ("sing", phones) if phones else ("extend", [])
    # romaji (strip pitch suffixes like D4, _H)
    rom = re.match(r"[a-zA-Z']+", last)
    if rom:
        p = romaji_to_phones(re.sub(r"[A-G][#b]?\d$", "", rom.group(0)))
        if p:
            return "sing", p
    try:                                     # already an nlsf phone string?
        return "sing", [s for s, _ in parse(text)]
    except ValueError:
        return "extend", []


@dataclass
class UstNote:
    index: int
    lyric: str
    ticks: int
    notenum: int
    tempo: float
    intensity: float = 100.0
    pbs: str = ""
    pbw: str = ""
    pby: str = ""
    vbr: str = ""
    start: float = 0.0      # seconds
    dur: float = 0.0


@dataclass
class Ust:
    tempo: float
    notes: list = field(default_factory=list)
    name: str = ""


def read(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8", "cp932", "shift_jis"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("cp932", errors="replace")
    sections, cur = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[#"):
            cur = {"__name__": line[2:-1]}
            sections.append(cur)
        elif "=" in line and cur is not None:
            k, v = line.split("=", 1)
            cur[k] = v
    setting = next((s for s in sections if s["__name__"] == "SETTING"), {})
    tempo = float(setting.get("Tempo", "120") or 120)
    u = Ust(tempo=tempo, name=setting.get("ProjectName", ""))
    t, cur_tempo = 0.0, tempo
    for s in sections:
        if not s["__name__"].isdigit():
            continue
        if s.get("Tempo"):
            cur_tempo = float(s["Tempo"])
        ticks = int(float(s.get("Length", "0") or 0))
        dur = ticks / TICKS_PER_BEAT * 60.0 / cur_tempo
        n = UstNote(int(s["__name__"]), s.get("Lyric", ""), ticks,
                    int(float(s.get("NoteNum", "60") or 60)), cur_tempo,
                    float(s.get("Intensity", "100") or 100), s.get("PBS", ""),
                    s.get("PBW", ""), s.get("PBY", ""), s.get("VBR", ""), t, dur)
        u.notes.append(n)
        t += dur
    return u


def _bend_opt(n, prev_notenum=None):
    """UTAU Mode2 PBS/PBW/PBY -> 'ms:cents;...' (heights are 1/10 semitone).

    As in UTAU/OpenUtau ("snap first"), when the previous note ends where
    this one starts, the curve's first point is moved to the previous note's
    pitch whatever PBS says, so consecutive notes always glide. After a rest
    the PBS start height is used."""
    if not n.pbs:
        return None
    try:
        parts = n.pbs.replace(",", ";").split(";")
        t0 = float(parts[0])
        if prev_notenum is not None:
            c0 = (prev_notenum - n.notenum) * 100.0
        elif len(parts) > 1 and parts[1]:
            c0 = float(parts[1]) * 10
        else:
            c0 = 0.0
        widths = [float(x) for x in n.pbw.split(",") if x.strip()]
        ys = [float(x) if x.strip() else 0.0 for x in n.pby.split(",")] if n.pby else []
    except ValueError:
        return None
    pts, t = [(t0, c0)], t0
    for i, w in enumerate(widths):
        t += w
        y = ys[i] * 10 if i < len(ys) else 0.0
        if i == len(widths) - 1:
            y = 0.0
        pts.append((t, y))
    return ";".join(f"{a:.0f}:{b:.0f}" for a, b in pts)


def _vbr_opts(n):
    """UTAU VBR (length%, period ms, depth cents, fade-in%, fade-out%, ...)."""
    try:
        v = [float(x) for x in n.vbr.split(",")[:5]]
    except ValueError:
        return {}
    if len(v) < 3 or v[2] <= 0 or v[0] <= 0:
        return {}
    o = dict(vib=f"{v[2]:.0f}", vibrate=f"{1000.0 / max(v[1], 1.0):.2f}",
             vibstart=f"{max(0.0, 1 - v[0] / 100):.2f}")
    if len(v) >= 5:
        o["vibfade"] = f"{v[3] / 100:.2f}"
        o["vibfadeout"] = f"{v[4] / 100:.2f}"
    return o


@dataclass
class Phrase:
    index: int
    first: int              # UST note numbers
    last: int
    start: float            # seconds
    end: float
    text: str               # lyrics, VCV prefixes and suffixes removed
    low: int                # MIDI range
    high: int


def lyric_text(lyric):
    """Readable lyric: 'a かD4' -> 'か', 'i R' -> ''."""
    kind, _ = lyric_to_phones(lyric)
    if kind != "sing":
        return "ー" if kind == "extend" else ""
    last = lyric.split()[-1] if lyric.split() else lyric
    m = _KANA_RUN.search(last)
    if m:
        return m.group(0)
    return re.sub(r"[A-G][#b]?\d$", "", last)


def phrases(u):
    """Runs of notes between rests: what you'd call the song's lines."""
    out, cur = [], []
    for n in u.notes + [None]:
        if n is None or lyric_to_phones(n.lyric)[0] == "rest":
            sung = [x for x in cur if lyric_to_phones(x.lyric)[0] == "sing"]
            if sung:
                out.append(Phrase(len(out), cur[0].index, cur[-1].index, cur[0].start,
                                  cur[-1].start + cur[-1].dur,
                                  "".join(lyric_text(x.lyric) for x in cur).strip("ー"),
                                  min(x.notenum for x in sung), max(x.notenum for x in sung)))
            cur = []
        else:
            cur.append(n)
    return out


def fmt_time(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def note_name(midi):
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"


def to_score(u, first=None, last=None, start=None, length=None, max_notes=40,
             scale=None, transpose=0, lung=None, profile=None):
    """Convert a range of a UST to score text. Returns (text, info dict).

    Range: notes first..last (inclusive indices), or a time window in
    seconds, or by default the first max_notes sung notes after any
    leading rest."""
    notes = u.notes
    if first is not None or last is not None:
        sel = [n for n in notes if (first is None or n.index >= first)
               and (last is None or n.index <= last)]
    elif start is not None:
        end = start + (length if length else 1e9)
        sel = [n for n in notes if n.start + n.dur > start and n.start < end]
    else:
        sel, count, began = [], 0, False
        for n in notes:
            kind, _ = lyric_to_phones(n.lyric)
            if not began and kind == "rest":
                continue
            began = True
            sel.append(n)
            count += kind == "sing"
            if count >= max_notes:
                break
    while sel and lyric_to_phones(sel[0].lyric)[0] != "sing":
        sel = sel[1:]                     # start on a sung note
    sung = [n.notenum + transpose for n in sel if lyric_to_phones(n.lyric)[0] == "sing"]
    if scale is None and not profile:
        med = sorted(sung)[len(sung) // 2] if sung else 60
        scale = 0.85 if med >= 60 else 1.0
    bpm = u.tempo
    lines = [f"# imported from UST: {u.name or 'untitled'}",
             f"# notes {sel[0].index}-{sel[-1].index}" if sel else "# (empty)",
             f"bpm {bpm:g}",
             "voice " + " ".join(x for x in (
                 f"profile={profile}" if profile else "",
                 f"scale={scale:g}" if scale else "",
                 f"lung={lung:g}" if lung else "", "lock=on") if x),
             "vibrato depth=0 rate=5.5 delay=0.3",
             "port 80"]          # OpenUtau default portamento: -40 ms, 80 ms long
    unknown, prev_sung, prev_num = 0, False, None
    for n in sel:
        kind, phones = lyric_to_phones(n.lyric)
        beats = n.ticks / TICKS_PER_BEAT * bpm / n.tempo
        if kind == "rest":
            lines.append(f"r  {beats:.4f}")
            prev_sung = False
            continue
        if kind == "extend" and not prev_sung:
            lines.append(f"r  {beats:.4f}")
            continue
        opts = {}
        b = _bend_opt(n, prev_num if prev_sung else None)
        if b:
            opts["bend"] = b
        opts.update(_vbr_opts(n))
        if abs(n.intensity - 100) > 1:
            opts["dyn"] = f"{max(0.4, min(1.6, (n.intensity / 100) ** 0.7)):.2f}"
        ph = " ".join(phones) if kind == "sing" else "-"
        prev_num = n.notenum
        o = " ".join(f"{k}={v}" for k, v in opts.items())
        lines.append(f"{note_name(n.notenum + transpose):4s} {beats:.4f}  {ph:12s} {o}"
                     f"   # {n.lyric}")
        prev_sung = True
    lines.append("r  1")
    info = dict(notes=len(sel), sung=len(sung), scale=scale, unknown=unknown,
                seconds=sum(n.dur for n in sel))
    return "\n".join(lines) + "\n", info
