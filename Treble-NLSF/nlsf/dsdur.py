"""DiffSinger phonemizer support for the OpenUtau bridge.

OpenUtau's DiffSinger phonemizers need, in the singer folder, a "dsdur"
directory with dsconfig.yaml, a phoneme list, dictionaries and two ONNX
models (a linguistic encoder and a duration predictor). They do not check
the singer type, so an nlsf bank can carry its own dsdur folder.

This module writes it:

- phonemes.txt: every symbol of every DiffSinger phonemizer, prefixed
  with its language ("en/aa", "ja/k", "zh/ang"), plus SP and AP. With
  use_lang_id the phonemizers emit these prefixed names, so the server
  always knows which language a phoneme belongs to.
- dictionaries: G2P languages (EN, DE, FR, IT, ES, PT, RU, UK, FI, FIL,
  KO) only need an empty dictionary, as their G2P is built into OpenUtau.
  Japanese (romaji, after OpenUtau's kana conversion), Mandarin (pinyin),
  Cantonese (jyutping) and Korean (every hangul syllable) get full
  syllable dictionaries. German Marzipan reuses symbol names with other
  meanings than German, so its dictionary remaps them to "de/mz_*".
- two tiny rule-based ONNX models instead of trained ones. The encoder
  passes the token ids through; the duration "predictor" gives each
  consonant its nlsf default length and lets the vowels of a word share
  the rest of the note, the way score.py places phones.

Every symbol maps to X-SAMPA (TABLES), which the server uses at synthe
time.
"""
import json
import os

import numpy as np

FRAME_MS = 5.0
SAMPLE_RATE, HOP = 48000, 240          # 5 ms frames for the duration model

# --------------------------------------------------------------------------
# symbol -> X-SAMPA, per language prefix

EN = {
    "aa": "A", "ae": "{", "ah": "V", "ao": "O", "aw": "a U", "ax": "@",
    "ay": "a I", "eh": "E", "er": "3`", "ey": "e I", "ih": "I", "iy": "i",
    "ow": "o U", "oy": "O I", "uh": "U", "uw": "u",
    "b": "b", "ch": "tS", "d": "d", "dh": "D", "dr": "d r\\", "dx": "4",
    "f": "f", "g": "g", "hh": "h", "jh": "dZ", "k": "k", "l": "l", "m": "m",
    "n": "n", "ng": "N", "p": "p", "q": "?", "r": "r\\", "s": "s", "sh": "S",
    "t": "t", "th": "T", "tr": "t r\\", "v": "v", "w": "w", "y": "j",
    "z": "z", "zh": "Z",
}
DE = {
    "aa": "a:", "ae": "E:", "ah": "a", "ao": "O", "aw": "a U", "ax": "@",
    "ay": "a I", "ee": "e:", "eh": "E", "er": "6", "ex": "6", "ih": "I",
    "iy": "i:", "oe": "9", "ohh": "2:", "ooh": "o:", "oy": "O Y", "ue": "y:",
    "uh": "U", "uw": "u:", "yy": "Y",
    "b": "b", "cc": "C", "ch": "tS", "d": "d", "dh": "D", "f": "f", "g": "g",
    "hh": "h", "jh": "dZ", "k": "k", "l": "l", "m": "m", "n": "n", "ng": "N",
    "p": "p", "pf": "pf", "q": "?", "r": "R", "rr": "R", "s": "s", "sh": "S",
    "t": "t", "th": "T", "ts": "ts", "v": "v", "w": "v", "x": "x", "y": "j",
    "z": "z", "zh": "Z",
}
DE_MARZIPAN = {
    "a": "a", "er": "6", "eh": "E:", "e": "e:", "ih": "i:", "i": "I",
    "uh": "u:", "u": "U", "oh": "o:", "o": "O", "ueh": "y:", "ue": "Y",
    "oeh": "2:", "oe": "9", "ex": "@", "ei": "a I", "au": "a U", "eu": "O Y",
    "w": "v",            # GermanMarzipanG2p's w (German w is [v])
    "j": "j", "p": "p", "t": "t", "k": "k", "f": "f", "s": "s", "sh": "S",
    "ch": "C", "xh": "x", "h": "h", "pf": "pf", "ts": "ts", "tsh": "tS",
    "th": "T", "m": "m", "n": "n", "ng": "N", "b": "b", "d": "d", "g": "g",
    "v": "v", "z": "z", "l": "l", "r": "R", "dsh": "dZ", "zh": "Z", "rh": "R",
    "rr": "r", "rx": "6", "dh": "D", "q": "?", "vf": "?", "cl": "cl",
}
FR = {
    "ah": "a", "eh": "e", "ae": "E", "ee": "2", "oe": "9", "ih": "i",
    "oh": "o", "oo": "O", "ou": "u", "uh": "y", "en": "a~", "in": "E~",
    "on": "o~",
    "y": "j", "w": "w", "f": "f", "k": "k", "p": "p", "s": "s", "sh": "S",
    "t": "t", "h": "h", "b": "b", "d": "d", "g": "g", "l": "l", "m": "m",
    "n": "n", "r": "R", "v": "v", "z": "z", "j": "Z", "ng": "N", "q": "?",
    "uy": "H", "vf": "?", "cl": "cl",
}
IT = {
    "a": "a", "e": "e", "EE": "E", "i": "i", "o": "o", "OO": "O", "u": "u",
    "b": "b", "d": "d", "dz": "dz", "dZZ": "dZ", "f": "f", "g": "g", "j": "j",
    "JJ": "J", "k": "k", "l": "l", "LL": "L", "m": "m", "n": "n", "nf": "F",
    "ng": "N", "p": "p", "r": "r", "s": "s", "SS": "S", "t": "t", "ts": "ts",
    "tSS": "tS", "v": "v", "w": "w", "z": "z",
}
ES = {
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
    "b": "b", "B": "B", "ch": "tS", "d": "d", "D": "D", "f": "f", "g": "g",
    "G": "G", "gn": "J", "I": "j", "k": "k", "l": "l", "ll": "L", "m": "m",
    "n": "n", "p": "p", "r": "4", "rr": "r", "s": "s", "t": "t", "U": "w",
    "w": "w", "x": "x", "y": "j", "Y": "j\\", "z": "T",
}
PT = {
    "E": "E", "O": "O", "a": "a", "a~": "6~", "e": "e", "e~": "e~",
    "i": "i", "i~": "i~", "o": "o", "o~": "o~", "u": "u", "u~": "u~",
    "J": "J", "L": "L", "R": "x", "S": "S", "X": "R", "Z": "Z", "b": "b",
    "d": "d", "dZ": "dZ", "f": "f", "g": "g", "j": "j", "j~": "j~", "k": "k",
    "l": "l", "m": "m", "n": "n", "p": "p", "r": "4", "s": "s", "t": "t",
    "tS": "tS", "v": "v", "w": "w", "w~": "w~", "z": "z",
}
RU = {
    "a": "a", "aa": "a", "ay": "@", "ee": "e", "i": "i", "ii": "i",
    "ja": "j a", "je": "j e", "jo": "j o", "ju": "j u", "oo": "o", "u": "u",
    "uj": "u j", "uu": "u", "y": "1", "yy": "1",
    "b": "b", "bb": "b_j", "c": "ts", "ch": "ts\\", "d": "d", "dd": "d_j",
    "f": "f", "ff": "f_j", "g": "g", "gg": "g_j", "h": "x", "hh": "x_j",
    "j": "j", "k": "k", "kk": "k_j", "l": "l", "ll": "l_j", "m": "m",
    "mm": "m_j", "n": "n", "nn": "n_j", "p": "p", "pp": "p_j", "r": "r",
    "rr": "r_j", "s": "s", "sch": "s\\:", "sh": "s`", "ss": "s_j", "t": "t",
    "tt": "t_j", "v": "v", "vv": "v_j", "z": "z", "zh": "z`", "zz": "z_j",
}
UK = {
    "a": "a", "e": "E", "i": "i", "o": "O", "u": "u", "y": "I",
    "b": "b", "bj": "b_j", "c": "ts", "ch": "tS", "cj": "ts_j", "d": "d",
    "dj": "d_j", "f": "f", "fj": "f_j", "g": "g", "gh": "h\\", "ghj": "h\\_j",
    "gj": "g_j", "h": "x", "hj": "x_j", "j": "j", "k": "k", "kj": "k_j",
    "l": "l", "lj": "l_j", "m": "m", "mj": "m_j", "n": "n", "nj": "n_j",
    "p": "p", "pj": "p_j", "r": "r", "rj": "r_j", "s": "s", "sh": "S",
    "shj": "S_j", "sj": "s_j", "t": "t", "tj": "t_j", "v": "v", "vj": "v_j",
    "z": "z", "zh": "Z", "zhj": "Z_j", "zj": "z_j",
}
FI = {
    "a": "A", "e": "e", "i": "i", "o": "o", "u": "u", "y": "y", "ae": "{",
    "oe": "2",
    "ng": "N", "sh": "S", "m": "m", "n": "n", "p": "p", "t": "t", "d": "d",
    "k": "k", "s": "s", "h": "h", "v": "v", "l": "l", "j": "j", "r": "r",
    "f": "f", "b": "b", "g": "g", "z": "z", "q": "?",
}
FIL = {
    "a": "a", "e": "E", "i": "i", "o": "o", "u": "u",
    "ts": "ts",          # FilipinoG2p's affricate
    "q": "?", "b": "b", "d": "d", "dy": "d_j", "f": "f", "g": "g", "H": "h",
    "hh": "h", "h": "h", "j": "j", "y": "j", "Y": "j", "k": "k", "l": "l",
    "m": "m", "n": "n", "ng": "N", "ny": "J", "p": "p", "dx": "4", "r": "4",
    "s": "s", "sy": "s_j", "t": "t", "ty": "t_j", "th": "T", "ch": "tS",
    "v": "v", "w": "w", "W": "w", "z": "z", "vf": "?",
}
KO = {
    "a": "a", "e": "e", "eo": "V", "eu": "M", "i": "i", "o": "o", "u": "u",
    "w": "w", "y": "j",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "N", "P": "p", "T": "t",
    "b": "b", "ch": "tS_h", "d": "d", "g": "g", "h": "h", "j": "dZ",
    "jj": "tS", "k": "k_h", "kk": "k", "m": "m", "n": "n", "p": "p_h",
    "pp": "p", "r": "4", "s": "s", "ss": "s", "t": "t_h", "tt": "t",
}
ZH_INITIALS = {
    "b": "p", "p": "p_h", "m": "m", "f": "f", "d": "t", "t": "t_h", "n": "n",
    "l": "l", "g": "k", "k": "k_h", "h": "x", "j": "ts\\", "q": "ts\\_h",
    "x": "s\\", "zh": "ts`", "ch": "ts`_h", "sh": "s`", "r": "z`",
    "z": "ts", "c": "ts_h", "s": "s",
}
ZH_FINALS = {
    "a": "a", "o": "o", "e": "7", "i": "i", "u": "u", "v": "y", "ai": "a I",
    "ei": "e I", "ao": "a U", "ou": "o U", "an": "a n", "en": "@ n",
    "ang": "A N", "eng": "@ N", "ong": "U N", "er": "@`", "ia": "j a",
    "ie": "j E", "iao": "j a U", "iu": "j o U", "ian": "j E n", "in": "i n",
    "iang": "j A N", "ing": "i N", "iong": "j U N", "ua": "w a", "uo": "w o",
    "uai": "w a I", "ui": "w e I", "uan": "w a n", "un": "w @ n",
    "uang": "w A N", "ueng": "w @ N", "ve": "H E", "van": "H E n",
    "vn": "y n", "i0": "1", "ir": "@`",
}
YUE_INITIALS = {
    "b": "p", "p": "p_h", "m": "m", "f": "f", "d": "t", "t": "t_h", "n": "n",
    "l": "l", "g": "k", "k": "k_h", "ng": "N", "h": "h", "gw": "k w",
    "kw": "k_h w", "w": "w", "z": "ts", "c": "ts_h", "s": "s", "j": "j",
}
YUE_FINALS = {
    "aa": "a:", "aai": "a: I", "aau": "a: U", "aam": "a: m", "aan": "a: n",
    "aang": "a: N", "aap": "a: p", "aat": "a: t", "aak": "a: k", "a": "6",
    "ai": "6 I", "au": "6 U", "am": "6 m", "an": "6 n", "ang": "6 N",
    "ap": "6 p", "at": "6 t", "ak": "6 k", "e": "E", "ei": "e I",
    "eu": "E U", "em": "E m", "eng": "E N", "ep": "E p", "ek": "E k",
    "i": "i", "iu": "i U", "im": "i m", "in": "i n", "ing": "I N",
    "ip": "i p", "it": "i t", "ik": "I k", "o": "O", "oi": "O I",
    "ou": "o U", "on": "O n", "ong": "O N", "ot": "O t", "ok": "O k",
    "u": "u", "ui": "u I", "un": "u n", "ung": "U N", "ut": "u t",
    "uk": "U k", "oe": "9", "oeng": "9 N", "oek": "9 k", "eoi": "8 y",
    "eon": "8 n", "eot": "8 t", "yu": "y", "yun": "y n", "yut": "y t",
    "m": "m=", "ng": "N=",
}


def _ja():
    from .enunu import JA
    t = {k: " ".join(v) for k, v in JA.items()}
    t.update({"N": "N", "cl": "cl"})
    return t


def tables():
    """prefix -> {symbol: X-SAMPA string}."""
    zh = {**{k: v for k, v in ZH_INITIALS.items()}, **ZH_FINALS}
    yue = {**YUE_INITIALS, **YUE_FINALS}
    de = dict(DE)
    de.update({"mz_" + k: v for k, v in DE_MARZIPAN.items()})
    return {"en": EN, "de": de, "fr": FR, "it": IT, "es": ES, "pt": PT,
            "ru": RU, "uk": UK, "fi": FI, "fil": FIL, "ko": KO, "ja": _ja(),
            "zh": {k: v for k, v in zh.items()},
            "yue": {k: v for k, v in yue.items()}}


_TABLES = None


def lookup(token):
    """'en/aa' -> ['A'], or None when unknown."""
    global _TABLES
    if _TABLES is None:
        _TABLES = tables()
    lang, _, sym = token.partition("/")
    t = _TABLES.get(lang)
    if t is None or sym not in t:
        return None
    return t[sym].split()


# --------------------------------------------------------------------------
# dictionaries for the syllable-based phonemizers

def _pinyin_parse(s):
    """'zhuang' -> ('zh', 'uang'); spelling rules for y/w and j/q/x + u."""
    yw = {"yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iu",
          "yan": "ian", "yin": "in", "yang": "iang", "ying": "ing",
          "yong": "iong", "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
          "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "ui",
          "wan": "uan", "wen": "un", "wang": "uang", "weng": "ueng"}
    if s in yw:
        return "", yw[s]
    ini = ""
    for i in sorted(ZH_INITIALS, key=len, reverse=True):
        if s.startswith(i) and len(s) > len(i):
            ini = i
            break
    fin = s[len(ini):]
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    if fin == "i" and ini in ("z", "c", "s"):
        fin = "i0"
    if fin == "i" and ini in ("zh", "ch", "sh", "r"):
        fin = "ir"
    fin = {"ue": "ve", "uen": "un", "uei": "ui", "iou": "iu"}.get(fin, fin)
    if fin not in ZH_FINALS or (ini == "" and s not in ZH_FINALS and s != fin):
        return None
    return ini, fin


def pinyin_entries():
    spellings = set()
    for ini in [""] + list(ZH_INITIALS) + ["y", "w"]:
        for fin in list(ZH_FINALS) + ["ue", "uen", "uei", "iou"]:
            for f in (fin, fin.replace("v", "u"), fin.replace("v", "ü")):
                spellings.add(ini + f)
    for s in ("yi", "ya", "ye", "yao", "you", "yan", "yin", "yang", "ying",
              "yong", "yu", "yue", "yuan", "yun", "wu", "wa", "wo", "wai",
              "wei", "wan", "wen", "wang", "weng"):
        spellings.add(s)
    out = {}
    for s in sorted(spellings):
        p = _pinyin_parse(s.replace("ü", "v"))
        if p is None:
            continue
        ini, fin = p
        out[s] = ([f"zh/{ini}"] if ini else []) + [f"zh/{fin}"]
    return out


def jyutping_entries():
    out = {}
    for ini in [""] + list(YUE_INITIALS):
        for fin in YUE_FINALS:
            if ini and fin in ("m", "ng"):
                continue
            out[ini + fin] = ([f"yue/{ini}"] if ini else []) + [f"yue/{fin}"]
    return out


def _yue_tokens():
    # initials and finals share names ("m", "ng"): finals win in the table,
    # which only matters for the two syllabic nasals
    return list(YUE_INITIALS) + [f for f in YUE_FINALS if f not in YUE_INITIALS]


KO_ONSET = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "",
            "j", "jj", "ch", "k", "t", "p", "h"]
KO_VOWEL = [["a"], ["e"], ["y", "a"], ["y", "e"], ["eo"], ["e"], ["y", "eo"],
            ["y", "e"], ["o"], ["w", "a"], ["w", "e"], ["w", "e"], ["y", "o"],
            ["u"], ["w", "eo"], ["w", "e"], ["w", "i"], ["y", "u"], ["eu"],
            ["eu", "i"], ["i"]]
KO_CODA = ["", "K", "K", "K", "N", "N", "N", "T", "L", "K", "M", "P", "L", "L",
           "P", "L", "M", "P", "P", "T", "T", "NG", "T", "T", "K", "T", "P", "T"]


def hangul_entries():
    out = {}
    for code in range(0xAC00, 0xD7A4):
        i = code - 0xAC00
        on, vo, co = i // 588, (i % 588) // 28, i % 28
        ph = ([KO_ONSET[on]] if KO_ONSET[on] else []) + KO_VOWEL[vo] + \
             ([KO_CODA[co]] if KO_CODA[co] else [])
        out[chr(code)] = ["ko/" + p for p in ph]
    return out


def romaji_entries():
    """Japanese: romaji syllables (OpenUtau's kana conversion) and kana."""
    from .enunu import JA, kana_table, _romaji_split
    out = {}
    extra = ["ti", "tu", "di", "du", "dyu", "tyu", "tsa", "tse", "tsi", "tso",
             "fa", "fi", "fe", "fo", "va", "vi", "vu", "ve", "vo", "wi", "we",
             "wo", "je", "che", "she", "ye", "swa", "swi", "swe", "swo", "zwa",
             "zwi", "zwe", "zwo", "kwa", "gwa"]
    table = kana_table()
    for k, v in table.items():
        if all(p in JA or p in ("N", "cl") for p in v):
            out[k] = ["ja/" + p for p in v]
    for r in extra:
        ph = _romaji_split(r)
        if not ph:
            continue
        c = ph[0] if len(ph) == 2 else ""
        if c and c not in JA and c[:-1] in JA and c[-1] in "wy":
            ph = [c[:-1], c[-1]] + ph[1:]
        if all(p in JA for p in ph):
            out.setdefault(r, ["ja/" + p for p in ph])
    out["n"] = ["ja/N"]
    out["N"] = ["ja/N"]
    out["cl"] = ["ja/cl"]
    return out


# --------------------------------------------------------------------------
# tokens

G2P_LANGS = ("en", "de", "fr", "it", "es", "pt", "ru", "uk", "fi", "fil", "ko")
LANG_IDS = {lang: i + 1 for i, lang in
            enumerate(G2P_LANGS + ("ja", "zh", "yue"))}


def tokens():
    """Ordered phoneme list (phonemes.txt)."""
    t = tables()
    out = ["SP", "AP"]
    for lang in G2P_LANGS + ("ja",):
        out += [f"{lang}/{s}" for s in t[lang]]
    out += [f"zh/{s}" for s in list(ZH_INITIALS) + list(ZH_FINALS)]
    out += [f"yue/{s}" for s in _yue_tokens()]
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def _token_info(tok):
    """(is_vowel, consonant length in frames) for the duration model."""
    from .enunu import is_vowel_sym, default_dur
    if tok in ("SP", "AP"):
        return True, 0.0
    x = lookup(tok)
    if not x or x == ["cl"] or tok in ("ja/N", "N"):
        return True, 0.0                     # moraic N, cl: hold the note
    if any(is_vowel_sym(s) for s in x):
        return True, 0.0
    from .phonemes import AFFRICATE_DUR, AFFRICATES, is_affricate_pair
    if (len(x) == 2 and is_affricate_pair(*x)) or (len(x) == 1 and x[0] in AFFRICATES):
        return False, AFFRICATE_DUR * 1000 / FRAME_MS
    return False, sum(default_dur(s) for s in x) * 1000 / FRAME_MS


# --------------------------------------------------------------------------
# ONNX models

def _models(toks):
    import onnx
    from onnx import TensorProto, helper as h
    isv, cd = zip(*(_token_info(t) for t in toks))
    isv = np.array(isv, np.float32)
    cd = np.array(cd, np.float32)
    I64, F32 = TensorProto.INT64, TensorProto.FLOAT
    c = lambda name, arr: h.make_tensor(name, F32 if arr.dtype == np.float32 else I64,
                                        arr.shape, arr.flatten().tolist())
    # linguistic encoder: token ids pass through as a 1-channel "encoding"
    lin = h.make_graph(
        [h.make_node("Cast", ["tokens"], ["tf"], to=F32),
         h.make_node("ReduceSum", ["word_div"], ["wd_sum"], keepdims=0),
         h.make_node("ReduceSum", ["word_dur"], ["wu_sum"], keepdims=0),
         h.make_node("ReduceSum", ["languages"], ["lg_sum"], keepdims=0),
         h.make_node("Add", ["wd_sum", "wu_sum"], ["s1"]),
         h.make_node("Add", ["s1", "lg_sum"], ["s2"]),
         h.make_node("Mul", ["s2", "zero64"], ["s3"]),
         h.make_node("Cast", ["s3"], ["s4"], to=F32),
         h.make_node("Add", ["tf", "s4"], ["tf2"]),
         h.make_node("Unsqueeze", ["tf2", "ax2"], ["encoder_out"]),
         h.make_node("GreaterOrEqual", ["tokens", "zero64"], ["x_masks"])],
        "nlsf_linguistic",
        [h.make_tensor_value_info("tokens", I64, [1, "n"]),
         h.make_tensor_value_info("word_div", I64, [1, "w"]),
         h.make_tensor_value_info("word_dur", I64, [1, "w"]),
         h.make_tensor_value_info("languages", I64, [1, "n"])],
        [h.make_tensor_value_info("encoder_out", F32, [1, "n", 1]),
         h.make_tensor_value_info("x_masks", TensorProto.BOOL, [1, "n"])],
        [c("zero64", np.array(0, np.int64)), c("ax2", np.array([2], np.int64))])
    # duration: consonants keep their length; the vowels of each word group
    # share what is left of its duration (at least one frame each)
    nodes = [
        h.make_node("Squeeze", ["encoder_out", "ax02"], ["tokf"]),
        h.make_node("Cast", ["tokf"], ["tok"], to=I64),
        h.make_node("Gather", ["ISV", "tok"], ["isv"]),
        h.make_node("Gather", ["CD", "tok"], ["cd"]),
        h.make_node("Sub", ["one", "isv"], ["notv"]),
        h.make_node("Mul", ["cd", "notv"], ["cons"]),
        h.make_node("Squeeze", ["word_div", "ax0"], ["div"]),
        h.make_node("Squeeze", ["word_dur", "ax0"], ["durw_i"]),
        h.make_node("Cast", ["durw_i"], ["durw"], to=F32),
        h.make_node("CumSum", ["div", "zero64"], ["ends"]),
        h.make_node("Sub", ["ends", "div"], ["starts"]),
        h.make_node("Shape", ["tok"], ["n"]),
        h.make_node("Squeeze", ["n", "ax0"], ["n0"]),
        h.make_node("Range", ["zero64", "n0", "one64"], ["idx"]),
        h.make_node("Unsqueeze", ["idx", "ax0"], ["idx_r"]),          # [1,n]
        h.make_node("Unsqueeze", ["starts", "ax1"], ["st_c"]),        # [w,1]
        h.make_node("Unsqueeze", ["ends", "ax1"], ["en_c"]),
        h.make_node("GreaterOrEqual", ["idx_r", "st_c"], ["ge"]),
        h.make_node("Less", ["idx_r", "en_c"], ["lt"]),
        h.make_node("And", ["ge", "lt"], ["Mb"]),
        h.make_node("Cast", ["Mb"], ["M"], to=F32),                    # [w,n]
        h.make_node("Unsqueeze", ["cons", "ax1"], ["cons_c"]),        # [n,1]
        h.make_node("Unsqueeze", ["isv", "ax1"], ["isv_c"]),
        h.make_node("MatMul", ["M", "cons_c"], ["csum_c"]),           # [w,1]
        h.make_node("MatMul", ["M", "isv_c"], ["nv_c"]),
        h.make_node("Squeeze", ["csum_c", "ax1"], ["csum"]),
        h.make_node("Squeeze", ["nv_c", "ax1"], ["nv"]),
        h.make_node("Sub", ["durw", "csum"], ["left"]),
        h.make_node("Max", ["nv", "one"], ["nv1"]),
        h.make_node("Div", ["left", "nv1"], ["vw0"]),
        h.make_node("Max", ["vw0", "one"], ["vw"]),
        h.make_node("Unsqueeze", ["vw", "ax0"], ["vw_r"]),            # [1,w]
        h.make_node("MatMul", ["vw_r", "M"], ["vd_r"]),               # [1,n]
        h.make_node("Squeeze", ["vd_r", "ax0"], ["vd"]),
        h.make_node("Mul", ["isv", "vd"], ["vpart"]),
        h.make_node("Add", ["vpart", "cons"], ["d0"]),
        h.make_node("Max", ["d0", "one"], ["d1"]),
        # unused inputs still have to be read
        h.make_node("ReduceSum", ["ph_midi"], ["pm"], keepdims=0),
        h.make_node("Cast", ["x_masks"], ["xm"], to=F32),
        h.make_node("ReduceSum", ["xm"], ["xs"], keepdims=0),
        h.make_node("Cast", ["pm"], ["pmf"], to=F32),
        h.make_node("Add", ["pmf", "xs"], ["u1"]),
        h.make_node("Mul", ["u1", "zerof"], ["u2"]),
        h.make_node("Add", ["d1", "u2"], ["d2"]),
        h.make_node("Unsqueeze", ["d2", "ax0"], ["ph_dur"]),
    ]
    dur = h.make_graph(
        nodes, "nlsf_duration",
        [h.make_tensor_value_info("encoder_out", F32, [1, "n", 1]),
         h.make_tensor_value_info("x_masks", TensorProto.BOOL, [1, "n"]),
         h.make_tensor_value_info("ph_midi", I64, [1, "n"]),
         h.make_tensor_value_info("word_div", I64, [1, "w"]),
         h.make_tensor_value_info("word_dur", I64, [1, "w"])],
        [h.make_tensor_value_info("ph_dur", F32, [1, "n"])],
        [c("ISV", isv), c("CD", cd), c("one", np.array(1, np.float32)),
         c("zerof", np.array(0, np.float32)), c("zero64", np.array(0, np.int64)),
         c("one64", np.array(1, np.int64)), c("ax0", np.array([0], np.int64)),
         c("ax1", np.array([1], np.int64)), c("ax02", np.array([0, 2], np.int64))])
    out = []
    for g in (lin, dur):
        m = h.make_model(g, opset_imports=[h.make_operatorsetid("", 17)],
                         producer_name="nlsf")
        m.ir_version = 8
        onnx.checker.check_model(m)
        out.append(m.SerializeToString())
    return out


# --------------------------------------------------------------------------
# writing

def _yaml_str(s):
    return json.dumps(s, ensure_ascii=False)      # JSON strings are YAML


def _write_dict(path, symbols, entries=(), replacements=()):
    if os.path.exists(path):
        return  # keep a user-provided (or previously generated) dictionary
    with open(path, "w", encoding="utf-8") as f:
        f.write("symbols:\n")
        for s, kind in symbols:
            f.write(f"  - {{symbol: {_yaml_str(s)}, type: {kind}}}\n")
        if replacements:
            f.write("replacements:\n")
            for a, b in replacements:
                f.write(f"  - {{from: {_yaml_str(a)}, to: {_yaml_str(b)}}}\n")
        f.write("entries:\n" if entries else "entries: []\n")
        for g, ph in entries:
            f.write(f"  - {{grapheme: {_yaml_str(g)}, phonemes: "
                    f"[{', '.join(_yaml_str(p) for p in ph)}]}}\n")


def _symbols(toks):
    out = [("SP", "vowel"), ("AP", "vowel")]
    for t in toks:
        if t in ("SP", "AP"):
            continue
        v, _ = _token_info(t)
        out.append((t, "vowel" if v else "stop"))
    return out


def write(dest):
    """Write the dsdur folder into a bank folder."""
    d = os.path.join(dest, "dsdur")
    os.makedirs(d, exist_ok=True)
    toks = tokens()
    with open(os.path.join(d, "phonemes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(toks))
    with open(os.path.join(d, "languages.json"), "w", encoding="utf-8") as f:
        json.dump(LANG_IDS, f)
    lin, dur = _models(toks)
    open(os.path.join(d, "linguistic.onnx"), "wb").write(lin)
    open(os.path.join(d, "dur.onnx"), "wb").write(dur)
    with open(os.path.join(d, "dsconfig.yaml"), "w", encoding="utf-8") as f:
        f.write("# nlsf: rule-based stand-ins for DiffSinger's phonemizer models\n"
                "phonemes: phonemes.txt\nlanguages: languages.json\n"
                "use_lang_id: true\nlinguistic: linguistic.onnx\ndur: dur.onnx\n"
                f"dur_type: rel\npredict_dur: true\nsample_rate: {SAMPLE_RATE}\n"
                f"hop_size: {HOP}\n")
    # G2P languages: OpenUtau's own G2P; the dictionary only has to exist
    for name in ("en", "de", "fr-millefeuille", "it", "es", "pt", "ru", "uk",
                 "fi", "fil", "ko"):
        lang = name.split("-")[0]
        syms = [(t, k) for t, k in _symbols(toks) if t.startswith(lang + "/")]
        entries = hangul_entries().items() if lang == "ko" else ()
        _write_dict(os.path.join(d, f"dsdict-{name}.yaml"), syms, entries)
    mz = [(s, f"de/mz_{s}") for s in DE_MARZIPAN]
    _write_dict(os.path.join(d, "dsdict-de-marzipan.yaml"),
                [(t, k) for t, k in _symbols(toks) if t.startswith("de/mz_")],
                replacements=mz)
    ja = sorted(romaji_entries().items())
    _write_dict(os.path.join(d, "dsdict-ja.yaml"),
                [(t, k) for t, k in _symbols(toks) if t.startswith("ja/")], ja)
    _write_dict(os.path.join(d, "dsdict.yaml"), _symbols(toks), ja)  # DIFFS
    _write_dict(os.path.join(d, "dsdict-zh.yaml"),
                [(t, k) for t, k in _symbols(toks) if t.startswith("zh/")],
                sorted(pinyin_entries().items()))
    _write_dict(os.path.join(d, "dsdict-zh-yue.yaml"),
                [(t, k) for t, k in _symbols(toks) if t.startswith("yue/")],
                sorted(jyutping_entries().items()))
    return d
