"""IPA <-> X-SAMPA for this synthesizer's phone set.

to_ipa("k_j") -> "kʲ", to_ipa('a_"') -> "ä"; from_ipa("tɕʰiɛ") -> ['t', 's\\_h', 'i', 'E'] ...
from_ipa reads espeak-ng output: stress, syllable dots, tones and ties are
dropped; length, aspiration, palatalisation, nasalisation etc. become
X-SAMPA diacritics when the phone set knows them, else are dropped.
"""
from functools import lru_cache

# X-SAMPA diacritic -> IPA combining mark / modifier
DIAC = {"_h": "ʰ", "_j": "ʲ", "_w": "ʷ", "~": "̃", "_0": "̥", ":": "ː", "`": "˞",
        "=": "̩", '_"': "̈", "_o": "̞", "_r": "̝", "_+": "̟",
        "_-": "̠", "_t": "̤", "_k": "̰", "_O": "̹", "_c": "̜",
        "_A": "̘", "_q": "̙", "_x": "̽", "_G": "ˠ", "_?\\": "ˤ"}
IPA_DIAC = {v: k for k, v in DIAC.items()}
IPA_DIAC.update({"͡": None, "͜": None, "ˑ": None})   # ties, half-long: dropped
SKIP = set("ˈˌ.‿ -'|‖˥˦˧˨˩0123456789") | {"‍"}
EXTRA = {"ɡ": "g", "ɚ": "@`", "ɝ": "3`", "ʧ": "tS", "ʤ": "dZ", "ɹ̩": "r\\=", "ʦ": "ts", "ɬ": "K",
         "ᵻ": "1", "ɐ": "6", "ɘ": "@\\", "r": "r"}


@lru_cache(maxsize=1)
def _tables():
    from .phonemes import PHONES
    from .vowels import TABLE
    x2i, i2x = {}, {}
    for s, p in PHONES.items():
        if p.ipa:
            x2i[s] = p.ipa
            if len(p.ipa) == 1 or p.ipa not in i2x:
                i2x.setdefault(p.ipa, s)
    for s, row in TABLE.items():
        x2i[s] = row[0]
        i2x.setdefault(row[0], s)
    for k, v in EXTRA.items():
        i2x.setdefault(k, v)
    return x2i, i2x


def to_ipa(sym):
    """IPA for one X-SAMPA phone symbol (base + diacritics); the symbol itself
    when unknown."""
    x2i, _ = _tables()
    if sym in x2i:
        return x2i[sym]
    for k in range(len(sym), 0, -1):                 # longest known base
        base = sym[:k]
        if base in x2i:
            rest, out = sym[k:], x2i[base]
            while rest:
                for d in sorted(DIAC, key=len, reverse=True):
                    if rest.startswith(d):
                        out += DIAC[d]
                        rest = rest[len(d):]
                        break
                else:
                    return sym
            return out
    return sym


def _valid(sym):
    from .phonemes import phone
    try:
        phone(sym)
        return True
    except ValueError:
        return False


def from_ipa(ipa):
    """X-SAMPA phone symbols for an IPA string (unknown marks skipped)."""
    _, i2x = _tables()
    keys = sorted(i2x, key=len, reverse=True)
    out, i = [], 0
    while i < len(ipa):
        ch = ipa[i]
        if ch in SKIP:
            i += 1
            continue
        if ch in IPA_DIAC:                           # a modifier on the previous phone
            d = IPA_DIAC[ch]
            if d and out and _valid(out[-1] + d):
                out[-1] += d
            i += 1
            continue
        for k in keys:
            if ipa.startswith(k, i):
                for s in i2x[k].split():
                    out.append(s)
                i += len(k)
                break
        else:
            i += 1                                   # not in the phone set
    return [s for s in out if _valid(s)]


def label(sym, mode="ipa"):
    """Display text for a phone: "ipa" (kʲ) or "xsampa" (k_j); "both" gives "kʲ k_j"."""
    if mode == "xsampa":
        return sym
    ipa = to_ipa(sym)
    if mode == "ipa" or ipa == sym:
        return ipa
    return f"{ipa} {sym}"
