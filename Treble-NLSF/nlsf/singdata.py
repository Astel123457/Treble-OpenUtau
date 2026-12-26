"""Vowels from unlabelled singing recordings, for voiceprinting.

A singer's own songs cover their real range continuously (UTAU banks give a
few pitch folders of careful syllables). Without labels, the sustained
vowels are found and named automatically:

1. pitch is tracked every 10 ms; voiced runs are split where the pitch jumps
   (note changes) and stretches of at least MIN_STRETCH s are kept;
2. the phoneme recognizer (recognize.py, local model) runs over each phrase
   with per-frame output, restricted to the language's vowel tokens; a
   stretch is labelled only if exactly one vowel token falls in it, with at
   least MIN_PROB confidence;
3. diphthongs keep their held first part (English singers sustain the
   first element: "ay" -> a).

The result is an index (nlsf/data/singing/<name>.json) of (file, start, end,
pitch, vowel, confidence); the audio stays where it is. Breath noise isn't
fitted from it (recordings may be denoised). Spot-check the labels by ear
(write_check) before fitting.

    python -m nlsf.singdata index NAME FILE... [--lang en]
    python -m nlsf.singdata check NAME          # out/singing_check_NAME.wav
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

DATA = os.path.join(os.path.dirname(__file__), "data", "singing")
HOP = 0.01                 # s, pitch frames
MIN_STRETCH = 0.15         # s
JUMP_CENTS = 80.0          # a jump this big between frames is a new note
MIN_PROB = 0.5             # (spike decoding; unused by the posterior vote)
MIN_SHARE = 0.6            # a stretch's winning vowel holds this share of its vowel probability
MIN_MASS = 0.15            # and vowels must hold this share of all its probability
EDGE = 0.03                # s trimmed from each end of a stretch
DIPHTHONG_SHARE = 0.55     # share of a diphthong stretch kept (the held start)

# English vowel tokens (espeak IPA) -> X-SAMPA, and diphthongs (held start)
EN_VOWELS = {
    "i": "i", "iː": "i", "ɪ": "I", "ɪː": "I", "ᵻ": "I", "ɛ": "E", "ɛː": "E", "æ": "{", "æː": "{",
    "ɑ": "A", "ɑː": "A", "ɒ": "A", "ɔ": "O", "ɔː": "O", "ʊ": "U", "u": "u", "uː": "u",
    "ʌ": "V", "ə": "@", "ɐ": "@", "ɜ": "3`", "ɜː": "3`", "ɚ": "3`",
    "ɑːɹ": "A", "ɔːɹ": "O", "oːɹ": "o", "ɪɹ": "I", "ɛɹ": "E", "ʊɹ": "U",
}   # plain a / e / o are not English vowels: they come only from diphthongs below
EN_DIPHTHONGS = {"eɪ": "e", "oʊ": "o", "əʊ": "o", "aɪ": "a", "aʊ": "a", "ɔɪ": "O", "ɪə": "I",
                 "eə": "E", "ʊə": "U", "aɪə": "a", "aɪɚ": "a"}
LANGS = {"en": (EN_VOWELS, EN_DIPHTHONGS)}
VOWELISH = set("aɑæɐeɛəiɪoɔuʊɯɨyøœʌɜɚɝɒᵻ")


# ---------------------------------------------------------------------------
# pitch stretches
# ---------------------------------------------------------------------------

OCTAVE_WIN = 0.15          # s: local reference for octave correction (each side)
OUTLIER_ST = 3.0           # semitones from the local median: not trusted (unvoiced)


def _local_median(c, i, half):
    seg = c[max(0, i - half):i + half + 1]
    seg = seg[np.isfinite(seg)]
    return float(np.median(seg)) if len(seg) >= 3 else np.nan


def pitch_track(x, fs):
    """(times, f0 Hz or NaN) every HOP s. Single-frame estimates make octave
    and outlier errors (a phrase copy jumped 140 -> 715 Hz in 10 ms, and the
    folds broke into noise); estimates are folded by octaves toward their
    local median, still-distant ones dropped, then median-smoothed."""
    from . import estimate_f0
    hop, win = int(HOP * fs), int(0.04 * fs)
    t = np.arange(win // 2, len(x) - win // 2, hop)
    f0 = np.array([estimate_f0(x[i - win // 2:i + win // 2], fs, fmin=70, fmax=1100) for i in t])
    c = 1200 * np.log2(np.where(np.isfinite(f0), f0, np.nan))
    half = max(2, int(OCTAVE_WIN / HOP))
    for _ in range(2):                       # fold octave errors toward the local median
        ref = np.array([_local_median(c, i, half) for i in range(len(c))])
        d = c - ref
        k = np.round(d / 1200)
        fix = np.isfinite(d) & (k != 0) & (np.abs(d - 1200 * k) < 150)
        c[fix] -= 1200 * k[fix]
    ref = np.array([_local_median(c, i, half) for i in range(len(c))])
    c[np.abs(c - ref) > 100 * OUTLIER_ST] = np.nan
    out = c.copy()                           # 5-frame median (voiced frames only)
    for i in range(len(c)):
        if np.isfinite(c[i]):
            seg = c[max(0, i - 2):i + 3]
            out[i] = np.median(seg[np.isfinite(seg)])
    return t / fs, 2 ** (out / 1200)


def stretches(tt, f0):
    """[(t0, t1, median f0)] of steady voiced runs."""
    out, start = [], None
    cents = 1200 * np.log2(np.where(np.isfinite(f0), f0, 1.0))
    for i in range(len(f0) + 1):
        ok = i < len(f0) and np.isfinite(f0[i])
        cont = ok and start is not None and abs(cents[i] - cents[i - 1]) < JUMP_CENTS
        if start is not None and not cont:
            if tt[i - 1] - tt[start] >= MIN_STRETCH:
                out.append((float(tt[start]), float(tt[i - 1]), float(np.median(f0[start:i]))))
            start = None
        if ok and start is None:
            start = i
    return out


# ---------------------------------------------------------------------------
# recognizer with frame timing
# ---------------------------------------------------------------------------

def _allowed(lang):
    """Token ids the language's vowels and every non-vowel token."""
    from .recognize import recognizer
    _, mdl, tok = recognizer()
    vow, dip = LANGS[lang]
    keep = []
    for i, t in tok.items():
        if not t or t.startswith("<") or t == "|":
            keep.append(i)
        elif t[0] in VOWELISH:
            if t in vow or t in dip:
                keep.append(i)
        else:
            keep.append(i)
    return np.array(sorted(keep))


def recognize_frames(x, fs, allowed=None):
    """[(token, start s, end s, confidence)] runs of the per-frame argmax
    (20 ms frames), blanks dropped. `allowed`: token ids to decode over."""
    import torch
    from scipy.signal import resample_poly
    from .recognize import recognizer
    ext, mdl, tok = recognizer()
    g = np.gcd(int(fs), 16000)
    a = resample_poly(np.asarray(x, float), 16000 // g, int(fs) // g).astype(np.float32)
    a = a / (np.abs(a).max() + 1e-9) * 0.5
    with torch.inference_mode():
        logits = mdl(**ext(a, sampling_rate=16000, return_tensors="pt")).logits[0]
    if allowed is not None:
        mask = torch.full_like(logits, float("-inf"))
        mask[:, allowed] = 0.0
        logits = logits + mask
    p = torch.softmax(logits, -1).numpy()
    best = p.argmax(-1)
    dt = len(a) / 16000 / max(len(best), 1)
    out, i = [], 0
    while i < len(best):
        j = i
        while j + 1 < len(best) and best[j + 1] == best[i]:
            j += 1
        b = int(best[i])
        t = tok[b]
        if b != mdl.config.pad_token_id and not t.startswith("<") and t != "|":
            out.append((t, i * dt, (j + 1) * dt, float(p[i:j + 1, b].max())))
        i = j + 1
    return out


def posteriors(x, fs, allowed=None):
    """(frame times s, P[frame, token]) of the recognizer, 20 ms frames."""
    import torch
    from scipy.signal import resample_poly
    from .recognize import recognizer
    ext, mdl, tok = recognizer()
    g = np.gcd(int(fs), 16000)
    a = resample_poly(np.asarray(x, float), 16000 // g, int(fs) // g).astype(np.float32)
    a = a / (np.abs(a).max() + 1e-9) * 0.5
    with torch.inference_mode():
        logits = mdl(**ext(a, sampling_rate=16000, return_tensors="pt")).logits[0]
    if allowed is not None:
        mask = torch.full_like(logits, float("-inf"))
        mask[:, allowed] = 0.0
        logits = logits + mask
    P = torch.softmax(logits, -1).numpy()
    dt = len(a) / 16000 / max(len(P), 1)
    return (np.arange(len(P)) + 0.5) * dt, P


def vowel_classes(lang):
    """{x-sampa: [token ids]} and {token id: is diphthong}."""
    from .recognize import recognizer
    _, _, tok = recognizer()
    vow, dip = LANGS[lang]
    cls, isdip = {}, {}
    for i, t in tok.items():
        v = vow.get(t) or dip.get(t)
        if v:
            cls.setdefault(v, []).append(i)
            isdip[i] = t in dip
    return cls, isdip


def phrases(x, fs, max_len=20.0):
    """[(start, end)] s: stretches between silences, at most max_len long."""
    hop = int(0.05 * fs)
    n = len(x) // hop
    rms = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, 1)) + 1e-12)
    loud = rms > np.percentile(rms, 25) + 6
    out, s = [], None
    for i in range(n + 1):
        on = i < n and loud[i]
        if on and s is None:
            s = i
        if s is not None and (not on or (i - s) * 0.05 >= max_len):
            out.append((max(0.0, s * 0.05 - 0.1), min(len(x) / fs, i * 0.05 + 0.1)))
            s = None
    return out


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------

def index(name, files, lang="en", log=print):
    vow, dip = LANGS[lang]
    allowed = _allowed(lang)
    cls, isdip = vowel_classes(lang)
    from .recognize import recognizer
    tokname = recognizer()[2]
    blank = recognizer()[1].config.pad_token_id
    entries, stats = [], dict(stretches=0, labelled=0, ambiguous=0, unsure=0, none=0)
    for path in files:
        x, fs = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        tt, f0 = pitch_track(x, fs)
        st = stretches(tt, f0)
        times, Ps = [], []
        for a, b in phrases(x, fs):
            tm, P = posteriors(x[int(a * fs):int(b * fs)], fs, allowed)
            times.append(tm + a)
            Ps.append(P)
        times = np.concatenate(times)
        P = np.concatenate(Ps)
        stats["stretches"] += len(st)
        for t0, t1, f in st:
            m = (times >= t0) & (times <= t1)
            if m.sum() < 3:
                stats["none"] += 1
                continue
            sub_p = P[m]
            mass = {v: float(sub_p[:, ids].sum()) for v, ids in cls.items()}
            tot_v = sum(mass.values())
            # CTC frames are mostly "blank": vowels are judged against the
            # other (non-blank) tokens, and need about a frame's worth of mass
            nonblank = float(sub_p.sum() - sub_p[:, blank].sum())
            if tot_v < max(MIN_MASS * nonblank, 0.5):
                stats["none"] += 1
                continue
            v = max(mass, key=mass.get)
            conf = mass[v] / tot_v
            if conf < MIN_SHARE:
                stats["ambiguous"] += 1
                continue
            ids = cls[v]
            dmass = sum(float(sub_p[:, i].sum()) for i in ids if isdip.get(i))
            is_dip = dmass > 0.5 * mass[v]
            best_tok = tokname[max(ids, key=lambda i: float(sub_p[:, i].sum()))]
            inside = [(best_tok, conf)]
            a, b = t0 + EDGE, t1 - EDGE
            if is_dip:
                b = a + DIPHTHONG_SHARE * (b - a)
            if b - a < MIN_STRETCH - 2 * EDGE:
                continue
            entries.append(dict(file=os.path.abspath(path), start=round(a, 3), end=round(b, 3),
                                f0=round(f, 1), vowel=v, token=inside[0][0], conf=round(conf, 3)))
            stats["labelled"] += 1
        log(f"  {os.path.basename(path)}: {len(st)} steady stretches, {len(entries)} labelled so far")
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(lang=lang, files=[os.path.abspath(f) for f in files], entries=entries, stats=stats),
                  fh, ensure_ascii=False, indent=1)
    log(f"{stats}\nwrote {path}")
    return entries


def _label_stretches(path):
    """Index entries for one labelled recording (NAME.lab beside it)."""
    from . import labels as L
    from .phonemes import phone
    rows = L.read_lab(os.path.splitext(path)[0] + ".lab")
    clean, masked = L.to_clean(rows)
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    tt, f0 = pitch_track(x, fs)
    st = stretches(tt, f0)
    out = []
    for s, a, b in clean:
        if s in ("_", "?") or s.endswith("_0") or any(a < mb and b > ma for ma, mb in masked):
            continue
        try:
            if phone(s).kind != "vowel":
                continue
        except ValueError:
            continue
        best = None                              # the longest steady piece inside the vowel
        for t0, t1, _ in st:
            lo, hi = max(a, t0) + EDGE, min(b, t1) - EDGE
            if hi - lo >= MIN_STRETCH - 2 * EDGE and (best is None or hi - lo > best[1] - best[0]):
                best = (lo, hi)
        if best is None:
            continue
        k = (tt >= best[0]) & (tt <= best[1]) & np.isfinite(f0)
        if k.sum() < 3:
            continue
        out.append(dict(file=os.path.abspath(path), start=round(best[0], 3), end=round(best[1], 3),
                        f0=round(float(np.median(f0[k])), 1), vowel=s, token=s, conf=1.0))
    return out


def index_labels(name, files, lang="ja", log=print):
    """Like index, but from hand labels (NAME.lab beside each recording):
    every labelled, unmasked, voiced vowel, cut to its steady-pitch part."""
    from .parallel import pool
    with pool() as p:
        per = p.map(_label_stretches, files)
    entries = []
    for f, es in zip(files, per):
        entries += es
        log(f"  {os.path.basename(f)}: {len(es)} vowels")
    from collections import Counter
    stats = dict(Counter(e["vowel"] for e in entries))
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(lang=lang, files=[os.path.abspath(f) for f in files], entries=entries,
                       stats=stats, source="labels"), fh, ensure_ascii=False, indent=1)
    log(f"{stats}\nwrote {path}")
    return entries


def load(name):
    with open(os.path.join(DATA, name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


HOLDOUT_EVERY = 4          # every 4th labelled stretch is kept out of fitting
PITCH_BINS = 3             # singing becomes this many pitch layers (equal counts)


def entries(name, part="fit", f0_range=None):
    """Labelled stretches: part "fit" (default), "holdout" or "all"."""
    es = load(name)["entries"]
    if part == "fit":
        es = [e for i, e in enumerate(es) if i % HOLDOUT_EVERY != HOLDOUT_EVERY - 1]
    elif part == "holdout":
        es = [e for i, e in enumerate(es) if i % HOLDOUT_EVERY == HOLDOUT_EVERY - 1]
    if f0_range:
        es = [e for e in es if f0_range[0] <= e["f0"] < f0_range[1]]
    return es


def pitch_bins(name, part="fit"):
    """[(lo, hi)] Hz edges splitting the stretches into PITCH_BINS equal-count bins."""
    f = np.sort([e["f0"] for e in entries(name, part)])
    q = np.quantile(f, np.linspace(0, 1, PITCH_BINS + 1))
    q[0], q[-1] = 0.0, 1e9
    return list(zip(q[:-1], q[1:]))


def parse_source(spec):
    """'singing:NAME[:part][@lo-hi]' -> (name, part, f0 range or None)."""
    body = spec.split(":", 1)[1]
    rng = None
    if "@" in body:
        body, r = body.split("@")
        lo, hi = r.split("-")
        rng = (float(lo), float(hi))
    name, _, part = body.partition(":")
    return name, part or "fit", rng


def collect(name, per_vowel=40, vowels=None, part="fit", f0_range=None):
    """{vowel: [(signal, fs, source)]} like voiceprint.collect, spread over pitch."""
    by = {}
    for e in entries(name, part, f0_range):
        if vowels is None or e["vowel"] in vowels:
            by.setdefault(e["vowel"], []).append(e)
    out = {}
    for v, lst in by.items():
        lst = sorted(lst, key=lambda e: e["f0"])
        pick = np.linspace(0, len(lst) - 1, min(per_vowel, len(lst))).round().astype(int)
        rows = []
        for i in sorted(set(pick)):
            e = lst[i]
            info = sf.info(e["file"])
            x, fs = sf.read(e["file"], start=int(e["start"] * info.samplerate),
                            stop=int(e["end"] * info.samplerate), dtype="float64", always_2d=True)
            rows.append((x.mean(1), fs, f"{os.path.basename(e['file'])} {e['start']:.2f}s [{e['token']}]"))
        out[v] = rows
    return out


def write_check(name, per_vowel=4, out_dir="out"):
    """A wav with a few labelled snippets per vowel (announced by a beep
    count = vowel order) and a text list, to check the labels by ear."""
    d = load(name)
    by = {}
    for e in d["entries"]:
        by.setdefault(e["vowel"], []).append(e)
    rng = np.random.default_rng(0)
    fs = 44100
    parts, lines, t = [], [], 0.0
    for k, v in enumerate(sorted(by)):
        lst = by[v]
        pick = rng.choice(len(lst), min(per_vowel, len(lst)), replace=False)
        for i in pick:
            e = lst[i]
            info = sf.info(e["file"])
            x, sr = sf.read(e["file"], start=int(max(0, e["start"] - 0.25) * info.samplerate),
                            stop=int((e["end"] + 0.25) * info.samplerate), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != fs:
                from scipy.signal import resample_poly
                x = resample_poly(x, fs, sr).astype(np.float32)
            x = x / (np.abs(x).max() + 1e-9) * 0.5
            lines.append(f"{t:7.2f}s  /{v}/  ({e['token']}, conf {e['conf']:.2f}, {e['f0']:.0f} Hz)  "
                         f"{os.path.basename(e['file'])} at {e['start']:.2f}s")
            parts += [x, np.zeros(int(0.4 * fs), np.float32)]
            t += len(x) / fs + 0.4
        lines.append("")
    os.makedirs(out_dir, exist_ok=True)
    wav = os.path.join(out_dir, f"singing_check_{name}.wav")
    sf.write(wav, np.concatenate(parts), fs)
    with open(os.path.join(out_dir, f"singing_check_{name}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {wav} and .txt ({sum(len(v) for v in by.values())} labelled stretches, "
          + ", ".join(f"{v} {len(by[v])}" for v in sorted(by)) + ")")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "index":
        args = [a for a in sys.argv[3:] if not a.startswith("--")]
        lang = sys.argv[sys.argv.index("--lang") + 1] if "--lang" in sys.argv else "en"
        args = [a for a in args if a != lang]
        index(sys.argv[2], args, lang)
    elif cmd == "index-labels":            # NAME WAV... (NAME.lab beside each)
        args = [a for a in sys.argv[3:] if not a.startswith("--")]
        lang = sys.argv[sys.argv.index("--lang") + 1] if "--lang" in sys.argv else "ja"
        args = [a for a in args if a != lang]
        index_labels(sys.argv[2], args, lang)
    elif cmd == "check":
        write_check(sys.argv[2])
