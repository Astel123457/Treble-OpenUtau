"""Copy synthesis of a singer's own phrases: transcribe a recorded phrase into
a timed phone score with the singer's exact pitch curve and loudness
contour, sing it through a voice profile, and put the two side by side.

Melody, timing, vibrato and dynamics are then the singer's own by
construction, so whatever still differs is the voice model itself (vowel
resonances, voice quality, consonants and transitions), not the score or
the editor's pitch curve. It is also the first half of fitting over whole
songs: the per-frame comparison of a phrase against its copy.

    python -m nlsf.phrasecopy PROFILE FILE [FILE ...] [--n 6]
        -> out/copy_PROFILE.wav (recording, then synthesis, per phrase) + .txt
"""
import os
import sys

import numpy as np
import soundfile as sf

from . import singdata

# English consonant tokens (espeak IPA) -> nlsf phones
EN_CONS = {"p": "p", "pʰ": "p", "b": "b", "t": "t", "tʰ": "t", "d": "d", "k": "k", "kʰ": "k",
           "ɡ": "g", "g": "g", "f": "f", "v": "v", "θ": "T", "ð": "D", "s": "s", "z": "z",
           "ʃ": "S", "ʒ": "Z", "h": "h", "m": "m", "n": "n", "ŋ": "N", "l": "l", "ɫ": "l",
           "ɹ": "r\\", "r": "r\\", "j": "j", "w": "w", "ɾ": "4", "ʔ": "?", "x": "x", "ç": "C"}
EN_AFFRICATES = {"tʃ": ["t", "S"], "ʧ": ["t", "S"], "dʒ": ["d", "Z"], "ʤ": ["d", "Z"]}
EN_DIPH = {"eɪ": ["e", "I"], "oʊ": ["o", "U"], "əʊ": ["o", "U"], "aɪ": ["a", "I"],
           "aʊ": ["a", "U"], "ɔɪ": ["O", "I"], "ɪə": ["I", "@"], "eə": ["E", "@"],
           "ʊə": ["U", "@"], "aɪə": ["a", "I"], "aɪɚ": ["a", "I"]}
# r-coloured vowels keep their r (EN_VOWELS maps them to the bare vowel, for
# vowel fitting; a copy has to sing the r)
EN_RHOTIC = {"ɪɹ": ["I", "r\\"], "ɛɹ": ["E", "r\\"], "ɑːɹ": ["A", "r\\"], "ɔːɹ": ["O", "r\\"],
             "oːɹ": ["o", "r\\"], "ʊɹ": ["U", "r\\"]}
VOICELESS = {"p", "t", "k", "f", "T", "s", "S", "h", "x", "C", "?"}
BREATH_DB = 10.0         # a dip this far under the phrase's singing level ...
BREATH_MIN = 0.15        # s ... lasting this long is a breath (a rest), whatever the
                         # pitch tracker says (breath noise reads as "voiced")
VOICED_OBSTRUENT_CONF = 0.7   # a voiced obstruent inside a held note needs this confidence
DYN_RANGE = (0.85, 1.2)       # breath-pressure multiplier range from the recorded loudness:
                              # deeper dips put the folds near threshold and they go
                              # irregular (0.6 doubled a phrase's aperiodic share);
                              # the rest of the contour is copied as output gain
ENV_SMOOTH = 0.05             # s, level envelope for the gain match
ENV_MAX_DB = 12.0
CONS_MAX = 0.08          # s: a consonant takes at most this; the vowels get the rest
REST_GAP = 0.25          # s: an unvoiced quiet gap this long between tokens is a rest
DIPH_SPLIT = 0.6         # share of a diphthong on its first vowel ...
GLIDE_MAX = 0.15         # s ... and its second (or an r-coloured vowel's r) at most this
ONSET_LAG = 0.03         # s: aligner spikes come this late after a phone's onset
SNAP_BEFORE, SNAP_AFTER = 0.15, 0.06   # s: a vowel onset moves to a note change this near


def phones_of(tok):
    """nlsf phone(s) for a recognizer token, or None."""
    if tok in EN_RHOTIC:
        return EN_RHOTIC[tok]
    if tok in EN_DIPH:
        return EN_DIPH[tok]
    if tok in EN_AFFRICATES:
        return EN_AFFRICATES[tok]
    v = singdata.EN_VOWELS.get(tok)
    if v:
        return [v]
    c = EN_CONS.get(tok)
    return [c] if c else None


def lyric_tokens(text, voice="en-us"):
    """Recognizer tokens for lyrics: espeak-ng's IPA, split greedily into the
    longest recognizer tokens that are English phones (stress marks dropped)."""
    import subprocess
    import unicodedata
    from .recognize import recognizer
    _, _, tok = recognizer()
    vocab = {t: i for i, t in tok.items() if phones_of(t)}
    longest = max(len(t) for t in vocab)
    ipa = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", voice, text], capture_output=True,
                         text=True, check=True).stdout
    out = []
    for word in ipa.replace("\n", " ").split():
        w = "".join(ch for ch in word if ch not in "ˈˌ‍_-")
        i = 0
        while i < len(w):
            for n in range(min(longest, len(w) - i), 0, -1):
                if w[i:i + n] in vocab:
                    out.append((w[i:i + n], vocab[w[i:i + n]]))
                    i += n
                    break
            else:
                if not unicodedata.combining(w[i]):
                    print(f"  lyrics: no phone for {w[i]!r} in {word!r}, skipped")
                i += 1
    return out


def align(x, fs, text):
    """CTC forced alignment of the lyrics: [(token, start s, end s, posterior)]
    over the frames Viterbi gives each token (the recognizer only has to find
    when each known phone is, not guess which it is)."""
    from .recognize import recognizer
    _, mdl, _ = recognizer()
    toks = lyric_tokens(text)
    tf, P = singdata.posteriors(x, fs)
    L = np.log(P + 1e-12)
    blank = mdl.config.pad_token_id
    ext = [blank]
    for _, i in toks:
        ext += [i, blank]
    S, T = len(ext), len(L)
    ext = np.array(ext)
    # a skip over a blank is allowed between two different tokens
    skip = np.zeros(S, bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    D = np.full((T, S), -np.inf)
    B = np.zeros((T, S), np.int8)
    D[0, :2] = L[0, ext[:2]]
    for t in range(1, T):
        prev = D[t - 1]
        c0 = prev
        c1 = np.concatenate([[-np.inf], prev[:-1]])
        c2 = np.where(skip, np.concatenate([[-np.inf, -np.inf], prev[:-2]]), -np.inf)
        stack = np.stack([c0, c1, c2])
        B[t] = np.argmax(stack, 0)
        D[t] = stack[B[t], np.arange(S)] + L[t, ext]
    s = S - 1 if D[-1, S - 1] >= D[-1, S - 2] else S - 2
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= B[t, s]
    dt = tf[1] - tf[0] if len(tf) > 1 else 0.02
    out = []
    for k, (t, i) in enumerate(toks):
        fr = np.where(path == 2 * k + 1)[0]
        if len(fr):
            out.append((t, fr[0] * dt, (fr[-1] + 1) * dt, float(P[fr, i].mean())))
    return out


def breaths(x, fs):
    """[(start, end)] s of breaths: level BREATH_DB under the phrase's singing
    for BREATH_MIN or longer, away from the phrase's ends."""
    hop = int(0.02 * fs)
    n = len(x) // hop
    lv = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, 1)) + 1e-12)
    lv = np.convolve(lv, np.ones(3) / 3, "same")
    sung = np.median(lv[lv > np.percentile(lv, 40)])
    low = lv < sung - BREATH_DB
    out, i = [], 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if (j - i) * 0.02 >= BREATH_MIN and i > 0 and j < n:
                out.append((i * 0.02, j * 0.02))
            i = j
        else:
            i += 1
    return out


def prosody(x, fs):
    """(frame times, f0 per frame, breath-pressure factor per frame, pitch
    track times, voiced per pitch frame): the singer's pitch curve and loudness."""
    from .stream import FRAME_RATE
    dur = len(x) / fs
    nf = int(np.ceil(dur * FRAME_RATE))
    tf = np.arange(nf) / FRAME_RATE
    tt, f0 = singdata.pitch_track(x, fs)
    voiced = np.isfinite(f0)
    f0i = np.interp(tf, tt[voiced], np.log2(f0[voiced])) if voiced.any() else np.full(nf, np.log2(150))
    f0f = 2 ** f0i
    # loudness -> breath pressure (sound level grows ~1.5x faster than pressure, in dB)
    hop = int(0.01 * fs)
    env = np.array([np.sqrt(np.mean(x[i:i + 2 * hop] ** 2) + 1e-12) for i in range(0, len(x), hop)])
    te = np.arange(len(env)) * 0.01
    ref = np.median(env[env > np.percentile(env, 50)])
    dyn = np.clip((np.interp(tf, te, env) / ref) ** (1 / 1.5), *DYN_RANGE)
    dyn = np.convolve(dyn, np.ones(5) / 5, "same")
    return tf, f0f, dyn, tt, voiced


def from_labels(x, fs, rows, t0):
    """(clean, tf, f0, dyn, trash) for the phrase x that starts at t0 s of a
    labelled recording (labels.read_lab rows): phones and timing are the labels'."""
    from . import labels
    tf, f0f, dyn, _, _ = prosody(x, fs)
    clean, trash = labels.to_clean(rows, t0, t0 + len(x) / fs)
    if clean and clean[0][1] > 0:
        clean.insert(0, ["_", 0.0, clean[0][1]])
    return clean, tf, f0f, dyn, trash


def transcribe(x, fs, lyrics=None):
    """(clean [[sym, start, end]...], frame times, f0 per frame, dyn per frame).
    With `lyrics` the phones are the lyrics', aligned to the recording;
    without, whatever the recognizer hears."""
    from .phonemes import phone
    from .stream import FRAME_RATE
    if lyrics:
        toks = align(x, fs, lyrics)
    else:
        allowed = singdata._allowed("en")
        toks = [(t, s, e, c) for t, s, e, c in singdata.recognize_frames(x, fs, allowed) if phones_of(t)]
    rests = breaths(x, fs)
    dur = len(x) / fs
    # consonants the recognizer hears inside a held note are mostly errors: a
    # voiceless one can't occur in steady voicing (it opened the glottis and
    # hissed mid-vowel), a voiced obstruent needs high confidence
    tt0, f00 = singdata.pitch_track(x, fs)
    held = singdata.stretches(tt0, f00)

    def in_held(t):
        return any(a + 0.03 < t < b - 0.03 for a, b, _ in held)
    kept = []
    for t, s, e, c in toks:
        ph = phones_of(t)
        mid = 0.5 * (s + e)
        if not lyrics and phone(ph[0]).kind not in ("vowel",) and in_held(mid):
            if ph[0] in VOICELESS or ph[-1] in VOICELESS:
                continue
            if phone(ph[0]).kind in ("stop", "fricative") and c < VOICED_OBSTRUENT_CONF:
                continue
        kept.append((t, s, e, c))
    toks = kept
    tf, f0f, dyn, tt, voiced = prosody(x, fs)
    # phone centres and boundaries
    items = []
    for t, s, e, c in toks:
        items.append([phones_of(t), 0.5 * (s + e)])
    clean = []
    if not items:
        return [["_", 0.0, dur]], tf, f0f, dyn
    cs = [c for _, c in items]
    if lyrics:
        # the aligner's spikes mark onsets (a frame or two late): a phone runs
        # from its onset to the next one's; a vowel's onset snaps to a nearby
        # note change, where sung syllables start
        notes = [a for a, _, _ in held]
        on = [s - ONSET_LAG for _, s, _, _ in toks]
        for k in range(1, len(on)):
            if phone(items[k][0][0]).kind == "vowel":
                near = [n for n in notes if on[k] - SNAP_BEFORE <= n <= on[k] + SNAP_AFTER and n > on[k - 1] + 0.03]
                if near:
                    on[k] = min(near, key=lambda n: abs(n - on[k]))
        for k in range(len(items)):
            if phone(items[k][0][0]).kind != "vowel":
                items[k][1] = on[k] + CONS_MAX / 2
        cs = [c for _, c in items]
        last = tt[voiced][-1] + 0.05 if voiced.any() else dur
        bounds = [max(0.0, on[0] - 0.03)] + on[1:] + [min(dur, max(last, on[-1] + 0.1))]
    else:
        bounds = [max(0.0, cs[0] - 0.08)] + [0.5 * (a + b) for a, b in zip(cs[:-1], cs[1:])] + [min(dur, cs[-1] + 0.15)]
    segs = []
    for (ph, c), a, b in zip(items, bounds[:-1], bounds[1:]):
        if len(ph) == 1 and phone(ph[0]).kind != "vowel" and b - a > CONS_MAX:
            a2, b2 = max(a, c - CONS_MAX / 2), min(b, c + CONS_MAX / 2)
            segs.append([ph[0], a2, b2, a, b])
        elif len(ph) == 2 and phone(ph[0]).kind != "vowel":     # affricate: stop + fricative
            a2, b2 = max(a, c - CONS_MAX / 2), min(b, c + CONS_MAX / 2)
            m = a2 + 0.4 * (b2 - a2)
            segs += [[ph[0], a2, m, a, m], [ph[1], m, b2, m, b]]
        elif len(ph) == 2:
            m = max(a + DIPH_SPLIT * (b - a), b - GLIDE_MAX)    # a held note holds the first vowel
            segs += [[ph[0], a, m, a, m], [ph[1], m, b, m, b]]
        else:
            segs.append([ph[0], a, b, a, b])
    # give a consonant's trimmed time to its vowel neighbours; long quiet gaps become rests
    t = 0.0
    for i, (sym, a, b, a0, b0) in enumerate(segs):
        if a > t + 1e-6:
            gap_voiced = np.mean(voiced[(tt >= t) & (tt < a)]) if ((tt >= t) & (tt < a)).any() else 0.0
            prev_vowel = clean and phone(clean[-1][0]).kind == "vowel"
            if a - t >= REST_GAP and gap_voiced < 0.3:
                clean.append(["_", t, a])
            elif prev_vowel:
                clean[-1][2] = a
            else:
                a = t
        clean.append([sym, a, b])
        t = b
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if nxt and phone(sym).kind != "vowel" and nxt[1] > b and phone(nxt[0]).kind == "vowel":
            nxt[1] = b                       # the vowel starts right after the consonant
    # breaths are rests: carve them out of whatever the phones were stretched over
    for bs, be in rests:
        new, placed = [], False
        for s, a, b in clean:
            if b <= bs or a >= be:
                if a >= be and not placed:
                    new.append(["_", bs, be])
                    placed = True
                new.append([s, a, b])
                continue
            if a < bs:
                new.append([s, a, bs])
            elif s != "_":                       # a phone aligned into the breath: squeeze it in front
                new.append([s, bs, bs])
            if not placed:
                new.append(["_", bs, be])
                placed = True
            if b > be and (a >= bs or phone(s).kind == "vowel"):
                new.append([s, be, b])
        if not placed:
            new.append(["_", bs, be])
        clean = new
    for i in range(len(clean)):               # squeezed phones get a short slot before the rest
        if clean[i][1] == clean[i][2] and clean[i][0] != "_":
            w = min(0.05, max(0.0, clean[i][1] - (clean[i - 1][1] if i else 0.0)) / 2)
            if i:
                clean[i - 1][2] -= w
            clean[i][1] -= w
    clean = [c for c in clean if c[2] - c[1] > 1e-3]
    if clean[0][1] > 0:
        clean.insert(0, ["_", 0.0, clean[0][1]])
    if clean[-1][2] < dur:
        clean.append(["_", clean[-1][2], dur])
    out = []
    for s, a, b in clean:
        if b - a > 1e-3:
            if out:
                a = out[-1][2]
            out.append([s, a, b])
    return out, tf, f0f, dyn


def match_envelope(y, ref, fs=44100):
    """Give y the level contour of ref (smoothed ENV_SMOOTH, at most
    ENV_MAX_DB of gain either way), keeping y's overall level as ref's."""
    n = int(ENV_SMOOTH * fs)
    k = np.ones(n) / n
    ey = np.sqrt(np.convolve(y ** 2, k, "same") + 1e-12)
    er = np.sqrt(np.convolve(ref[:len(y)] ** 2, k, "same") + 1e-12)
    if len(er) < len(ey):
        er = np.pad(er, (0, len(ey) - len(er)), constant_values=er[-1] if len(er) else 1e-6)
    g = np.clip(er / ey, 10 ** (-ENV_MAX_DB / 20), 10 ** (ENV_MAX_DB / 20))
    g = g * np.sqrt(np.mean(ref ** 2)) / (np.sqrt(np.mean((y * g) ** 2)) + 1e-12)
    return y * g


def render(profile, clean, tf, f0, dyn):
    from .score import segment_controls
    from .stream import Voice
    ctrl, voice, _ = segment_controls(clean, tf, f0, dict(profile=profile, tune="off"), dyn=dyn)
    return Voice(seed=0, **voice).process(ctrl, len(tf))["audio"]


def pick_phrases(path, n, min_len=3.0, max_len=9.0):
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    merged = []
    for a, b in singdata.phrases(x, fs, 60.0):          # join pieces split by short gaps
        if merged and a - merged[-1][1] < 0.4 and b - merged[-1][0] <= max_len:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    ph = [(a, b) for a, b in merged if min_len <= b - a <= max_len]
    idx = np.linspace(0, len(ph) - 1, min(n, len(ph))).round().astype(int) if ph else []
    return x, fs, [ph[i] for i in sorted(set(idx))]


def read_lyrics(path, base=None):
    """Phrases with words, one per line: FILE START END lyrics (# comments).
    FILE is relative to the lyrics file's folder unless absolute."""
    base = base or os.path.dirname(os.path.abspath(path))
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#")[0].strip()
        if line:
            f, a, b, words = line.split(None, 3)
            out.append((f if os.path.isabs(f) else os.path.join(base, f), float(a), float(b), words))
    return out


def main(profile, files, n=6, out_dir="out", lyrics=None, labels_mode=False):
    """files: recordings to pick phrases from (recognized), or with `lyrics`
    a lyrics file (read_lyrics) whose phrases are aligned to their words, or
    with labels_mode each file's NAME.lab (nlsf.labels) gives phones and timing."""
    from scipy.signal import resample_poly
    parts, lines, t = [], [], 0.0
    jobs = []
    if labels_mode:
        from . import labels as LB
        for path in files:
            rows = LB.read_lab(os.path.splitext(path)[0] + ".lab")
            x, fs = sf.read(path, dtype="float32", always_2d=True)
            x = x.mean(1)
            ph = LB.phrases(rows)
            pick = np.linspace(0, len(ph) - 1, min(max(1, n // len(files)), len(ph))).round().astype(int)
            jobs += [(path, x, fs, ph[i][0], ph[i][1], rows) for i in sorted(set(pick))]
    elif lyrics:
        cache = {}
        for f, a, b, words in read_lyrics(lyrics):
            if f not in cache:
                x, fs = sf.read(f, dtype="float32", always_2d=True)
                cache[f] = (x.mean(1), fs)
            jobs.append((f, *cache[f], a, b, words))
    else:
        per = max(1, n // len(files))
        for path in files:
            x, fs, phr = pick_phrases(path, per)
            jobs += [(path, x, fs, a, b, None) for a, b in phr]
    for path, x, fs, a, b, words in jobs:
        seg = x[int(a * fs):int(b * fs)]
        if isinstance(words, list):                      # label rows
            clean, tf, f0, dyn, _ = from_labels(seg, fs, words, a)
            words = None
        else:
            clean, tf, f0, dyn = transcribe(seg, fs, words)
        y = render(profile, clean, tf, f0, dyn)
        r = resample_poly(seg, 44100, fs) if fs != 44100 else seg
        y = np.clip(match_envelope(y, r), -1, 1)
        sil = np.zeros(int(0.5 * 44100), np.float32)
        lines.append(f"{t:7.2f}s  recording  {os.path.basename(path)} {a:.1f}-{b:.1f}s"
                     + (f'  "{words}"' if words else ""))
        lines.append(f"{t + len(r) / 44100 + 0.5:7.2f}s  synthesis  phones: "
                     + " ".join(s for s, _, _ in clean))
        parts += [r.astype(np.float32), sil, y.astype(np.float32), sil, sil]
        t += (len(r) + len(y)) / 44100 + 1.5
    os.makedirs(out_dir, exist_ok=True)
    wav = os.path.join(out_dir, f"copy_{profile}.wav")
    sf.write(wav, np.concatenate(parts), 44100)
    with open(os.path.join(out_dir, f"copy_{profile}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {wav} ({len(lines) // 2} phrases)")


if __name__ == "__main__":
    argv = sys.argv[1:]
    opt = {}
    for k in ("--n", "--lyrics", "--out"):
        if k in argv:
            i = argv.index(k)
            opt[k] = argv[i + 1]
            del argv[i:i + 2]
    lab = "--labels" in argv
    argv = [a for a in argv if a != "--labels"]
    main(argv[0], argv[1:], int(opt.get("--n", 6)), opt.get("--out", "out"), opt.get("--lyrics"), lab)
