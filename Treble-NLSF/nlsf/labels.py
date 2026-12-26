"""HTK phone labels (DiffSinger style) for a singer's own recordings.

A .lab file sits next to its .wav: one phone per line, "start end phone",
times in 100 ns units. Phones are ARPAbet (lower case), plus
  SP / sil / pau   silence             AP / br   breath
  cl               a held closure: merged into the stop after it (the tt of
                   "kitto"); not before a stop, a glottal stop
  trash            no data here: stumbles, noises, anything unwanted. Never
                   sung, fitted or compared. Splits phrases.
  PHONE_trash      e.g. w_trash: that phone (timing, copy synthesis), but its
                   audio is junk: masked from fitting and comparison
  PHONE?           e.g. ao?: usable audio, the phone name is a best guess:
                   sung as that phone, masked from fitting (l? = el)
  tr               an auto-labeler merge: ch + r, split in half, masked
  vf               vocal fry: masked from fitting and comparison like trash,
                   but the phrase goes on through it (the neighbouring sung
                   phone covers it in copy synthesis); kept for modelling fry

Drafting: the song's lyrics (NAME.txt next to NAME.wav, any line breaks)
are turned into phones with espeak-ng and force-aligned to the whole song
at once (CTC Viterbi over the recognizer's posteriors). The alignment may
skip lines that aren't sung. Pauses 10 dB under the singing become AP
(breath noise) or SP (silence). The draft is meant to be corrected by hand,
e.g. in vLabeler; it never overwrites an existing NAME.lab (it writes
NAME.draft.lab instead).

    python -m nlsf.labels draft WAV [WAV ...]
    python -m nlsf.labels check WAV [WAV ...]     # summary of NAME.lab
    python -m nlsf.labels to-audacity WAV ...     # NAME.lab -> NAME.audacity.txt
    python -m nlsf.labels from-audacity WAV ...   # NAME.audacity.txt -> NAME.lab
                                                  # (the old .lab kept as NAME.lab.bak)
Audacity: File > Import > Labels... loads NAME.audacity.txt as a label track
over the recording; edit, then File > Export Other > Export Labels... back
to the same file.
"""
import os
import re
import sys

import numpy as np

UNIT = 1e7
# (not "r": labels are lower-cased, and ARPAbet r is a phone, not UTAU's R rest)
RESTS = {"sp", "sil", "pau", "ap", "br", "breath", "exh", ""}
BREATHS = {"ap", "br", "breath", "exh"}
GLOTTAL = "gs"             # glottal stop (PJS manual labels v2)
# Japanese labels (PJS / NNSVS style) keep these upper-case: moraic N and
# the devoiced vowels; every other label is lower-cased
KEEP_CASE = {"N", "A", "I", "U", "E", "O"}
TRASH = "trash"
FRY = "vf"
MASK_SUFFIX = "_trash"     # w_trash: a w (timing, copy synthesis) whose audio is junk
GUESS = "?"                # ao?: usable audio, the phone name is a best guess
GUESSED = {"l": "el"}      # l? is the singer's syllabic l
MERGED = {"tr": ("ch", "r")}   # auto-labeler merges, as the singer pronounces them


def normalize(rows):
    """(rows, masked spans): PHONE_trash and PHONE? become PHONE (with the
    guessed-name map), merged labels are split in half, and each of those
    spans is masked from fitting and comparison (junk audio, or a phone name
    or boundary that is only a guess); trash and vf are masked too."""
    out, masked = [], []
    for a, b, p in rows:
        if p.endswith(MASK_SUFFIX) and p != MASK_SUFFIX:
            masked.append((a, b))
            out.append((a, b, p[:-len(MASK_SUFFIX)]))
        elif p.endswith(GUESS) and len(p) > 1:
            masked.append((a, b))
            q = p[:-1]
            out.append((a, b, GUESSED.get(q, q)))
        elif p in MERGED:
            masked.append((a, b))
            m = a + 0.5 * (b - a)
            out += [(a, m, MERGED[p][0]), (m, b, MERGED[p][1])]
        else:
            if p in (TRASH, FRY):
                masked.append((a, b))
            out.append((a, b, p))
    return out, masked


def masked_spans(rows):
    """Spans never fitted or compared (see normalize)."""
    return normalize(rows)[1]
STOPS = {"p", "b", "t", "d", "k", "g", "ch", "jh"}

# recognizer token (espeak IPA) -> ARPAbet
IPA2ARPA = {
    "i": ["iy"], "iː": ["iy"], "ɪ": ["ih"], "ᵻ": ["ih"], "ɛ": ["eh"], "æ": ["ae"], "ɑ": ["aa"], "ɑː": ["aa"],
    "ɒ": ["aa"], "ɔ": ["ao"], "ɔː": ["ao"], "ʊ": ["uh"], "u": ["uw"], "uː": ["uw"], "ʌ": ["ah"], "ə": ["ah"],
    "ɐ": ["ah"], "ɜ": ["er"], "ɜː": ["er"], "ɚ": ["er"], "eɪ": ["ey"], "oʊ": ["ow"], "əʊ": ["ow"],
    "aɪ": ["ay"], "aʊ": ["aw"], "ɔɪ": ["oy"], "ɪə": ["ih", "ah"], "eə": ["eh", "ah"], "ʊə": ["uh", "ah"],
    "aɪə": ["ay", "ah"], "aɪɚ": ["ay", "er"], "ɪɹ": ["ih", "r"], "ɛɹ": ["eh", "r"], "ɑːɹ": ["aa", "r"],
    "ɔːɹ": ["ao", "r"], "oːɹ": ["ao", "r"], "ʊɹ": ["uh", "r"],
    "p": ["p"], "b": ["b"], "t": ["t"], "d": ["d"], "k": ["k"], "ɡ": ["g"], "g": ["g"], "f": ["f"], "v": ["v"],
    "θ": ["th"], "ð": ["dh"], "s": ["s"], "z": ["z"], "ʃ": ["sh"], "ʒ": ["zh"], "h": ["hh"], "m": ["m"],
    "n": ["n"], "ŋ": ["ng"], "l": ["l"], "ɫ": ["l"], "ɹ": ["r"], "r": ["r"], "j": ["y"], "w": ["w"],
    "ɾ": ["d"], "ʔ": ["cl"], "tʃ": ["ch"], "dʒ": ["jh"], "n̩": ["ah", "n"], "l̩": ["ah", "l"],
}
VOWELS = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw", "ax"}
SKIP_LOG = -20.0           # log-score of skipping lyric lines (not sung)
CHUNK, OVERLAP = 20.0, 4.0  # s: recognizer windows over a whole song
REST_DB = 10.0             # a pause this far under the local singing level ...
REST_MIN = 0.15            # s ... this long is a rest
BREATH_OVER_FLOOR = 8.0    # dB over the recording's noise floor: a breath, not silence


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def read_lab(path):
    """[(start s, end s, phone lower-case)]."""
    rows = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) >= 3:
            ph = p[2].strip()
            rows.append((int(p[0]) / UNIT, int(p[1]) / UNIT, ph if ph in KEEP_CASE else ph.lower()))
        elif len(p) == 1 and p[0]:                 # phone-only line: no timing
            raise ValueError(f"{path}: line without times: {line.strip()!r}")
    return rows


def to_clean(rows, t0=0.0, t1=None):
    """Timed nlsf phones [[sym, start, end]] (relative to t0) for the rows in
    [t0, t1), and the trash intervals [(a, b)] (relative). Rests, breaths and
    trash become '_'; cl joins the stop after it; diphthongs and affricates
    are split (glide capped like phrasecopy.GLIDE_MAX)."""
    from .enunu import ARPA, JA, MORAIC, N_FINAL, N_PLACE, _syms, guess_language, layout
    from .phrasecopy import GLIDE_MAX, DIPH_SPLIT
    ja = guess_language([p for _, _, p in rows if p not in RESTS and p not in KEEP_CASE]) == "ja"
    if not ja:                                       # ARPAbet: case means nothing
        rows = [(a, b, p.lower()) for a, b, p in rows]
    t1 = rows[-1][1] if t1 is None else t1
    rows = [(max(a, t0) - t0, min(b, t1) - t0, p) for a, b, p in rows if b > t0 and a < t1]
    clean, trash = [], []
    rows, extra = normalize(rows)                    # w_trash, ao?, tr

    def ja_cons(p):
        return p in JA and p not in ("a", "i", "u", "e", "o") and p not in KEEP_CASE
    trash += [(a, b) for a, b in extra if not any(p in (TRASH, FRY) and a == x and b == y
                                                   for x, y, p in rows)]
    i = 0
    while i < len(rows):
        a, b, p = rows[i]
        if p == "cl":
            nxt = rows[i + 1][2] if i + 1 < len(rows) else ""
            if nxt in STOPS or (ja and ja_cons(nxt)):   # held closure / geminate: part of the next phone
                rows[i + 1] = (a, rows[i + 1][1], nxt)
                i += 1
                continue
            clean.append(["?", a, b])
        elif p == GLOTTAL:
            clean.append(["?", a, b])
        elif p == TRASH:
            trash.append((a, b))
            clean.append(["_", a, b])
        elif p == FRY:                               # masked, but the phrase goes on
            trash.append((a, b))
            clean.append(["~", a, b])
        elif p in RESTS:
            clean.append(["_", a, b])
        elif ja:                                     # as the OpenUtau bridge sings it
            if p not in JA and p != "N":
                raise ValueError(f"unknown phone {p!r} at {a + t0:.2f}s")
            # (not enunu.to_xsampa: there a lower-case r is UTAU's rest)
            x = [MORAIC] if p == "N" else _syms(JA[p])
            if x == [MORAIC]:                        # ん takes the next consonant's place
                nx = next((r[2] for r in rows[i + 1:i + 2] if r[2] not in RESTS), None)
                nsym = _syms(JA[nx])[0] if nx and nx in JA else None
                x = [next((s for g, s in N_PLACE if nsym in g), N_FINAL)]
            clean += layout(x, a, b)
        else:
            ph = ARPA.get(p)
            if ph is None:
                raise ValueError(f"unknown phone {p!r} at {a + t0:.2f}s")
            if len(ph) == 1 and i + 1 < len(rows):     # English allophones (enunu.EN_ALLOPHONES)
                from .enunu import en_allophone
                nx = ARPA.get(rows[i + 1][2])
                if nx:
                    ph = [en_allophone(ph[0], nx[0])]
            if p == "ch":
                ph = ["t", "S"]
            elif p == "jh":
                ph = ["d", "Z"]
            elif p in ("el", "em", "en"):
                ph = ["@", {"el": "l", "em": "m", "en": "n"}[p]]
            if len(ph) == 1:
                clean.append([ph[0], a, b])
            elif p in ("ch", "jh"):
                m = a + 0.4 * (b - a)
                clean += [[ph[0], a, m], [ph[1], m, b]]
            else:
                m = max(a + DIPH_SPLIT * (b - a), b - GLIDE_MAX) if ph[0] != "@" else a + 0.3 * (b - a)
                clean += [[ph[0], a, m], [ph[1], m, b]]
        i += 1
    from .phonemes import phone

    def vowel(c):
        return c is not None and c[0] not in "_~?" and phone(c[0]).kind == "vowel"
    for k, c in enumerate(clean):                   # fry: the vowel next to it covers it
        if c[0] != "~":
            continue
        prev = clean[k - 1] if k else None
        nxt = clean[k + 1] if k + 1 < len(clean) else None
        if vowel(prev) and abs(prev[2] - c[1]) < 1e-3:
            prev[2], c[2] = c[2], c[1]
        elif vowel(nxt) and abs(nxt[1] - c[2]) < 1e-3:
            nxt[1], c[1] = c[1], c[2]
        else:                                       # no vowel beside it: silence
            c[0] = "_"
    clean = [c for c in clean if c[0] != "~"]
    out = []
    for s, a, b in clean:                           # merge neighbouring rests
        if out and s == "_" and out[-1][0] == "_":
            out[-1][2] = b
        elif b - a > 1e-4:
            out.append([s, a, b])
    return out, trash


def phrases(rows, min_len=3.0, max_len=9.0, gap=0.3):
    """[(start, end)] s of phrases to copy: sung runs split at rests >= gap
    and at trash (a phrase never contains trash), joined up to max_len."""
    runs, cur = [], None
    for a, b, p in rows:
        brk = p == TRASH or (p in RESTS and b - a >= gap)
        if brk:
            if cur:
                runs.append(cur)
            cur = None
            if p == TRASH:
                runs.append(None)                   # never join across trash
        elif p not in RESTS:
            cur = [cur[0] if cur else a, b]
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        if r is None:
            out.append(None)
        elif out and out[-1] is not None and r[1] - out[-1][0] <= max_len and r[0] - out[-1][1] < 1.0:
            out[-1] = [out[-1][0], r[1]]
        else:
            out.append(list(r))
    trash = [(a, b) for a, b, p in rows if p == TRASH]

    def pad(a, b):                                   # 0.15 s margins, never into trash
        lo, hi = max(0.0, a - 0.15), b + 0.15
        for ta, tb in trash:
            if tb <= a:
                lo = max(lo, tb)
            if ta >= b:
                hi = min(hi, ta)
        return lo, hi
    return [pad(a, b) for a, b in (r for r in out if r) if min_len <= b - a <= max_len]


# ---------------------------------------------------------------------------
# drafting
# ---------------------------------------------------------------------------

def _clean_text(line):
    line = line.replace("’", "'").replace("‘", "'").replace("“", " ").replace("”", " ").replace("…", " ")
    line = re.sub(r"(?<=\w)-(?=\w)", "", line)       # Ev-e-ry-time -> Everytime
    return line.strip()


def lyric_lines(path):
    """[(text, [(token, id), ...])] per non-empty lyric line."""
    from .phrasecopy import lyric_tokens
    out = []
    for line in open(path, encoding="utf-8"):
        t = _clean_text(line)
        if t:
            toks = [(tok, i) for tok, i in lyric_tokens(t) if tok in IPA2ARPA]
            if toks:
                out.append((t, toks))
    return out


def song_posteriors(x, fs, log=print):
    """(frame step s, log P[frame, token]) over a whole recording, from
    overlapping CHUNK windows (each frame from the window it's most central in)."""
    from . import singdata
    dt = 0.02
    n = int(np.ceil(len(x) / fs / dt))
    L, best = None, np.full(n, -1.0)
    starts = np.arange(0.0, max(len(x) / fs - OVERLAP, 1e-3), CHUNK - OVERLAP)
    for k, s in enumerate(starts):
        seg = x[int(s * fs):int(min(s + CHUNK, len(x) / fs) * fs)]
        if len(seg) < fs * 0.5:
            continue
        tf, P = singdata.posteriors(seg, fs)
        if L is None:
            L = np.full((n, P.shape[1]), np.log(1.0 / P.shape[1]), np.float32)
        idx = np.round((s + tf) / dt - 0.5).astype(int)
        cen = np.minimum(tf, tf[-1] - tf)            # distance from the window edge
        ok = (idx >= 0) & (idx < n)
        idx, cen, P = idx[ok], cen[ok], P[ok]
        take = cen > best[idx]
        L[idx[take]] = np.log(P[take] + 1e-12)
        best[idx[take]] = cen[take]
        log(f"  recognizer {min(s + CHUNK, len(x) / fs):6.1f}/{len(x) / fs:.1f} s", end="\r")
    log("")
    return dt, L


def align_song(L, lines, blank):
    """CTC Viterbi of all lyric lines over the song, lines skippable.
    Returns [(line, token index in line, first frame, last frame)]."""
    ids, line_of = [], []
    a_tok, b_tok = [], []
    for j, (_, toks) in enumerate(lines):
        a_tok.append(len(ids))
        ids += [i for _, i in toks]
        line_of += [j] * len(toks)
        b_tok.append(len(ids) - 1)
    N, J, T = len(ids), len(lines), len(L)
    ext = np.full(2 * N + 1, blank)
    ext[1::2] = ids
    S = len(ext)
    skip = np.zeros(S, bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    a_tok, b_tok = np.array(a_tok), np.array(b_tok)
    ent = np.stack([2 * a_tok, 2 * a_tok + 1], 1)          # entry states per line
    exi = np.stack([2 * b_tok + 1, 2 * b_tok + 2], 1)      # exit states per line
    ent_line = np.full(S, -1)
    ent_line[ent[:, 0]] = np.arange(J)
    ent_line[ent[:, 1]] = np.arange(J)
    D = np.full(S, -np.inf)
    D[ent.ravel()] = np.repeat(np.where(np.arange(J) == 0, 0.0, SKIP_LOG), 2) + L[0, ext[ent.ravel()]]
    B = np.zeros((T, S), np.int8)
    JS = np.zeros((T, J), np.int16)                         # jump source line
    JE = np.zeros((T, J), np.int8)                          # its exit state (0/1)
    idx = np.arange(J)
    ninf2 = np.array([-np.inf, -np.inf])
    for t in range(1, T):
        prev = D
        c1 = np.concatenate([[-np.inf], prev[:-1]])
        c2 = np.where(skip, np.concatenate([ninf2, prev[:-2]]), -np.inf)
        ex = prev[exi]                                      # (J, 2)
        e_sel = np.argmax(ex, 1)
        e_val = ex[idx, e_sel]
        cm = np.maximum.accumulate(e_val)
        src = np.maximum.accumulate(np.where(e_val >= cm, idx, 0))
        # into line j from any line k <= j-2 (j-1 is the ordinary path)
        jv = np.full(J, -np.inf)
        js = np.zeros(J, int)
        jv[2:] = cm[:-2] + SKIP_LOG
        js[2:] = src[:-2]
        c3 = np.full(S, -np.inf)
        c3[ent[:, 0]] = jv
        c3[ent[:, 1]] = jv
        stack = np.stack([prev, c1, c2, c3])
        b = np.argmax(stack, 0)
        B[t] = b
        JS[t] = js
        JE[t] = e_sel[js]
        D = stack[b, np.arange(S)] + L[t, ext]
    end_pen = np.where(np.arange(J) == J - 1, 0.0, SKIP_LOG)
    fin = D[exi] + end_pen[:, None]
    jl, which = np.unravel_index(np.argmax(fin), fin.shape)
    s = exi[jl, which]
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        b = B[t, s]
        if b < 3:
            s -= b
        else:
            k = JS[t, ent_line[s]]
            s = exi[k, JE[t, ent_line[s]]]
    out = []
    tok_line_pos = [k - a_tok[line_of[k]] for k in range(N)]
    for k in range(N):
        fr = np.where(path == 2 * k + 1)[0]
        if len(fr):
            out.append((line_of[k], tok_line_pos[k], int(fr[0]), int(fr[-1])))
    return out


def _levels(x, fs, hop=0.02):
    h = int(hop * fs)
    n = len(x) // h
    lv = 20 * np.log10(np.sqrt(np.mean(x[:n * h].reshape(n, h) ** 2, 1)) + 1e-12)
    return np.convolve(lv, np.ones(3) / 3, "same")


def draft(wav, lyrics=None, log=print):
    """Write a draft .lab for wav from its lyrics. Returns the path written."""
    import soundfile as sf
    from . import singdata
    from .phrasecopy import ONSET_LAG, SNAP_AFTER, SNAP_BEFORE
    from .recognize import recognizer
    lyrics = lyrics or os.path.splitext(wav)[0] + ".txt"
    x, fs = sf.read(wav, dtype="float32", always_2d=True)
    x = x.mean(1)
    dur = len(x) / fs
    lines = lyric_lines(lyrics)
    log(f"{os.path.basename(wav)}: {dur:.0f} s, {len(lines)} lyric lines, "
        f"{sum(len(t) for _, t in lines)} phones")
    dt, L = song_posteriors(x, fs, log)
    _, mdl, _ = recognizer()
    al = align_song(L, lines, mdl.config.pad_token_id)
    sung = sorted(set(j for j, *_ in al))
    log(f"  aligned {len(al)} phones; lines sung: {len(sung)}/{len(lines)}"
        + (f" (skipped: {', '.join(str(j + 1) for j in range(len(lines)) if j not in sung)})"
           if len(sung) < len(lines) else ""))
    # level for rests: local singing level (median of the louder frames within 5 s)
    lv = _levels(x, fs)
    floor = np.percentile(lv, 5)
    win = int(5 / 0.02)
    loud = np.array([np.percentile(lv[max(0, i - win):i + win], 70) for i in range(0, len(lv), 10)])
    loud = np.repeat(loud, 10)[:len(lv)]
    low = lv < loud - REST_DB
    tt, f0 = singdata.pitch_track(x, fs)
    notes = np.array([a for a, _, _ in singdata.stretches(tt, f0)])
    # phones with onsets
    ph = []
    for j, k, f_a, f_b in al:
        tok = lines[j][1][k][0]
        on = f_a * dt - ONSET_LAG
        arp = IPA2ARPA[tok]
        if arp[0] in VOWELS and len(notes):
            near = notes[(notes >= on - SNAP_BEFORE) & (notes <= on + SNAP_AFTER)]
            if len(near) and (not ph or near[np.argmin(np.abs(near - on))] > ph[-1][1] + 0.03):
                on = float(near[np.argmin(np.abs(near - on))])
        ph.append([arp, max(on, ph[-1][1] + 0.01 if ph else 0.0), f_b * dt])
    rows = []

    def rest(a, b):
        if b - a < 1e-3:
            return
        m = slice(int(a / 0.02), max(int(b / 0.02), int(a / 0.02) + 1))
        lab = "AP" if np.median(lv[m]) > floor + BREATH_OVER_FLOOR else "SP"
        rows.append((a, b, lab))
    t = 0.0
    for i, (arp, on, last) in enumerate(ph):
        nxt = ph[i + 1][1] if i + 1 < len(ph) else dur
        # a low run between this phone's last frame and the next onset ends it
        f0_, f1_ = int(max(on + 0.03, last) / 0.02), int(nxt / 0.02)
        end, gap = nxt, None
        k = f0_
        while k < f1_:
            if low[k]:
                m = k
                while m < f1_ and low[m]:
                    m += 1
                if (m - k) * 0.02 >= REST_MIN or m >= len(low) - 1:
                    end, gap = k * 0.02, (k * 0.02, nxt)
                    break
                k = m
            k += 1
        if i == len(ph) - 1 and gap is None:
            end, gap = min(dur, max(last + 0.3, on + 0.1)), (min(dur, max(last + 0.3, on + 0.1)), dur)
        if on > t + 1e-3:
            rest(t, on)
        if len(arp) == 1:
            rows.append((on, end, arp[0]))
        else:
            m = max(on + 0.6 * (end - on), end - 0.15) if arp[1] == "r" or arp[0] in VOWELS else on + 0.5 * (end - on)
            rows += [(on, m, arp[0]), (m, end, arp[1])]
        t = end
        if gap:
            rest(*gap)
            t = gap[1]
    if t < dur:
        rest(t, dur)
    out = os.path.splitext(wav)[0] + ".lab"
    if os.path.exists(out):
        out = os.path.splitext(wav)[0] + ".draft.lab"
    with open(out, "w", encoding="utf-8") as fh:
        for a, b, p in rows:
            fh.write(f"{int(round(a * UNIT))} {int(round(b * UNIT))} {p}\n")
    log(f"  wrote {out} ({len(rows)} labels)")
    return out


def check(wav):
    lab = os.path.splitext(wav)[0] + ".lab"
    rows = normalize(read_lab(lab))[0]
    from .enunu import ARPA, JA
    known = set(ARPA) | set(JA) | KEEP_CASE | RESTS | {TRASH, FRY, GLOTTAL, "cl", "ch", "jh", "el", "em", "en"}
    unk = [(a, p) for a, _, p in rows if p not in known]
    if unk:
        print(f"{os.path.basename(lab)}: {len(unk)} unknown labels: "
              + ", ".join(f"{p!r} at {a:.2f}s" for a, p in unk))
        return
    clean, trash = to_clean(rows)
    sung = sum(b - a for a, b, p in rows if p not in RESTS and p != TRASH)
    print(f"{os.path.basename(lab)}: {len(rows)} labels, {sung:.0f} s sung, "
          f"{sum(b - a for a, b in trash):.1f} s trash, {sum(p in BREATHS for *_, p in rows)} breaths, "
          f"{sum(p == 'cl' for *_, p in rows)} cl, {sum(b - a for a, b, p in rows if p == FRY):.1f} s fry; {len(phrases(rows))} phrases for copying")
    bad = [(a, b, p) for (a, b, p), (_, a2, _) in zip(rows[1:], rows[:-1]) if a < a2 - 1e-6]
    if bad:
        print(f"  {len(bad)} overlapping labels, first at {bad[0][0]:.2f}s")


def to_audacity(wav):
    base = os.path.splitext(wav)[0]
    rows = [(int(q[0]) / UNIT, int(q[1]) / UNIT, q[2]) for q in
            (line.split() for line in open(base + ".lab", encoding="utf-8")) if len(q) >= 3]  # case kept
    with open(base + ".audacity.txt", "w", encoding="utf-8") as fh:
        for a, b, p in rows:
            fh.write(f"{a:.7f}\t{b:.7f}\t{p}\n")
    print(f"wrote {base}.audacity.txt ({len(rows)} labels)")


def from_audacity(wav):
    import shutil
    base = os.path.splitext(wav)[0]
    rows = []
    for line in open(base + ".audacity.txt", encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and not p[0].startswith("\\"):   # "\" lines: Audacity's spectral data
            rows.append((float(p[0]), float(p[1]), p[2].strip()))
    rows.sort()
    if os.path.exists(base + ".lab"):
        shutil.copy(base + ".lab", base + ".lab.bak")
    with open(base + ".lab", "w", encoding="utf-8") as fh:
        for a, b, p in rows:
            fh.write(f"{int(round(a * UNIT))} {int(round(b * UNIT))} {p}\n")
    print(f"wrote {base}.lab ({len(rows)} labels; previous kept as {os.path.basename(base)}.lab.bak)")
    check(wav)


if __name__ == "__main__":
    cmd, files = sys.argv[1], sys.argv[2:]
    fn = {"draft": draft, "check": check, "to-audacity": to_audacity, "from-audacity": from_audacity}[cmd]
    for f in files:
        fn(f)
