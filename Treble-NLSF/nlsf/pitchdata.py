"""Training data for the lightweight AI autopitch (pitch style model).

Pairs each labelled singing wav with its HTS .lab phoneme alignment, estimates
the f0 track (singdata.pitch_track), segments the f0 into notes, and emits
per-10ms-frame features + targets. The model (nlsf/pitchmodel.py) learns the
singer's pitch style — scoops, portamento timing, vibrato, drift, intonation —
as a deviation from a GLIDING base curve (the score tone with raised-cosine
portamento ramps across contiguous note boundaries), so the renderer can add
it to any song without snapping between notes. DiffSinger-style: the target is
the sung f0 itself, vibrato and all, not a pre-smoothed contour.

    python -m nlsf.pitchdata build      # extract + cache per-song npz shards

Feature layout per frame (CONT names are the contract with pitchmodel.py and
with the C# inference in TrebleRenderer):
  0 phone_progress  0..1 within the current phoneme
  1 log_dur         log(1 + phoneme duration s)
  2 since_note      seconds since the current note started (capped 2)
  3 till_note       seconds until the current note ends   (capped 2)
  4 note_progress   0..1 within the current note
  5 tone            note tone, MIDI number, centred by META.tone_mean /12
  6 interval_prev   semitones to the previous note  (/12, clipped +-1)
  7 interval_next   semitones to the next note      (/12, clipped +-1)
  8 is_vowel        1 if the current phoneme is a vowel

Targets: dev (semitones relative to the GLIDING base curve — the sung f0,
vibrato included, clipped +-6) on voiced frames, and the voiced flag itself
(the model also learns where pitch exists).
"""
import glob
import json
import os
import sys

import numpy as np

from . import singdata

DATA = os.path.join(os.path.dirname(__file__), "data")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(DATA, "pitchds")
HOP = singdata.HOP  # 0.01 s

# Shared contract with the renderer's LoadRenderedPitchAI: adjacent notes less
# than REST_GAP apart are glued with a raised-cosine glide of half-width RAMP
# centred on the boundary midpoint. Both sides must implement base_curve the
# same way or the model's deviation lands on the wrong base.
REST_GAP = 0.06    # s — wider gaps are re-attacks: hard step, no glide
RAMP = 0.045       # s — half-width of the base glide around a boundary
SLOW_SIGMA = 0.06  # s — Gaussian sigma for stripping vibrato from the target

# lab token -> X-SAMPA (the renderer's phone alphabet). Anything unmapped
# passes through unchanged; truly unknown symbols become <unk> at both ends.
TOK_MAP = {
    # ARPABET (Adair's English labels)
    "aa": "A", "ae": "{", "ah": "V", "ao": "O", "aw": "aU", "ay": "aI",
    "eh": "E", "er": "3`", "ey": "eI", "ih": "I", "iy": "i", "ow": "oU",
    "oy": "OI", "uh": "U", "uw": "u",
    "b": "b", "ch": "tS", "d": "d", "dh": "D", "f": "f", "g": "g", "hh": "h",
    "jh": "dZ", "k": "k", "l": "l", "m": "m", "n": "n", "ng": "N", "p": "p",
    "r": "r", "s": "s", "sh": "S", "t": "t", "th": "T", "v": "v", "w": "w",
    "y": "j", "z": "z", "zh": "Z", "dx": "4", "cl": "cl", "vf": "vf",
    # PJS Japanese labels
    "N": "N", "U": "M", "ts": "ts", "ky": "kJ", "gy": "gJ", "ny": "nJ",
    "hy": "hJ", "my": "mJ", "ry": "r_j", "by": "b_j", "py": "p_j",
    "sh": "S", "ch": "tS", "j": "dZ", "r": "4",
}

# X-SAMPA vowel symbols (renderer-side IsVowelSym is the engine's phone table;
# this list must agree with it for the symbols these corpora use).
VOWELS = {
    "a", "e", "i", "o", "u", "A", "E", "I", "O", "U", "M", "@", "3", "3`",
    "6", "V", "2", "9", "y", "1", "{", "aI", "aU", "eI", "oU", "OI",
}


def corpora():
    out = []
    for f in sorted(glob.glob(os.path.join(REPO, "data", "pjs", "pjs*.wav"))):
        lab = f[:-4] + ".lab"
        if os.path.exists(lab):
            out.append((f, lab))
    for f in sorted(glob.glob("/home/astelmurray/Downloads/Adair/wav/ad-*.wav")):
        lab = f[:-4] + ".lab"
        if not os.path.exists(lab):
            # hand-corrected labels live next to the wav; the auto-drafted
            # (uncorrected) set is in the sibling lab/ folder — audited against
            # the audio, good enough for pitch-style training
            alt = os.path.join(os.path.dirname(os.path.dirname(f)), "lab",
                               os.path.basename(lab))
            if not os.path.exists(alt):
                continue
            lab = alt
        out.append((f, lab))
    return out


def parse_lab(path):
    """[(t0, t1, xsampa)] — HTS labels are in 100 ns units."""
    segs = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) < 3:
            continue
        t0, t1 = int(p[0]) * 1e-7, int(p[1]) * 1e-7
        tok = p[2]
        segs.append((t0, t1, TOK_MAP.get(tok, tok if tok in ("SP", "AP") else tok)))
    return segs


def notes_from_f0(tt, f0):
    """Ordered [(t0, t1, tone_midi)] note plateaus from the f0 track."""
    cents = 1200 * np.log2(np.where(np.isfinite(f0), f0, 1.0) / 440.0) + 6900
    raw = singdata.stretches(tt, f0)
    notes = []
    for t0, t1, med in raw:
        tone = 12 * np.log2(med / 440.0) + 69
        if notes and abs(tone - notes[-1][2]) < 0.5 and t0 - notes[-1][1] < 0.05:
            notes[-1] = (notes[-1][0], t1, (notes[-1][2] + tone) / 2)
        else:
            notes.append((t0, t1, float(tone)))
    # fill unvoiced lead-in/out so every frame has a nearest note
    return notes


def assign_note(t, notes):
    """Index of the note covering t, else the nearest by centre."""
    for k, (t0, t1, _) in enumerate(notes):
        if t0 - HOP <= t <= t1 + HOP:
            return k
    best, bd = 0, 1e9
    for k, (t0, t1, _) in enumerate(notes):
        d = min(abs(t - t0), abs(t - t1))
        if d < bd:
            best, bd = k, d
    return best


def base_curve(tt, notes):
    """Per-frame base pitch in semitones: the score tone with raised-cosine
    portamento glides across contiguous note boundaries. The renderer
    (LoadRenderedPitchAI) reimplements this on its tick grid — keep in sync."""
    base = np.array([notes[assign_note(t, notes)][2] for t in tt])
    for k in range(len(notes) - 1):
        t1, t0n = notes[k][1], notes[k + 1][0]
        if t0n - t1 > REST_GAP:
            continue
        lo = 0.5 * (t1 + t0n) - RAMP
        m = (tt >= lo) & (tt <= lo + 2 * RAMP)
        if not m.any():
            continue
        s = 0.5 - 0.5 * np.cos(np.pi * (tt[m] - lo) / (2 * RAMP))
        base[m] = notes[k][2] + (notes[k + 1][2] - notes[k][2]) * s
    return base


def slow_cents(tt, cents, voiced):
    """Vibrato-stripped pitch contour in cents: interpolate unvoiced gaps,
    then Gaussian-smooth with sigma SLOW_SIGMA. Only voiced frames become
    targets, so the interpolation across long rests is harmless."""
    c = cents.astype(np.float64).copy()
    if not voiced.any():
        return c
    c[~voiced] = np.interp(tt[~voiced], tt[voiced], cents[voiced])
    k = int(3 * SLOW_SIGMA / HOP)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * HOP / SLOW_SIGMA) ** 2)
    w /= w.sum()
    return np.convolve(np.pad(c, k, mode="edge"), w, mode="valid")


def phone_at(t, segs):
    for t0, t1, tok in segs:
        if t0 <= t < t1:
            return tok, (t - t0) / max(1e-6, t1 - t0), t1 - t0
    # inside a label gap: nearest segment's token keeps the feature dense
    best, bd = ("<sil>", 0.0, 0.0), 1e9
    for t0, t1, tok in segs:
        d = min(abs(t - t0), abs(t - t1))
        if d < bd:
            best, bd = (tok, 0.5, t1 - t0), d
    return best


def extract(wav, lab, meta):
    import soundfile as sf

    x, fs = sf.read(wav, dtype="float32", always_2d=True)
    x = x.mean(1)
    tt, f0 = singdata.pitch_track(x, fs)
    segs = parse_lab(lab)
    notes = notes_from_f0(tt, f0)
    if len(notes) < 2:
        return None
    tone_mean = meta["tone_mean"]
    if not np.isfinite(f0).any():
        return None

    n = len(tt)
    toks = np.zeros(n, dtype=np.int64)
    cont = np.zeros((n, 9), dtype=np.float32)
    dev = np.zeros(n, dtype=np.float32)
    voiced = np.zeros(n, dtype=np.float32)
    cents = 1200 * np.log2(np.where(np.isfinite(f0), f0, 1.0) / 440.0) + 6900
    base = base_curve(tt, notes)

    for i, t in enumerate(tt):
        tok, prog, dur = phone_at(t, segs)
        k = assign_note(t, notes)
        nt0, nt1, tone = notes[k]
        toks[i] = meta["tokens"].get(tok, meta["tokens"]["<unk>"])
        cont[i] = (
            np.clip(prog, 0, 1),
            np.log1p(dur),
            min(t - nt0, 2.0),
            min(nt1 - t, 2.0),
            (t - nt0) / max(1e-6, nt1 - nt0),
            (tone - tone_mean) / 12.0,
            np.clip((notes[k - 1][2] - tone) / 12.0 if k > 0 else 0, -1, 1),
            np.clip((notes[k + 1][2] - tone) / 12.0 if k + 1 < len(notes) else 0, -1, 1),
            1.0 if tok in meta["vowels"] else 0.0,
        )
        if np.isfinite(f0[i]):
            voiced[i] = 1.0
            dev[i] = np.clip((cents[i] - 100 * base[i]) / 100.0, -6, 6)
    return toks, cont, dev, voiced


def build(log=print, pairs=None, out_dir=None):
    """Extract per-song npz shards. pairs defaults to the known corpora();
    pass explicit (wav, lab) pairs (e.g. voiceprint.dataset_pairs of a
    DiffSinger dataset folder) with out_dir to build a custom dataset."""
    out_dir = out_dir or OUT
    os.makedirs(out_dir, exist_ok=True)
    files = pairs if pairs is not None else corpora()
    log(f"{len(files)} labelled wav/lab pairs")
    # vocab pass
    tokens = {"<pad>": 0, "<unk>": 1, "<sil>": 2}
    for _, lab in files:
        for _, _, tok in parse_lab(lab):
            if tok not in ("SP", "AP") and tok not in tokens:
                tokens[tok] = len(tokens)
    meta = {"tokens": tokens, "vowels": sorted(VOWELS), "tone_mean": 57.0,
            "base": {"rest_gap_s": REST_GAP, "ramp_s": RAMP, "slow_sigma_s": SLOW_SIGMA},
            "cont_names": ["phone_progress", "log_dur", "since_note", "till_note",
                           "note_progress", "tone", "interval_prev", "interval_next",
                           "is_vowel"]}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"), indent=1)

    done = skipped = 0
    for wav, lab in files:
        name = os.path.splitext(os.path.basename(wav))[0]
        outp = os.path.join(out_dir, name + ".npz")
        if os.path.exists(outp):
            done += 1
            continue
        try:
            r = extract(wav, lab, meta)
        except Exception as e:  # noqa: BLE001 — bad wav/label: skip, keep going
            log(f"  skip {name}: {e}")
            skipped += 1
            continue
        if r is None:
            skipped += 1
            continue
        toks, cont, dev, voiced = r
        np.savez(outp, toks=toks, cont=cont, dev=dev, voiced=voiced)
        done += 1
        if done % 10 == 0:
            log(f"  {done}/{len(files)}")
    log(f"done: {done} cached, {skipped} skipped -> {out_dir}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:          # build FOLDER: a DiffSinger dataset folder
        from . import voiceprint as VP
        folder = sys.argv[1]
        pairs = VP.dataset_pairs(folder)
        if not pairs:
            raise SystemExit(f"{folder}: no wav+lab pairs (or it is a voicebank)")
        build(pairs=pairs, out_dir=os.path.join(OUT, os.path.basename(folder.rstrip("/"))))
    else:
        build()
