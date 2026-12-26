"""Autopitch: the singer's pitch style, measured from their singing recordings.

The editor's "Load rendered pitch" (opt-in, as with DiffSinger) asks the
renderer for a pitch curve. Treble decorates the flat editor pitch the way the
singer sings: a portamento glide into each note timed to the vowel onset, a
small overshoot on landing, vibrato on held notes. This module measures how
the singer actually does those things, from the same unlabelled-singing index
singdata.py builds for voiceprinting, and stamps the numbers into the voice
profile (the renderer reads them as profile.autopitch).

    python -m nlsf autopitch VOICE --singing SINGING   # measure + stamp profile

Measured per voice:

* transitions between adjacent notes: glide duration vs interval size
  (seconds = trans_a + trans_b * |cents|, clamped), where the 50% crossing
  sits relative to the next vowel onset (cross, usually slightly early) and
  how far the pitch overshoots the target on landing (cents);
* vibrato on sustained vowels: rate (Hz), extent (cents peak) and how long
  after the note starts it reaches full depth (vib_ramp).

Notes without a measured block still get autopitch: the renderer falls back
to a conservative pop-singer average.
"""
import json
import os
import sys

import numpy as np

from . import singdata

DATA = os.path.join(os.path.dirname(__file__), "data", "singing")
HOP = singdata.HOP

# glide fits: the interpolation of duration against interval size is only
# trusted inside the measured range, and never below a plausible floor
MIN_DUR = 0.03


def _cents(f0):
    return 1200 * np.log2(np.maximum(f0, 1e-9) / 55.0)


def _med(tt, f0, t0, t1):
    m = (tt >= t0) & (tt <= t1) & np.isfinite(f0)
    return None if m.sum() < 3 else float(np.median(_cents(f0[m])))


def _roll_rms(x, w):
    n = len(x)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sqrt(np.mean(x[max(0, i - w):i + w] ** 2))
    return out


def measure(name):
    """The autopitch block for a singing index (nlsf/data/singing/<name>.json)."""
    d = json.load(open(os.path.join(DATA, f"{name}.json"), encoding="utf-8"))
    by_file = {}
    for e in d["entries"]:
        by_file.setdefault(e["file"], []).append(e)
    trans, vib = [], []
    for path, es in by_file.items():
        if not os.path.exists(path):
            continue
        es = sorted(es, key=lambda e: e["start"])
        tt, f0 = singdata.pitch_track(*_audio(path))
        for a, b in zip(es, es[1:]):
            row = _transition(tt, f0, a, b)
            if row is not None:
                trans.append(row)
        for i, e in enumerate(es):
            row = _vibrato(tt, f0, e, es[i - 1] if i else None)
            if row is not None:
                vib.append(row)
    if not trans or not vib:
        raise SystemExit(f"autopitch: {name}: too little singing to measure "
                         f"({len(trans)} transitions, {len(vib)} sustained notes)")
    iv = np.array([abs(t["interval"]) for t in trans])
    dur = np.array([t["dur"] for t in trans])
    ok = dur < 0.6
    b, a = np.polyfit(iv[ok], dur[ok], 1)
    crosses = [t["cross"] for t in trans if np.isfinite(t["cross"])]
    rates = [v["rate"] for v in vib if np.isfinite(v["rate"])]
    block = {
        "trans_a": round(float(max(a, 0.0)), 4),
        "trans_b": round(float(b), 6),
        "trans_min": round(float(max(MIN_DUR, np.percentile(dur[ok], 10))), 3),
        "trans_max": round(float(np.percentile(dur[ok], 90)), 3),
        "cross": round(float(np.median(crosses)), 3) if crosses else 0.0,
        "overshoot": round(float(np.median([t["over"] for t in trans])), 1),
        "vib_rate": round(float(np.median(rates)), 2) if rates else 0.0,
        "vib_extent": round(float(np.median([v["extent"] for v in vib])), 1) if rates else 0.0,
        "vib_ramp": round(float(np.clip(np.median([v["ramp"] for v in vib if np.isfinite(v["ramp"])] or [0.25]), 0.08, 0.5)), 3),
        "n_transitions": len(trans),
        "n_sustained": len(vib),
    }
    return block


def _audio(path):
    import soundfile as sf
    x, fs = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, fs


def _transition(tt, f0, a, b):
    gap = b["start"] - a["end"]
    if not (-0.02 <= gap <= 0.35):
        return None
    p0 = _med(tt, f0, a["end"] - 0.08, a["end"])
    p1 = _med(tt, f0, b["start"] + 0.08, b["start"] + 0.20)
    if p0 is None or p1 is None:
        return None
    iv = p1 - p0
    if abs(iv) < 40:
        return None
    seg = (tt >= a["end"] - 0.15) & (tt <= b["start"] + 0.30) & np.isfinite(f0)
    ts, cs = tt[seg], _cents(f0[seg])
    if len(ts) < 5:
        return None
    frac = (cs - p0) / iv
    lo, hi = (0.1, 0.9) if iv > 0 else (0.9, 0.1)
    if not (frac >= lo).any() or not (frac >= hi).any():
        return None
    t10 = ts[np.argmax(frac >= lo)]
    t90 = ts[np.argmax(frac >= hi)]
    dur = float(t90 - t10)
    if not (0 <= dur <= 0.6):
        return None
    near = None
    above = np.where(frac >= 0.5)[0] if iv > 0 else np.where(frac <= 0.5)[0]
    if len(above):
        k = above[0]
        if k > 0:
            cross = float(np.interp(0.5, [frac[k - 1], frac[k]], [ts[k - 1], ts[k]]) - b["start"])
        else:
            cross = float(ts[0] - b["start"])
    else:
        cross = np.nan
    win = (ts > t90) & (ts <= t90 + 0.15)
    over = float(np.max(np.abs(cs[win] - p1))) if win.sum() >= 3 else 0.0
    return dict(interval=iv, dur=dur, cross=cross, over=over)


def _vibrato(tt, f0, e, prev):
    if e["end"] - e["start"] < 0.6:
        return None
    seg = (tt >= e["start"]) & (tt <= e["end"]) & np.isfinite(f0)
    ts, cs = tt[seg], _cents(f0[seg])
    if len(ts) < 40:
        return None
    k = np.polyfit(ts - ts[0], cs, 1)
    res = cs - np.polyval(k, ts - ts[0])
    steady = float(np.median(_roll_rms(res, int(0.12 / HOP))[-24:]))
    ac = np.fft.rfft(res * np.hanning(len(res)))
    fr = np.fft.rfftfreq(len(res), HOP)
    band = (fr >= 3) & (fr <= 10)
    rate = float(fr[band][np.argmax(np.abs(ac[band]))]) if band.any() else np.nan
    # ramp-in from an estimated note start: the stretch plus the consonant gap
    # before it (the glide already carries pitch, so vibrato is read from there)
    gap = max(0.0, e["start"] - prev["end"]) if prev is not None else 0.2
    start = e["start"] - min(0.35, gap if gap > 0 else 0.2)
    seg0 = (tt >= start) & (tt <= e["end"]) & np.isfinite(f0)
    ramp = np.nan
    if seg0.sum() >= 40:
        ts0 = tt[seg0]
        res0 = _cents(f0[seg0]) - np.polyval(k, ts0 - ts[0])
        rms = _roll_rms(res0, int(0.12 / HOP))
        half = np.argmax(rms >= 0.5 * steady) if steady > 5 else 0
        ramp = float(ts0[half] - start)
    return dict(rate=rate, extent=2 * np.sqrt(2) * steady, ramp=ramp)


def stamp(profile_name, singing_name):
    """Measure a singing index and stamp the block into a voice profile."""
    from . import voiceprint
    prof = voiceprint.load(profile_name)
    block = measure(singing_name)
    prof.autopitch = block
    path = prof.save()
    print(f"autopitch {profile_name} <- singing {singing_name}: "
          + ", ".join(f"{k}={v}" for k, v in block.items() if not k.startswith("n_")))
    print(f"saved {path}")


def main(argv):
    import argparse
    p = argparse.ArgumentParser(prog="python -m nlsf.autopitch")
    p.add_argument("profile", help="voice profile name (nlsf/data/voices/<name>.json)")
    p.add_argument("--singing", required=True, help="singing index name (nlsf/data/singing/<name>.json)")
    a = p.parse_args(argv)
    stamp(a.profile, a.singing)


if __name__ == "__main__":
    main(sys.argv[1:])
