"""Voices from a colour: a hex code (#RRGGBB) becomes a voice profile.

No recordings: a voice here is a handful of physical settings, so making a
new one means choosing them. The colour is read in HSV:

  saturation  masculine (0) -> feminine (1): vocal tract length, the
              pharynx's share of it, the usual pitch, a little more breath
  value       tone, dark (0) -> bright (1): breathy, soft-closing folds
              and lossy walls -> pressed, quickly closing folds, low loss
  hue         who it is: everything that tells two voices of the same size
              and tone apart (vowel-space quirks, the epilarynx ring,
              nasal leak, piriform sinuses, small size and pitch offsets)

Each "who" setting is a smooth loop over the hue circle (a few sinusoids
with fixed phases), so neighbouring hues are similar voices and the same
code is always the same voice: share the code, get the voice.

Every setting stays inside the range real voices span (the voiceprinted
profiles: tract 0.80-1.02 x 17.5 cm, adduction -0.035..0.034, taper
0.0007..0.009, hf_loss 0.03..0.6) and the result goes through the same
stability map a voiceprint does.

    python -m nlsf.generate "#AC3BA0" [--name NAME] [--no-check] [--demo] [--install]
                                        (--install: also an OpenUtau bank)
    python -m nlsf.generate --grid               # out/generate/grid_*.wav
"""
import colorsys
import os
import re
import sys

import numpy as np

# fixed for good: changing these changes what every shared code sounds like
GEN_VERSION = 1
_PHASES = np.random.default_rng(20261114).uniform(0, 2 * np.pi, (16, 3))
_HARM = (1, 2, 3)

# masculine -> feminine (saturation)
TRACT = (1.02, 0.83)          # x 17.5 cm
TRACT_RANGE = (0.80, 1.04)    # never outside what the voiceprinted voices span
PHARYNX = (0.82, 0.92)        # pharynx proportion (tract.warp): men's is longer
F0 = (140.0, 280.0)           # Hz, the voice's middle (layers, passaggio)
BREATH_FEM = 0.35             # aspiration x (1 + this) at fully feminine
# tone: dark/breathy -> bright/pressed (value)
ADDUCTION = (0.03, -0.035)    # cm^2 rest area (negative presses)
TAPER = (0.008, 0.0015)       # cm (log-interpolated)
ASPIRATION = (3.0, 0.6)       # (log-interpolated)
HF_LOSS = (0.55, 0.12)
LUNG = (1.0, 1.6)
ASP_CUTOFF = (2000.0, 7000.0)  # Hz (log-interpolated)
# who (hue): standard deviations of the per-voice offsets
SD = dict(tract=0.03, pharynx=0.03, f0=0.12, hf_loss=0.05, wall=0.10, lung=0.08,
          epilarynx=0.12, velum=0.012, pir_area=0.25, pir_len=0.12,
          v_front=0.035, v_open=0.035, v_spread=0.10, v_round=0.08, v_jitter=0.025)


def parse_hex(code):
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", code.strip())
    if not m:
        raise ValueError(f"not a colour code: {code!r} (expected #RRGGBB)")
    h = m.group(1).upper()
    return "#" + h, tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def axes(code):
    """(fem 0..1, tone 0..1, hue 0..1) of a colour code."""
    _, (r, g, b) = parse_hex(code)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return s, v, h


def _who(hue, k):
    """The k-th per-voice offset at this hue: unit variance, smooth in hue."""
    ph = _PHASES[k]
    return float(np.sqrt(2.0 / len(_HARM)) * sum(np.sin(2 * np.pi * n * hue + p) for n, p in zip(_HARM, ph)))


def _lerp(a, b, t):
    return a + (b - a) * t


def _loglerp(a, b, t):
    return float(np.exp(_lerp(np.log(a), np.log(b), t)))


REAL_W = 0.5                  # base vowels: this share real voiceprints, the rest textbook chart
BASE = os.path.join(os.path.dirname(__file__), "data", "generate_base.json")
_BASE = None


def base_vowels():
    """The starting vowel positions: the mean chart position over the
    voiceprinted voices (frozen in data/generate_base.json; the textbook
    chart's Japanese e and o are far too close: F1 ~500 Hz where the real
    voices have 620-890 Hz)."""
    global _BASE
    if _BASE is None:
        import json
        from . import vowels
        with open(BASE, encoding="utf-8") as fh:
            real = json.load(fh)["vowels"]
        _BASE = {}
        for k, p in real.items():
            c = vowels.canonical_position(k)
            _BASE[k] = {q: (1 - REAL_W) * c[q] + REAL_W * p[q] for q in p}
    return _BASE


def settings(code):
    """Every physical setting of the voice for this code (a flat dict)."""
    fem, tone, hue = axes(code)
    z = {k: _who(hue, i) for i, k in enumerate(SD)}
    s = {}
    s["tract_scale"] = float(np.clip(_lerp(*TRACT, fem) * np.exp(SD["tract"] * z["tract"]), *TRACT_RANGE))
    s["pharynx"] = _lerp(*PHARYNX, fem) + SD["pharynx"] * z["pharynx"]
    s["f0"] = _loglerp(*F0, fem) * 2 ** (SD["f0"] * z["f0"])
    s["adduction"] = _lerp(*ADDUCTION, tone)
    s["taper"] = _loglerp(*TAPER, tone)
    s["aspiration"] = _loglerp(*ASPIRATION, tone) * (1 + BREATH_FEM * fem)
    s["hf_loss"] = float(np.clip(_lerp(*HF_LOSS, tone) + SD["hf_loss"] * z["hf_loss"], 0.02, 0.6))
    s["wall"] = float(np.clip(SD["wall"] * z["hf_loss"], 0.0, 0.9))
    s["lung"] = _lerp(*LUNG, tone) * np.exp(SD["lung"] * z["lung"])
    s["asp_cutoff"] = _loglerp(*ASP_CUTOFF, tone)
    s["epilarynx"] = float(np.clip(0.55 + SD["epilarynx"] * z["epilarynx"], 0.35, 0.8))
    s["velum"] = float(np.clip(0.015 + SD["velum"] * z["velum"], 0.0, 0.04))
    s["piriform"] = dict(area=round(0.5 * np.exp(SD["pir_area"] * z["pir_area"]), 3),
                         length=round(2.0 * np.exp(SD["pir_len"] * z["pir_len"]), 3))
    s["vowel_space"] = dict(front=SD["v_front"] * z["v_front"], open=SD["v_open"] * z["v_open"],
                            spread=float(np.exp(SD["v_spread"] * z["v_spread"])),
                            round=SD["v_round"] * z["v_round"])
    s["axes"] = dict(feminine=round(fem, 3), tone=round(tone, 3), hue=round(hue, 3))
    return {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()}


def vowel_shapes(code, s=None):
    """Chart positions of every vowel: the canonical ones moved by this
    voice's vowel-space shift and spread, rounding habit and small per-vowel
    quirks (seeded by the hue, so also fixed per code)."""
    s = s or settings(code)
    vs = s["vowel_space"]
    hue = s["axes"]["hue"]
    rng = np.random.default_rng(int(round(hue * 3600)) + 7919 * GEN_VERSION)
    out = {}
    for sym, p in base_vowels().items():
        j = rng.normal(0, SD["v_jitter"], 2)
        f = 0.5 + (p["front"] - 0.5) * vs["spread"] + vs["front"] + j[0]
        o = 0.5 + (p["open"] - 0.5) * vs["spread"] + vs["open"] + j[1]
        r = p["round"] + (vs["round"] if p["round"] > 0.5 else 0.5 * vs["round"])
        c = lambda x: float(np.clip(x, 0.02, 0.98))  # noqa: E731
        out[sym] = dict(front=round(c(f), 4), open=round(c(o), 4), round=round(c(r), 4))
    return out


def profile(code, name=None):
    from .voiceprint import Profile
    hexcode, _ = parse_hex(code)
    s = settings(hexcode)
    source = {k: s[k] for k in ("adduction", "taper", "aspiration", "lung", "hf_loss", "asp_cutoff",
                                "pharynx", "epilarynx", "velum", "piriform")}
    source["register"] = 0.0
    name = name or "gen_" + hexcode[1:].lower()
    return Profile(name, s["tract_scale"], vowel_shapes(hexcode, s), source, s["f0"],
                   refinement=dict(generated=dict(code=hexcode, version=GEN_VERSION, settings=s)))


def random_hue_code(code, rng=None):
    """The same position on the pad (masculine/feminine, tone) with a new hue."""
    import random
    fem, tone, _ = axes(code)
    h = (rng or random).random()
    r, g, b = colorsys.hsv_to_rgb(h, fem, tone)
    return "#%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))


def code_of(fem, tone, hue):
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, min(max(fem, 0), 1), min(max(tone, 0), 1))
    return "#%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))


def describe(prof):
    s = prof.refinement["generated"]["settings"]
    ax = s["axes"]
    return (f"{prof.refinement['generated']['code']}: feminine "
            f"{ax['feminine']:.2f}, tone {ax['tone']:.2f}, hue {ax['hue']:.2f} | "
            f"tract {17.5 * prof.tract_scale:.1f} cm, pitch ~{prof.f0:.0f} Hz, pharynx {s['pharynx']:.2f}, "
            f"adduction {s['adduction']:+.3f}, aspiration {s['aspiration']:.2f}, hf_loss {s['hf_loss']:.2f}, "
            f"epilarynx {s['epilarynx']:.2f}, velum {s['velum']:.3f}")


# a short test phrase around the voice's own pitch (MIDI offsets from it)
# (Japanese vowels as the OpenUtau bridge sings them: enunu.JA_VOWELS)
DEMO = [(0, 1, 's a_"'), (2, 1, "k M"), (4, 2, '4 a_"'), (0, 1, "m i"), (-3, 1, "n e_o"),
        (0, 2, "h o_o"), (None, 1, ""), (5, 1, 'a_"'), (4, 1, "i"), (2, 1, "M"), (0, 1, "e_o"), (-1, 2, "o_o")]
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def demo_score(prof, named=True):
    """The test phrase as a score; named=False leaves the profile out (pass
    the Profile itself to score.compile_score as default_profile)."""
    base = int(round(69 + 12 * np.log2(prof.f0 / 440.0))) - 2
    lines = ["bpm 96", (f"voice profile={prof.name} lock=on" if named else "voice lock=on"), "vibrato depth=20 rate=5.4 delay=0.35", "port 60"]
    for off, beats, ph in DEMO:
        if off is None:
            lines.append(f"r   {beats}")
            continue
        m = base + off
        lines.append(f"{NOTE[m % 12]}{m // 12 - 1}  {beats}   {ph}")
    return "\n".join(lines) + "\n"


def demo(prof, out_dir="out/generate"):
    import soundfile as sf
    from .score import render_score
    audio, fs, _ = render_score(demo_score(prof))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{prof.name}.wav")
    sf.write(path, audio / (np.max(np.abs(audio)) or 1.0) * 0.9, fs)
    return path, audio, fs


GRID = ["#808080", "#FFFFFF", "#404040",                     # masculine: mid, bright, dark
        "#AC3BA0", "#FF66CC", "#6A1B9A",                     # Vocoflex's example, bright, dark fem
        "#3B7FAC", "#3BAC5A", "#ACA03B", "#AC3B3B",          # same size/tone, other hues
        "#B0C4DE", "#2E8B57"]


def main(argv):
    from . import voiceprint as VP
    if "--grid" in argv:
        import soundfile as sf
        parts, fs = [], None
        for code in GRID:
            prof = profile(code)
            prof.save()
            print(describe(prof), flush=True)
            path, a, fs = demo(prof)
            parts += [a / (np.max(np.abs(a)) or 1) * 0.8, np.zeros(int(0.6 * fs))]
        sf.write("out/generate/grid.wav", np.concatenate(parts), fs)
        print("wrote out/generate/grid.wav (the codes in order: " + " ".join(GRID) + ")")
        return
    code = argv[0]
    name = argv[argv.index("--name") + 1] if "--name" in argv else None
    prof = profile(code, name)
    print(describe(prof))
    if "--no-check" not in argv:
        VP.stability_map(prof)
    path = prof.save()
    print(f"saved {path}")
    if "--demo" in argv:
        print(f"wrote {demo(prof)[0]}")
    if "--install" in argv:                      # add to OpenUtau's list (data/banks.txt)
        from . import enunu
        enunu.add_to_bank_list(prof.name)
        enunu.sync_banks()


if __name__ == "__main__":
    main(sys.argv[1:])
