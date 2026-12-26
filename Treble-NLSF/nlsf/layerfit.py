"""Per-pitch-layer fits of a voice profile, and a dataset for learned models.

A real voice changes with pitch: F1 rises (jaw opening, vowel adjustment)
and the source changes, which one fitted shape and source can't follow
(tools/pitch_trend.py measured it on a multi-pitch bank). Banks recorded at
several pitches let each layer be fitted on its own:

* folders are grouped into layers by measured pitch (within a semitone);
* each layer starts from the profile, picks the register that matches its
  recordings better while holding pitch, refines the vowel shapes and the
  glottal settings by analysis-by-synthesis (vowelfit.py), and adds the
  inverse-filtered source fit (sourcefit.py) where that is reliable;
* the profile stores the layers; singing interpolates between them by each
  vowel's pitch (vowels.params_at, score.layer_source).

Every layer x vowel fit is also written as one example to
nlsf/data/fits/<profile>.jsonl: the recorded evidence (harmonic envelope by
harmonic number, confidence, pitch, vowel, source descriptors) next to the
fitted parameters in the bounded fitting coordinates. That is the input ->
output pairing a learned inverse model ("given this sound, what tract and
source?") can be trained on, so the dataset grows with every voiceprint.
"""
import copy
import glob
import json
import os

import numpy as np

from . import glottal, vowels, vowelfit

FITS = os.path.join(os.path.dirname(__file__), "data", "fits")
GROUP_SEMITONES = 1.0
LAYER_SOURCE_KEYS = (("adduction", -0.03, 0.09, False), ("taper", 0.0005, 0.015, True),
                     ("lung", 0.5, 2.2, True))      # not hf_loss: it is voice-wide


def folders(bank):
    out = []
    for oto in sorted(glob.glob(os.path.join(bank, "**", "oto.ini"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(oto), bank)
        out.append("" if rel == "." else rel)
    return out


def discover(bank, prof, per_vowel=12, log=print):
    """[(f0, samples)] pitch layers of a bank: folders grouped by measured pitch."""
    from . import voiceprint as VP
    anchors = set(prof.model.get("anchors") or prof.measured)
    found = []
    for b in VP.banks(bank):                 # labelled singing: layers by pitch band
        if str(b).startswith("singing:"):
            from . import singdata
            name, part, _ = singdata.parse_source(b)
            for lo, hi in singdata.pitch_bins(name, part):
                s = VP.collect(f"singing:{name}:{part}@{lo:.1f}-{hi:.1f}", None, per_vowel)
                s = {v: lst for v, lst in s.items() if v in anchors}
                f0s = [h.f0 for lst in s.values() for x, fs, _ in lst[:4]
                       for h in [vowelfit.reference(x, fs)] if h is not None]
                if len(s) >= 3 and len(f0s) >= 4:
                    found.append((float(np.median(f0s)), f"singing {lo:.0f}-{min(hi, 2000):.0f} Hz", s))
    for b, fo in ((b, fo) for b in VP.banks(bank) if not str(b).startswith("singing:")
                  for fo in folders(b)):
        if not fo or not VP.normal_quality(fo):
            continue
        s = VP.collect(b, os.sep + fo + os.sep, per_vowel) or VP.collect(b, fo, per_vowel)
        s = {v: lst for v, lst in s.items() if v in anchors}
        f0s = [h.f0 for lst in s.values() for x, fs, _ in lst[:4]
               for h in [vowelfit.reference(x, fs)] if h is not None]
        if len(s) >= 3 and len(f0s) >= 4:
            label = fo if len(VP.banks(bank)) == 1 else f"{os.path.basename(b.rstrip('/'))}/{fo}"
            found.append((float(np.median(f0s)), label, s))
    found.sort(key=lambda r: r[0])
    layers = []
    for f0, fo, s in found:
        if layers and 12 * np.log2(f0 / layers[-1]["f0s"][0]) <= GROUP_SEMITONES:
            L = layers[-1]
            L["f0s"].append(f0)
            L["folders"].append(fo)
            for v, lst in s.items():
                L["samples"].setdefault(v, []).extend(lst)
        else:
            layers.append(dict(f0s=[f0], folders=[fo], samples={v: list(l) for v, l in s.items()}))
    for L in layers:
        L["f0"] = float(np.median(L["f0s"]))
        log(f"  layer {L['f0']:5.0f} Hz: {', '.join(L['folders'])} "
            f"({sum(len(v) for v in L['samples'].values())} vowel samples)")
    return layers


def _register_errors(lp, samples):
    """{register: harmonic error} for this layer; inf where the register
    doesn't hold its pitch."""
    from .voiceprint import holds_pitch
    out = {}
    for r in (0.0, 1.0):
        src = dict(lp.source, register=r)
        errs = []
        for v, lst in samples.items():
            refs = vowelfit.references(lst)
            if refs:
                errs.append(vowelfit.error(vowels.shape(lp.vowels[v]), lp.tract_scale, src,
                                           vowelfit.group(refs), lp.f0))
        # every vowel must hold its pitch in this register (checking only the
        # first let chest win up to E5 for tarou, cracking its /i/ and /u/)
        ok = True
        for v, lst in samples.items():
            refs = vowelfit.references(lst)
            if v in lp.vowels and refs:
                f0 = float(np.median([h.f0 for h in refs]))
                if holds_pitch(vowels.shape(lp.vowels[v]), lp.tract_scale, f0, src) < 0.9:
                    ok = False
                    break
        out[r] = float(np.mean(errs)) if (errs and ok) else np.inf
    return out


def assign_registers(errs):
    """One switch point: chest up to it, falsetto above, chosen to minimise
    the summed error over all layers (a voice doesn't flip register from one
    pitch layer to the next)."""
    n = len(errs)
    best = None
    for k in range(n + 1):              # layers [0, k) chest, [k, n) falsetto
        c = sum(e[0.0] for e in errs[:k]) + sum(e[1.0] for e in errs[k:])
        if np.isfinite(c) and (best is None or c < best[0]):
            best = (c, k)
    k = best[1] if best else n
    return [0.0] * k + [1.0] * (n - k)


def _pick_register(lp, samples, log):
    """The register whose synthesis matches this layer's harmonics better,
    among those that hold their pitch."""
    from .voiceprint import holds_pitch
    best = None
    for r in (0.0, 1.0):
        src = dict(lp.source, register=r)
        errs = []
        for v, lst in samples.items():
            refs = vowelfit.references(lst)
            if refs:
                errs.append(vowelfit.error(vowels.shape(lp.vowels[v]), lp.tract_scale, src,
                                           vowelfit.group(refs), lp.f0))
        v0 = next(iter(samples))
        f0 = float(np.median([h.f0 for h in vowelfit.references(samples[v0])] or [lp.f0]))
        ok = holds_pitch(vowels.shape(lp.vowels[v0]), lp.tract_scale, f0, src) >= 0.9
        e = float(np.mean(errs)) if errs else np.inf
        if ok and (best is None or e < best[1]):
            best = (r, e)
    return best[0] if best else float(lp.source.get("register", 0.0))


def _examples(prof_name, bank, L, lp, samples, report):
    """Training examples: recorded evidence -> fitted parameters."""
    from . import voiceprint as VP
    rows = []
    for v, lst in samples.items():
        refs = vowelfit.references(lst)
        if not refs:
            continue
        n = min(len(h.db) for h in refs)
        n = min(n, 40)
        db = np.median([h.db[:n] for h in refs], axis=0)
        conf = np.median([h.confidence[:n] for h in refs], axis=0)
        desc = []
        for x, fs, _ in lst[:8]:
            h = vowelfit.reference(x, fs)
            if h is not None:
                d = glottal.descriptors(x, fs, h.f0, skip=0.0)
                if d:
                    desc.append((d["naq"], d["h1h2"]))
        rows.append(dict(
            profile=prof_name, bank=",".join(os.path.basename(b.rstrip("/")) for b in VP.banks(bank)),
            layer_f0=L["f0"],
            folders=L["folders"], vowel=v, f0=float(np.median([h.f0 for h in refs])),
            tract_scale=lp.tract_scale,
            harmonics_db=[round(float(x), 2) for x in db], confidence=[round(float(x), 3) for x in conf],
            naq=float(np.median([d[0] for d in desc])) if desc else None,
            h1h2=float(np.median([d[1] for d in desc])) if desc else None,
            shape_z=[round(float(z), 4) for z in vowels._from_params(lp.vowels[v])],
            shape=lp.vowels[v], source={k: lp.source.get(k) for k in
                                        ("adduction", "taper", "lung", "register", "aspiration", "hf_loss")},
            fit_error=report.get(v, {}).get("rounds", [{}])[-1].get("check")))
    return rows


# per-pitch source settings follow a straight line over log pitch: value at
# the layers' middle pitch plus a slope per octave. Fitted per layer they
# jumped from layer to layer (tarou: pressed and nearly silent at 263 Hz,
# loose and loud at 275 Hz), absorbing fit noise and recording-session
# differences that are not the voice.
TREND_KEYS = (("adduction", -0.03, 0.09, False, 0.03), ("taper", 0.0005, 0.015, True, 1.0),
              ("lung", 0.5, 2.2, True, 0.7))      # (name, lo, hi, log, max slope per octave)
QUIET_DB = 10.0      # a layer may be at most this much quieter than the profile's own source


def _trend_src(base, z, f0, f_mid):
    """Source settings at f0 from trend coordinates z (level, slope per key)."""
    out = dict(base)
    octs = np.log2(f0 / f_mid)
    for i, (k, lo, hi, lg, smax) in enumerate(TREND_KEYS):
        s = 1 / (1 + np.exp(-z[2 * i]))
        mid = np.log(lo) + s * np.log(hi / lo) if lg else lo + s * (hi - lo)
        slope = smax * np.tanh(z[2 * i + 1])
        v = mid + slope * octs
        out[k] = round(float(np.clip(np.exp(v) if lg else v, lo, hi)), 5)
    return out


def _trend_z(src):
    z = []
    for k, lo, hi, lg, _ in TREND_KEYS:
        x = src.get(k, {"adduction": 0.02, "taper": 0.002, "lung": 1.0}[k])
        s = np.clip(np.log(x / lo) / np.log(hi / lo) if lg else (x - lo) / (hi - lo), 1e-3, 1 - 1e-3)
        z += [float(np.log(s / (1 - s))), 0.0]
    return np.array(z)


def _level_db(shape, scale, src, f0, ref_f0):
    x = vowelfit.render(vowels.shape(shape), scale, dict(src, aspiration=0.0), f0, ref_f0)
    x = x[int(0.15 * 44100):]
    return 10 * np.log10(np.mean(x ** 2) + 1e-30)


def _layer_cost_job(args):
    """One layer's harmonic error under a source, plus a penalty if it is
    much quieter than the profile's own source there (near silence)."""
    src, shapes, scale, groups, ref_f0, f0, ref_db = args
    e = float(np.mean([vowelfit.error(vowels.shape(shapes[v]), scale, src, groups[v], ref_f0)
                       for v in groups]))
    v0 = next(iter(groups))
    db = _level_db(shapes[v0], scale, src, f0, ref_f0)
    return e + 5.0 * max(0.0, ref_db - db - QUIET_DB) ** 2


# ---- larynx height / pharynx length over pitch ---------------------------
# Singers' larynx and pharynx move with pitch (the larynx rises, the pharynx
# shortens and narrows going up, unless trained not to), which moves every
# vowel's formants together. A straight line over log pitch of the pharynx
# proportion (tract.warp), fitted on all layers at once with the voice's
# pooled vowel positions held fixed, takes that common movement, so each
# layer's own vowel refit only has to explain what is left: positions stay
# nearer their canonical places and pronunciation stays put across pitch.
PHARYNX_LEVELS = (-0.12, -0.06, 0.0, 0.06, 0.12)          # log offset at the mid pitch
PHARYNX_SLOPES = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)   # log change per octave
PHARYNX_RANGE = (0.6, 1.4)
PHARYNX_PRIOR = 0.03       # share of the error a full-range level or slope costs


def pharynx_at(base, level, slope, f0, f_mid):
    return float(np.clip(base * np.exp(level + slope * np.log2(f0 / f_mid)), *PHARYNX_RANGE))


def _pharynx_job(args):
    src, shapes, scale, groups, ref_f0 = args
    return float(np.mean([vowelfit.error(vowels.shape(shapes[v]), scale, src, groups[v], ref_f0)
                          for v in groups]))


def fit_pharynx(prof, layer_data, regs, pool, log=print):
    """(level, slope, f_mid) of the pharynx-proportion trend over pitch."""
    f_mid = float(np.exp(np.mean(np.log([d["f0"] for d in layer_data]))))
    base = float(prof.source.get("pharynx", 1.0))
    cands = [(a, b) for a in PHARYNX_LEVELS for b in PHARYNX_SLOPES]
    jobs = []
    for a, b in cands:
        for d, r in zip(layer_data, regs):
            src = dict(prof.source, register=r, pharynx=pharynx_at(base, a, b, d["f0"], f_mid))
            jobs.append((src, prof.vowels, prof.tract_scale, d["groups"], prof.f0))
    res = np.array(pool.map(_pharynx_job, jobs, chunksize=1)).reshape(len(cands), len(layer_data))
    err = res.mean(1)
    e0 = err[cands.index((0.0, 0.0))]
    cost = err + PHARYNX_PRIOR * e0 * np.array(
        [(a / max(PHARYNX_LEVELS)) ** 2 + (b / max(PHARYNX_SLOPES)) ** 2 for a, b in cands])
    k = int(np.argmin(cost))
    a, b = cands[k]
    lo, hi = (pharynx_at(base, a, b, d["f0"], f_mid) for d in (layer_data[0], layer_data[-1]))
    log(f"  pharynx over pitch: error {e0:.1f} -> {err[k]:.1f}; x{lo / base:.2f} at "
        f"{layer_data[0]['f0']:.0f} Hz .. x{hi / base:.2f} at {layer_data[-1]['f0']:.0f} Hz "
        f"(level {a:+.2f}, slope {b:+.2f}/octave)")
    return a, b, f_mid


def fit_trend(prof, layer_data, regs, pool, log=print, budget=80):
    """Joint straight-line source trends over all layers."""
    f_mid = float(np.exp(np.mean(np.log([d["f0"] for d in layer_data]))))
    ref = []
    for d, r in zip(layer_data, regs):
        v0 = next(iter(d["groups"]))
        ref.append(_level_db(d["shapes"][v0], prof.tract_scale,
                             dict(prof.source, register=r, pharynx=d.get("pharynx", prof.source.get("pharynx", 1.0))),
                             d["f0"], prof.f0))

    def cost_many(zs):
        jobs, idx = [], []
        for j, z in enumerate(zs):
            for d, r, rdb in zip(layer_data, regs, ref):
                src = dict(_trend_src(prof.source, z, d["f0"], f_mid), register=r)
                if "pharynx" in d:
                    src["pharynx"] = d["pharynx"]
                jobs.append((src, d["shapes"], prof.tract_scale, d["groups"], prof.f0, d["f0"], rdb))
                idx.append(j)
        res = pool.map(_layer_cost_job, jobs)
        out = np.zeros(len(zs))
        for j, e in zip(idx, res):
            out[j] += e / len(layer_data)
        return out

    z = _trend_z(prof.source)
    best = cost_many([z])[0]
    first, step, used = best, 0.5, 1
    while used < budget and step > 0.05:
        trials = []
        for i in range(len(z)):
            for sg in (1, -1):
                t = z.copy()
                t[i] += sg * step
                trials.append(t)
        c = cost_many(trials)
        used += len(trials)
        k = int(np.argmin(c))
        if c[k] < best:
            z, best = trials[k], c[k]
        else:
            step /= 2
    lines = []
    for i, (k, *_r) in enumerate(TREND_KEYS):
        a = _trend_src(prof.source, z, f_mid / 2, f_mid)[k]
        b = _trend_src(prof.source, z, f_mid * 2, f_mid)[k]
        lines.append(f"{k} {a:g} -> {b:g}")
    log(f"  source trend over pitch: error {first:.1f} -> {best:.1f}; an octave below -> above "
        f"{f_mid:.0f} Hz: " + ", ".join(lines))
    return z, f_mid


def fit(prof, bank, log=print, budget=200):
    """Fit prof's pitch layers from bank (in place). Returns the report."""
    from .voiceprint import _jsonable
    log("finding pitch layers ...")
    layers = discover(bank, prof, log=log)
    if len(layers) < 2:
        log("  fewer than two pitch layers: nothing to fit per pitch")
        return {}
    os.makedirs(FITS, exist_ok=True)
    out, examples, rep_all = [], [], {}
    base = copy.deepcopy(prof)
    base.layers = []
    errs = [_register_errors(base, L["samples"]) for L in layers]
    regs = assign_registers(errs)
    log("registers by layer: " + ", ".join(f"{L['f0']:.0f} {'F' if r else 'C'}" for L, r in zip(layers, regs)))
    from .parallel import pool as Pool
    # 0. the pharynx proportion as a trend over pitch (larynx height)
    for L in layers:
        L["groups"] = {v: vowelfit.group(vowelfit.references(lst)) for v, lst in L["samples"].items()
                       if v in prof.vowels and len(vowelfit.references(lst)) >= 2}
    with Pool() as pool:
        pa, pb, pf = fit_pharynx(prof, [dict(f0=L["f0"], groups=L["groups"]) for L in layers], regs, pool, log)
    base_ph = float(prof.source.get("pharynx", 1.0))
    for L in layers:
        L["pharynx"] = pharynx_at(base_ph, pa, pb, L["f0"], pf)
    # 1. each layer's vowels under the profile's source (its register)
    fitted, reports = [], []
    for L, reg in zip(layers, regs):
        log(f"layer {L['f0']:.0f} Hz ({'falsetto' if reg else 'chest'}, pharynx x{L['pharynx']:.2f}):")
        lp = copy.deepcopy(base)
        lp.source = dict(prof.source, register=reg, pharynx=L["pharynx"])
        r = vowelfit.refine(lp, L["samples"], log, budget=budget, rounds=1, source_budget=0)
        fitted.append(lp)
        reports.append(r)
    # 2. the source as straight-line trends over pitch, jointly
    data = []
    for L, lp in zip(layers, fitted):
        groups = {v: vowelfit.group(vowelfit.references(lst)) for v, lst in L["samples"].items()
                  if v in lp.vowels and len(vowelfit.references(lst)) >= 2}
        data.append(dict(f0=L["f0"], shapes=lp.vowels, groups=groups, pharynx=L["pharynx"]))
    with Pool() as pool:
        z, f_mid = fit_trend(prof, data, regs, pool, log)
    # 3. each layer's vowels again, under its trend source
    for L, lp, reg, r0 in zip(layers, fitted, regs, reports):
        lp.source = dict(_trend_src(prof.source, z, L["f0"], f_mid), register=reg, pharynx=L["pharynx"])
        log(f"layer {L['f0']:.0f} Hz, vowels under the trend source:")
        r = vowelfit.refine(lp, L["samples"], log, budget=budget // 2, rounds=1, source_budget=0)
        anchors = [v for v in L["samples"] if v in lp.vowels]
        out.append(dict(f0=L["f0"], folders=L["folders"],
                        source={k: lp.source.get(k) for k in ("adduction", "taper", "lung", "register",
                                                             "aspiration", "pharynx")},
                        vowels={v: lp.vowels[v] for v in anchors}))
        examples += _examples(prof.name, bank, L, lp, L["samples"], r)
        rep_all[f"{L['f0']:.0f}"] = _jsonable(dict(vowels=r0, vowels_trend=r))
    prof.model["source_trend"] = dict(z=[float(x) for x in z], f_mid=f_mid)
    prof.model["pharynx_trend"] = dict(level=pa, slope=pb, f_mid=pf, base=base_ph)
    prof.layers = out
    path = os.path.join(FITS, f"{prof.name}.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps(_jsonable(e), ensure_ascii=False) + "\n")
    log(f"{len(out)} layers stored; {len(examples)} training examples written to {path}")
    prof.refinement = dict(prof.refinement or {}, layers=rep_all)
    return rep_all
