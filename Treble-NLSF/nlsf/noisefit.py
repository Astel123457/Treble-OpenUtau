"""Fit a voice's breath noise: how much (aspiration gain) and how bright
(aspiration source corner), from the recordings' noise-to-harmonic ratios.

The recordings and our synthesis are measured the same way (hnsep.py, WORLD
by default), in bands from 1 to 8 kHz: below that WORLD reads a floor and
above it saturates, while on our own synthesis (where the true noise is known
by rendering with and without aspiration) it is within a few dB there. The
fitted vowel shapes are held fixed. Each candidate renders every anchor vowel
at its recordings' pitch.

Ratios from a separator are estimates, not ground truth.
"""
import numpy as np

from . import hnsep, vowels, vowelfit

FIT_LO, FIT_HI = 1000, 8000            # Hz: bands used for fitting
GAIN = (0.1, 30.0)                     # aspiration gain range (log)
CUTOFF = (1500.0, 12000.0)             # aspiration corner range, Hz (log). Below ~1.5 kHz
                                       # the noise piles up under the voice, where the fit (1-8 kHz)
                                       # can't see it (mint: +13 dB at 80-200 Hz)
SKIP = 0.12                            # s of each render's onset to skip


def fit_bands(fs=44100):
    return [i for i, (lo, hi) in enumerate(hnsep.bands(fs)) if lo >= FIT_LO and hi <= FIT_HI]


def nh_db(x, fs, f0, method):
    H, N = hnsep.band_powers(x, fs, f0, method)
    return 10 * np.log10((N + 1e-30) / (H + 1e-30))


def targets(samples, method="world", per_vowel=8):
    """{vowel: (median pitch, median N/H dB per band, n)} from recordings."""
    from scipy.signal import resample_poly
    out = {}
    for v, lst in samples.items():
        rows, pitches = [], []
        for x, fs, _ in lst:
            h = vowelfit.reference(x, fs)
            if h is None:
                continue
            if fs != 44100:
                x = resample_poly(x, 44100, fs)
            rows.append(nh_db(x, 44100, h.f0, method))
            pitches.append(h.f0)
            if len(rows) >= per_vowel:
                break
        if len(rows) >= 2:
            out[v] = (float(np.median(pitches)), np.median(rows, axis=0), len(rows))
    return out


def synth_nh(area, scale, source, f0, ref_f0, method="world"):
    x = vowelfit.render(area, scale, source, f0, ref_f0)[int(SKIP * 44100):]
    return nh_db(x, 44100, f0, method)


def _err_job(args):
    source, shapes, scale, tg, ref_f0, method = args
    idx = fit_bands()
    d = []
    for v, (f0, rec, _) in tg.items():
        syn = synth_nh(vowels.shape(shapes[v]), scale, source, f0, ref_f0, method)
        d.append(syn[idx] - rec[idx])
    d = np.array(d)
    return float(np.mean(d ** 2)), d.mean(axis=0)


def _src(base, z):
    g = GAIN[0] * (GAIN[1] / GAIN[0]) ** (1 / (1 + np.exp(-z[0])))
    c = CUTOFF[0] * (CUTOFF[1] / CUTOFF[0]) ** (1 / (1 + np.exp(-z[1])))
    return dict(base, aspiration=round(float(g), 4), asp_cutoff=round(float(c), 1))


def _z(source):
    out = []
    for val, (lo, hi) in ((source.get("aspiration", 1.0), GAIN),
                          (source.get("asp_cutoff") or 1000.0, CUTOFF)):
        s = np.clip(np.log(val / lo) / np.log(hi / lo), 1e-3, 1 - 1e-3)
        out.append(np.log(s / (1 - s)))
    return np.array(out)


def fit(prof, samples, log=print, method="world", budget=60):
    """Fit aspiration gain and corner for prof (in place). Returns a report."""
    from .parallel import pool as Pool
    anchors = prof.model.get("anchors") or list(prof.vowels)
    tg = targets({v: s for v, s in samples.items() if v in anchors}, method)
    if not tg:
        log("  no usable samples for the noise fit")
        return {}
    shapes = {v: prof.vowels[v] for v in tg}
    scale, ref_f0 = prof.tract_scale, prof.f0
    job = lambda src: (src, shapes, scale, tg, ref_f0, method)  # noqa: E731
    with Pool() as pool:
        before, bias0 = pool.map(_err_job, [job(prof.source)])[0]
        # coarse grid, then a coordinate search in log space around the best
        grid = [dict(prof.source, aspiration=g, asp_cutoff=c)
                for g in (0.5, 1.5, 4.0, 10.0, 25.0) for c in (1500.0, 2500.0, 4500.0, 8000.0)]
        res = pool.map(_err_job, [job(s) for s in grid])
        k = int(np.argmin([r[0] for r in res]))
        best_src, (best, bias) = grid[k], res[k]
        z, step, used = _z(best_src), 0.6, len(grid)
        while used < budget and step > 0.05:
            trials = [z + d for d in (np.array([step, 0]), np.array([-step, 0]),
                                      np.array([0, step]), np.array([0, -step]))]
            rr = pool.map(_err_job, [job(_src(prof.source, t)) for t in trials])
            used += len(trials)
            j = int(np.argmin([r[0] for r in rr]))
            if rr[j][0] < best:
                z, (best, bias) = trials[j], rr[j]
                best_src = _src(prof.source, z)
            else:
                step /= 2
    names = [f"{lo / 1000:g}-{hi / 1000:g}k" for i, (lo, hi) in enumerate(hnsep.bands(44100))
             if i in fit_bands()]
    log(f"  breath noise ({method}): N/H error {np.sqrt(before):.1f} -> {np.sqrt(best):.1f} dB rms"
        f"  (aspiration {prof.source.get('aspiration', 1.0)} -> {best_src['aspiration']}, "
        f"corner {prof.source.get('asp_cutoff') or 1000.0:g} -> {best_src['asp_cutoff']:g} Hz)")
    log("  mean synth - recorded N/H by band " + ", ".join(names) + ": before "
        + " ".join(f"{x:+.0f}" for x in bias0) + " dB, after " + " ".join(f"{x:+.0f}" for x in bias))
    report = dict(method=method, before_rms_db=float(np.sqrt(before)), after_rms_db=float(np.sqrt(best)),
                  bias_before=bias0.tolist(), bias_after=bias.tolist(), bands=names,
                  source_before={k: prof.source.get(k) for k in ("aspiration", "asp_cutoff")},
                  source_after={k: best_src[k] for k in ("aspiration", "asp_cutoff")})
    prof.source = best_src
    return report
