"""Resting nasal coupling and epilarynx (twang) from a voicebank's vowels.

Singers never seal the velum completely: a small velopharyngeal opening
couples the nose to every vowel (a pole-zero pair near F1, a broader F1,
damped low harmonics), and how much is part of a voice's identity. The
epilarynx tube just above the folds sets "twang": narrowing it raises the
singer's-formant cluster (2.5-3.5 kHz) and strengthens the source.

Both are voice-wide settings in prof.source ("velum", "epilarynx"), fitted
by analysis-by-synthesis on sung vowels: a grid over the two, scored by the
harmonic-shape error (periodic.compare) of rendered vowels against the
recordings, kept only if held-out samples agree. Nasal coupling affects each
vowel differently (relative to its F1), so the recording-chain EQ, which is
the same for every vowel, can't absorb it; the chain is refitted after.
"""
import numpy as np

from . import tonefit

VELUM_GRID = (0.0, 0.03, 0.06, 0.1, 0.15, 0.22, 0.3)     # cm^2
EPI_GRID = (0.2, 0.28, 0.38, 0.5, 0.65, 0.85)             # cm^2 (0.5 = the old fixed value)
BAND_SLACK = 1.1          # the band balance may not get worse than this


def _cost(pool, prof, src, rows):
    chunks = [rows[i::4] for i in range(4) if rows[i::4]]
    res = pool.map(tonefit._job, [(prof, src, c) for c in chunks])
    n = [len(c) for c in chunks]
    if not n:
        raise ValueError("nasal fit: no rows to fit")
    band = np.sqrt(sum(r[0] ** 2 * k for r, k in zip(res, n)) / sum(n))
    shape = sum(r[1] * k for r, k in zip(res, n)) / sum(n)
    return float(shape), float(band)


def fit(prof, samples, log=print):
    """Fit prof.source["velum"] and ["epilarynx"] in place. Returns a report."""
    from .parallel import pool as Pool
    fit_rows, check_rows = tonefit.targets(prof, samples)
    if len(fit_rows) < 4:
        log("  nasal/epilarynx: too few usable samples")
        return {}
    base = dict(prof.source)
    v0, e0 = float(base.get("velum", 0.0)), float(base.get("epilarynx", 0.5))
    with Pool() as pool:
        s_old, b_old = _cost(pool, prof, dict(base, velum=v0, epilarynx=e0), fit_rows)
        grid = {}
        for e in EPI_GRID:
            for v in VELUM_GRID:
                grid[(v, e)] = _cost(pool, prof, dict(base, velum=v, epilarynx=e), fit_rows)
        ok = {k: c for k, c in grid.items() if c[1] <= BAND_SLACK * b_old}
        (v, e), (s_new, b_new) = min(ok.items(), key=lambda kv: kv[1][0]) if ok else ((v0, e0), (s_old, b_old))
        cs_old, cb_old = _cost(pool, prof, dict(base, velum=v0, epilarynx=e0), check_rows)
        cs_new, cb_new = _cost(pool, prof, dict(base, velum=v, epilarynx=e), check_rows)
    keep = cs_new < cs_old and cb_new <= BAND_SLACK * cb_old
    log("  harmonic shape error by velum (rows) x epilarynx (columns):")
    log("          " + " ".join(f"{x:6.2f}" for x in EPI_GRID))
    for vv in VELUM_GRID:
        log(f"    {vv:5.2f} " + " ".join(f"{grid[(vv, ee)][0]:6.1f}" for ee in EPI_GRID))
    log(f"  velum {v0:.2f} -> {v:.2f} cm^2, epilarynx {e0:.2f} -> {e:.2f} cm^2: fit {s_old:.1f} -> "
        f"{s_new:.1f}, check {cs_old:.1f} -> {cs_new:.1f} (bands {cb_old:.1f} -> {cb_new:.1f} dB): "
        f"{'kept' if keep else 'rejected'}")
    if keep:
        prof.source["velum"] = v
        prof.source["epilarynx"] = e
    return dict(velum=(v0, v), epilarynx=(e0, e), fit=(s_old, s_new), check=(cs_old, cs_new),
                bands=(cb_old, cb_new), kept=bool(keep),
                grid={f"{a}/{b}": c for (a, b), c in grid.items()})
