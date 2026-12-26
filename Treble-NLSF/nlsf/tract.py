"""Vocal tract geometry: area functions, vowel presets and impedance analysis.

The supraglottal tract is 44 sections from glottis (index 0) to lips (index 43).
The first 8 sections are the epilarynx tube, whose area Ae is the paper's
main coupling parameter.
"""
import numpy as np

from .constants import (A_SUB, A_TRACT, C, N_EPI, N_NASAL, N_SUB, N_SUPRA,
                        RHO, SECTION_LEN)

SECTION_POS = (np.arange(N_SUPRA) + 0.5) * SECTION_LEN   # cm above glottis
TRACT_LEN = N_SUPRA * SECTION_LEN


def subglottal_areas(area=A_SUB):
    """Uniform trachea, lungs at index 0, glottis at index N_SUB-1."""
    return np.full(N_SUB, float(area))


def nasal_areas():
    """Nasal tract from velopharyngeal port (index 0) to nostrils.

    A smoothed version of the profiles in Dang, Honda & Suzuki (1994) and
    Story's tube models: nasopharynx ~1.5 cm^2 widening to ~3 cm^2 in the
    main cavity, narrowing to ~1 cm^2 at the two nostrils combined. Index 0
    is overwritten at run time by the velum opening.
    """
    x = np.linspace(0, 1, N_NASAL)
    A = 1.5 + 1.6 * np.sin(np.pi * np.clip(x / 0.85, 0, 1)) ** 1.5
    A[x > 0.8] = np.interp(x[x > 0.8], [0.8, 1.0], [A[x <= 0.8][-1], 0.9])
    return A


def area_function(epilarynx=0.5, base=A_TRACT, pharynx=None,
                  constrictions=(), lips=None, lip_len=1.2, pharynx_end=7.5):
    """Build a 44-section supraglottal area function.

    epilarynx      area of the first 8 sections (Ae).
    base           default cavity area.
    pharynx        optional area for the region just above the epilarynx,
                   blending into `base` over the 3 cm before pharynx_end.
    constrictions  iterable of (centre_cm, area, width_cm). Each one pulls the
                   log-area smoothly toward `area` with a raised-cosine
                   profile, like a tongue body.
    lips           area of the last lip_len cm (None keeps base).
    """
    logA = np.full(N_SUPRA, np.log(base))
    x = SECTION_POS
    if pharynx is not None:
        w = np.clip((pharynx_end - x) / 3.0, 0, 1)  # blend pharynx into oral
        logA = w * np.log(pharynx) + (1 - w) * logA
    for centre, amin, width in constrictions:
        d = np.abs(x - centre) / (width / 2)
        bump = np.where(d < 1, 0.5 * (1 + np.cos(np.pi * d)), 0.0)
        target = np.log(amin)
        logA = logA + bump * (target - logA)
    A = np.exp(logA)
    if lips is not None:
        A[x > TRACT_LEN - lip_len] = lips
    A[:N_EPI] = epilarynx
    return A


# Legacy hand-made shapes. All X-SAMPA vowels come from nlsf/vowels.py,
# fitted to formant targets by tools/fit_vowels.py (nlsf/data/vowels.json).
# "neutral" is the paper's uniform 3 cm^2 tube.
VOWELS = {"neutral": dict()}


def vowel(name, epilarynx=0.5, f0=None):
    """Area function for an X-SAMPA vowel symbol (or 'neutral'/'schwa'),
    at pitch f0 when the active profile has per-pitch layers."""
    if name in VOWELS:
        return area_function(epilarynx=epilarynx, **VOWELS[name])
    from . import vowels
    return vowels.area(name, epilarynx, f0)


# --------------------------------------------------------------------------
# Frequency-domain analysis (chain matrices, Sondhi & Schroeter 1987 style).
# --------------------------------------------------------------------------

def _chain(areas, w):
    """Product of lossy section matrices for every frequency in w at once."""
    w = np.asarray(w, float)
    M = np.zeros((len(w), 2, 2), complex)
    M[:, 0, 0] = M[:, 1, 1] = 1.0
    for A in np.maximum(areas, 1e-4):       # a closed section stays finite
        k = w / C - 1j * 0.0025 * np.sqrt(np.maximum(w, 1.0) / 1000.0) / np.sqrt(A)
        Z0 = RHO * C / A
        ch, sh = np.cos(k * SECTION_LEN), np.sin(k * SECTION_LEN)
        S = np.empty((len(w), 2, 2), complex)
        S[:, 0, 0] = ch
        S[:, 0, 1] = 1j * Z0 * sh
        S[:, 1, 0] = 1j * sh / Z0
        S[:, 1, 1] = ch
        M = M @ S
    return M


def radiation_impedance(A, w):
    """Piston-in-baffle radiation as a parallel R-L (Story 1995)."""
    A = max(float(A), 1e-4) if np.ndim(A) == 0 else np.maximum(A, 1e-4)   # closed lips stay finite, like _chain
    a = np.sqrt(A / np.pi)
    Z0 = RHO * C / A
    R = 128.0 / (9 * np.pi ** 2) * Z0
    L = 8 * a / (3 * np.pi * C) * Z0
    return 1j * w * L * R / (R + 1j * w * L)


def input_impedance(areas, freqs, termination="radiation", lung_r=-0.8):
    """Input impedance seen from the glottal end of a tube.

    areas are ordered starting at the glottis. For the supraglottal tract
    pass areas as-is. For the trachea pass subglottal areas reversed.
    """
    w = 2 * np.pi * np.asarray(freqs, float)
    if termination == "radiation":
        ZL = radiation_impedance(areas[-1], w)
    else:  # lungs: pressure reflection lung_r against the last section
        ZL = RHO * C / max(float(areas[-1]), 1e-4) * (1 + lung_r) / (1 - lung_r) * np.ones(len(w))
    M = _chain(areas, w)
    return (M[:, 0, 0] * ZL + M[:, 0, 1]) / (M[:, 1, 0] * ZL + M[:, 1, 1])


def transfer_function(areas, freqs):
    """Volume-velocity transfer U_lips / U_glottis for an ideal flow source."""
    w = 2 * np.pi * np.asarray(freqs, float)
    M = _chain(areas, w)
    return 1.0 / (M[:, 1, 0] * radiation_impedance(areas[-1], w) + M[:, 1, 1])


def tract_formants(areas, fmax=5000, n=1000):
    f = np.linspace(50, fmax, n)
    mag = np.abs(transfer_function(areas, f))
    peaks = np.where((mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:]))[0] + 1
    return f[peaks]


def resample(areas, n):
    """Resample an area function (last axis) to n sections, keeping its shape
    along normalised length. This is how tract length is scaled."""
    areas = np.asarray(areas, float)
    m = areas.shape[-1]
    if m == n:
        return areas
    src = (np.arange(m) + 0.5) / m
    dst = (np.arange(n) + 0.5) / n
    # linear in area. Vowel shapes are fitted on the simulator's own grid
    # (vowels.sim_grid), so they stay accurate after this resampling.
    flat = areas.reshape(-1, m)
    out = np.stack([np.interp(dst, src, row) for row in flat])
    return out.reshape(areas.shape[:-1] + (n,))


def pharynx_share(pharynx=1.0):
    """Share of the tract length below the velum, for a voice whose pharynx
    is `pharynx` times as long, relative to its mouth, as the reference
    tract's. Shorter tracts (women, children) have relatively shorter pharynges
    (Fant 1966), which uniform scaling alone can't give."""
    from .constants import N_SUPRA, VELUM_JUNCTION
    b = VELUM_JUNCTION / N_SUPRA
    return b * pharynx / (b * pharynx + 1.0 - b)


def warp(areas, pharynx=1.0):
    """Re-proportion an area function (last axis, same section count) so its
    pharynx takes pharynx_share(pharynx) of the length: the voice's anatomy
    applied to a shape drawn on the reference tract."""
    areas = np.asarray(areas, float)
    if abs(pharynx - 1.0) < 1e-9:
        return areas
    from .constants import N_SUPRA, VELUM_JUNCTION
    m = areas.shape[-1]
    b, b2 = VELUM_JUNCTION / N_SUPRA, pharynx_share(pharynx)
    s = (np.arange(m) + 0.5) / m                       # new positions
    u = np.where(s < b2, s / b2 * b, b + (s - b2) / (1 - b2) * (1 - b))   # where they come from
    src = (np.arange(m) + 0.5) / m
    flat = areas.reshape(-1, m)
    return np.stack([np.interp(u, src, row) for row in flat]).reshape(areas.shape)


def scaled_geometry(scale, hf_loss=0.0, pharynx=1.0):
    """Section counts for a tract `scale` times the 17.5 cm reference (with
    the velum and epilarynx moved to the voice's pharynx share)."""
    from .constants import N_EPI, N_NASAL, N_SUB, N_SUPRA, VELUM_JUNCTION
    # the per-section loss filter adds hf_loss samples of delay per section,
    # so use proportionally fewer sections to keep the acoustic length
    k_len = scale / (1.0 + hf_loss)
    n = lambda k: max(4, int(round(k * k_len)))  # noqa: E731
    share = pharynx_share(pharynx) / (VELUM_JUNCTION / N_SUPRA)
    return dict(n_sup=n(N_SUPRA), n_sub=n(N_SUB), n_nas=n(N_NASAL),
                vel_j=n(VELUM_JUNCTION * share), n_epi=n(N_EPI * share))
