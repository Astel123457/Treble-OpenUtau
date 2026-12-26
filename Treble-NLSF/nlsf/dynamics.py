"""Output dynamics shared by every render path: a look-ahead peak limiter
and a pointwise soft limiter.

The OpenUtau bridge had these (enunu.limit); the editor and project paths
mixed raw physical audio, so loud fricatives and bursts distorted on playback
(tanh) and one peak set the whole mix's headroom. Phrases are limited once at
render time (nlsf/project.render_phrase); live playback and the OpenUtau
server apply the same functions.
"""
import numpy as np

LIMIT_CEIL = 0.89           # -1 dBFS
LIMIT_LOOKAHEAD = 0.005     # s: the gain is down before a peak arrives
LIMIT_RELEASE = 0.08        # s: and recovers this slowly
KNEE = 0.8                  # soft limiter above this level


def limit(x, fs=44100):
    """Look-ahead peak limiter: gain falls smoothly to keep |x| under
    LIMIT_CEIL, starting LIMIT_LOOKAHEAD before each peak, and recovers over
    LIMIT_RELEASE. Unlike clipping it adds no distortion, which on loud
    fricatives and bursts was heard as peaking. soft_limit catches anything
    left above the ceiling."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    a = np.abs(x)
    if a.max() <= LIMIT_CEIL:
        return x
    need = np.maximum(a / LIMIT_CEIL, 1.0)                 # attenuation needed per sample
    n = max(1, int(LIMIT_LOOKAHEAD * fs))
    need = maximum_filter1d(need, 2 * n + 1)               # hold over the look-ahead window
    need = uniform_filter1d(need, n)                       # smooth the attack
    k = np.exp(-1.0 / (LIMIT_RELEASE * fs))
    # release: the attenuation decays at most this fast (peak-hold envelope)
    att = np.log(need)
    env = np.empty_like(att)
    e = 0.0
    for i, v in enumerate(att):          # (numpy loop; phrases are short)
        e = v if v > e else e * k
        env[i] = e
    return soft_limit(x * np.exp(-env))


def soft_limit(x, knee=KNEE):
    """Identity below the knee, smooth approach to 1.0 above it."""
    a = np.abs(x)
    over = a > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return y
