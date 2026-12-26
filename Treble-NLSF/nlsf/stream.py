"""Block-by-block (real-time) driver for the simulation kernel.

A Voice keeps every waveguide buffer, the fold state, filter memories and the
noise generator between calls, so it can feed an audio callback. The offline
render() in synth.py is built on the same class.
"""
import numpy as np
from scipy.signal import butter, ellip, lfilter, sosfilt, sosfilt_zi

from . import engine, engine_vl, tract
from .constants import FS_OUT, FS_SIM, LOSS_LP, N_SUPRA, OVERSAMPLE, SECTION_LEN

HOP = 64                                   # simulation samples per frame
ART_FLOW = int(__import__("os").environ.get("NLSF_ART_FLOW", "0"))   # experimental, see README
VISCOUS = int(__import__("os").environ.get("NLSF_VISCOUS", "0"))     # experimental, see README
ASP_CUTOFF = 1000.0                        # default aspiration noise corner, Hz
LATERAL_LEN = 1.6                          # cm: a lateral's closed pocket (tools/lateral_sweep.py: best heard on adair)
FRAME_RATE = FS_SIM / HOP                  # control frames per second
INTERACTION = {"none": (0, 0), "sub": (1, 0), "supra": (0, 1), "both": (1, 1)}

# control name -> default (lung_pressure in kPa, areas in cm^2)
DEFAULTS = dict(f0=220.0, q=np.nan, lung_pressure=1.0, adduction=0.02,
                chink=0.0, aspiration=1.0, frication=1.0, velum=0.0,
                expansion=0.0, taper=0.002, forced_amp=0.1, register=0.0,
                asp_fc=np.nan, q_scale=1.0, epilarynx=np.nan,
                pharynx=np.nan, lateral=0.0, lateral_pos=np.nan, length=1.0, asym=0.0,
                vent=-1.0, vent_ratio=0.5, vent_noise=0.0, growl=0.0)
SCALARS = list(DEFAULTS)
# side branches (engine.simulate br_*): 0 = piriform sinuses (the voice's,
# fixed), 1 = a lateral's pocket (per frame: `lateral` area, opening at
# `lateral_pos` cm from the glottis on the reference tract)
N_BRANCH, BRANCH_MAX = 2, 16

_DECIM = ellip(8, 0.05, 80, 20000, fs=FS_SIM, output="sos")
_LOW_CUT = butter(2, 50.0, "highpass", fs=FS_OUT, output="sos")
STREAM_GAIN = 2.5e-7      # radiated dU/dt (cm^3/s^2) -> about +-0.5 full scale


_CHAIN = {}


def chain_filter(eq):
    """Minimum-phase FIR (at FS_OUT) for a chain EQ {hz: [...], db: [...]}:
    a smooth curve in log frequency, held flat beyond its ends. A profile may
    carry precomputed taps (eq["fir"], written by tools/stamp_chain_fir.py) so
    the C# renderer can apply the same filter; those are used verbatim."""
    if not eq or not eq.get("hz"):
        return None
    key = (tuple(eq["hz"]), tuple(eq["db"]))
    if key not in _CHAIN:
        fir = eq.get("fir")
        if fir:
            _CHAIN[key] = np.asarray(fir, float)
            return _CHAIN[key]
        from scipy.signal import firwin2, minimum_phase
        f = np.linspace(0, FS_OUT / 2, 1025)
        g_db = np.interp(np.log(np.maximum(f, 20.0)), np.log(eq["hz"]), eq["db"])
        h = firwin2(1023, f / (FS_OUT / 2), 10 ** (g_db / 20 * 2))   # squared: minimum_phase halves dB
        _CHAIN[key] = minimum_phase(h, method="homomorphic")
    return _CHAIN[key]


STRETCH_STEP, STRETCH_MAX = 0.005, 1.5     # the stretch table's grid
STRETCH_REF_HZ = (4000.0, 8000.0, 11000.0)  # where a stretched section's loss is matched
_STRETCH = {}


def _lagrange(eps, w):
    z = np.exp(-1j * w)
    h = [(eps - 1) * (eps - 2) * (eps - 3) / -6, eps * (eps - 2) * (eps - 3) / 2,
         eps * (eps - 1) * (eps - 3) / -2, eps * (eps - 1) * (eps - 2) / 6]
    return abs(sum(hk * z ** k for k, hk in enumerate(h)))


def stretch_table(lb):
    """(kap, eps) per stretch sr = 1, 1 + STRETCH_STEP, ... STRETCH_MAX for a
    section of the variable-length tract (engine_vl): an extra one-zero lowpass
    kap and a cubic Lagrange delay eps, after the section's usual lowpass lb,
    that together add the loss (at STRETCH_REF_HZ) and the delay of sr - 1 more
    fixed sections: kap + eps = (1 + lb) * (sr - 1). sr = 1 gives (0, 0)."""
    key = round(float(lb), 12)
    if key in _STRETCH:
        return _STRETCH[key]
    from scipy.optimize import minimize_scalar
    w = 2 * np.pi * np.array(STRETCH_REF_HZ) / FS_SIM
    one_zero = lambda c: np.abs((1 - c) + c * np.exp(-1j * w))     # noqa: E731
    section = np.log(one_zero(lb))
    grid = np.arange(1.0, STRETCH_MAX + STRETCH_STEP / 2, STRETCH_STEP)
    kap, eps = [0.0], [0.0]
    for sr in grid[1:]:
        total = (1 + lb) * (sr - 1)
        def err(c):
            lag = np.log([_lagrange(total - c, wi) for wi in w])
            return float(np.sum((np.log(one_zero(c)) + lag - (sr - 1) * section) ** 2))
        c = minimize_scalar(err, bounds=(0.0, min(total, 0.5)), method="bounded").x
        kap.append(float(c))
        eps.append(float(total - c))
    _STRETCH[key] = (np.array(kap), np.array(eps))
    return _STRETCH[key]


class Voice:
    """A running voice. Geometry options are fixed for its lifetime."""

    def __init__(self, tract_scale=1.0, hf_loss=None, wall_loss=None, interaction="both",
                 walls=True, mode="self", pitch_lock=False, seed=0, asp_cutoff=None,
                 pharynx=1.0, chain_eq=None, piriform=None, variable_length=False):
        from .synth import f0_to_q
        self._f0_to_q = f0_to_q
        self.tract_scale = tract_scale
        self.hf_loss = LOSS_LP if hf_loss is None else float(hf_loss)
        # extra per-section wall loss (0 = none): darkens the voice where
        # hf_loss's geometry compensation keeps the response fixed
        self.wall_loss = 0.0 if wall_loss is None else float(wall_loss)
        # aspiration noise source corner (Hz): sets how bright breath noise is
        self.asp_fc = ASP_CUTOFF if asp_cutoff is None else float(asp_cutoff)
        self.art_flow = ART_FLOW          # air displaced by moving articulators
        self.viscous = VISCOUS            # viscous glottal resistance
        # the voice's pharynx length relative to its mouth (tract.warp)
        self.pharynx = 1.0 if pharynx is None else float(pharynx)
        self.geom = g = tract.scaled_geometry(tract_scale, self.hf_loss, self.pharynx)
        # a tract whose length follows the `length` control (>= 1, x tract_scale):
        # engine_vl's stretchable sections; tract_scale is then the shortest length
        self.variable_length = bool(variable_length)
        self.hf_hist = np.zeros((g["n_sup"], 5))
        self.hb_hist = np.zeros((g["n_sup"], 5))
        if self.variable_length:
            self.sr_kap, self.sr_eps = stretch_table(self.hf_loss)
            lbn = min(self.hf_loss + engine.NASAL_HF, 0.5)
            self.sr_tabs = np.array([stretch_table(self.hf_loss), stretch_table(0.0), stretch_table(lbn)])
            self.sub_hist = (np.zeros((g["n_sub"], 5)), np.zeros((g["n_sub"], 5)))
            self.nas_hist = (np.zeros((g["n_nas"], 5)), np.zeros((g["n_nas"], 5)))
        self.sub_on, self.supra_on = INTERACTION[interaction]
        # rigid (0), or a multiplier on the wall damping (True = 1)
        self.walls = float(walls) if walls else 0.0
        self.forced = 1 if mode == "forced" else 0
        self.pitch_lock = 1 if pitch_lock else 0
        self.sub_area = tract.resample(tract.subglottal_areas(), g["n_sub"])
        self.nasal_area = tract.resample(tract.nasal_areas(), g["n_nas"])
        ns, nn, nb = g["n_sup"], g["n_nas"], g["n_sub"]
        z = np.zeros
        self.buf = [z(nb), z(nb), z(ns), z(ns), z(nn), z(nn), z(ns), z(ns),
                    z(ns), z(ns), z(nn), z(nn),
                    z(ns), z(ns), z(nn), z(nn)]   # + the wall-loss histories
        self.state = z(engine.N_STATE)
        self.energy = z(4)
        # piriform sinuses: {"area": cm^2, "length": cm} or None (absent)
        pf = piriform or {}
        self.pf_area = float(pf.get("area", 0.0))
        self.pf_len = int(np.clip(round(float(pf.get("length", 2.0)) / SECTION_LEN), 1, BRANCH_MAX))
        self.lat_len = int(np.clip(round(LATERAL_LEN / SECTION_LEN), 1, BRANCH_MAX))
        self.br_f = z((N_BRANCH, BRANCH_MAX))
        self.br_b = z((N_BRANCH, BRANCH_MAX))
        self.snap = z(nb + ns + nn)
        self.prms = z(nb + ns + nn)
        self.seed = seed
        self._last = None               # last control frame of previous block
        self._dz = sosfilt_zi(_DECIM) * 0.0
        self._lz = sosfilt_zi(_LOW_CUT) * 0.0
        # the recording chain (microphone, room, bandwidth) of the voice this
        # profile was printed from: a smooth minimum-phase EQ on the output
        self._eq = chain_filter(chain_eq)
        self._eqz = np.zeros(len(self._eq) - 1) if self._eq is not None else None
        self.time = 0.0
        self.area = None                # last supraglottal area (resampled)
        self.velum = 0.0
        self.reg_par = np.array(engine.FALSETTO, float)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def frames_for(seconds):
        return int(np.ceil(seconds * FRAME_RATE))

    def _frames(self, ctrl, n):
        """Normalise a control dict to arrays of n frames (+ area n x 44)."""
        out = {}
        for k in SCALARS:
            v = ctrl.get(k, DEFAULTS[k])
            v = np.asarray(v, float)
            out[k] = np.full(n, float(v)) if v.ndim == 0 else v[:n]
        a = np.asarray(ctrl.get("area", tract.vowel("neutral")), float)
        if a.ndim == 1:
            a = np.tile(a, (n, 1))
        # the pharynx proportion: the voice's, or a per-frame track (larynx
        # height and pharynx length change with pitch; score.layer_source)
        ph = out["pharynx"]
        ph = np.where(np.isnan(ph), self.pharynx, np.round(ph, 3))
        a = a[:n]
        if np.all(ph == ph[0]):
            warped = tract.warp(a, float(ph[0]))
        else:
            warped = np.empty_like(a)
            for u in np.unique(ph):
                m = ph == u
                warped[m] = tract.warp(a[m], float(u))
        out["area"] = tract.resample(warped, self.geom["n_sup"])
        epi = out["epilarynx"]                     # the voice's epilarynx (NaN: the area's own)
        if not np.all(np.isnan(epi)):
            ne = self.geom["n_epi"]
            out["area"] = out["area"].copy()
            out["area"][:, :ne] = np.where(np.isnan(epi)[:, None], out["area"][:, :ne], epi[:, None])
        ns, ne = self.geom["n_sup"], self.geom["n_epi"]
        br_area = np.zeros((n, N_BRANCH))
        br_j = np.zeros((n, N_BRANCH), np.int64)
        br_area[:, 0] = self.pf_area
        br_j[:, 0] = max(ne - 1, 0)                  # they open beside the epilarynx exit
        br_area[:, 1] = np.maximum(out["lateral"], 0.0)
        pos = np.where(np.isnan(out["lateral_pos"]), 14.0, out["lateral_pos"])
        br_j[:, 1] = np.clip(np.round(pos / tract.TRACT_LEN * ns).astype(np.int64), ne, ns - 2)
        out["br_area"], out["br_j"] = br_area, br_j
        if np.all(np.isnan(out["asp_fc"])):
            out["asp_fc"] = np.full(n, self.asp_fc)
        if np.all(np.isnan(out["q"])):
            out["q"] = self._f0_to_q(np.maximum(out["f0"], 20.0), out["register"])
        out["q"] = out["q"] * out["q_scale"]       # feed-forward tension (note releases)
        return out

    # -- main entry ------------------------------------------------------
    def process(self, ctrl, n_frames):
        """Advance n_frames control frames. Returns a dict with 'audio'
        (FS_OUT, scaled by STREAM_GAIN, low-cut) and diagnostics at FS_OUT."""
        cur = self._frames(ctrl, n_frames)
        prev = self._last if self._last is not None else {
            k: v[:1] for k, v in cur.items()}
        ext = {k: np.concatenate([prev[k], cur[k]]) for k in cur}
        self._last = {k: v[-1:] for k, v in cur.items()}

        n = n_frames * HOP
        out = np.zeros((engine.N_OUT, n))
        g = self.geom
        vl = (ext["length"], self.hf_hist, self.hb_hist, self.sr_kap, self.sr_eps, STRETCH_STEP,
              *self.sub_hist, *self.nas_hist, self.sr_tabs) \
            if self.variable_length else ()
        (engine_vl.simulate if self.variable_length else engine.simulate)(
            n_frames, HOP, self.sub_area, ext["area"], self.nasal_area,
            ext["velum"], ext["lung_pressure"] * 1e4, ext["q"],
            ext["adduction"], ext["chink"], ext["forced_amp"], ext["f0"],
            ext["aspiration"], ext["frication"], ext["expansion"],
            ext["taper"], ext["register"], ext["asym"], ext["vent"], ext["vent_ratio"],
            ext["vent_noise"], ext["growl"], self.reg_par,
            np.array([engine.NASAL_LOSS, engine.NASAL_HF, engine.NASAL_LP]),
            ext["br_area"], ext["br_j"], np.array([self.pf_len, self.lat_len], np.int64),
            self.br_f, self.br_b, g["vel_j"], g["n_epi"], self.hf_loss, self.wall_loss, self.sub_on,
            self.supra_on, self.forced, self.pitch_lock, self.walls,
            float(FS_SIM), self.seed, ext["asp_fc"], self.art_flow, self.viscous, *vl, *self.buf, self.state, out,
            self.energy, self.snap, self.prms)
        self.seed = -1
        rad, self._dz = sosfilt(_DECIM, out[0], zi=self._dz)
        audio, self._lz = sosfilt(_LOW_CUT, rad[::OVERSAMPLE], zi=self._lz)
        if self._eq is not None:
            audio, self._eqz = lfilter(self._eq, [1.0], audio, zi=self._eqz)
        d = out[:, ::OVERSAMPLE]
        self.time += n / FS_SIM
        self.area = cur["area"][-1]
        self.velum = float(cur["velum"][-1])
        return dict(audio=audio * STREAM_GAIN, raw=audio, ug=d[1], ag=d[2],
                    ps=d[3], pe=d[4], x1=d[5], u_nose=d[6], p_velum=d[7],
                    x2=d[8])

    # -- state for displays ----------------------------------------------
    @property
    def f0(self):
        """Pitch measured from the last full fold cycle (0 = not voicing)."""
        return float(self.state[15])

    @property
    def pressures(self):
        """(subglottal, supraglottal, nasal) pressure per section, dyn/cm^2."""
        nb, ns = self.geom["n_sub"], self.geom["n_sup"]
        return self.snap[:nb], self.snap[nb:nb + ns], self.snap[nb + ns:]

    @property
    def rms(self):
        """(subglottal, supraglottal, nasal) acoustic RMS pressure per
        section over the last block, dyn/cm^2."""
        nb, ns = self.geom["n_sub"], self.geom["n_sup"]
        return self.prms[:nb], self.prms[nb:nb + ns], self.prms[nb + ns:]

    @property
    def folds(self):
        return float(self.state[0]), float(self.state[2])
