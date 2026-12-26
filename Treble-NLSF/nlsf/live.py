"""Live (performance) control source for stream.Voice.

Everything is smoothed toward targets that a UI or MIDI-like input sets:
pitch, loudness, vowel, held phones, and a free tongue constriction. Held
phones behave like Pink Trombone gestures: a stop closes while held and
bursts on release, a fricative hisses while held, a nasal hums.
"""
import threading

import numpy as np

from . import phonemes as P
from . import tract
from .stream import FRAME_RATE

DT = 1.0 / FRAME_RATE


def _approach(x0, target, tau, n):
    """Exponential approach from x0 toward target over n frames."""
    if tau <= 0:
        return np.full(n, float(target))
    k = np.exp(-DT * np.arange(1, n + 1) / tau)
    return target + (x0 - target) * k


class Smooth2:
    """Two cascaded one-pole smoothers: an S-shaped move that starts gently,
    like the raised-cosine ramps of the sequencer. Fast articulator moves
    with an abrupt start release trapped pressure as a loud spike."""

    def __init__(self, x=0.0):
        self.a = self.b = float(x)

    def run(self, target, total_time, n):
        tau = max(total_time, 1e-3) / 4.0
        out = np.empty(n)
        ka = np.exp(-DT / tau)
        a, b = self.a, self.b
        for i in range(n):
            a = target + (a - target) * ka
            b = a + (b - a) * ka
            out[i] = b
        self.a, self.b = a, b
        return out

    @property
    def value(self):
        return self.b


class LiveController:
    def __init__(self, epilarynx=0.5):
        self.lock = threading.Lock()
        self.epilarynx = epilarynx
        # targets set from the UI
        self.f0 = 220.0
        self.lung = 1.0             # kPa while voicing
        self.voice_on = False
        self.adduction = 0.02
        self.velum = 0.0
        self.aspiration = 1.0
        self.taper = 0.002
        self.register = 0.0         # 0 chest .. 1 falsetto
        self.ref_f0 = None          # a profile's fitted pitch: raise lung
                                    # pressure above it (see pitch_pressure)
        self.vib_depth = 0.0        # cents
        self.vib_rate = 5.5
        self.portamento = 0.04      # s
        self.vowel = "a"
        self.vowel_xy = None        # (x, y) on the vowel chart: overrides vowel
        self.tongue = None          # (centre_cm, area_cm2) or None
        self.held = set()           # phone symbols currently held
        # smoothed state
        self._area = tract.vowel(self.vowel, epilarynx)
        self._lf = np.log2(self.f0)
        self._lung = 0.0
        self._vel = 0.0
        self._w = {}                # phone -> Smooth2 constriction weight
        self._abd = Smooth2()       # voiceless glottal opening weight
        self._reg = Smooth2()       # register, glided like a singer's flip
        self._tw = Smooth2()        # tongue weight
        self._tpos = (12.0, 1.0)
        self._t = 0.0               # running time, for trills
        self._t0 = {}               # press time per held phone
        self._vphase = 0.0

    @staticmethod
    def _phone(sym):
        try:
            return P.phone(sym)
        except ValueError:
            return None

    # -- UI-facing setters (thread safe) -----------------------------------
    def set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if not hasattr(self, k):
                    raise AttributeError(k)
                setattr(self, k, v)

    def press(self, sym):
        with self.lock:
            self.held.add(sym)

    def release(self, sym):
        with self.lock:
            self.held.discard(sym)

    # -- block generation (audio thread) -----------------------------------
    def block(self, n):
        with self.lock:
            held = set(self.held)
            vowel, f0, voice = self.vowel, self.f0, self.voice_on
            vxy = self.vowel_xy
            tongue = self.tongue
            lung_t = self.lung if voice else 0.0
            add0, vel0, asp = self.adduction, self.velum, self.aspiration
            taper, reg_t = self.taper, self.register
            vd, vr, port = self.vib_depth, self.vib_rate, self.portamento

        if vxy is not None:
            from . import vowels as VW
            key = (round(vxy[0], 3), round(vxy[1], 3), self.epilarynx, VW.PROFILE_VERSION[0])
            if getattr(self, "_blend_key", None) != key:
                from . import vowels as VW
                self._blend_key = key
                self._blend = VW.blend_area(vxy[0], vxy[1], self.epilarynx)
            tgt = self._blend
        else:
            tgt = tract.vowel(vowel, self.epilarynx)
        a0 = self._area
        k = np.exp(-DT * np.arange(1, n + 1) / 0.05)[:, None]
        area = tgt[None, :] + (a0 - tgt)[None, :] * k
        self._area = area[-1].copy()

        lf = _approach(self._lf, np.log2(f0), port, n)
        self._lf = lf[-1]
        ph = self._vphase + 2 * np.pi * vr * DT * np.arange(1, n + 1)
        self._vphase = ph[-1] % (2 * np.pi)
        f0_track = 2 ** (lf + vd * np.sin(ph) / 1200)

        if self.ref_f0 and voice:
            from .voiceprint import pitch_pressure
            lung_t = lung_t * float(pitch_pressure(f0, self.ref_f0))
        lung = _approach(self._lung, lung_t, 0.03, n)
        self._lung = lung[-1]

        velum_t = max([vel0] + [self._phone(s).velum for s in held if self._phone(s)])
        vel = _approach(self._vel, velum_t, 0.04, n)
        self._vel = vel[-1]

        fric = np.full(n, P.VOWEL_FRICATION)
        aspg = np.ones(n)
        expand = np.zeros(n)
        vfric = np.zeros(n)
        abd_t = 0.0
        adelta = np.zeros(n)
        lungm = np.ones(n)
        self._t += n * DT
        for sym in set(self._w) | held:
            p = self._phone(sym)
            if p is None:
                continue
            if sym in held and sym not in self._t0:
                self._t0[sym] = self._t - n * DT
            r_in, r_out = P.RAMPS.get(p.kind, (0.03, 0.03))
            if p.release is not None:
                r_out = p.release
            on = sym in held
            sm = self._w.setdefault(sym, Smooth2())
            w = sm.run(1.0 if on else 0.0, r_in if on else r_out, n)
            if not on and sm.value < 1e-3:
                del self._w[sym]
            if p.target:
                tv = tract.vowel(p.target, self.epilarynx)[None, :]
                area = (1 - w[:, None]) * area + w[:, None] * tv
            tt = self._t - n * DT + DT * np.arange(1, n + 1) - self._t0.get(sym, 0.0)
            for i, (centre, amin, length) in enumerate(p.constrictions):
                g = P._profile(centre, length)[None, :] * w[:, None]
                a_t = amin
                if p.trill > 0 and i == 0:     # flutter while held
                    a_t = amin * (0.5 - 0.5 * np.cos(2 * np.pi * p.trill * tt))[:, None]
                area = np.minimum(area, area * (1 - g) + g * a_t)
            if p.adduct_delta:
                adelta = adelta + p.adduct_delta * w
            if p.lung_mult != 1.0:
                lungm = lungm * (1 - (1 - p.lung_mult) * w)
            if p.asp != 1.0:
                aspg = np.maximum(aspg, p.asp * w)
            if p.nasal_release and not on:
                pass
            if not on:
                self._t0.pop(sym, None)
            if p.kind == "h":
                aspg = np.maximum(aspg, p.noise * w)
            else:
                fric = np.maximum(fric, p.noise * w)
            if not p.voiced and on:
                peak = P.ABDUCTION if p.abduct is None else p.abduct
                abd_t = max(abd_t, (peak - add0) / max(P.ABDUCTION - add0, 1e-6))
            if p.voiced and p.kind == "stop":
                expand = np.maximum(expand, P.EXPANSION * p.expand * w)
            if p.voiced and p.kind == "fricative":
                vfric = np.maximum(vfric, w)
        # glottis opens fast for voiceless phones and closes over about VOT
        abd = self._abd.run(abd_t, 0.04 if abd_t else P.VOT, n)

        tw = self._tw.run(1.0 if tongue else 0.0, 0.06, n)
        if tongue:
            self._tpos = tongue
        if self._tw.value > 1e-3 or tongue:
            c, amin = self._tpos
            g = P._profile(c, 1.2, taper=2.0)[None, :] * tw[:, None]
            area = np.minimum(area, area * (1 - g) + g * amin)
            fric = np.maximum(fric, tw)

        add = add0 + (P.ABDUCTION - add0) * abd + P.VOICED_FRIC_OPEN * vfric + adelta
        lung = lung * lungm
        reg = self._reg.run(reg_t, 0.06, n)
        return dict(f0=f0_track, lung_pressure=lung, area=area, velum=vel,
                    adduction=add, frication=fric, expansion=expand,
                    aspiration=asp * aspg, taper=np.full(n, taper), register=reg)


class SequencePlayer:
    """Plays compiled score tracks block by block."""

    def __init__(self, compiled, loop=False):
        self.c = compiled
        self.pos = 0
        self.loop = loop
        self.n = len(compiled.ctrl["f0"])
        self.done = False

    @property
    def time(self):
        return self.pos * DT

    def block(self, n):
        idx = np.arange(self.pos, self.pos + n)
        if self.loop:
            idx %= self.n
        else:
            if idx[0] >= self.n:
                self.done = True
            idx = np.minimum(idx, self.n - 1)
        self.pos += n
        if self.loop:
            self.pos %= self.n
        out = {k: v[idx] for k, v in self.c.ctrl.items()}
        if not self.loop and self.pos >= self.n:
            out["lung_pressure"] = out["lung_pressure"] * 0.0
        return out
