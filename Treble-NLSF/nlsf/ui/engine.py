"""Audio engine shared by the UI and headless tools: runs a Voice from either
the live controller or a sequence player and keeps ring buffers for displays.
"""
import threading
import traceback

import numpy as np

from ..constants import FS_OUT, OVERSAMPLE
from ..dynamics import soft_limit
from ..live import LiveController, SequencePlayer
from ..stream import HOP, Voice

BLOCK = 1024                                   # output samples per block
FRAMES = BLOCK * OVERSAMPLE // HOP             # control frames per block


class Ring:
    def __init__(self, n):
        self.buf = np.zeros(n, np.float32)
        self.n = n
        self.i = 0

    def push(self, x):
        x = np.asarray(x, np.float32)[-self.n:]
        k = len(x)
        j = (self.i + k) % self.n
        if self.i + k <= self.n:
            self.buf[self.i:self.i + k] = x
        else:
            c = self.n - self.i
            self.buf[self.i:] = x[:c]
            self.buf[:k - c] = x[c:]
        self.i = j

    def last(self, m):
        m = min(m, self.n)
        idx = (np.arange(self.i - m, self.i)) % self.n
        return self.buf[idx]


class PhrasePlayer:
    """Plays pre-rendered phrases (like OpenUtau's render cache): items are
    (start s, key); audio is looked up in `cache` as it plays, so a phrase
    that finishes rendering after play started is still heard."""

    def __init__(self, items, cache, start, end):
        self.items = sorted(items)
        self.cache = cache
        self.t = float(start)
        self.end = float(end)
        self.done = False
        self.missing = set()                   # keys not ready when their turn came

    @property
    def time(self):
        return self.t

    def audio_block(self, n):
        out = np.zeros(n, np.float32)
        i0 = int(round(self.t * FS_OUT))
        ctrl = None
        for ts, key in self.items:
            s0 = int(round(ts * FS_OUT))
            if s0 >= i0 + n:
                break
            r = self.cache.get(key)
            if r is None:
                if s0 <= i0 + n:
                    self.missing.add(key)
                continue
            _, audio, frames = r
            a, b = max(i0, s0), min(i0 + n, s0 + len(audio))
            if a < b:
                out[a - i0:b - i0] += audio[a - s0:b - s0]
                k = int((self.t - ts) * frames["rate"])
                if 0 <= k < frames["n"]:
                    ctrl = {kk: v[k] for kk, v in frames.items() if kk not in ("rate", "n")}
        self.t += n / FS_OUT
        if self.t >= self.end:
            self.done = True
        return out, ctrl


class Engine:
    def __init__(self, audio=True):
        self.lock = threading.RLock()
        self.live = LiveController()
        self.voice_kw = dict(tract_scale=1.0, pitch_lock=True)
        self.voice = Voice(**self.voice_kw)
        self.source = self.live
        self.volume = 0.8
        self.audio = Ring(FS_OUT * 6)
        self.ug = Ring(8192)
        self.ag = Ring(8192)
        self.last_ctrl = None
        self.time = 0.0
        self.stream = None
        self.error = None
        self.on_sequence_end = None
        if audio:
            self.start_audio()

    # -- audio -----------------------------------------------------------
    def start_audio(self):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=FS_OUT, blocksize=BLOCK,
                                      channels=1, dtype="float32",
                                      latency="high", callback=self._callback)
        self.stream.start()

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _callback(self, outdata, frames, t, status):
        try:
            outdata[:, 0] = self.step()[:frames]
        except Exception:                                 # keep audio alive
            self.error = traceback.format_exc()
            outdata[:] = 0

    def step(self):
        """Synthesize one block (BLOCK samples) and update displays."""
        with self.lock:
            src, voice = self.source, self.voice
            if isinstance(src, PhrasePlayer):
                return self._step_phrases(src)
            ctrl = src.block(FRAMES)
            o = voice.process(ctrl, FRAMES)
            if isinstance(src, SequencePlayer) and src.done:
                self.source = self.live
                if self.on_sequence_end:
                    self.on_sequence_end()
        a = soft_limit(o["audio"] * self.volume)     # soft limiter
        self.audio.push(a)
        self.ug.push(o["ug"])
        self.ag.push(o["ag"])
        self.last_ctrl = {k: (v[-1] if np.ndim(v) else v) for k, v in ctrl.items()}
        self.time += BLOCK / FS_OUT
        return a.astype(np.float32)

    def _step_phrases(self, src):
        a, ctrl = src.audio_block(BLOCK)
        if src.done:
            self.source = self.live
            self.live.set(voice_on=False)
        a = soft_limit(a * self.volume)
        self.audio.push(a)
        if ctrl is not None:
            self.last_ctrl = ctrl
        self.time += BLOCK / FS_OUT
        return a.astype(np.float32)

    def play_phrases(self, player):
        with self.lock:
            self.source = player

    @property
    def phrase_player(self):
        s = self.source
        return s if isinstance(s, PhrasePlayer) else None

    @property
    def output_latency(self):
        """s between synthesizing a block and hearing it."""
        try:
            return float(self.stream.latency) + BLOCK / FS_OUT if self.stream is not None else 0.0
        except Exception:
            return 0.0

    def advance(self, seconds):
        """Run without an audio device (tests, screenshots)."""
        out = [self.step() for _ in range(int(np.ceil(seconds * FS_OUT / BLOCK)))]
        return np.concatenate(out) if out else np.zeros(0)

    # -- control ---------------------------------------------------------
    def set_voice(self, **kw):
        with self.lock:
            self.voice_kw.update(kw)
            self.voice = Voice(**self.voice_kw)

    def play(self, compiled, loop=False):
        with self.lock:
            kw = dict(self.voice_kw)
            kw.update(compiled.voice)
            self.voice = Voice(**kw)
            self.source = SequencePlayer(compiled, loop)

    def stop(self):
        with self.lock:
            self.source = self.live
            self.live.set(voice_on=False)

    @property
    def sequence(self):
        s = self.source
        return s if isinstance(s, SequencePlayer) else None
