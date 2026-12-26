"""Treble NLSF real-time UI (PySide6 + pyqtgraph).

Left: controls (Live performance tab, Score sequencer tab).
Right: the running model -- vocal tract coloured by acoustic pressure with
the nasal branch, the vocal folds in coronal section, glottal flow and output
scopes, spectrum with formant markers, and a scrolling spectrogram.
"""
import glob
import os

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import phonemes as P
from .. import tract
from ..constants import FS_OUT
from ..engine import LG
from ..score import compile_score, parse_score
from .engine import Engine

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCORES = os.path.join(ROOT, "examples", "scores")

BG = "#15171c"
FG = "#d4d7dd"
ACCENT = "#e0a040"
# IPA pulmonic consonant chart in X-SAMPA: rows = manner, columns = place,
# each cell (voiceless, voiced); None = empty or impossible
PLACES = ["Bilab", "Labdent", "Dental", "Alv", "Postalv", "Retro", "Alv-pal",
          "Palatal", "Velar", "Uvular", "Phar", "Glottal"]
CHART = [
    ("Plosive",   [("p", "b"), None, None, ("t", "d"), None, ("t`", "d`"), None, ("c", "J\\"),
                   ("k", "g"), ("q", "G\\"), None, ("?", None)]),
    ("Nasal",     [(None, "m"), (None, "F"), None, (None, "n"), None, (None, "n`"), None,
                   (None, "J"), (None, "N"), (None, "N\\"), None, None]),
    ("Trill",     [(None, "B\\"), None, None, (None, "r"), None, None, None, None, None,
                   (None, "R\\"), None, None]),
    ("Tap",       [None, None, None, (None, "4"), None, (None, "r`"), None, None, None, None, None, None]),
    ("Fricative", [("p\\", "B"), ("f", "v"), ("T", "D"), ("s", "z"), ("S", "Z"), ("s`", "z`"),
                   ("s\\", "z\\"), ("C", "j\\"), ("x", "G"), ("X", "R"), ("X\\", "?\\"), ("h", "h\\")]),
    ("Lat. fric", [None, None, None, ("K", "K\\"), None, None, None, None, None, None, None, None]),
    ("Approx",    [None, (None, "v\\"), None, (None, "r\\"), None, (None, "r\\`"), None, (None, "j"),
                   (None, "M\\"), None, None, None]),
    ("Lat. appr", [None, None, None, (None, "l"), None, (None, "l`"), None, (None, "L"),
                   (None, "L\\"), None, None, None]),
]
OTHERS = ["w", "W", "H", "x\\", "5", "l\\"]
MODIFIERS = [("_h", "aspirated"), ("_w", "labialised"), ("_j", "palatalised"),
             ("~", "nasalised"), ("_0", "voiceless"), ("_t", "breathy"), ("_k", "creaky")]
# computer keyboard piano: lower row, semitone offsets from C
PIANO = {QtCore.Qt.Key_Z: 0, QtCore.Qt.Key_S: 1, QtCore.Qt.Key_X: 2,
         QtCore.Qt.Key_D: 3, QtCore.Qt.Key_C: 4, QtCore.Qt.Key_V: 5,
         QtCore.Qt.Key_G: 6, QtCore.Qt.Key_B: 7, QtCore.Qt.Key_H: 8,
         QtCore.Qt.Key_N: 9, QtCore.Qt.Key_J: 10, QtCore.Qt.Key_M: 11,
         QtCore.Qt.Key_Comma: 12}

pg.setConfigOptions(background=BG, foreground=FG, antialias=True)


_CMAP = pg.colormap.get("inferno")


def level_colors(prms, top=2000.0, span_db=40.0):
    """Colour each section by its acoustic RMS pressure (dB, 40 dB span):
    standing waves of the current vowel show up as bright and dark bands."""
    db = 20 * np.log10(np.maximum(np.asarray(prms), 1e-3) / top)
    x = np.clip(1 + db / span_db, 0.02, 1.0)
    cols = _CMAP.map(x, mode="byte")
    return [pg.mkBrush(int(c[0]), int(c[1]), int(c[2]), 235) for c in cols]


# --------------------------------------------------------------------------
# Visualisation widgets
# --------------------------------------------------------------------------

class TractView(pg.PlotWidget):
    """Mid-sagittal-ish 'tube' view: trachea | glottis | vocal tract -> lips,
    with the nasal tract branching up at the velum. Drag in the mouth to
    place a tongue constriction (distance from the midline sets the area)."""

    tongue = QtCore.Signal(object)       # (centre_cm_reference, area) or None

    def __init__(self):
        super().__init__()
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.hideButtons()
        self.setAspectLocked(True)
        self.getPlotItem().hideAxis("left")
        self.setLabel("bottom", "distance from glottis (cm)")
        self.sub = pg.BarGraphItem(x=[0], height=[0], width=0.4, y0=[0])
        self.sup = pg.BarGraphItem(x=[0], height=[0], width=0.4, y0=[0])
        self.nas = pg.BarGraphItem(x=[0], height=[0], width=0.4, y0=[0])
        self.port = pg.BarGraphItem(x=[0], height=[0], width=0.4, y0=[0],
                                    brush=pg.mkBrush(200, 200, 200, 160))
        for it in (self.sub, self.sup, self.nas, self.port):
            self.addItem(it)
        pen = pg.mkPen(FG, width=1.5)
        self.up = self.plot(pen=pen)
        self.lo = self.plot(pen=pen)
        self.nup = self.plot(pen=pen)
        self.nlo = self.plot(pen=pen)
        self.marker = pg.ScatterPlotItem(size=10, brush=pg.mkBrush(ACCENT))
        self.addItem(self.marker)
        self.setTitle("vocal tract · colour = acoustic pressure level "
                      "(standing waves) · drag in the mouth to move the tongue")
        self.labels = {}
        for key in ("lungs", "glottis", "lips", "nostrils", "velum"):
            t = pg.TextItem(key, color="#8a90a0", anchor=(0.5, 1))
            self.addItem(t)
            self.labels[key] = t
        self.scale = 1.0
        self.dragging = False
        self.NASAL_Y = 3.4

    def update_view(self, voice, ctrl):
        g = voice.geom
        sub_p, sup_p, nas_p = voice.rms
        top = max(np.max(sup_p), np.max(sub_p), 50.0)
        L = 17.46 * voice.tract_scale
        dx_sup = L / g["n_sup"]
        dx_sub = 14.3 * voice.tract_scale / g["n_sub"]
        dx_nas = 11.1 * voice.tract_scale / g["n_nas"]
        self.scale = voice.tract_scale
        if voice.area is None:
            return
        r_sup = np.sqrt(np.maximum(voice.area, 1e-4) / np.pi)
        r_sub = np.sqrt(voice.sub_area / np.pi)[::-1]  # lungs on the left
        nas = voice.nasal_area.copy()
        nas[0] = max(voice.velum, 1e-4)
        r_nas = np.sqrt(nas / np.pi)
        xs = -(np.arange(g["n_sub"]) + 0.5) * dx_sub
        xs = xs[::-1]
        xu = (np.arange(g["n_sup"]) + 0.5) * dx_sup
        xv = (g["vel_j"] + 1) * dx_sup
        xn = xv + (np.arange(g["n_nas"]) + 0.5) * dx_nas
        self.sub.setOpts(x=xs, height=2 * r_sub, y0=-r_sub, width=dx_sub,
                         brushes=level_colors(sub_p[::-1], top), pen=None)
        self.sup.setOpts(x=xu, height=2 * r_sup, y0=-r_sup, width=dx_sup,
                         brushes=level_colors(sup_p, top), pen=None)
        self.nas.setOpts(x=xn, height=2 * r_nas, y0=self.NASAL_Y - r_nas,
                         width=dx_nas, brushes=level_colors(nas_p, top), pen=None)
        rv = np.sqrt(max(voice.velum, 0.0) / np.pi)
        top = r_sup[min(g["vel_j"], len(r_sup) - 1)]
        self.port.setOpts(x=[xv], width=[max(2 * rv, 0.02)], y0=[top],
                          height=[self.NASAL_Y - r_nas[0] - top])
        X = np.concatenate([xs, xu])
        R = np.concatenate([r_sub, r_sup])
        self.up.setData(X, R)
        self.lo.setData(X, -R)
        self.nup.setData(xn, self.NASAL_Y + r_nas)
        self.nlo.setData(xn, self.NASAL_Y - r_nas)
        self.labels["lungs"].setPos(xs[0] + 1.5, -1.25)
        self.labels["glottis"].setPos(0, -1.25)
        self.labels["lips"].setPos(xu[-1], -1.9)
        self.labels["nostrils"].setPos(xn[-1] - 0.5, self.NASAL_Y + 1.6)
        self.labels["velum"].setPos(xv - 0.8, self.NASAL_Y - 0.4)
        self.setXRange(xs[0] - 0.5, max(xu[-1], xn[-1]) + 0.5, padding=0)
        self.setYRange(-2.4, self.NASAL_Y + 2.2, padding=0)

    # mouse: tongue placement
    def _emit(self, ev):
        p = self.getPlotItem().vb.mapSceneToView(self.mapToScene(ev.position().toPoint()))
        x, y = p.x(), p.y()
        x_ref = x / self.scale
        if not (3.5 < x_ref < 17.4):
            return
        area = float(np.clip(np.pi * min(abs(y), 2.0) ** 2, 0.0, 6.0))
        self.marker.setData([x], [y])
        self.tongue.emit((x_ref, area))

    def mousePressEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            self.dragging = True
            self._emit(ev)

    def mouseMoveEvent(self, ev):
        if self.dragging:
            self._emit(ev)

    def mouseReleaseEvent(self, ev):
        if self.dragging:
            self.dragging = False
            self.marker.setData([], [])
            self.tongue.emit(None)


class FoldView(pg.PlotWidget):
    """Coronal section through the two vocal folds (two-mass model)."""

    def __init__(self):
        super().__init__(title="vocal folds (coronal)")
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.hideButtons()
        self.setXRange(-0.2, 0.2, padding=0)
        self.setYRange(-0.05, 0.5, padding=0)
        self.getPlotItem().hideAxis("left")
        self.getPlotItem().hideAxis("bottom")
        sc = pg.TextItem("true scale · view is 4 mm wide", color="#8a90a0", anchor=(0.5, 0))
        sc.setPos(0, 0.5)
        self.addItem(sc)
        self.left = QtWidgets.QGraphicsPolygonItem()
        self.right = QtWidgets.QGraphicsPolygonItem()
        for it in (self.left, self.right):
            it.setBrush(pg.mkBrush(200, 110, 110, 220))
            it.setPen(pg.mkPen("#f0b0b0", width=1.5))
            self.addItem(it)
        self.flow = pg.ArrowItem(angle=90, tipAngle=30, headLen=12,
                                 brush=pg.mkBrush(120, 180, 255, 200))
        self.addItem(self.flow)
        t = pg.TextItem("trachea ↑ air", color="#8a90a0", anchor=(0.5, 0))
        t.setPos(0, -0.01)
        self.addItem(t)

    def update_view(self, x1, x2, ag0, ug):
        from ..engine import IF_D1, IF_D2
        h1 = max((ag0 + 2 * LG * x1) / (2 * LG), 0.0)
        h2 = max((ag0 + 2 * LG * x2) / (2 * LG), 0.0)
        # lower mass (thick, IF_D1) then upper mass (IF_D2, drawn 3x taller)
        top = IF_D1 + 3 * IF_D2
        y = [0.0, 0.0, 0.6 * IF_D1, IF_D1, IF_D1, top, top + 0.08, top + 0.08, 0.0]
        w = 0.2
        xl = [-w, -h1 - 0.09, -h1, -h1, -h2, -h2, -h2 - 0.06, -w, -w]
        self.left.setPolygon(QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in zip(xl, y)]))
        self.right.setPolygon(QtGui.QPolygonF([QtCore.QPointF(-a, b) for a, b in zip(xl, y)]))
        s = float(np.clip(ug / 800.0, 0, 1))
        self.flow.setPos(0, 0.06 + 0.25 * s)
        self.flow.setOpacity(0.2 + 0.8 * s)


class Scopes(pg.GraphicsLayoutWidget):
    def __init__(self):
        super().__init__()
        self.p_ug = self.addPlot(title="glottal flow (cm³/s), 40 ms")
        self.c_ug = self.p_ug.plot(pen=pg.mkPen("#7ab8ff", width=1.5))
        self.p_ug.setYRange(-50, 900)
        self.nextRow()
        self.p_out = self.addPlot(title="radiated sound, 40 ms")
        self.c_out = self.p_out.plot(pen=pg.mkPen(ACCENT, width=1.2))
        self.p_out.setYRange(-1, 1)
        for p in (self.p_ug, self.p_out):
            p.hideAxis("bottom")
            p.setMouseEnabled(False, False)
            p.hideButtons()

    def update_view(self, engine):
        n = int(0.04 * FS_OUT)
        self.c_ug.setData(engine.ug.last(n))
        self.c_out.setData(engine.audio.last(n))


class SpectrumView(pg.GraphicsLayoutWidget):
    NFFT = 4096
    COLS = 160

    def __init__(self):
        super().__init__()
        self.p = self.addPlot(title="spectrum (dB) · formants of current tract shape")
        self.curve = self.p.plot(pen=pg.mkPen("#a0e0a0", width=1.2))
        self.p.setXRange(0, 6000)
        self.p.setYRange(-90, 0)
        self.p.setMouseEnabled(False, False)
        self.p.hideButtons()
        self.formant_lines = [pg.InfiniteLine(angle=90, pen=pg.mkPen(ACCENT, style=QtCore.Qt.DashLine))
                              for _ in range(4)]
        for ln in self.formant_lines:
            self.p.addItem(ln)
        self.nextRow()
        self.sp = self.addPlot(title="spectrogram (0–8 kHz)")
        self.img = pg.ImageItem()
        self.sp.addItem(self.img)
        self.sp.hideAxis("bottom")
        self.sp.setMouseEnabled(False, False)
        self.sp.hideButtons()
        self.freqs = np.fft.rfftfreq(2048, 1 / FS_OUT)
        self.nb = int(np.searchsorted(self.freqs, 8000))
        self.data = np.full((self.COLS, self.nb), -100.0, np.float32)
        self.img.setColorMap(pg.colormap.get("inferno"))
        self.img.setRect(QtCore.QRectF(0, 0, self.COLS, 8000))
        self.sp.setYRange(0, 8000)
        self.win = np.hanning(self.NFFT)
        self.win2 = np.hanning(2048)
        self._fcount = 0

    def update_view(self, engine, ctrl_area, scale):
        x = engine.audio.last(self.NFFT)
        S = 20 * np.log10(np.abs(np.fft.rfft(x * self.win)) / (self.NFFT / 4) + 1e-9)
        f = np.fft.rfftfreq(self.NFFT, 1 / FS_OUT)
        self.curve.setData(f, S)
        y = engine.audio.last(2048)
        col = 20 * np.log10(np.abs(np.fft.rfft(y * self.win2))[:self.nb] / 512 + 1e-9)
        self.data = np.roll(self.data, -1, axis=0)
        self.data[-1] = col
        self.img.setImage(self.data, autoLevels=False, levels=(-90, -10))
        self.img.setRect(QtCore.QRectF(0, 0, self.COLS, 8000))
        self._fcount += 1
        if ctrl_area is not None and self._fcount % 6 == 0:
            fm = tract.tract_formants(ctrl_area, fmax=6000, n=600) / scale
            for i, ln in enumerate(self.formant_lines):
                ln.setValue(fm[i] if i < len(fm) else -100)


class Timeline(pg.PlotWidget):
    """Piano-roll of the compiled score with phones and a playhead."""

    def __init__(self):
        super().__init__()
        self.setMenuEnabled(False)
        self.setLabel("bottom", "time (s)")
        self.setLabel("left", "MIDI")
        self.head = pg.InfiniteLine(angle=90, pen=pg.mkPen(ACCENT, width=2))
        self.items = []
        self.addItem(self.head)

    def show_score(self, comp):
        for it in self.items:
            self.removeItem(it)
        self.items = []
        pitched = [n for n in comp.notes if n.pitch > 0]
        if not pitched:
            return
        midis = [69 + 12 * np.log2(n.pitch / 440) for n in pitched]
        lo, hi = min(midis) - 4, max(midis) + 3
        for n, m in zip(pitched, midis):
            r = QtWidgets.QGraphicsRectItem(n.start, m - 0.4, n.end - n.start, 0.8)
            r.setBrush(pg.mkBrush(90, 140, 220, 200))
            r.setPen(pg.mkPen(None))
            self.addItem(r)
            self.items.append(r)
        f0 = comp.ctrl["f0"]
        t = np.arange(len(f0)) / (len(f0) / comp.duration)
        c = self.plot(t, 69 + 12 * np.log2(f0 / 440), pen=pg.mkPen("#ffffff", width=1))
        self.items.append(c)
        for s, a, b in comp.segments:
            if s == "_":
                continue
            kind = P.phone(s).kind
            col = "#a0e0a0" if kind == "vowel" else "#ffb070"
            txt = pg.TextItem(s, color=col, anchor=(0, 0.5))
            txt.setPos(a, lo + 1.2)
            self.addItem(txt)
            ln = pg.PlotDataItem([a, a], [lo + 0.5, lo + 1.9], pen=pg.mkPen("#555a66"))
            self.addItem(ln)
            self.items += [txt, ln]
        self.setXRange(0, comp.duration)
        self.setYRange(lo, hi)

    def set_time(self, t):
        self.head.setValue(t)


# --------------------------------------------------------------------------
# Control panels
# --------------------------------------------------------------------------

class VowelChart(pg.PlotWidget):
    """Clickable IPA vowel trapezoid. Rounded vowels sit right of their
    unrounded partners; the small label under each is its X-SAMPA symbol."""

    picked = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        from ..vowels import TABLE
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.hideButtons()
        self.getPlotItem().hideAxis("left")
        self.getPlotItem().hideAxis("bottom")
        self.setMinimumHeight(230)
        edge = pg.mkPen("#4a5060", width=1.5)
        self.plot([0, 4.6, 4.6, 2.3, 0], [0, 0, -6, -6, 0], pen=edge)
        for h in (2, 4):
            self.plot([h / 6 * 2.3, 4.6], [-h, -h], pen=pg.mkPen("#2e333d"))
        self.plot([2.3, 3.45], [0, -6], pen=pg.mkPen("#2e333d"))   # central line
        self.pos = {}
        self.labels = {}
        from ..vowels import chart_xy
        for sym, (ipa, h, bk, rnd, _) in TABLE.items():
            x, y = chart_xy(sym)
            self.pos[sym] = (x, y)
            t = pg.TextItem(ipa, color=FG, anchor=(0.5, 0.5))
            f = t.textItem.font()
            f.setPointSize(13)
            t.setFont(f)
            t.setPos(x, y)
            self.addItem(t)
            sx = pg.TextItem(sym, color="#7f8696", anchor=(0.5, 0.0))
            sx.setPos(x, y - 0.25)
            self.addItem(sx)
            self.labels[sym] = (t, sx, ipa)
        from .notation import notation
        notation().changed.connect(self.apply_notation)
        self.apply_notation(notation().mode)
        self.marker = pg.ScatterPlotItem(size=30, pen=pg.mkPen(ACCENT, width=2),
                                         brush=pg.mkBrush(0, 0, 0, 0))
        self.addItem(self.marker)
        self.setXRange(-0.5, 5.1, padding=0)
        self.setYRange(-6.8, 0.6, padding=0)
        self.select("a")

    def apply_notation(self, mode):
        for sym, (big, small, ipa) in self.labels.items():
            big.setText(sym if mode == "xsampa" else ipa)
            small.setVisible(mode == "both")

    def select(self, sym):
        if sym in self.pos:
            x, y = self.pos[sym]
            self.marker.setData([x], [y])

    dragged = QtCore.Signal(float, float)

    def _xy(self, ev):
        p = self.getPlotItem().vb.mapSceneToView(self.mapToScene(ev.position().toPoint()))
        return p.x(), p.y()

    def mousePressEvent(self, ev):
        """Click on a symbol to select that vowel; drag anywhere to blend
        continuously between neighbouring vowels (as in Pink Trombone)."""
        x, y = self._xy(ev)
        best = min(self.pos, key=lambda s: (self.pos[s][0] - x) ** 2
                   + 0.5 * (self.pos[s][1] - y) ** 2)
        d = ((self.pos[best][0] - x) ** 2 + (self.pos[best][1] - y) ** 2) ** 0.5
        if d < 0.25:
            self.select(best)
            self.picked.emit(best)
        else:
            self.marker.setData([x], [y])
            self.dragged.emit(x, y)

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            x, y = self._xy(ev)
            self.marker.setData([x], [y])
            self.dragged.emit(x, y)


class UstImportDialog(QtWidgets.QDialog):
    """Pick a section of a UST to import: piano roll of the whole song with a
    draggable selection, a phrase list with lyrics and times, transpose and
    voice controls."""

    def __init__(self, u, parent=None):
        super().__init__(parent)
        from .. import ust
        self.u, self.ust = u, ust
        self.setWindowTitle(f"Import UST — {u.name or 'untitled'}")
        self.resize(1100, 720)
        self.ph = ust.phrases(u)
        lay = QtWidgets.QVBoxLayout(self)
        total = u.notes[-1].start + u.notes[-1].dur if u.notes else 0
        lay.addWidget(QtWidgets.QLabel(
            f"{len(u.notes)} notes · {len(self.ph)} phrases · {u.tempo:g} BPM · "
            f"{ust.fmt_time(total)}.  Drag the shaded region or its edges, or pick "
            "phrases in the list (shift/ctrl for several). Scroll to zoom."))
        self.roll = pg.PlotWidget()
        self.roll.setLabel("bottom", "time (s)")
        self.roll.setLabel("left", "note")
        self.roll.setMouseEnabled(x=True, y=False)
        self.roll.getAxis("left").setTicks([[(m, ust.note_name(m)) for m in range(24, 109, 12)]])
        sung = [n for n in u.notes if ust.lyric_to_phones(n.lyric)[0] != "rest"]
        for n in sung:
            r = QtWidgets.QGraphicsRectItem(n.start, n.notenum - 0.4, n.dur, 0.8)
            r.setBrush(pg.mkBrush(90, 140, 220, 210))
            r.setPen(pg.mkPen(None))
            self.roll.addItem(r)
        for p in self.ph:
            t = pg.TextItem(str(p.index), color="#a0a6b4", anchor=(0, 1))
            t.setPos(p.start, p.high + 1.2)
            self.roll.addItem(t)
        self.band = pg.LinearRegionItem(brush=pg.mkBrush(224, 160, 64, 50))
        self.band.sigRegionChanged.connect(self._region_changed)
        self.roll.addItem(self.band)
        if sung:
            lo = min(n.notenum for n in sung)
            hi = max(n.notenum for n in sung)
            self.roll.setYRange(lo - 2, hi + 3)
        lay.addWidget(self.roll, 3)

        mid = QtWidgets.QHBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.list.setFont(f)
        for p in self.ph:
            self.list.addItem(f"{p.index:3d}  {ust.fmt_time(p.start):>7s}  "
                              f"{ust.note_name(p.low):>4s}-{ust.note_name(p.high):<4s}  {p.text}")
        self.list.itemSelectionChanged.connect(self._list_changed)
        mid.addWidget(self.list, 3)

        form = QtWidgets.QFormLayout()
        self.transpose = QtWidgets.QSpinBox()
        self.transpose.setRange(-36, 36)
        self.transpose.setSuffix(" semitones")
        self.transpose.valueChanged.connect(self._update_info)
        form.addRow("Transpose", self.transpose)
        self.voice = QtWidgets.QComboBox()
        from .. import voiceprint
        self.voice.addItems(["Auto (from pitch)", "Female (0.85)", "Male (1.0)", "Child (0.75)"]
                            + [f"Profile: {n}" for n in voiceprint.available()])
        form.addRow("Voice", self.voice)
        self.suggest = QtWidgets.QPushButton("Suggest transpose")
        self.suggest.setToolTip("Shift the selection into a comfortable range for the chosen voice")
        self.suggest.clicked.connect(self._suggest)
        form.addRow("", self.suggest)
        self.play_after = QtWidgets.QCheckBox("Play after import")
        self.play_after.setChecked(True)
        form.addRow("", self.play_after)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        form.addRow(self.info)
        box = QtWidgets.QWidget()
        box.setLayout(form)
        mid.addWidget(box, 2)
        lay.addLayout(mid, 2)

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Import")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        if self.ph:
            self.list.item(0).setSelected(True)

    # selection helpers
    def _list_changed(self):
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        if not rows:
            return
        a, b = self.ph[rows[0]].start, self.ph[rows[-1]].end
        self.band.blockSignals(True)
        self.band.setRegion((a - 0.05, b + 0.05))
        self.band.blockSignals(False)
        self.roll.setXRange(a - 3, b + 3)
        self.list.scrollToItem(self.list.item(rows[0]))
        self._update_info()

    def _region_changed(self):
        self._update_info()

    def selected_notes(self):
        a, b = self.band.getRegion()
        return [n for n in self.u.notes if n.start + n.dur > a + 1e-3 and n.start < b - 1e-3]

    def _update_info(self):
        sel = [n for n in self.selected_notes()
               if self.ust.lyric_to_phones(n.lyric)[0] == "sing"]
        if not sel:
            self.info.setText("Nothing selected.")
            return
        tr = self.transpose.value()
        lo = min(n.notenum for n in sel) + tr
        hi = max(n.notenum for n in sel) + tr
        a, b = self.band.getRegion()
        self.info.setText(
            f"<b>{len(sel)} sung notes</b>, {max(0, b - a):.1f} s<br>"
            f"range after transpose: <b>{self.ust.note_name(lo)}–{self.ust.note_name(hi)}</b>"
            f"<br><span style='color:#8a90a0'>comfortable: male ~A2–A4, female ~F3–D5</span>")

    def _scale(self):
        return {0: None, 1: 0.85, 2: 1.0, 3: 0.75}.get(self.voice.currentIndex())

    def _profile(self):
        t = self.voice.currentText()
        return t.split(": ", 1)[1] if t.startswith("Profile: ") else None

    def _suggest(self):
        sel = [n.notenum for n in self.selected_notes()
               if self.ust.lyric_to_phones(n.lyric)[0] == "sing"]
        if not sel:
            return
        med = sorted(sel)[len(sel) // 2]
        prof = self._profile()
        if prof:
            from .. import voiceprint
            p = voiceprint.load(prof)
            target = int(round(69 + 12 * np.log2(p.f0 / 440)))     # the bank's own pitch
        else:
            target = {None: 64, 0.85: 64, 1.0: 55, 0.75: 69}[self._scale()]   # E4 / G3 / A4
        self.transpose.setValue(int(round((target - med) / 12.0)) * 12
                                if abs(target - med) >= 9 else target - med)

    def score_text(self):
        a, b = self.band.getRegion()
        return self.ust.to_score(self.u, start=max(0.0, a), length=b - a,
                                 transpose=self.transpose.value(), scale=self._scale(),
                                 profile=self._profile())[0]


def _singers_dir():
    from .. import enunu
    return enunu.singers_dir()


def ensure_features(parent, feature, *modules):
    """Offer to install modules an optional feature needs. When everything
    is present returns True; otherwise asks, installs on request, and tells
    the user to restart Treble NLSF before trying the feature again."""
    from .. import deps
    missing = deps.missing(*modules)
    if not missing:
        return True
    pkgs = [deps.PIP_NAMES.get(m, m) for m in missing]
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Question)
    box.setWindowTitle("Missing component")
    box.setText(f"{feature} needs {', '.join(missing)}, which is not installed.")
    box.setInformativeText("Install now? (internet needed"
                           + (", torch is a large download" if "torch" in missing else "")
                           + ". Restart Treble NLSF afterwards and try again.)")
    box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Yes
                           | QtWidgets.QMessageBox.StandardButton.No)
    box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.No)
    if box.exec() != QtWidgets.QMessageBox.StandardButton.Yes:
        return False
    import sys
    progress = QtWidgets.QProgressDialog(f"Installing {', '.join(pkgs)} …",
                                         "Cancel", 0, 0, parent)
    progress.setWindowTitle("Installing dependency")
    progress.setMinimumDuration(0)
    proc = QtCore.QProcess(parent)
    proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
    cancelled = {"v": False}

    def finished(code, _status):
        progress.close()
        if cancelled["v"]:
            return
        if code == 0:
            QtWidgets.QMessageBox.information(
                parent, "Installed",
                f"Installed {', '.join(pkgs)}. Restart Treble NLSF, then try again.")
        else:
            QtWidgets.QMessageBox.warning(
                parent, "Install failed",
                f"Could not install {', '.join(pkgs)}. Install them manually:\n"
                f"pip install {' '.join(pkgs)}")

    proc.finished.connect(finished)
    def on_cancel():
        cancelled["v"] = True
        proc.kill()
    progress.canceled.connect(on_cancel)
    proc.start(sys.executable, ["-m", "pip", "install", *pkgs])
    progress.exec()
    return False


class VoiceprintDialog(QtWidgets.QDialog):
    """Build a voice profile from a voicebank without the command line. The
    analysis runs as a separate process (python -m nlsf voiceprint ...) with
    a capped worker pool, so the UI stays responsive."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New voiceprint")
        self.resize(900, 760)
        self.made = None
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        row = QtWidgets.QHBoxLayout()
        self.bank = QtWidgets.QComboBox()
        self.bank.setEditable(True)
        for d in sorted(glob.glob(os.path.join(_singers_dir(), "*"))):
            if (glob.glob(os.path.join(d, "**", "oto.ini"), recursive=True)
                    or os.path.exists(os.path.join(d, "nlsf.txt"))):
                self.bank.addItem(os.path.basename(d), d)
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(self.bank, 1)
        row.addWidget(browse)
        form.addRow("Voicebank", row)
        self.folder = QtWidgets.QComboBox()
        form.addRow("Subfolder", self.folder)
        self.name = QtWidgets.QLineEdit()
        form.addRow("Profile name", self.name)
        self.per = QtWidgets.QSpinBox()
        self.per.setRange(8, 100)
        self.per.setValue(30)
        form.addRow("Samples per vowel", self.per)
        self.cons = QtWidgets.QCheckBox("Fit consonants too (fricatives, stops, h)")
        self.cons.setChecked(True)
        self.cons.setToolTip("Matches each consonant's noise spectrum, level and VOT to the "
                             "bank's CV samples (about a minute more)")
        self.cons_only = QtWidgets.QCheckBox("Only consonants: keep this profile's vowels")
        self.cons_only.setToolTip("Refit the consonants of an existing profile of this name")
        form.addRow("", self.cons)
        form.addRow("", self.cons_only)
        self.ap = QtWidgets.QCheckBox(
            "Also train the AI autopitch model (DiffSinger datasets only)")
        self.ap.setEnabled(False)
        self.ap.setToolTip("Trains the pitch-style model on the dataset and exports "
                           "pitch.onnx to the matching OpenUtau bank (NLSF <profile>), "
                           "or next to the dataset folder when there is no bank")
        form.addRow("", self.ap)
        self.ds_note = QtWidgets.QLabel("")
        self.ds_note.setStyleSheet("color:#8a90a0")
        form.addRow("", self.ds_note)
        self.table = QtWidgets.QLineEdit()
        self.table.setPlaceholderText("(none: kana, ARPAbet and X-SAMPA aliases are understood by default)")
        tbrowse = QtWidgets.QPushButton("Browse…")
        tbrowse.clicked.connect(self._browse_table)
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(self.table, 1)
        trow.addWidget(tbrowse)
        form.addRow("Phoneme table", trow)
        self.detect_btn = QtWidgets.QPushButton("Preview aliases")
        self.detect_btn.setToolTip("Reads the bank's oto.ini and reports which aliases resolve on "
                                   "their own and which tokens a phoneme table would need to map")
        self.detect_btn.clicked.connect(self._detect)
        form.addRow("", self.detect_btn)
        lay.addLayout(form)
        note = QtWidgets.QLabel("""
        The voiceprinter will read the folder you give it and build a profile of the character's voice.
        This profile can then be used in the OpenUtau fork included, or the rudementary editor in this program.
        Diffsinger datasets are also supported, and will allow you to train an autopitch model for the dataset.
        If the banks uses an alternate or non-standard phoneme set, you can provide a phoneme table in JSON format to map the aliases to the expected X-SAMPA phonemes.
        """)
        note.setWordWrap(True)
        note.setStyleSheet("color:#8a90a0")
        lay.addWidget(note)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        lay.addWidget(self.log, 2)
        self.report = QtWidgets.QLabel()
        self.report.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(self.report, 2)
        bb = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Analyse")
        self.run_btn.clicked.connect(self.run)
        self.use_btn = QtWidgets.QPushButton("Use this profile")
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(self.accept)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.reject)
        for b in (self.run_btn, self.use_btn, close):
            bb.addWidget(b)
        lay.addLayout(bb)
        self.proc = QtCore.QProcess(self)
        self.proc.setWorkingDirectory(ROOT)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.bank.currentIndexChanged.connect(self._bank_changed)
        self._bank_changed()

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Voicebank folder", _singers_dir())
        if d:
            self.bank.addItem(os.path.basename(d), d)
            self.bank.setCurrentIndex(self.bank.count() - 1)

    def _bank_path(self):
        return self.bank.currentData() or self.bank.currentText()

    def _bank_changed(self):
        bank = self._bank_path()
        self.folder.clear()
        self.folder.addItem("(all)", "")
        if bank and os.path.isdir(bank):
            subs = sorted({os.path.relpath(os.path.dirname(o), bank)
                           for o in glob.glob(os.path.join(bank, "**", "oto.ini"), recursive=True)})
            for sub in subs:
                if sub != ".":
                    self.folder.addItem(sub, sub)
            base = os.path.basename(bank.rstrip("/"))
            self.name.setText("".join(c if c.isalnum() else "_" for c in base).strip("_").lower()[:24])
        from .. import voiceprint as VP
        pairs = VP.dataset_pairs(bank) if bank and os.path.isdir(bank) else []
        is_ds = bool(pairs)
        self.ap.setEnabled(is_ds)
        if not is_ds:
            self.ap.setChecked(False)
        self.detect_btn.setEnabled(not is_ds)
        self.cons.setEnabled(not is_ds)
        self.cons_only.setEnabled(not is_ds)
        if is_ds:
            self.cons.setChecked(False)
        self.ds_note.setText(
            f"DiffSinger dataset: {len(pairs)} labelled songs — voiceprint + autopitch "
            "supported" if is_ds else "")

    def _browse_table(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Phoneme table (JSON)", ROOT, "JSON (*.json);;All files (*)")
        if f:
            self.table.setText(f)

    def _table_map(self):
        """The table file's map, or None; reports problems to the log."""
        p = self.table.text().strip()
        if not p:
            return None
        try:
            from ..cli import _load_table
            return _load_table(p)
        except Exception as e:
            self.log.appendPlainText(f"phoneme table could not be read: {e}")
            return False

    def _detect(self):
        bank = self._bank_path()
        if not bank or not os.path.isdir(bank):
            self.log.appendPlainText("pick a voicebank folder first")
            return
        table = self._table_map()
        if table is False:
            return
        from .. import voiceprint as VP
        rep = VP.scan(bank, self.folder.currentData() or None, table)
        n = sum(len(v) for k, v in rep.items() if k != "tokens")
        nv, nc = len(rep["vowel"]), len(rep["cv"])
        self.log.appendPlainText(
            f"\n{n} distinct aliases: {nv} vowels, {nc} CVs, {n - nv - nc} unresolved")
        if rep["vowel"]:
            vs = sorted(rep["vowel"].items())
            shown = " ".join(f"{k}->{v}" for k, v in vs[:40])
            if len(vs) > 40:
                shown += f" ... (+{len(vs) - 40} more)"
            self.log.appendPlainText("vowels: " + shown)
        if rep["cv"]:
            cs = sorted(rep["cv"].items())
            shown = " ".join(f"{k}->{c}+{v}" for k, (c, v) in cs[:40])
            if len(cs) > 40:
                shown += f" ... (+{len(cs) - 40} more)"
            self.log.appendPlainText("CVs: " + shown)
        if rep["other"]:
            self.log.appendPlainText("unresolved tokens (map these in a phoneme-table JSON):")
            for tok, cnt in sorted(rep["tokens"].items(), key=lambda kv: -kv[1])[:60]:
                self.log.appendPlainText(f"  {tok} x{cnt}")
            if len(rep["tokens"]) > 60:
                self.log.appendPlainText(f"  ... (+{len(rep['tokens']) - 60} more)")

    def run(self):
        import sys
        bank = self._bank_path()
        name = self.name.text().strip()
        if not bank or not name:
            return
        args = ["-m", "nlsf", "voiceprint", bank, "--name", name, "--max", str(self.per.value())]
        if self.folder.currentData():
            args += ["--folder", self.folder.currentData()]
        table = self._table_map()
        if table is False:
            return
        if table:
            args += ["--table", self.table.text().strip()]
        if self.cons_only.isChecked():
            from .. import voiceprint
            if name not in voiceprint.available():
                self.log.setPlainText(f"no profile named {name!r} yet: analyse it first")
                return
            args.append("--consonants-only")
        elif self.cons.isChecked():
            args.append("--consonants")
        if self.ap.isEnabled() and self.ap.isChecked():
            args.append("--autopitch")
        self.log.clear()
        self.report.clear()
        self.use_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        self.log.appendPlainText("analysing ... (about 1-3 minutes)\n")
        self.proc.start(sys.executable, args)

    def _read(self):
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in text.splitlines():
            if "Warning" in line or "warnings.warn" in line or line.startswith("  return"):
                continue
            self.log.appendPlainText(line)

    def _done(self, code, _status):
        self.run_btn.setEnabled(True)
        name = self.name.text().strip()
        if code != 0:
            self.log.appendPlainText(f"\nfailed (exit code {code})")
            text = self.log.toPlainText()
            key = "No module named '"
            i = text.find(key)
            if i >= 0:
                ensure_features(self, "Voiceprint", text[i + len(key):].split("'")[0])
            return
        img = os.path.join(ROOT, "out", f"voiceprint_{name}.png")
        if os.path.exists(img):
            pm = QtGui.QPixmap(img)
            self.report.setPixmap(pm.scaledToWidth(min(860, pm.width()), QtCore.Qt.SmoothTransformation))
        self.made = name
        self.use_btn.setEnabled(True)

    def reject(self):
        if self.proc.state() != QtCore.QProcess.NotRunning:
            self.proc.kill()
        super().reject()


def _hsv_image(hue, w, h):
    """QImage of the pad at one hue: x = saturation, y = value (top = 1)."""
    s = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    v = np.linspace(1, 0, h)[:, None].repeat(w, 1)
    i = np.floor(hue * 6) % 6
    f = hue * 6 - np.floor(hue * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r, g, b = [(v, q, p, p, t, v)[int(i)], (t, v, v, q, p, p)[int(i)], (p, p, t, v, v, q)[int(i)]]
    rgb = np.dstack([r, g, b])
    a = np.ascontiguousarray((rgb * 255).round().astype(np.uint8))
    img = QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return img.copy()


class ColourPad(QtWidgets.QWidget):
    """The masculine/feminine x tone pad (saturation x value at one hue)."""
    changed = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.hue, self.fem, self.tone = 0.85, 0.66, 0.68
        self._img, self._img_key = None, None
        self.setMinimumSize(240, 240)
        self.setCursor(QtCore.Qt.CrossCursor)

    def sizeHint(self):
        return QtCore.QSize(300, 300)

    def set(self, fem, tone, hue):
        self.fem, self.tone, self.hue = fem, tone, hue
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)
        key = (round(self.hue, 4), r.width(), r.height())
        if key != self._img_key:
            self._img, self._img_key = _hsv_image(self.hue, max(r.width(), 2), max(r.height(), 2)), key
        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(r), 10, 10)
        p.setClipPath(path)
        p.drawImage(r, self._img)
        p.setClipping(False)
        p.setPen(QtGui.QColor(255, 255, 255, 170))
        f = p.font()
        f.setPointSizeF(f.pointSizeF() * 0.9)
        p.setFont(f)
        p.drawText(r.adjusted(10, 0, -10, -8), QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom, "Masculine")
        p.drawText(r.adjusted(10, 0, -10, -8), QtCore.Qt.AlignRight | QtCore.Qt.AlignBottom, "Feminine")
        p.setPen(QtGui.QColor(0, 0, 0, 120))
        p.drawText(r.adjusted(10, 8, -10, 0), QtCore.Qt.AlignRight | QtCore.Qt.AlignTop, "bright ↑")
        p.setPen(QtGui.QColor(255, 255, 255, 140))
        p.drawText(r.adjusted(10, 0, -10, -26), QtCore.Qt.AlignRight | QtCore.Qt.AlignBottom, "dark ↓")
        x = r.left() + self.fem * r.width()
        y = r.top() + (1 - self.tone) * r.height()
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 2))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(QtCore.QPointF(x, y), 13, 13)
        p.setBrush(QtGui.QColor("white"))
        p.drawEllipse(QtCore.QPointF(x, y), 2, 2)

    def _pick(self, pos):
        r = self.rect().adjusted(1, 1, -1, -1)
        self.fem = float(np.clip((pos.x() - r.left()) / r.width(), 0, 1))
        self.tone = float(np.clip(1 - (pos.y() - r.top()) / r.height(), 0, 1))
        self.update()
        self.changed.emit()

    def mousePressEvent(self, ev):
        self._pick(ev.position())

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            self._pick(ev.position())


class HueStrip(QtWidgets.QWidget):
    """The hue: who the voice is."""
    changed = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.hue = 0.85
        self.setFixedHeight(22)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(1, 3, -1, -3)
        g = QtGui.QLinearGradient(r.left(), 0, r.right(), 0)
        for k in range(13):
            g.setColorAt(k / 12, QtGui.QColor.fromHsvF(min(k / 12, 0.9999), 0.85, 0.95))
        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(r), 6, 6)
        p.fillPath(path, g)
        x = r.left() + self.hue * r.width()
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 2))
        p.drawRect(QtCore.QRectF(x - 3, 1, 6, self.height() - 2))

    def _pick(self, pos):
        r = self.rect().adjusted(1, 3, -1, -3)
        self.hue = float(np.clip((pos.x() - r.left()) / r.width(), 0, 0.9999))
        self.update()
        self.changed.emit()

    def mousePressEvent(self, ev):
        self._pick(ev.position())

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            self._pick(ev.position())


class ColourVoiceDialog(QtWidgets.QDialog):
    """Make a voice from a colour (generate.py). Dragging on the pad changes
    the live voice at once (play it with the keyboard piano); Sing sample
    sings a test phrase through the live engine; Save runs the stability
    check in a separate process and stores the profile."""

    def __init__(self, panel, code="#AC3BA0"):
        super().__init__(panel)
        from .. import generate as G
        self.G, self.panel = G, panel
        self.setWindowTitle("New voice from a colour")
        self.setModal(False)
        self.resize(760, 560)
        self.made = None
        self.prof = None
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.pad = ColourPad()
        self.strip = HueStrip()
        left.addWidget(self.pad, 1)
        left.addWidget(QtWidgets.QLabel("Hue: who the voice is"))
        left.addWidget(self.strip)
        lay.addLayout(left, 1)

        right = QtWidgets.QVBoxLayout()
        row = QtWidgets.QHBoxLayout()
        self.hex = QtWidgets.QLineEdit()
        self.hex.setMaxLength(7)
        self.hex.setFixedWidth(96)
        self.hex.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.hex.setToolTip("Share this code: the same code is always the same voice")
        self.hex.editingFinished.connect(self._from_hex)
        rnd = QtWidgets.QPushButton("# Random")
        rnd.setToolTip("A new hue: another person of the same size and tone")
        rnd.clicked.connect(self._random)
        self.swatch = QtWidgets.QLabel()
        self.swatch.setFixedSize(28, 28)
        row.addWidget(self.swatch)
        row.addWidget(self.hex)
        row.addWidget(rnd)
        row.addStretch(1)
        right.addLayout(row)
        self.desc = QtWidgets.QLabel()
        self.desc.setWordWrap(True)
        self.desc.setTextFormat(QtCore.Qt.RichText)
        right.addWidget(self.desc)
        self.live_cb = QtWidgets.QCheckBox("Preview live (keyboard piano plays this voice)")
        self.live_cb.setChecked(True)
        self.live_cb.toggled.connect(lambda on: self._apply_live() if on else self.panel.restore_profile())
        right.addWidget(self.live_cb)
        sing = QtWidgets.QPushButton("Sing sample  ▶")
        sing.setToolTip("Sing a short Japanese phrase with this voice through the live engine")
        sing.clicked.connect(self._sing)
        right.addWidget(sing)
        form = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit()
        form.addRow("Profile name", self.name)
        self.install_cb = QtWidgets.QCheckBox("Add to OpenUtau")
        self.install_cb.setChecked(True)
        form.addRow("", self.install_cb)
        right.addLayout(form)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        right.addWidget(self.log)
        right.addStretch(1)
        bb = QtWidgets.QHBoxLayout()
        self.save_btn = QtWidgets.QPushButton("Save voice")
        self.save_btn.setToolTip("Stores the profile after a stability check (about 2 minutes)")
        self.save_btn.clicked.connect(self._save)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.reject)
        bb.addStretch(1)
        bb.addWidget(self.save_btn)
        bb.addWidget(close)
        right.addLayout(bb)
        lay.addLayout(right, 1)

        self.proc = QtCore.QProcess(self)
        self.proc.setWorkingDirectory(ROOT)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._apply_live)
        self.pad.changed.connect(self._from_pad)
        self.strip.changed.connect(self._from_pad)
        self._set_code(code)

    # -- state ----------------------------------------------------------
    def code(self):
        return self.G.code_of(self.pad.fem, self.pad.tone, self.strip.hue)

    def _set_code(self, code):
        fem, tone, hue = self.G.axes(code)
        self.pad.set(fem, tone, hue)
        self.strip.hue = hue
        self.strip.update()
        self._changed(self.G.parse_hex(code)[0])

    def _from_pad(self):
        self.pad.hue = self.strip.hue
        self.pad.update()
        self._changed(self.code())

    def _from_hex(self):
        try:
            self._set_code(self.hex.text())
        except ValueError:
            self.hex.setText(self._code)

    def _random(self):
        self._set_code(self.G.random_hue_code(self._code))

    def _changed(self, code):
        self._code = code
        self.hex.setText(code)
        self.swatch.setStyleSheet(f"background:{code}; border-radius:6px; border:1px solid #555")
        old = self.name.text()
        if not old or old.startswith("gen_"):
            self.name.setText("gen_" + code[1:].lower())
        self.prof = self.G.profile(code, self.name.text().strip() or None)
        s = self.prof.refinement["generated"]["settings"]
        ax = s["axes"]
        self.desc.setText(
            f"<b>{'feminine' if ax['feminine'] >= 0.5 else 'masculine'}</b> {ax['feminine']:.2f} · "
            f"<b>tone</b> {ax['tone']:.2f} · <b>hue</b> {ax['hue']:.2f}<br>"
            f"<span style='color:#8a90a0'>vocal tract {17.5 * self.prof.tract_scale:.1f} cm · "
            f"pitch centre {self.prof.f0:.0f} Hz · pharynx share {s['pharynx']:.2f}<br>"
            f"adduction {s['adduction']:+.3f} · taper {s['taper']:.4f} · breath {s['aspiration']:.2f} · "
            f"wall loss {s['hf_loss']:.2f}<br>"
            f"singer's ring (epilarynx) {s['epilarynx']:.2f} · nasal leak {s['velum']:.3f} · "
            f"vowel spread ×{s['vowel_space']['spread']:.2f}</span>")
        if self.live_cb.isChecked():
            self._debounce.start()

    def _apply_live(self):
        if self.prof is not None:
            self.panel.apply_profile(self.prof)

    def _sing(self):
        from ..score import compile_score, parse_score
        self._apply_live()
        comp = compile_score(parse_score(self.G.demo_score(self.prof, named=False)),
                             default_profile=self.prof)
        self.panel.e.play(comp)

    # -- saving ---------------------------------------------------------
    def _save(self):
        import sys
        name = self.name.text().strip()
        if not name or not all(c.isalnum() or c in "_-" for c in name):
            self.log.setPlainText("profile name: letters, digits, _ and - only")
            return
        args = ["-m", "nlsf.generate", self._code, "--name", name]
        if self.install_cb.isChecked():
            args.append("--install")
        self.log.setPlainText("checking stability (holds every vowel C3..C6, about 2 minutes) ...")
        self.save_btn.setEnabled(False)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("NLSF_WORKERS", "2")
        self.proc.setProcessEnvironment(env)
        self.proc.start(sys.executable, args)

    def _read(self):
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in text.splitlines():
            if "Warning" in line or "warnings.warn" in line or line.startswith("  return"):
                continue
            self.log.appendPlainText(line)

    def _done(self, code, _status):
        self.save_btn.setEnabled(True)
        if code != 0:
            self.log.appendPlainText(f"failed (exit code {code})")
            return
        self.made = self.name.text().strip()
        self.panel.refresh_profiles()
        self.panel.select_profile(self.made)
        self.log.appendPlainText(f"saved {self.made}" + (" · in OpenUtau after a singers refresh"
                                                         if self.install_cb.isChecked() else ""))

    def reject(self):
        if self.proc.state() != QtCore.QProcess.NotRunning:
            self.proc.kill()
        if self.made is None:
            self.panel.restore_profile()
        super().reject()


class BankDialog(QtWidgets.QDialog):
    """Which voices OpenUtau lists (data/banks.txt). Unticked banks are moved
    to backups/openutau_banks/ with their settings; ticking one again brings
    it back."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from .. import enunu, voiceprint
        self.enunu = enunu
        self.setWindowTitle("OpenUtau voicebanks")
        self.resize(520, 600)
        lay = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel(
            "Ticked voices get a bank in OpenUtau's Singers folder. The generic voices "
            "are always there. Other profiles stay usable here and from the command line.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8a90a0")
        lay.addWidget(note)
        flt = QtWidgets.QLineEdit()
        flt.setPlaceholderText("filter…")
        lay.addWidget(flt)
        self.list = QtWidgets.QListWidget()
        listed = set(enunu.read_bank_list() or voiceprint.available())
        fixed = ["generic"] + list(enunu.PRESETS)
        for n in fixed:
            it = QtWidgets.QListWidgetItem(f"{n}   (always)")
            it.setFlags(QtCore.Qt.ItemIsEnabled)
            it.setCheckState(QtCore.Qt.Checked)
            it.setData(QtCore.Qt.UserRole, None)
            self.list.addItem(it)
        gen = []
        for n in voiceprint.available():
            label = n
            if n.startswith("gen_"):
                label += "   (colour)"
            if os.path.isdir(enunu.bank_dir(n)):
                label += "   · installed"
            it = QtWidgets.QListWidgetItem(label)
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if n in listed else QtCore.Qt.Unchecked)
            it.setData(QtCore.Qt.UserRole, n)
            if n.startswith("gen_"):
                pr = voiceprint.load(n).refinement.get("generated", {})
                if pr.get("code"):
                    pm = QtGui.QPixmap(14, 14)
                    pm.fill(QtGui.QColor(pr["code"]))
                    it.setIcon(QtGui.QIcon(pm))
            self.list.addItem(it)
        flt.textChanged.connect(lambda t: [self.list.item(i).setHidden(t.lower() not in self.list.item(i).text().lower())
                                           for i in range(self.list.count())])
        lay.addWidget(self.list, 1)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(120)
        lay.addWidget(self.log)
        row = QtWidgets.QHBoxLayout()
        self.singers_label = QtWidgets.QLabel()
        self.singers_label.setStyleSheet("color:#8a90a0")
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._browse_singers)
        row.addWidget(self.singers_label, 1)
        row.addWidget(browse)
        lay.addLayout(row)
        self._refresh_singers_label()
        bb = QtWidgets.QHBoxLayout()
        apply_ = QtWidgets.QPushButton("Apply")
        apply_.clicked.connect(self.apply)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        bb.addStretch(1)
        bb.addWidget(apply_)
        bb.addWidget(close)
        lay.addLayout(bb)

    def _refresh_singers_label(self):
        d = self.enunu.singers_dir()
        suffix = "" if os.path.isdir(d) else "  (not found)"
        self.singers_label.setText("Singers folder: " + d + suffix)

    def _browse_singers(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "OpenUtau Singers folder", self.enunu.singers_dir())
        if d:
            self.enunu.save_singers_dir(d)
            self._refresh_singers_label()

    def chosen(self):
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            n = it.data(QtCore.Qt.UserRole)
            if n and it.checkState() == QtCore.Qt.Checked:
                out.append(n)
        return out

    def apply(self):
        self.enunu.write_bank_list(self.chosen())
        if not os.path.isdir(self.enunu.singers_dir()):
            self.log.setPlainText("no OpenUtau Singers folder found — use Browse… to pick one, "
                                  "or the list is saved for later")
            return
        lines = []
        try:
            self.enunu.sync_banks(log=lines.append)
        except ModuleNotFoundError as e:
            ensure_features(self, "OpenUtau bank install", e.name)
            return
        lines.append("done: refresh the singers list in OpenUtau" if lines else "nothing to change")
        self.log.setPlainText("\n".join(lines))


class ListeningTestDialog(QtWidgets.QDialog):
    """A/B listening test against the real voicebank: play the real bank
    sample, the profile's render (A) and a candidate position (B), then
    save the listener's pick to out/listening-ratings.csv. The candidate
    starts at the profile's vowel position; drag the sliders to try other
    parameter sets. With Blind A/B on, positions stay out of the log and
    the A/B assignment reshuffles after every rating; the CSV always
    records which position each label actually played.
    """

    def __init__(self, parent=None, profile=None):
        super().__init__(parent)
        self.setWindowTitle("Listening test — real bank sample vs renders")
        self.resize(560, 560)
        from .. import voiceprint
        self.samples = {}          # vowel -> [(signal, fs, source)]
        self.prof = None
        self.swap = False          # blind: the A button plays the candidate
        self.effect = None
        self.effect_path = None
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.profile = QtWidgets.QComboBox()
        self.profile.addItems(voiceprint.available())
        if profile and self.profile.findText(profile) >= 0:
            self.profile.setCurrentText(profile)
        form.addRow("Voice profile", self.profile)
        self.bank = QtWidgets.QLineEdit()
        self.bank.setPlaceholderText("OpenUtau voicebank folder with recordings")
        form.addRow("Voicebank folder", self.bank)
        brow = QtWidgets.QHBoxLayout()
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        brow.addWidget(self.bank, 1)
        brow.addWidget(browse)
        form.addRow("", brow)
        load = QtWidgets.QPushButton("Load real samples")
        load.setToolTip("Collect steady vowel stretches from the bank, like voiceprinting does")
        load.clicked.connect(self._load)
        form.addRow("", load)
        lay.addLayout(form)
        self.log = QtWidgets.QLabel("Load a voicebank folder to get the real vowel samples.")
        self.log.setWordWrap(True)
        lay.addWidget(self.log)
        lay.addWidget(QtWidgets.QLabel("Vowel"))
        self.vowel = QtWidgets.QComboBox()
        self.vowel.currentTextChanged.connect(self._vowel_changed)
        lay.addWidget(self.vowel)
        pb = QtWidgets.QHBoxLayout()
        real = QtWidgets.QPushButton("Real (bank) ▶")
        real.clicked.connect(lambda: self._play("real"))
        a = QtWidgets.QPushButton("A ▶")
        a.clicked.connect(lambda: self._play("a"))
        b = QtWidgets.QPushButton("B ▶")
        b.clicked.connect(lambda: self._play("b"))
        for btn in (real, a, b):
            pb.addWidget(btn)
        lay.addLayout(pb)
        lay.addWidget(QtWidgets.QLabel("B: candidate vowel position"))
        self.sliders = {}
        for k in ("front", "open", "round"):
            s = Slider(k, 0.0, 1.0, 0.5)
            self.sliders[k] = s
            lay.addWidget(s)
        self.blind = QtWidgets.QCheckBox("Blind A/B (hide positions, reshuffle after each rating)")
        lay.addWidget(self.blind)
        rb = QtWidgets.QHBoxLayout()
        for text, choice in (("A better", "a"), ("B better", "b"), ("Tie", "tie")):
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _=False, c=choice: self._rate(c))
            rb.addWidget(btn)
        lay.addLayout(rb)
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("Optional note")
        lay.addWidget(self.note)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.reject)
        lay.addWidget(close)

    def _profile(self):
        from .. import voiceprint
        name = self.profile.currentText()
        if not name:
            return None
        if self.prof is None or self.prof.name != name:
            self.prof = voiceprint.load(name)
        return self.prof

    def _browse(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "Voicebank folder", self.bank.text())
        if p:
            self.bank.setText(p)

    def _load(self):
        from .. import voiceprint
        bank = self.bank.text().strip()
        if not bank:
            self.log.setText("Pick the voicebank folder first.")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.samples = voiceprint.collect(bank, per_vowel=2)
        except Exception as e:
            self.samples = {}
            self.log.setText(f"Could not read the bank: {e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.vowel.clear()
        self.vowel.addItems(sorted(self.samples))
        n = sum(len(lst) for lst in self.samples.values())
        self.log.setText(f"{len(self.samples)} vowels, {n} real samples loaded.")
        if self.samples:
            self._vowel_changed(self.vowel.currentText())

    def _vowel_changed(self, v):
        prof = self._profile()
        pos = prof.vowels.get(v) if prof else None
        if pos and "front" in pos:
            for k, s in self.sliders.items():
                s.set(float(pos.get(k, 0.5)))

    def _candidate(self):
        return {k: s.value() for k, s in self.sliders.items()}

    def _render(self, pos):
        from .. import vowels, voiceprint
        prof = self._profile()
        area = vowels.chart_shape(pos, prof.source.get("epilarynx", 0.5))
        out = voiceprint._render_vowel(area, prof.tract_scale, prof.f0 or 220.0,
                                       prof.source, 1.2)
        return out.audio, out.fs

    def _positions(self):
        prof = self._profile()
        pos = prof.vowels.get(self.vowel.currentText(), {}) if prof else {}
        if not pos or "front" not in pos:
            pos = {k: 0.5 for k in ("front", "open", "round")}
        a, b = pos, self._candidate()
        if self.blind.isChecked() and self.swap:
            a, b = b, a
        return a, b

    def _play(self, which):
        if which == "real":
            lst = self.samples.get(self.vowel.currentText()) or []
            if not lst:
                self.log.setText("No real sample for this vowel — load the bank first.")
                return
            x, fs, src = lst[0]
            self._sound(x, fs, f"real bank sample: {src}")
            return
        if self._profile() is None:
            return
        a, b = self._positions()
        pos = a if which == "a" else b
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            x, fs = self._render(pos)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if self.blind.isChecked():
            label = f"{which.upper()} playing"
        else:
            label = (f"{which.upper()}: front {pos['front']:.2f} open {pos['open']:.2f} "
                     f"round {pos['round']:.2f}")
        self._sound(x, fs, label)

    def _sound(self, x, fs, label):
        import tempfile
        from PySide6 import QtMultimedia
        import soundfile as sf
        x = np.asarray(x, float)
        x = x / (np.max(np.abs(x)) or 1) * 0.9
        if self.effect is not None:
            self.effect.stop()
            self.effect.deleteLater()
            try:
                os.remove(self.effect_path)
            except OSError:
                pass
        fd, self.effect_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(self.effect_path, x, fs)
        self.effect = QtMultimedia.QSoundEffect()
        self.effect.setSource(QtCore.QUrl.fromLocalFile(self.effect_path))
        self.effect.play()
        self.log.setText(label)

    def _rate(self, choice):
        import csv
        import json
        from datetime import datetime
        prof = self._profile()
        if prof is None:
            return
        a, b = self._positions()
        path = os.path.join(ROOT, "out", "listening-ratings.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new = not os.path.exists(path)
        fields = ["time", "profile", "bank", "vowel", "choice", "note", "blind", "a", "b"]
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({
                "time": datetime.now().isoformat(timespec="seconds"),
                "profile": prof.name,
                "bank": self.bank.text(),
                "vowel": self.vowel.currentText(),
                "choice": choice,
                "note": self.note.text(),
                "blind": self.blind.isChecked(),
                "a": json.dumps(a),
                "b": json.dumps(b),
            })
        self.log.setText(f"Saved “{choice}” for {self.vowel.currentText()} → {path}")
        if self.blind.isChecked():
            self.swap = not self.swap      # reshuffle after every rating
        self.note.clear()


class Slider(QtWidgets.QWidget):
    """Labelled slider over a float range, optionally logarithmic."""

    changed = QtCore.Signal(float)

    def __init__(self, name, lo, hi, value, fmt="{:.2f}", log=False, steps=1000):
        super().__init__()
        self.lo, self.hi, self.log, self.fmt, self.steps = lo, hi, log, fmt, steps
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.name = QtWidgets.QLabel(name)
        self.name.setMinimumWidth(110)
        self.s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.s.setRange(0, steps)
        self.val = QtWidgets.QLabel()
        self.val.setMinimumWidth(64)
        lay.addWidget(self.name)
        lay.addWidget(self.s, 1)
        lay.addWidget(self.val)
        self.s.valueChanged.connect(self._moved)
        self.set(value)

    def _to(self, i):
        x = i / self.steps
        if self.log:
            return self.lo * (self.hi / self.lo) ** x
        return self.lo + (self.hi - self.lo) * x

    def _from(self, v):
        if self.log:
            return int(round(np.log(v / self.lo) / np.log(self.hi / self.lo) * self.steps))
        return int(round((v - self.lo) / (self.hi - self.lo) * self.steps))

    def _moved(self, i):
        v = self._to(i)
        self.val.setText(self.fmt.format(v))
        self.changed.emit(v)

    def set(self, v):
        self.s.setValue(self._from(v))
        self.val.setText(self.fmt.format(v))

    def value(self):
        return self._to(self.s.value())


class LivePanel(QtWidgets.QWidget):
    def __init__(self, engine):
        super().__init__()
        self.e = engine
        live = engine.live
        lay = QtWidgets.QVBoxLayout(self)
        self.voice_btn = QtWidgets.QPushButton("Voice on  [Space]")
        self.voice_btn.setCheckable(True)
        self.voice_btn.toggled.connect(lambda on: live.set(voice_on=on))
        lay.addWidget(self.voice_btn)

        self.pitch = Slider("Pitch (Hz)", 60, 1100, 220, "{:.1f}", log=True)
        self.pitch.changed.connect(lambda v: live.set(f0=v))
        sliders = [
            self.pitch,
            ("Lung pressure (kPa)", 0.0, 2.0, 1.0, "{:.2f}", "lung"),
            ("Adduction (cm²)", -0.02, 0.15, 0.02, "{:.3f}", "adduction"),
            ("Register (chest → falsetto)", 0.0, 1.0, 0.0, "{:.2f}", "register"),
            ("Epilarynx Ae (cm²)", 0.2, 3.0, 0.5, "{:.2f}", "epilarynx"),
            ("Velum (cm²)", 0.0, 1.0, 0.0, "{:.2f}", "velum"),
            ("Aspiration gain", 0.0, 3.0, 1.0, "{:.2f}", "aspiration"),
            ("Vibrato (cents)", 0.0, 120.0, 0.0, "{:.0f}", "vib_depth"),
            ("Vibrato rate (Hz)", 3.0, 8.0, 5.5, "{:.1f}", "vib_rate"),
            ("Portamento (s)", 0.0, 0.3, 0.04, "{:.2f}", "portamento"),
        ]
        self.sliders = {}
        for item in sliders:
            if isinstance(item, Slider):
                lay.addWidget(item)
                continue
            name, lo, hi, v, fmt, attr = item
            s = Slider(name, lo, hi, v, fmt)
            s.changed.connect(lambda val, a=attr: live.set(**{a: val}))
            self.sliders[attr] = s
            lay.addWidget(s)

        self.vol = Slider("Volume", 0.0, 2.0, engine.volume, "{:.2f}")
        self.vol.changed.connect(lambda v: setattr(engine, "volume", v))
        lay.addWidget(self.vol)

        row = QtWidgets.QHBoxLayout()
        self.lock = QtWidgets.QCheckBox("Pitch lock")
        self.lock.setChecked(True)
        self.lock.toggled.connect(lambda on: engine.set_voice(pitch_lock=on))
        row.addWidget(self.lock)
        row.addWidget(QtWidgets.QLabel("Tract length ×"))
        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setRange(0.6, 1.3)
        self.scale.setSingleStep(0.05)
        self.scale.setValue(1.0)
        self.scale.setToolTip("1.0 = adult male (17.5 cm), 0.85 = adult female")
        self.scale.valueChanged.connect(lambda v: engine.set_voice(tract_scale=v))
        row.addWidget(self.scale)
        lay.addLayout(row)

        self.profile_bar = QtWidgets.QWidget()
        prow = QtWidgets.QHBoxLayout(self.profile_bar)
        prow.setContentsMargins(6, 4, 6, 0)
        prow.addWidget(QtWidgets.QLabel("<b>Voice</b>"))
        self.profile = QtWidgets.QComboBox()
        self.refresh_profiles()
        self.profile.currentIndexChanged.connect(self.set_profile)
        prow.addWidget(self.profile, 1)
        newvp = QtWidgets.QPushButton("Voiceprint…")
        newvp.setToolTip("Make a voice from a voicebank's recordings")
        newvp.clicked.connect(self.new_voiceprint)
        prow.addWidget(newvp)
        colour = QtWidgets.QPushButton("Colour…")
        colour.setToolTip("Make a new voice from a colour code")
        colour.clicked.connect(self.new_colour_voice)
        prow.addWidget(colour)
        edit = QtWidgets.QPushButton("Editor…")
        edit.setToolTip("Song editor: import a .ustx, edit notes, lyrics and expressions")
        edit.clicked.connect(lambda: self.open_editor())
        prow.addWidget(edit)
        banks = QtWidgets.QPushButton("Banks…")
        banks.setToolTip("Choose which voices OpenUtau lists")
        banks.clicked.connect(lambda: BankDialog(self).exec())
        prow.addWidget(banks)
        listen = QtWidgets.QPushButton("Listen…")
        listen.setToolTip("A/B listening test against the real voicebank samples")
        listen.clicked.connect(lambda: ListeningTestDialog(self, self.current_profile()).exec())
        prow.addWidget(listen)
        self.on_profile_changed = None   # set by the main window
        vrow = QtWidgets.QHBoxLayout()
        from .notation import notation, selector
        vrow.addWidget(QtWidgets.QLabel("Show phones as"))
        vrow.addWidget(selector(self))
        vrow.addStretch(1)
        lay.addLayout(vrow)
        self.vowel_label = QtWidgets.QLabel()
        self.vowel_label.setWordWrap(True)
        lay.addWidget(self.vowel_label)
        self.chart = VowelChart()
        self.chart.picked.connect(self.set_vowel)
        self.chart.dragged.connect(self.set_blend)
        lay.addWidget(self.chart)
        self.set_vowel("a")

        lay.addWidget(QtWidgets.QLabel("Consonants: hold a cell (IPA chart, voiceless | voiced)"))
        lay.addWidget(self._consonant_chart(live))
        notation().changed.connect(lambda _m: [b.setText(notation().label(s)) for b, s in self._cons_buttons])
        mods = QtWidgets.QHBoxLayout()
        mods.addWidget(QtWidgets.QLabel("+"))
        self.mod_boxes = []
        for code, name in MODIFIERS:
            cb = QtWidgets.QCheckBox(code)
            cb.setToolTip(f"{name} ({code}): applied to the consonant you hold")
            self.mod_boxes.append((cb, code))
            mods.addWidget(cb)
        mods.addStretch(1)
        lay.addLayout(mods)

        help_ = QtWidgets.QLabel(
            "Keyboard: Z S X D C V G B H N J M , = piano (hold to sing)\n"
            "↑/↓ octave · Space voice on/off · 1–7 vowels\n"
            "Drag in the mouth on the tract view to place the tongue.")
        help_.setStyleSheet("color:#8a90a0")
        lay.addWidget(help_)
        lay.addStretch(1)

    def new_voiceprint(self):
        dlg = VoiceprintDialog(self)
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.made:
            self.refresh_profiles()
            i = self.profile.findText(dlg.made)
            if i >= 0:
                self.profile.setCurrentIndex(i)

    def new_colour_voice(self):
        cur = self.current_profile()
        code = "#AC3BA0"
        if cur and cur.startswith("gen_"):
            from .. import voiceprint
            code = voiceprint.load(cur).refinement.get("generated", {}).get("code", code)
        self._colour_dlg = ColourVoiceDialog(self, code)
        self._colour_dlg.show()

    def open_editor(self, path=None):
        from .editor import EditorWindow
        if getattr(self, "_editor", None) is None:
            self._editor = EditorWindow(self.e, self, path)
        elif path:
            self._editor.open(path)
        self._editor.show()
        self._editor.raise_()

    def restore_profile(self):
        """Back to the voice the menu shows (after a colour preview)."""
        self.set_profile(self.profile.currentIndex())

    def refresh_profiles(self):
        from .. import voiceprint
        self.profile.blockSignals(True)
        self.profile.clear()
        self.profile.addItem("(generic voice)")
        self.profile.setToolTip("Voice used by both live mode and score playback")
        for name in voiceprint.available():
            self.profile.addItem(name)
        self.profile.blockSignals(False)

    def current_profile(self):
        i = self.profile.currentIndex()
        return self.profile.currentText() if i > 0 else None

    def select_profile(self, name):
        """Switch the voice menu to a profile name (None = generic)."""
        i = self.profile.findText(name) if name else 0
        if i >= 0 and i != self.profile.currentIndex():
            self.profile.setCurrentIndex(i)

    def set_profile(self, i):
        """Apply a voiceprint: tract length, the voice's vowels, its source."""
        from .. import voiceprint
        if self.on_profile_changed:
            self.on_profile_changed(self.current_profile())
        self.apply_profile(voiceprint.load(self.profile.currentText()) if i > 0 else None)

    def apply_profile(self, prof):
        """Make a Profile (or None: generic) the live voice, without the menu."""
        from .. import voiceprint
        live = self.e.live
        voiceprint.apply(prof)
        if prof is None:
            src, scale = {}, 1.0
        else:
            src, scale = prof.source, prof.tract_scale
        self.e.set_voice(hf_loss=src.get("hf_loss"),   # the profile's tract loss
                         wall_loss=src.get("wall"),    # and its wall loss
                         asp_cutoff=src.get("asp_cutoff"),   # and breath colour
                         pharynx=src.get("pharynx", 1.0),    # and proportions
                         chain_eq=src.get("chain_eq"),       # and recording chain
                         piriform=src.get("piriform"))       # and piriform sinuses
        self.scale.setValue(scale)                     # also rebuilds the Voice
        for attr, default in (("adduction", 0.02), ("aspiration", 1.0), ("lung", 1.0),
                              ("register", 0.0)):
            val = src.get(attr, default)
            self.sliders[attr].set(val)                # move the slider ...
            live.set(**{attr: val})                    # ... and apply
        live.set(taper=src.get("taper", 0.002), ref_f0=prof.f0 if prof else None)

    def _modded(self, sym):
        mods = "".join(code for cb, code in self.mod_boxes if cb.isChecked())
        return sym + mods

    def _consonant_chart(self, live):
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w)
        g.setSpacing(1)
        g.setContentsMargins(0, 0, 0, 0)
        small = QtGui.QFont()
        small.setPointSize(7)
        for j, pl in enumerate(PLACES):
            lab = QtWidgets.QLabel(pl)
            lab.setFont(small)
            lab.setStyleSheet("color:#8a90a0")
            lab.setAlignment(QtCore.Qt.AlignCenter)
            g.addWidget(lab, 0, 1 + j)
        from .notation import notation
        self._cons_buttons = []

        def button(sym):
            ph = P.PHONES[sym]
            b = QtWidgets.QPushButton(notation().label(sym))
            self._cons_buttons.append((b, sym))
            b.setFixedHeight(22)
            b.setMinimumWidth(14)
            b.setStyleSheet("padding:0px")
            b.setToolTip(f"[{ph.ipa}]  X-SAMPA {sym}  ·  {'voiced' if ph.voiced else 'voiceless'} {ph.kind}")
            held = {}
            def press(s=sym):
                held["s"] = self._modded(s)
                live.press(held["s"])
            def release():
                if "s" in held:
                    live.release(held.pop("s"))
            b.pressed.connect(press)
            b.released.connect(release)
            return b
        for i, (manner, cells) in enumerate(CHART):
            lab = QtWidgets.QLabel(manner)
            lab.setFont(small)
            lab.setStyleSheet("color:#8a90a0")
            g.addWidget(lab, 1 + i, 0)
            for j, cell in enumerate(cells):
                if not cell:
                    continue
                box = QtWidgets.QHBoxLayout()
                box.setSpacing(0)
                for sym in cell:
                    if sym:
                        box.addWidget(button(sym))
                    else:
                        sp = QtWidgets.QWidget()
                        sp.setFixedWidth(14)
                        box.addWidget(sp)
                g.addLayout(box, 1 + i, 1 + j)
        lab = QtWidgets.QLabel("Other")
        lab.setFont(small)
        lab.setStyleSheet("color:#8a90a0")
        g.addWidget(lab, 1 + len(CHART), 0)
        for j, sym in enumerate(OTHERS):
            g.addWidget(button(sym), 1 + len(CHART), 1 + j)
        return w

    def set_vowel(self, sym):
        from ..vowels import TABLE
        ipa, h, bk, rnd, F = TABLE[sym]
        heights = ["close", "near-close", "close-mid", "mid", "open-mid", "near-open", "open"]
        backs = {0.0: "front", 2.0: "central", 4.0: "back"}
        back = backs.get(bk, "near-front" if bk < 2 else "near-back")
        self.vowel_label.setText(
            f"Vowel  <b style='font-size:15px'>[{ipa}]</b>  X-SAMPA <b>{sym}</b> · "
            f"{heights[h]} {back} {'rounded' if rnd else 'unrounded'} · "
            f"target F1/F2 {F[0]}/{F[1]} Hz &nbsp; <span style='color:#8a90a0'>[keys 1–7: a e i o u U @]</span>")
        self.chart.select(sym)
        self.e.live.set(vowel=sym, vowel_xy=None)

    def set_blend(self, x, y):
        from ..vowels import TABLE, blend_area, blend_weights, resonances, sim_grid
        w = sorted(blend_weights(x, y), key=lambda t: -t[1])
        self.e.live.set(vowel_xy=(x, y))
        F = resonances(blend_area(x, y), 2, grid=sim_grid(self.e.voice.tract_scale)) * 1.06
        mix = " + ".join(f"{TABLE[s][0]} {100 * v:.0f}%" for s, v in w)
        self.vowel_label.setText(
            f"Vowel blend: <b>{mix}</b> · F1/F2 ≈ {F[0]:.0f}/{F[1]:.0f} Hz "
            f"&nbsp; <span style='color:#8a90a0'>(drag on the chart; click a symbol to snap)</span>")

    def set_vowel_index(self, i):
        keys = ["a", "e", "i", "o", "u", "U", "@"]
        if 0 <= i < len(keys):
            self.set_vowel(keys[i])


class ScorePanel(QtWidgets.QWidget):
    def __init__(self, engine, timeline):
        super().__init__()
        self.e = engine
        self.timeline = timeline
        self.comp = None
        self.path = None
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.examples = QtWidgets.QComboBox()
        self.examples.addItem("— examples —")
        for f in sorted(glob.glob(os.path.join(SCORES, "*.txt"))):
            self.examples.addItem(os.path.basename(f), f)
        self.examples.activated.connect(self._example)
        row.addWidget(self.examples, 1)
        for name, fn in (("Open…", self.open), ("Save…", self.save),
                         ("Import UST…", self.import_ust)):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.edit = QtWidgets.QPlainTextEdit()
        f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.edit.setFont(f)
        lay.addWidget(self.edit, 1)
        row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("▶ Play  [Ctrl+Enter]")
        self.play_btn.clicked.connect(self.play)
        self.stop_btn = QtWidgets.QPushButton("■ Stop  [Esc]")
        self.stop_btn.clicked.connect(self.stop)
        self.loop = QtWidgets.QCheckBox("Loop")
        self.render_btn = QtWidgets.QPushButton("Render WAV…")
        self.render_btn.clicked.connect(self.render_wav)
        for w in (self.play_btn, self.stop_btn, self.loop, self.render_btn):
            row.addWidget(w)
        lay.addLayout(row)
        self.msg = QtWidgets.QLabel("")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        ref = QtWidgets.QLabel(
            "Format: <pitch> <beats> <phones> [dyn= vib= port=]  ·  "
            "bpm N · voice scale= lung= lock= · vibrato depth= rate= delay= · "
            "port MS · r = rest · - = melisma · phone:ms sets a duration")
        ref.setWordWrap(True)
        ref.setStyleSheet("color:#8a90a0")
        lay.addWidget(ref)
        first = sorted(glob.glob(os.path.join(SCORES, "*.txt")))
        if first:
            self.load(first[0])

    def load(self, path):
        with open(path, encoding="utf-8") as fh:
            self.edit.setPlainText(fh.read())
        self.path = path
        self.sync_profile_from_text()
        self.compile()

    def _example(self, i):
        p = self.examples.itemData(i)
        if p:
            self.load(p)

    def open(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open score", SCORES, "Scores (*.txt)")
        if p:
            self.load(p)

    def import_ust(self):
        from .. import ust
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import UTAU sequence", os.path.expanduser("~"), "UTAU (*.ust)")
        if not p:
            return
        dlg = UstImportDialog(ust.read(p), self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self.edit.setPlainText(dlg.score_text())
        self.path = None
        self.sync_profile_from_text()
        if self.compile() and dlg.play_after.isChecked():
            self.play()

    def save(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save score", self.path or SCORES, "Scores (*.txt)")
        if p:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(self.edit.toPlainText())
            self.path = p

    current_profile = None     # callable returning the voice menu's profile
    select_profile = None      # callable switching the voice menu

    def sync_profile_from_text(self):
        """A score naming a profile switches the shared voice menu to it."""
        import re
        m = re.search(r"^\s*voice\b[^\n#]*\bprofile=(\S+)", self.edit.toPlainText(), re.M)
        if self.select_profile:
            self.select_profile(m.group(1) if m else (self.current_profile() if self.current_profile else None))

    def set_profile_in_text(self, name):
        """Rewrite the score's voice line to the shared voice (keeps the
        score file and what you hear in agreement)."""
        import re
        text = self.edit.toPlainText()
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            if re.match(r"^\s*voice\b", ln):
                parts = [p for p in ln.split()[1:] if not p.startswith("profile=")]
                if name:
                    parts = [p for p in parts if not p.startswith(("scale=", "lung="))]
                    parts.insert(0, f"profile={name}")
                lines[i] = "voice " + " ".join(parts) if parts else "voice lock=on"
                break
        else:
            if not name:
                return
            lines.insert(0, f"voice profile={name} lock=on")
        new = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
        if new != text:
            self.edit.setPlainText(new)

    def compile(self):
        try:
            prof = self.current_profile() if self.current_profile else None
            self.comp = compile_score(parse_score(self.edit.toPlainText()), default_profile=prof)
        except Exception as ex:                     # show parse errors inline
            self.msg.setText(f"<span style='color:#ff8080'>{ex}</span>")
            return None
        n = len([x for x in self.comp.notes if x.pitch > 0])
        self.msg.setText(f"{n} notes · {self.comp.duration:.2f} s")
        self.timeline.show_score(self.comp)
        return self.comp

    def play(self):
        self.sync_profile_from_text()
        if self.compile():
            self.e.play(self.comp, loop=self.loop.isChecked())

    def stop(self):
        self.e.stop()

    def render_wav(self):
        from ..score import render_score
        import soundfile as sf
        if not self.compile():
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Render to WAV", "out/score.wav", "WAV (*.wav)")
        if p:
            audio, fs, _ = render_score(self.edit.toPlainText())
            sf.write(p, audio / (np.max(np.abs(audio)) or 1) * 0.9, fs)
            self.msg.setText(f"wrote {p}")


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, engine):
        super().__init__()
        self.e = engine
        self.setWindowTitle("Treble NLSF — nonlinear source-filter voice")
        self.resize(1600, 980)
        self.octave = 4

        self.tractv = TractView()
        self.foldv = FoldView()
        self.scopes = Scopes()
        self.spec = SpectrumView()
        self.timeline = Timeline()
        self.tractv.tongue.connect(lambda tg: engine.live.set(tongue=tg))

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(self.tractv)
        mid = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        mid.addWidget(self.foldv)
        mid.addWidget(self.scopes)
        mid.addWidget(self.spec)
        mid.setSizes([260, 420, 620])
        right.addWidget(mid)
        right.addWidget(self.timeline)
        right.setSizes([330, 430, 200])

        self.tabs = QtWidgets.QTabWidget()
        self.live = LivePanel(engine)
        self.score = ScorePanel(engine, self.timeline)
        # scroll areas let the left panel be dragged narrow without
        # collapsing; the content keeps its natural layout and scrolls
        for panel, title in ((self.live, "Live"), (self.score, "Score")):
            sa = QtWidgets.QScrollArea()
            sa.setWidget(panel)
            sa.setWidgetResizable(True)
            sa.setFrameShape(QtWidgets.QFrame.NoFrame)
            self.tabs.addTab(sa, title)
        self.tabs.setMinimumWidth(240)

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.live.profile_bar)        # one voice for both tabs
        ll.addWidget(self.tabs)
        self.score.current_profile = self.live.current_profile
        self.score.select_profile = self.live.select_profile
        self.live.on_profile_changed = self._profile_changed
        self.score.sync_profile_from_text()
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([560, 1040])
        self.setCentralWidget(split)
        self.status = QtWidgets.QLabel()
        self.statusBar().addWidget(self.status, 1)

        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Return"), self, self.score.play)
        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, self.score.stop)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)
        QtWidgets.QApplication.instance().installEventFilter(self)

    # keyboard piano / shortcuts, ignored while typing in the score editor
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            return False
        if isinstance(QtWidgets.QApplication.focusWidget(),
                      (QtWidgets.QPlainTextEdit, QtWidgets.QLineEdit,
                       QtWidgets.QAbstractSpinBox)):
            return False
        if ev.isAutoRepeat():
            return ev.key() in PIANO or ev.key() == QtCore.Qt.Key_Space
        k = ev.key()
        # a key event can reach this filter once per widget it propagates
        # through; act on the first press and the first release only
        down = self.__dict__.setdefault("_down", set())
        if t == QtCore.QEvent.KeyPress:
            if k in down:
                return True
            down.add(k)
        else:
            if k not in down:
                return True
            down.discard(k)
        live = self.e.live
        if k in PIANO:
            if t == QtCore.QEvent.KeyPress:
                midi = 12 * (self.octave + 1) + PIANO[k]
                hz = 440 * 2 ** ((midi - 69) / 12)
                self.live.pitch.set(hz)
                live.set(f0=hz, voice_on=True)
                self._held_key = k
            elif getattr(self, "_held_key", None) == k and not self.live.voice_btn.isChecked():
                live.set(voice_on=False)
            return True
        if t != QtCore.QEvent.KeyPress:
            return False
        if k == QtCore.Qt.Key_Space:
            self.live.voice_btn.toggle()
            return True
        if k == QtCore.Qt.Key_Up:
            self.octave = min(self.octave + 1, 6)
            return True
        if k == QtCore.Qt.Key_Down:
            self.octave = max(self.octave - 1, 1)
            return True
        if QtCore.Qt.Key_1 <= k <= QtCore.Qt.Key_7:
            self.live.set_vowel_index(k - QtCore.Qt.Key_1)
            return True
        return False

    def refresh(self):
        e = self.e
        v = e.voice
        ctrl = e.last_ctrl
        if ctrl is None:
            return
        self.tractv.update_view(v, ctrl)
        x1, x2 = v.folds
        self.foldv.update_view(x1, x2, float(ctrl["adduction"]), float(e.ug.last(1)[0]))
        self.scopes.update_view(e)
        self.spec.update_view(e, ctrl.get("area"), v.tract_scale)
        seq = e.sequence
        self.timeline.set_time(seq.time if seq else -1)
        ps, sup, _ = v.pressures
        f0m = v.f0
        self.status.setText(
            f"F0 target {float(ctrl['f0']):6.1f} Hz · measured "
            f"{(f'{f0m:6.1f} Hz' if f0m else '   —   ')} · lung "
            f"{float(ctrl['lung_pressure']):.2f} kPa · subglottal "
            f"{ps[-1] / 1e4:+.2f} kPa · pharynx {sup[len(sup) // 3] / 1e4:+.2f} kPa · "
            
            + (f"playing {seq.time:5.2f} / {seq.c.duration:.2f} s" if seq else "live")
            + (" · AUDIO ERROR (see console)" if e.error else ""))

    def _profile_changed(self, name):
        """The voice menu changed: the loaded score follows it."""
        self.score.set_profile_in_text(name)
        if self.e.sequence is None:
            self.score.compile()

    def closeEvent(self, ev):
        self.timer.stop()
        self.e.close()
        super().closeEvent(ev)


def dark_palette(app):
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in [
        (QtGui.QPalette.Window, "#1c1f26"), (QtGui.QPalette.WindowText, FG),
        (QtGui.QPalette.Base, "#14161b"), (QtGui.QPalette.AlternateBase, "#1c1f26"),
        (QtGui.QPalette.Text, FG), (QtGui.QPalette.Button, "#262a33"),
        (QtGui.QPalette.ButtonText, FG), (QtGui.QPalette.Highlight, ACCENT),
        (QtGui.QPalette.HighlightedText, "#111111"), (QtGui.QPalette.ToolTipBase, "#262a33"),
        (QtGui.QPalette.ToolTipText, FG)]:
        pal.setColor(role, QtGui.QColor(col))
    app.setPalette(pal)


def run(score=None, audio=True, editor=None):
    """editor: True opens the song editor too, a path also opens that song
    (.ustx or .tnp.json) in it."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    icon = os.path.join(ROOT, "treble-clef.png")
    if os.path.exists(icon):
        app.setWindowIcon(QtGui.QIcon(icon))
    dark_palette(app)
    engine = Engine(audio=audio)
    w = MainWindow(engine)
    if score:
        w.score.load(score)
        w.tabs.setCurrentIndex(1)
    w.show()
    if editor:
        w.live.open_editor(editor if isinstance(editor, str) else None)
    if not audio:            # drive the engine from the GUI timer instead
        t = QtCore.QTimer(w)
        t.timeout.connect(lambda: engine.advance(0.023))
        t.start(23)
    return app.exec()


def screenshot(path, score=None, at=1.0, live=None, size=(1600, 980)):
    """Render the UI offscreen after simulating `at` seconds. `live` is a
    dict of LiveController settings, e.g. {'vowel': 'i', 'f0': 220}."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dark_palette(app)
    engine = Engine(audio=False)
    w = MainWindow(engine)
    w.resize(*size)
    if score:
        w.score.load(score)
        w.tabs.setCurrentIndex(1)
        w.score.play()
    else:
        settings = dict(voice_on=True)
        settings.update(live or {})
        held = settings.pop("hold", None)
        vowel = settings.pop("vowel", None)
        engine.live.set(**settings)
        if vowel:
            w.live.set_vowel(vowel)
        if held:
            engine.live.press(held)
    w.show()
    # step audio and redraw like the real timer would (spectrogram scrolls)
    steps = int(np.ceil(at / 0.033))
    for _ in range(steps):
        engine.advance(0.033)
        w.refresh()
        app.processEvents()
    img = w.grab()
    img.save(path)
    return w
