"""A small piano-roll editor: import a .ustx (or open a project), edit notes
and lyrics, choose each note's language, draw expression curves, and play
from the playhead. Like OpenUtau, the track is split into phrases at rests
and each phrase is rendered in the background as soon as it changes (the
strip under the ruler: grey rendering, green ready); Play reads that cache.

Mouse (piano roll)
  drag on empty space      new note (length follows the drag)
  drag a note              move it (all selected notes)
  drag a note's right end  change its length
  double-click a note      edit the lyric (Tab: next note, Enter: done)
  click the ruler          move the playhead
  Ctrl/Shift+drag          box-select (adds to the selection, from anywhere)
  Ctrl/Shift+click         add / remove one note
Keys: Space play/stop · Delete remove · Ctrl+Z / Ctrl+Shift+Z undo / redo ·
Ctrl+A select all · Esc select none · ↑/↓ transpose selection · Ctrl+wheel zoom
The white line over the notes is the rendered pitch (toolbar: Pitch).
Expression lane: left-drag draws, right-drag resets to the default.
Phones lane: drag a boundary to retime it, double-click a phone to edit the
note's phonemes (IPA charts), right-click to reset the note's timing.
"""
import copy
import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import project as P

ROW_H = 14
RULER_H = 20
LANG_COL = {"ja": QtGui.QColor("#e0a040"), "en": QtGui.QColor("#5a9cf0"), "zh": QtGui.QColor("#e05a5a"),
            "yue": QtGui.QColor("#d0708a"), "ko": QtGui.QColor("#5ac8a0"), "de": QtGui.QColor("#a07ae0"),
            "fr": QtGui.QColor("#6ac0e0"), "es": QtGui.QColor("#e0c050"), "it": QtGui.QColor("#80c860"),
            "pt": QtGui.QColor("#c0a070"), "ru": QtGui.QColor("#b0b0c8")}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BLACK = {1, 3, 6, 8, 10}
SNAPS = [("1/4", 480), ("1/8", 240), ("1/16", 120), ("1/32", 60), ("triplet 1/8", 160), ("off", 1)]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Roll(QtWidgets.QWidget):
    """Piano roll drawn directly (fast enough for a few thousand notes)."""
    changed = QtCore.Signal()            # notes edited (after the edit)
    about_to_change = QtCore.Signal()    # before an edit (undo snapshot)
    selection = QtCore.Signal()
    seek = QtCore.Signal(int)            # tick
    view_moved = QtCore.Signal()

    def __init__(self, ed):
        super().__init__()
        self.ed = ed
        self.zoom = 0.12                 # px per tick
        self.x0 = 0.0                    # first visible tick
        self.y0 = (127 - 76) * ROW_H     # px from the top (C#5 near the top)
        self.sel = set()                 # note ids (index in track.notes)
        self.drag = None
        self.playhead = 0
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumHeight(260)
        self.editor = QtWidgets.QLineEdit(self)
        self.editor.hide()
        self.editor.returnPressed.connect(lambda: self._commit_lyric(next_note=False))
        self.editor.installEventFilter(self)
        self._edit_idx = None

    # -- geometry --------------------------------------------------------
    @property
    def notes(self):
        return self.ed.track.notes

    def tx(self, tick):
        return 46 + (tick - self.x0) * self.zoom

    def xt(self, x):
        return self.x0 + (x - 46) / self.zoom

    def ty(self, tone):
        return RULER_H + (127 - tone) * ROW_H - self.y0

    def yt(self, y):
        return int(127 - np.floor((y - RULER_H + self.y0) / ROW_H))

    def snap(self, tick):
        s = self.ed.snap()
        return int(round(tick / s) * s)

    def x_of(self, ticks):
        """Vectorised tx."""
        return 46 + (np.asarray(ticks, float) - self.x0) * self.zoom

    def note_rect(self, n):
        return QtCore.QRectF(self.tx(n.pos), self.ty(n.tone), max(n.dur * self.zoom, 3), ROW_H - 1)

    def hit(self, pos):
        """(index, 'edge'|'body') of the note under pos, or (None, None)."""
        for i in range(len(self.notes) - 1, -1, -1):
            r = self.note_rect(self.notes[i])
            if r.adjusted(0, 0, 4, 0).contains(pos):
                return i, ("edge" if pos.x() > r.right() - 6 else "body")
        return None, None

    # -- drawing -------------------------------------------------------------
    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QtGui.QColor("#15171c"))
        top = self.yt(RULER_H)
        bot = self.yt(h)
        for tone in range(max(bot, 0), min(top, 127) + 1):
            y = self.ty(tone)
            if tone % 12 in BLACK:
                p.fillRect(QtCore.QRectF(46, y, w, ROW_H), QtGui.QColor("#1b1e25"))
            p.setPen(QtGui.QColor("#23262e"))
            p.drawLine(QtCore.QPointF(46, y + ROW_H), QtCore.QPointF(w, y + ROW_H))
        # beats and bars
        res = self.ed.project.resolution
        t0, t1 = int(self.xt(46)), int(self.xt(w)) + 1
        step = res if self.zoom * res > 18 else res * 4
        for k in range((t0 // step) * step, t1, step):
            x = self.tx(k)
            bar = k % (res * 4) == 0
            p.setPen(QtGui.QColor("#3a3e48" if bar else "#262931"))
            p.drawLine(QtCore.QPointF(x, RULER_H), QtCore.QPointF(x, h))
        # notes
        ph = self.ed.phonemes()
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.85))
        p.setFont(f)
        for i, n in enumerate(self.notes):
            if n.end < t0 or n.pos > t1:
                continue
            r = self.note_rect(n)
            if r.bottom() < RULER_H or r.top() > h:
                continue
            lang = n.lang or self.ed.track.lang
            col = QtGui.QColor(LANG_COL.get(lang, QtGui.QColor("#9aa0aa")))
            kind = ph[i][0] if i < len(ph) else "sing"
            if kind == "rest":
                col.setAlpha(90)
            p.setBrush(col.lighter(135) if i in self.sel else col)
            p.setPen(QtGui.QPen(QtGui.QColor("white") if i in self.sel else col.darker(160), 1))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QtGui.QColor("#101216"))
            label = n.lyric
            if r.width() > 60 and kind == "sing":
                from .notation import notation
                label += "  " + notation().seq(ph[i][1])
            p.drawText(r.adjusted(3, 0, -2, 0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, label)
        # rendered pitch (from the phrase cache: bends, vibrato and pitd included)
        if self.ed.show_pitch.isChecked():
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 170), 1.3))
            p.setBrush(QtCore.Qt.NoBrush)
            for ticks, midi in self.ed.pitch_lines(t0, t1):
                ok = np.isfinite(midi)
                path = QtGui.QPainterPath()
                pen_down = False
                xs = self.x_of(ticks)
                ys = RULER_H + (127.5 - midi) * ROW_H - self.y0
                for x, y, good in zip(xs, ys, ok):
                    if not good:
                        pen_down = False
                    elif pen_down:
                        path.lineTo(x, y)
                    else:
                        path.moveTo(x, y)
                        pen_down = True
                p.drawPath(path)
        # keyboard
        p.fillRect(QtCore.QRectF(0, RULER_H, 46, h), QtGui.QColor("#1f2229"))
        for tone in range(max(bot, 0), min(top, 127) + 1):
            y = self.ty(tone)
            if tone % 12 in BLACK:
                p.fillRect(QtCore.QRectF(0, y, 30, ROW_H), QtGui.QColor("#0e0f12"))
            if tone % 12 == 0:
                p.setPen(QtGui.QColor("#8a90a0"))
                p.drawText(QtCore.QRectF(2, y, 42, ROW_H), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight,
                           f"C{tone // 12 - 1}")
        # ruler
        p.fillRect(QtCore.QRectF(0, 0, w, RULER_H), QtGui.QColor("#1f2229"))
        p.setPen(QtGui.QColor("#8a90a0"))
        bar = res * 4
        every = max(1, int(np.ceil(60 / (bar * self.zoom))))
        for k in range((t0 // bar) * bar, t1, bar):
            if (k // bar) % every == 0:
                p.drawText(QtCore.QPointF(self.tx(k) + 3, 14), str(k // bar + 1))
        # phrase render state (grey: rendering, green: ready, red: failed)
        for a, b, state in self.ed.phrase_states():
            col = {"ready": "#4caf6a", "failed": "#e05a5a"}.get(state, "#6a6f7c")
            p.fillRect(QtCore.QRectF(self.tx(a), RULER_H - 4, max(2.0, self.tx(b) - self.tx(a)), 3),
                       QtGui.QColor(col))
        # playhead
        x = self.tx(self.playhead)
        p.setPen(QtGui.QPen(QtGui.QColor("#ff6060"), 1.5))
        p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))
        # box selection
        if self.drag and self.drag["mode"] == "box":
            p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1, QtCore.Qt.DashLine))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawRect(QtCore.QRectF(self.drag["p0"], self.drag["p1"]).normalized())

    # -- mouse -----------------------------------------------------------------
    def mousePressEvent(self, ev):
        self.setFocus()
        pos = ev.position()
        if self.editor.isVisible():
            self._commit_lyric(next_note=False)
        if pos.y() < RULER_H:
            self.seek.emit(max(0, self.snap(self.xt(pos.x()))))
            return
        if pos.x() < 46:
            return
        i, part = self.hit(pos)
        ctrl = ev.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.ShiftModifier)
        if ctrl and ev.button() == QtCore.Qt.LeftButton:   # box select (adds); a click toggles
            self.drag = dict(mode="box", p0=pos, p1=pos, base=set(self.sel), hit=i)
            self.update()
            return
        if ev.button() == QtCore.Qt.RightButton:
            if i is not None:                         # right-click: delete
                self.about_to_change.emit()
                del self.notes[i]
                self.sel.clear()
                self.changed.emit()
            return
        if i is None:
            self.sel.clear()
            self.about_to_change.emit()
            tick = max(0, int(np.floor(self.xt(pos.x()) / self.ed.snap()) * self.ed.snap()))
            n = P.PNote(tick, self.ed.snap() if self.ed.snap() > 1 else 240, self.yt(pos.y()),
                        self.ed.last_lyric())
            self.notes.append(n)
            self.ed.track.sort()
            idx = self.notes.index(n)
            self.sel = {idx}
            self.drag = dict(mode="resize", idx=idx, start=pos, orig={idx: (n.pos, n.dur, n.tone)}, made=True)
            self.update()
            self.selection.emit()
            return
        if i not in self.sel:
            self.sel = {i}
            self.selection.emit()
        self.about_to_change.emit()
        self.drag = dict(mode="resize" if part == "edge" else "move", idx=i, start=pos,
                         orig={k: (self.notes[k].pos, self.notes[k].dur, self.notes[k].tone) for k in self.sel})
        self.update()

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if not self.drag:
            _, part = self.hit(pos)
            self.setCursor(QtCore.Qt.SizeHorCursor if part == "edge" else
                           (QtCore.Qt.OpenHandCursor if part == "body" else QtCore.Qt.ArrowCursor))
            return
        d = self.drag
        if d["mode"] == "box":
            d["p1"] = pos
            r = QtCore.QRectF(d["p0"], d["p1"]).normalized()
            self.sel = d["base"] | {i for i, n in enumerate(self.notes) if r.intersects(self.note_rect(n))}
            self.update()
            return
        dt = (pos.x() - d["start"].x()) / self.zoom
        if d["mode"] == "move":
            dtick = self.snap(dt)
            dtone = -int(round((pos.y() - d["start"].y()) / ROW_H))
            for k, (p0, du, to) in d["orig"].items():
                self.notes[k].pos = max(0, p0 + dtick)
                self.notes[k].tone = int(np.clip(to + dtone, 0, 127))
        else:
            for k, (p0, du, to) in d["orig"].items():
                end = self.snap(p0 + du + dt) if self.ed.snap() > 1 else p0 + du + dt
                self.notes[k].dur = int(max(self.ed.snap() if self.ed.snap() > 1 else 15, end - p0))
        self.update()

    def mouseReleaseEvent(self, ev):
        d, self.drag = self.drag, None
        if not d:
            return
        if d["mode"] == "box":
            moved = (d["p1"] - d["p0"]).manhattanLength() > 3
            if not moved:                                  # a click: toggle the note under it
                self.sel = d["base"] ^ ({d["hit"]} if d["hit"] is not None else set())
            self.selection.emit()
            self.update()
            return
        moved = any((self.notes[k].pos, self.notes[k].dur, self.notes[k].tone) != v
                    for k, v in d["orig"].items() if k < len(self.notes))
        keep = [self.notes[k] for k in self.sel if k < len(self.notes)]
        self.ed.track.sort()
        self.sel = {self.notes.index(n) for n in keep}
        if moved or d.get("made"):
            self.changed.emit()
        else:
            self.ed.drop_undo()
        if d.get("made"):
            self.start_lyric(self.notes.index(keep[0]))
        self.update()

    def mouseDoubleClickEvent(self, ev):
        i, _ = self.hit(ev.position())
        if i is not None:
            self.start_lyric(i)

    def wheelEvent(self, ev):
        dy = ev.angleDelta().y()
        if ev.modifiers() & QtCore.Qt.ControlModifier:
            t = self.xt(ev.position().x())
            self.zoom = float(np.clip(self.zoom * (1.15 if dy > 0 else 1 / 1.15), 0.01, 1.5))
            self.x0 = t - (ev.position().x() - 46) / self.zoom
        elif ev.modifiers() & QtCore.Qt.ShiftModifier or ev.angleDelta().x():
            self.x0 = max(0.0, self.x0 - (dy or ev.angleDelta().x()) / self.zoom * 0.5)
        else:
            self.y0 = float(np.clip(self.y0 - dy * 0.6, 0, 128 * ROW_H - self.height() + RULER_H))
        self.x0 = max(0.0, self.x0)
        self.update()
        self.view_moved.emit()

    # -- lyrics ------------------------------------------------------------
    def start_lyric(self, i):
        self._edit_idx = i
        r = self.note_rect(self.notes[i])
        self.editor.setGeometry(int(r.left()), int(r.top()) - 3, max(90, int(r.width())), ROW_H + 6)
        self.editor.setText(self.notes[i].lyric)
        self.editor.show()
        self.editor.selectAll()
        self.editor.setFocus()

    def _commit_lyric(self, next_note):
        i = self._edit_idx
        if i is None or i >= len(self.notes):
            self.editor.hide()
            return
        text = self.editor.text().strip()
        if text != self.notes[i].lyric:
            self.about_to_change.emit()
            n = self.notes[i]
            n.lyric, n.phones, n.ph_len, n.voff = text, None, None, 0.0
            self.changed.emit()
        self.editor.hide()
        self._edit_idx = None
        self.setFocus()
        if next_note and i + 1 < len(self.notes):
            self.sel = {i + 1}
            self.ensure_visible(i + 1)
            self.start_lyric(i + 1)

    def eventFilter(self, obj, ev):
        if obj is self.editor and ev.type() == QtCore.QEvent.KeyPress:
            if ev.key() == QtCore.Qt.Key_Tab:
                self._commit_lyric(next_note=True)
                return True
            if ev.key() == QtCore.Qt.Key_Escape:
                self.editor.hide()
                self._edit_idx = None
                self.setFocus()
                return True
        return super().eventFilter(obj, ev)

    def ensure_visible(self, i):
        n = self.notes[i]
        if not (self.xt(46) <= n.pos <= self.xt(self.width()) - 200):
            self.x0 = max(0.0, n.pos - 200 / self.zoom)
        y = self.ty(n.tone)
        if y < RULER_H or y > self.height() - ROW_H:
            self.y0 = float(np.clip((127 - n.tone) * ROW_H - self.height() / 2, 0, 128 * ROW_H))
        self.update()
        self.view_moved.emit()

    # -- keys --------------------------------------------------------------
    def keyPressEvent(self, ev):
        k = ev.key()
        if k in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace) and self.sel:
            self.about_to_change.emit()
            for i in sorted(self.sel, reverse=True):
                del self.notes[i]
            self.sel.clear()
            self.changed.emit()
        elif k in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Down) and self.sel:
            self.about_to_change.emit()
            step = (12 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1) * (1 if k == QtCore.Qt.Key_Up else -1)
            for i in self.sel:
                self.notes[i].tone = int(np.clip(self.notes[i].tone + step, 0, 127))
            self.changed.emit()
        elif k == QtCore.Qt.Key_Escape and self.sel:
            self.sel = set()
            self.selection.emit()
            self.update()
        elif k in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and len(self.sel) == 1:
            self.start_lyric(next(iter(self.sel)))
        else:
            super().keyPressEvent(ev)


class Lane(QtWidgets.QWidget):
    """One expression curve under the roll, same time axis."""
    about_to_change = QtCore.Signal()
    changed = QtCore.Signal()

    def __init__(self, ed, roll):
        super().__init__()
        self.ed, self.roll = ed, roll
        self.abbr = "dyn"
        self.setMinimumHeight(110)
        self.last = None

    def vy(self, v):
        _, lo, hi, _, _ = P.EXPRESSIONS[self.abbr]
        return 6 + (1 - (v - lo) / (hi - lo)) * (self.height() - 12)

    def yv(self, y):
        _, lo, hi, _, _ = P.EXPRESSIONS[self.abbr]
        return float(np.clip(lo + (1 - (y - 6) / (self.height() - 12)) * (hi - lo), lo, hi))

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor("#121418"))
        name, lo, hi, default, unit = P.EXPRESSIONS[self.abbr]
        w = self.width()
        for n in self.ed.track.notes:                 # notes for orientation
            x0, x1 = self.roll.tx(n.pos), self.roll.tx(n.end)
            if x1 < 46 or x0 > w:
                continue
            p.fillRect(QtCore.QRectF(x0, self.height() - 5, max(x1 - x0 - 1, 1), 4), QtGui.QColor("#2c3038"))
        p.setPen(QtGui.QPen(QtGui.QColor("#3a3e48"), 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(46, self.vy(default)), QtCore.QPointF(w, self.vy(default)))
        ticks = self.roll.xt(np.arange(46, w, 2.0))
        vals = P._curve_at(self.ed.track.curves.get(self.abbr), ticks, default)
        path = QtGui.QPainterPath()
        xs = np.arange(46, w, 2.0)
        path.moveTo(xs[0], self.vy(vals[0]))
        for x, v in zip(xs[1:], vals[1:]):
            path.lineTo(x, self.vy(v))
        p.setPen(QtGui.QPen(QtGui.QColor("#e0a040"), 1.6))
        p.drawPath(path)
        x = self.roll.tx(self.roll.playhead)
        p.setPen(QtGui.QPen(QtGui.QColor("#ff6060"), 1.2))
        p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, self.height()))
        p.fillRect(QtCore.QRectF(0, 0, 46, self.height()), QtGui.QColor("#1f2229"))
        p.setPen(QtGui.QColor("#8a90a0"))
        p.drawText(QtCore.QRectF(2, 2, 44, 16), QtCore.Qt.AlignRight, f"{hi:g}")
        p.drawText(QtCore.QRectF(2, self.height() - 18, 44, 16), QtCore.Qt.AlignRight, f"{lo:g}")

    def _paint_to(self, pos, reset):
        _, lo, hi, default, _ = P.EXPRESSIONS[self.abbr]
        t1 = max(0.0, self.roll.xt(pos.x()))
        v1 = default if reset else self.yv(pos.y())
        t0, v0 = self.last if self.last else (t1, v1)
        a, b = sorted((t0, t1))
        pts = [q for q in self.ed.track.curves.get(self.abbr, []) if not (a - 2.5 <= q[0] <= b + 2.5)]
        n = max(1, int((b - a) / 5))
        for k in range(n + 1):
            t = a + (b - a) * k / n
            u = 0.0 if b == a else (t - t0) / (t1 - t0)
            pts.append([int(round(t)), round(v0 + (v1 - v0) * u, 2)])
        pts.sort()
        self.ed.track.curves[self.abbr] = pts
        self.last = (t1, v1)
        self.update()

    def mousePressEvent(self, ev):
        if ev.position().x() < 46:
            return
        self.about_to_change.emit()
        self.last = None
        self._paint_to(ev.position(), ev.button() == QtCore.Qt.RightButton)

    def mouseMoveEvent(self, ev):
        if ev.buttons() & (QtCore.Qt.LeftButton | QtCore.Qt.RightButton):
            self._paint_to(ev.position(), bool(ev.buttons() & QtCore.Qt.RightButton))

    def mouseReleaseEvent(self, ev):
        self.last = None
        _, _, _, default, _ = P.EXPRESSIONS[self.abbr]
        pts = self.ed.track.curves.get(self.abbr, [])
        if pts and all(abs(v - default) < 1e-6 for _, v in pts):
            self.ed.track.curves.pop(self.abbr, None)        # back to flat: no curve
        self.changed.emit()

    def wheelEvent(self, ev):
        self.roll.wheelEvent(ev)


def _vowel_index(syms):
    from ..enunu import is_vowel_sym
    return next((i for i, s in enumerate(syms) if is_vowel_sym(s)), len(syms) - 1)


class TimingLane(QtWidgets.QWidget):
    """The phones as they will be sung, on the roll's time axis. Drag a
    boundary to move it: consonant lengths and the vowel's onset are stored
    per note. Double-click a phone: edit the note's phonemes. Right-click:
    reset that note's timing."""
    about_to_change = QtCore.Signal()
    changed = QtCore.Signal()
    pick = QtCore.Signal(int)            # note index

    def __init__(self, ed, roll):
        super().__init__()
        self.ed, self.roll = ed, roll
        self.setFixedHeight(54)
        self.setMouseTracking(True)
        self.drag = None

    def segs(self):
        return self.ed.timing()

    def paintEvent(self, _ev):
        from .notation import notation
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#16181d"))
        w, h = self.width(), self.height()
        t0, t1 = self.roll.xt(46), self.roll.xt(w)
        sel = self.roll.sel
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.9))
        p.setFont(f)
        from ..enunu import is_vowel_sym
        for n in self.ed.track.notes:                  # note starts
            if t0 <= n.pos <= t1:
                p.setPen(QtGui.QColor("#3a3e48"))
                p.drawLine(QtCore.QPointF(self.roll.tx(n.pos), 0), QtCore.QPointF(self.roll.tx(n.pos), h))
        for ni, k, sym, a, b in self.segs():
            if b < t0 or a > t1:
                continue
            x0, x1 = self.roll.tx(a), self.roll.tx(b)
            vowel = is_vowel_sym(sym)
            lang = self.ed.track.notes[ni].lang or self.ed.track.lang
            base = QtGui.QColor(LANG_COL.get(lang, QtGui.QColor("#9aa0aa")))
            col = base.darker(170) if vowel else base.darker(260)
            if ni in sel:
                col = col.lighter(150)
            r = QtCore.QRectF(x0, 8 if vowel else 14, max(x1 - x0, 1), h - (16 if vowel else 28))
            p.fillRect(r, col)
            p.setPen(QtGui.QColor("#0d0f12"))
            p.drawLine(QtCore.QPointF(x0, 4), QtCore.QPointF(x0, h - 4))
            if x1 - x0 > 9:
                p.setPen(QtGui.QColor("#e8eaee"))
                p.drawText(r.adjusted(2, 0, 0, 0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                           notation().label(sym))
        x = self.roll.tx(self.roll.playhead)
        p.setPen(QtGui.QPen(QtGui.QColor("#ff6060"), 1.2))
        p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))
        p.fillRect(QtCore.QRectF(0, 0, 46, h), QtGui.QColor("#1f2229"))
        p.setPen(QtGui.QColor("#8a90a0"))
        p.drawText(QtCore.QRectF(2, 0, 44, h), QtCore.Qt.AlignCenter, "phones")

    def _boundary(self, x):
        """Index j of the boundary (end of seg j / start of seg j+1) near x."""
        segs = self.segs()
        best, bd = None, 5.0
        for j in range(len(segs) - 1):
            a, b = segs[j], segs[j + 1]
            if abs(a[4] - b[3]) > 1:                    # not touching (a rest between)
                continue
            d = abs(self.roll.tx(a[4]) - x)
            if d < bd:
                best, bd = j, d
        return best

    def _seg_at(self, x):
        t = self.roll.xt(x)
        for s in self.segs():
            if s[3] <= t < s[4]:
                return s
        return None

    def mouseMoveEvent(self, ev):
        x = ev.position().x()
        if not self.drag:
            self.setCursor(QtCore.Qt.SizeHorCursor if self._boundary(x) is not None else QtCore.Qt.ArrowCursor)
            return
        d = self.drag
        dt = self.ed.project.seconds(self.roll.xt(x)) - self.ed.project.seconds(self.roll.xt(d["x"]))
        self._apply(d, dt)
        self.ed.timing_changed()

    def _note_lens(self, ni):
        """The note's per-phone lengths (s), filled from what is sung now."""
        n = self.ed.track.notes[ni]
        syms = self.ed.phonemes()[ni][1]
        lens = list(n.ph_len) if n.ph_len and len(n.ph_len) == len(syms) else [None] * len(syms)
        for (j, k, sym, a, b) in self.segs():
            if j == ni and 0 <= k < len(lens) and lens[k] is None:
                lens[k] = self.ed.project.seconds(b) - self.ed.project.seconds(a)
        return lens

    def mousePressEvent(self, ev):
        x = ev.position().x()
        if x < 46:
            return
        if ev.button() == QtCore.Qt.RightButton:
            s = self._seg_at(x)
            if s:
                self.about_to_change.emit()
                n = self.ed.track.notes[s[0]]
                n.ph_len, n.voff = None, 0.0
                self.changed.emit()
            return
        j = self._boundary(x)
        if j is None:
            s = self._seg_at(x)
            if s:
                self.roll.sel = {s[0]}
                self.ed._selection_changed()
                self.roll.update()
                self.update()
            return
        segs = self.segs()
        A, B = segs[j], segs[j + 1]
        notes = {A[0], B[0]}
        self.about_to_change.emit()
        orig = {ni: (self._note_lens(ni), self.ed.track.notes[ni].voff) for ni in notes}
        self.drag = dict(x=x, A=A, B=B, orig=orig)

    def _apply(self, d, dt):
        A, B = d["A"], d["B"]
        ph = self.ed.phonemes()
        for ni, (lens, voff) in d["orig"].items():      # start from the state at the press
            n = self.ed.track.notes[ni]
            n.ph_len, n.voff = list(lens), voff
        MIN = 0.015

        def grow(ni, k, by):
            n = self.ed.track.notes[ni]
            if 0 <= k < len(n.ph_len) and n.ph_len[k] is not None:
                n.ph_len[k] = max(MIN, n.ph_len[k] + by)

        na, ka = A[0], A[1]
        nb, kb = B[0], B[1]
        vb = _vowel_index(ph[nb][1]) if nb < len(ph) and ph[nb][1] else 0
        va = _vowel_index(ph[na][1]) if na < len(ph) and ph[na][1] else 0
        if kb >= 0 and kb == vb:                        # ... | vowel: the vowel's onset moves
            self.ed.track.notes[nb].voff = float(np.clip(d["orig"][nb][1] + dt, -0.4, 2.0))
            if na == nb and ka >= 0:
                grow(na, ka, dt)                        # the consonant before it keeps its start
        elif na == nb and ka == va:                     # vowel | coda: the coda consonant shrinks
            grow(nb, kb, -dt)
        else:                                           # between consonants (or into a note's onset)
            if na == nb:
                grow(na, ka, dt)
            grow(nb, kb, -dt)

    def mouseReleaseEvent(self, ev):
        if self.drag:
            self.drag = None
            self.changed.emit()

    def mouseDoubleClickEvent(self, ev):
        s = self._seg_at(ev.position().x())
        if s:
            self.pick.emit(s[0])

    def wheelEvent(self, ev):
        self.roll.wheelEvent(ev)


class PhonemePicker(QtWidgets.QDialog):
    """Set a note's phonemes from the IPA charts (or typed X-SAMPA)."""

    def __init__(self, parent, syms, lyric=""):
        super().__init__(parent)
        from .app import CHART, MODIFIERS, OTHERS, PLACES, VowelChart
        from .notation import notation, selector
        from .. import phonemes as PH
        self.setWindowTitle(f"Phonemes · {lyric}" if lyric else "Phonemes")
        self.resize(820, 640)
        self.auto = False
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.text = QtWidgets.QLineEdit(" ".join(syms))
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.text.setToolTip("X-SAMPA, space separated")
        self.text.textChanged.connect(self._shown)
        top.addWidget(QtWidgets.QLabel("X-SAMPA"))
        top.addWidget(self.text, 1)
        top.addWidget(selector(self))
        lay.addLayout(top)
        self.show_lbl = QtWidgets.QLabel()
        f = self.show_lbl.font()
        f.setPointSizeF(f.pointSizeF() * 1.6)
        self.show_lbl.setFont(f)
        lay.addWidget(self.show_lbl)
        self.err = QtWidgets.QLabel()
        self.err.setStyleSheet("color:#ff8080")
        lay.addWidget(self.err)
        vc = VowelChart()
        vc.picked.connect(self.add)
        vc.setMinimumHeight(220)
        lay.addWidget(vc)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(1)
        small = QtGui.QFont()
        small.setPointSize(7)
        for j, pl in enumerate(PLACES):
            lab = QtWidgets.QLabel(pl)
            lab.setFont(small)
            lab.setStyleSheet("color:#8a90a0")
            lab.setAlignment(QtCore.Qt.AlignCenter)
            grid.addWidget(lab, 0, 1 + j)
        self._btns = []

        def button(sym):
            b = QtWidgets.QPushButton(notation().label(sym))
            b.setFixedHeight(22)
            b.setStyleSheet("padding:0px")
            b.setToolTip(f"[{PH.PHONES[sym].ipa}]  X-SAMPA {sym}")
            b.clicked.connect(lambda _=False, s=sym: self.add(s))
            self._btns.append((b, sym))
            return b
        for i, (manner, cells) in enumerate(CHART):
            lab = QtWidgets.QLabel(manner)
            lab.setFont(small)
            lab.setStyleSheet("color:#8a90a0")
            grid.addWidget(lab, 1 + i, 0)
            for j, cell in enumerate(cells):
                if not cell:
                    continue
                box = QtWidgets.QHBoxLayout()
                box.setSpacing(0)
                for sym in cell:
                    if sym:
                        box.addWidget(button(sym))
                grid.addLayout(box, 1 + i, 1 + j)
        row = QtWidgets.QHBoxLayout()
        lab = QtWidgets.QLabel("Other")
        lab.setFont(small)
        lab.setStyleSheet("color:#8a90a0")
        row.addWidget(lab)
        for sym in OTHERS:
            row.addWidget(button(sym))
        row.addStretch(1)
        lay.addLayout(grid)
        lay.addLayout(row)
        mods = QtWidgets.QHBoxLayout()
        mods.addWidget(QtWidgets.QLabel("Add to the last phone:"))
        for code, name in MODIFIERS + [(":", "long")]:
            b = QtWidgets.QPushButton(code)
            b.setToolTip(name)
            b.setFixedWidth(40)
            b.clicked.connect(lambda _=False, c=code: self.modify(c))
            mods.addWidget(b)
        mods.addStretch(1)
        lay.addLayout(mods)
        notation().changed.connect(lambda _m: ([b.setText(notation().label(s)) for b, s in self._btns],
                                               self._shown()))
        bb = QtWidgets.QHBoxLayout()
        for text, fn in (("⌫ Remove last", self.backspace), ("Clear", lambda: self.text.setText("")),
                         ("From lyric (auto)", self.set_auto)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            bb.addWidget(b)
        bb.addStretch(1)
        ok = QtWidgets.QPushButton("OK")
        ok.setDefault(True)
        ok.clicked.connect(self._ok)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        bb.addWidget(ok)
        bb.addWidget(cancel)
        lay.addLayout(bb)
        self._shown()

    def syms(self):
        return self.text.text().split()

    def _shown(self):
        from .notation import notation
        from ..phonemes import phone
        bad = []
        for s in self.syms():
            try:
                phone(s)
            except ValueError:
                bad.append(s)
        self.show_lbl.setText("[ " + notation().seq(self.syms()) + " ]" if self.syms() else "(silent: a rest)")
        self.err.setText(("unknown: " + " ".join(bad)) if bad else "")
        return not bad

    def add(self, sym):
        self.text.setText((self.text.text().rstrip() + " " + sym).strip())

    def modify(self, code):
        s = self.syms()
        if not s:
            return
        from ..phonemes import phone
        try:
            phone(s[-1] + code)
            s[-1] += code
            self.text.setText(" ".join(s))
        except ValueError:
            self.err.setText(f"{s[-1]}{code} isn't a phone this voice can make")

    def backspace(self):
        self.text.setText(" ".join(self.syms()[:-1]))

    def set_auto(self):
        self.auto = True
        self.accept()

    def _ok(self):
        if self._shown():
            self.accept()


class PhraseRenderer(QtCore.QObject):
    """Renders phrases in worker processes (nlsf.parallel.pool) and caches
    them by content, like OpenUtau's render cache: an edit re-renders only
    the phrases it touched, and playback reads the cache."""
    ready = QtCore.Signal(str)
    failed = QtCore.Signal(str, str)
    WORKERS = 2
    KEEP = 150                                  # cached phrases kept (~1.5 MB each; recent undo states too)
    TIMEOUT = 90.0                              # s: a job lost with a crashed worker counts as failed

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cache, self.errors = {}, {}
        self.inflight, self.queue = set(), []
        self.started = {}                       # key -> submit time
        self.pool = None
        self._watch = QtCore.QTimer(self)
        self._watch.timeout.connect(self._check_lost)
        self._watch.start(5000)
        self.ready.connect(self._pump)
        self.failed.connect(self._pump)

    def _start(self):
        if self.pool is None:
            from ..parallel import pool
            self.pool = pool(self.WORKERS)

    def want(self, jobs):
        """Render these (key, args) jobs, in this order, replacing the old queue."""
        for k in [k for k, e in self.errors.items() if "timed out" in e]:
            del self.errors[k]                  # a lost worker is worth another try
        self.queue = [(k, a) for k, a in jobs if k not in self.cache and k not in self.errors]
        if len(self.cache) > self.KEEP:
            keep = {k for k, _ in jobs}
            for k in list(self.cache)[:len(self.cache) - self.KEEP]:
                if k not in keep:
                    self.cache.pop(k, None)
        self._pump()

    def _pump(self, *_):
        self._start()
        while self.queue and len(self.inflight) < self.WORKERS:
            key, args = self.queue.pop(0)
            if key in self.cache or key in self.inflight:
                continue
            self.inflight.add(key)
            self.started[key] = time.monotonic()
            self.pool.apply_async(P.render_phrase, args,
                                  callback=lambda r, k=key: self._done(k, r),
                                  error_callback=lambda e, k=key: self._fail(k, e))

    def _check_lost(self):
        now = time.monotonic()
        for key in [k for k in list(self.inflight) if now - self.started.get(k, now) > self.TIMEOUT]:
            self._fail(key, "render timed out (worker lost)")

    def _done(self, key, r):                  # pool result thread
        self.cache[key] = r
        self.inflight.discard(key)
        self.ready.emit(key)

    def _fail(self, key, err):
        self.errors[key] = str(err)
        self.inflight.discard(key)
        self.failed.emit(key, str(err))

    def busy(self):
        return bool(self.queue or self.inflight)

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


class EditorWindow(QtWidgets.QMainWindow):
    def __init__(self, engine, live_panel=None, path=None):
        super().__init__()
        self.e, self.live_panel = engine, live_panel
        self.setWindowTitle("Treble editor")
        self.resize(1400, 760)
        self.project = P.Project()
        self.ti = 0
        self.path = None
        self.undo, self.redo = [], []
        self._ph_cache = None
        self.playing = False
        self._phrases = []                      # [(key, args, first tick, last tick, start s)]
        self._waiting = None                    # play is waiting for this phrase
        self._lines = {}                        # phrase key -> (ticks, midi) rendered pitch
        self.renderer = PhraseRenderer(self)
        self.renderer.ready.connect(self._phrase_ready)
        self.renderer.failed.connect(self._phrase_failed)
        self._render_timer = QtCore.QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(300)
        self._render_timer.timeout.connect(self.schedule_render)

        tb = self.addToolBar("main")
        tb.setMovable(False)
        for text, fn, key in (("Open…", self.open, "Ctrl+O"), ("Save", self.save, "Ctrl+S"),
                              ("Save as…", self.save_as, "Ctrl+Shift+S")):
            a = tb.addAction(text, fn)
            a.setShortcut(key)
        tb.addSeparator()
        self.play_act = tb.addAction("▶ Play", self.toggle_play)
        tb.addAction("Render WAV…", self.render_wav)
        self.show_pitch = tb.addAction("Pitch")
        self.show_pitch.setCheckable(True)
        self.show_pitch.setChecked(True)
        self.show_pitch.setToolTip("show the rendered pitch (bends, vibrato and the pitd curve included)")
        self.show_pitch.toggled.connect(lambda _on: self.roll.update())
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Snap "))
        self.snap_box = QtWidgets.QComboBox()
        for name, _ in SNAPS:
            self.snap_box.addItem(name)
        self.snap_box.setCurrentIndex(1)
        tb.addWidget(self.snap_box)
        tb.addWidget(QtWidgets.QLabel("  Show "))
        from .notation import notation, selector
        tb.addWidget(selector(self))
        notation().changed.connect(lambda _m: (self.roll.update(), self.timing_lane.update(),
                                               self._selection_changed()))
        tb.addWidget(QtWidgets.QLabel("  Tempo "))
        self.bpm = QtWidgets.QDoubleSpinBox()
        self.bpm.setRange(20, 400)
        self.bpm.setDecimals(1)
        self.bpm.valueChanged.connect(self._bpm_changed)
        tb.addWidget(self.bpm)

        # track bar
        trk = QtWidgets.QWidget()
        tl = QtWidgets.QHBoxLayout(trk)
        tl.setContentsMargins(6, 2, 6, 2)
        tl.addWidget(QtWidgets.QLabel("<b>Track</b>"))
        self.track_box = QtWidgets.QComboBox()
        self.track_box.currentIndexChanged.connect(self._track_changed)
        tl.addWidget(self.track_box, 1)
        add = QtWidgets.QPushButton("+")
        add.setFixedWidth(28)
        add.setToolTip("New track")
        add.clicked.connect(self._add_track)
        tl.addWidget(add)
        tl.addWidget(QtWidgets.QLabel("Voice"))
        self.voice_box = QtWidgets.QComboBox()
        self.voice_box.currentIndexChanged.connect(self._voice_changed)
        tl.addWidget(self.voice_box, 1)
        tl.addWidget(QtWidgets.QLabel("Language"))
        self.lang_box = QtWidgets.QComboBox()
        for k, name in P.LANG_NAMES.items():
            self.lang_box.addItem(name, k)
        self.lang_box.currentIndexChanged.connect(lambda _i: self._track_lang_changed(self.lang_box.currentData()))
        tl.addWidget(self.lang_box)

        # note inspector
        insp = QtWidgets.QWidget()
        il = QtWidgets.QHBoxLayout(insp)
        il.setContentsMargins(6, 2, 6, 2)
        il.addWidget(QtWidgets.QLabel("<b>Note</b>"))
        self.lyric_edit = QtWidgets.QLineEdit()
        self.lyric_edit.setPlaceholderText("lyric (selected notes)")
        self.lyric_edit.editingFinished.connect(self._lyric_from_inspector)
        il.addWidget(self.lyric_edit, 1)
        il.addWidget(QtWidgets.QLabel("Language"))
        self.note_lang = QtWidgets.QComboBox()
        self.note_lang.addItem("(track's)", "")
        for k, name in P.LANG_NAMES.items():
            self.note_lang.addItem(name, k)
        self.note_lang.activated.connect(self._note_lang_changed)
        il.addWidget(self.note_lang)
        pick = QtWidgets.QPushButton("Phonemes…")
        pick.setToolTip("Set the selected notes' phonemes from the IPA charts")
        pick.clicked.connect(lambda: self.pick_phonemes())
        il.addWidget(pick)
        self.ph_label = QtWidgets.QLabel()
        self.ph_label.setStyleSheet("color:#8a90a0")
        self.ph_label.setMinimumWidth(220)
        il.addWidget(self.ph_label, 1)

        self.roll = Roll(self)
        self.lane = Lane(self, self.roll)
        self.timing_lane = TimingLane(self, self.roll)
        self._timing = None
        lanebar = QtWidgets.QHBoxLayout()
        lanebar.setContentsMargins(6, 0, 6, 0)
        lanebar.addWidget(QtWidgets.QLabel("<b>Expression</b>"))
        self.exp_box = QtWidgets.QComboBox()
        for ab, (name, lo, hi, d, unit) in P.EXPRESSIONS.items():
            self.exp_box.addItem(f"{name}  ({ab}{', ' + unit if unit else ''})", ab)
        self.exp_box.currentIndexChanged.connect(self._exp_changed)
        lanebar.addWidget(self.exp_box)
        hint = QtWidgets.QLabel("left-drag draws · right-drag resets")
        hint.setStyleSheet("color:#8a90a0")
        lanebar.addWidget(hint)
        lanebar.addStretch(1)
        self.status = QtWidgets.QLabel()
        self.status.setStyleSheet("color:#8a90a0")
        lanebar.addWidget(self.status)

        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addLayout(lanebar)
        bl.addWidget(self.lane, 1)
        rollbox = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(rollbox)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(1)
        rl.addWidget(self.roll, 1)
        rl.addWidget(self.timing_lane)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(rollbox)
        split.addWidget(bottom)
        split.setSizes([520, 170])
        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(trk)
        cl.addWidget(insp)
        cl.addWidget(split, 1)
        self.setCentralWidget(central)

        self.roll.about_to_change.connect(self.snapshot)
        self.roll.changed.connect(self._edited)
        self.roll.selection.connect(self._selection_changed)
        self.roll.seek.connect(self._seek)
        self.roll.view_moved.connect(self.lane.update)
        self.roll.view_moved.connect(self.timing_lane.update)
        self.roll.selection.connect(self.timing_lane.update)
        self.timing_lane.about_to_change.connect(self.snapshot)
        self.timing_lane.changed.connect(self._edited)
        self.timing_lane.pick.connect(lambda i: self.pick_phonemes([i]))
        self.lane.about_to_change.connect(self.snapshot)
        self.lane.changed.connect(self._edited)
        for key, fn in (("Ctrl+Z", self.undo_), ("Ctrl+Shift+Z", self.redo_), ("Ctrl+Y", self.redo_),
                        ("Space", self.toggle_play), ("Ctrl+A", self.select_all)):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, fn)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(40)
        self._refresh_voices()
        self._load_into_ui()
        if path:
            self.open(path)

    # -- model helpers -----------------------------------------------------
    @property
    def track(self):
        return self.project.tracks[self.ti]

    def snap(self):
        return SNAPS[self.snap_box.currentIndex()][1]

    def phonemes(self):
        if self._ph_cache is None:
            try:
                self._ph_cache = P.phonemize(self.track)
            except Exception as ex:                 # a bad lyric must not break drawing
                self.status.setText(f"phonemes: {ex}")
                self._ph_cache = [("sing", [])] * len(self.track.notes)
        return self._ph_cache

    def last_lyric(self):
        return "a" if self.track.lang == "ja" else "la"

    def snapshot(self):
        self.undo.append((self.ti, copy.deepcopy(self.track.notes), copy.deepcopy(self.track.curves)))
        self.undo = self.undo[-200:]
        self.redo.clear()

    def drop_undo(self):
        if self.undo:
            self.undo.pop()

    def _restore(self, src, dst):
        if not src:
            return
        ti, notes, curves = src.pop()
        dst.append((ti, copy.deepcopy(self.project.tracks[ti].notes), copy.deepcopy(self.project.tracks[ti].curves)))
        self.project.tracks[ti].notes, self.project.tracks[ti].curves = notes, curves
        if ti != self.ti:
            self.track_box.setCurrentIndex(ti)
        self.roll.sel.clear()
        self._edited()

    def select_all(self):
        w = QtWidgets.QApplication.focusWidget()
        if isinstance(w, QtWidgets.QLineEdit):            # text fields keep their own Ctrl+A
            w.selectAll()
            return
        self.roll.sel = set(range(len(self.track.notes)))
        self.roll.selection.emit()
        self.roll.update()

    def undo_(self):
        self._restore(self.undo, self.redo)

    def redo_(self):
        self._restore(self.redo, self.undo)

    def timing(self):
        if self._timing is None:
            try:
                self._timing = P.timing(self.project, self.track)
            except Exception as ex:
                self.status.setText(f"timing: {ex}")
                self._timing = []
        return self._timing

    def timing_changed(self):
        """Live update while a phone boundary is dragged."""
        self._timing = None
        self.timing_lane.update()

    def pick_phonemes(self, idx=None):
        idx = sorted(idx if idx is not None else self.roll.sel)
        idx = [i for i in idx if i < len(self.track.notes)]
        if not idx:
            self.status.setText("select a note first")
            return
        ph = self.phonemes()
        first = self.track.notes[idx[0]]
        dlg = PhonemePicker(self, ph[idx[0]][1], first.lyric)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self.snapshot()
        for i in idx:
            n = self.track.notes[i]
            n.phones = None if dlg.auto else dlg.syms()
            n.ph_len, n.voff = None, 0.0
        self._edited()

    def _edited(self):
        self._ph_cache = None
        self._timing = None
        self.timing_lane.update()
        self.roll.update()
        self.lane.update()
        self._selection_changed()
        self.setWindowModified(True)
        self._render_timer.start()

    # -- UI sync -------------------------------------------------------------
    def _refresh_voices(self):
        from .. import voiceprint
        self.voice_box.blockSignals(True)
        self.voice_box.clear()
        self.voice_box.addItem("(generic voice)", "")
        for n in voiceprint.available():
            self.voice_box.addItem(n, n)
        self.voice_box.blockSignals(False)

    def _load_into_ui(self):
        self.track_box.blockSignals(True)
        self.track_box.clear()
        for t in self.project.tracks:
            self.track_box.addItem(f"{t.name}  ({len(t.notes)} notes)")
        self.track_box.setCurrentIndex(self.ti)
        self.track_box.blockSignals(False)
        self.bpm.blockSignals(True)
        self.bpm.setValue(sorted(self.project.tempos)[0][1])
        self.bpm.blockSignals(False)
        self.bpm.setEnabled(len(self.project.tempos) == 1)
        self.bpm.setToolTip("" if len(self.project.tempos) == 1 else "this song changes tempo (kept from the file)")
        self._track_changed(self.ti)
        self.setWindowTitle(f"Treble editor — {self.project.name}[*]")

    def _track_changed(self, i):
        if i < 0:
            return
        self.ti = i
        self.roll.sel.clear()
        self._ph_cache = None
        self._timing = None
        t = self.track
        k = self.voice_box.findData(t.profile)
        self.voice_box.blockSignals(True)
        self.voice_box.setCurrentIndex(max(k, 0))
        self.voice_box.blockSignals(False)
        self.lang_box.blockSignals(True)
        self.lang_box.setCurrentIndex(max(0, self.lang_box.findData(t.lang)))
        self.lang_box.blockSignals(False)
        if t.notes:
            self.roll.x0 = max(0.0, t.notes[0].pos - 240)
            mid = int(np.median([n.tone for n in t.notes]))
            self.roll.y0 = float(np.clip((127 - mid) * ROW_H - 200, 0, 128 * ROW_H))
        self.roll.update()
        self.lane.update()
        self._selection_changed()
        self._phrases = []
        self._render_timer.start()

    def _add_track(self):
        self.project.tracks.append(P.Track(f"Track {len(self.project.tracks) + 1}", self.track.profile, self.track.lang))
        self.ti = len(self.project.tracks) - 1
        self._load_into_ui()

    def _voice_changed(self, _i):
        self.track.profile = self.voice_box.currentData() or ""
        self.setWindowModified(True)
        self._render_timer.start()

    def _track_lang_changed(self, lang):
        if lang and lang != self.track.lang:
            self.snapshot()
            self.track.lang = lang
            self._edited()

    def _bpm_changed(self, v):
        if len(self.project.tempos) == 1:
            self.project.tempos = [[0, float(v)]]
            self.setWindowModified(True)
            self._render_timer.start()

    def _exp_changed(self, _i):
        self.lane.abbr = self.exp_box.currentData()
        self.lane.update()

    def _selection_changed(self):
        sel = sorted(self.roll.sel)
        notes = [self.track.notes[i] for i in sel if i < len(self.track.notes)]
        self.lyric_edit.blockSignals(True)
        if not notes:
            self.lyric_edit.setText("")
            self.ph_label.setText(f"{len(self.track.notes)} notes · double-click a note to type its lyric")
        else:
            lyr = {n.lyric for n in notes}
            self.lyric_edit.setText(lyr.pop() if len(lyr) == 1 else "")
            ph = self.phonemes()
            from .notation import notation
            shown = [(notation().seq(ph[i][1]) or ph[i][0]) + (" ✎" if self.track.notes[i].phones is not None else "")
                     for i in sel[:6] if i < len(ph)]
            self.ph_label.setText("phones: " + " | ".join(shown) + (" …" if len(sel) > 6 else ""))
            langs = {n.lang for n in notes}
            self.note_lang.setCurrentIndex(max(0, self.note_lang.findData(langs.pop() if len(langs) == 1 else "")))
        self.lyric_edit.blockSignals(False)

    def _lyric_from_inspector(self):
        text = self.lyric_edit.text().strip()
        sel = [i for i in self.roll.sel if i < len(self.track.notes)]
        if not sel or not text or all(self.track.notes[i].lyric == text for i in sel):
            return
        self.snapshot()
        for i in sel:
            n = self.track.notes[i]
            n.lyric, n.phones, n.ph_len, n.voff = text, None, None, 0.0
        self._edited()

    def _note_lang_changed(self, _i):
        lang = self.note_lang.currentData() or ""
        sel = [i for i in self.roll.sel if i < len(self.track.notes)]
        if not sel:
            return
        self.snapshot()
        for i in sel:
            self.track.notes[i].lang = lang
        self._edited()

    # -- files ---------------------------------------------------------------
    def open(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open", os.path.expanduser("~"), "Songs (*.ustx *.tnp.json *.json)")
        if not path:
            return
        try:
            self.project = P.Project.load(path)
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, "Open", f"Couldn't read {path}:\n{ex}")
            return
        self.path = path if path.endswith(".json") else None
        self.ti = max(range(len(self.project.tracks)), key=lambda k: len(self.project.tracks[k].notes))
        self.undo.clear()
        self.redo.clear()
        self._load_into_ui()
        self.setWindowModified(False)
        self.status.setText(f"opened {os.path.basename(path)}")

    def closeEvent(self, ev):
        if self.playing:
            self.e.stop()
        self.renderer.close()
        super().closeEvent(ev)

    def save(self):
        if not self.path:
            return self.save_as()
        self.project.save(self.path)
        self.setWindowModified(False)
        self.status.setText(f"saved {self.path}")

    def save_as(self):
        start = os.path.join(ROOT, "out", "editor", f"{self.project.name}.tnp.json")
        os.makedirs(os.path.dirname(start), exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", start, "Treble project (*.tnp.json)")
        if path:
            if not path.endswith(".json"):
                path += ".tnp.json"
            self.path = path
            self.save()

    # -- playback --------------------------------------------------------------
    def _profile(self):
        from .. import voiceprint
        return voiceprint.load(self.track.profile) if self.track.profile else None

    # -- phrase rendering ------------------------------------------------------
    def schedule_render(self):
        """Queue every phrase of the track not yet rendered, the ones at and
        after the playhead first."""
        from ..score import LEAD_IN, TAIL
        try:
            groups = P.phrases(self.project, self.track)
            prof = self.track.profile or ""
            ph = []
            for g in groups:
                key, args = P.phrase_job(self.project, self.track, g, prof)
                notes = [self.track.notes[i] for i in g]
                a, b = notes[0].pos, max(n.end for n in notes)
                t0 = self.project.seconds(a) - LEAD_IN
                t1 = self.project.seconds(b) + TAIL + 0.1
                ph.append((key, args, a, b, t0, t1))
        except Exception as ex:
            self.status.setText(f"can't render: {ex}")
            return
        self._phrases = ph
        self._check_waiting()
        head = self.roll.playhead
        order = [x for x in ph if x[3] > head] + [x for x in ph if x[3] <= head]
        self.renderer.want([(x[0], x[1]) for x in order])
        self.roll.update()

    def phrase_states(self):
        r = self.renderer
        return [(a, b, "ready" if k in r.cache else "failed" if k in r.errors else "pending")
                for k, _, a, b, _, _ in self._phrases]

    def pitch_lines(self, t0, t1):
        """Rendered pitch of the cached phrases overlapping ticks t0..t1, as
        (ticks, midi) with NaN where nothing is sung."""
        out = []
        for k, _, a, b, _, _ in self._phrases:
            if b < t0 or a > t1:
                continue
            line = self._lines.get(k)
            if line is None:
                r = self.renderer.cache.get(k)
                if r is None:
                    continue
                ts, _, fr = r
                f0 = np.asarray(fr.get("f0", ()), float)
                if not len(f0):
                    continue
                sec = ts + np.arange(len(f0)) / fr["rate"]
                midi = 69 + 12 * np.log2(np.maximum(f0, 1e-3) / 440.0)
                lung = np.asarray(fr.get("lung_pressure", np.ones(len(f0))), float)
                midi[lung < 0.15 * max(np.percentile(lung, 90), 1e-6)] = np.nan
                ga, gb = self.project.ticks(max(sec[0], 0.0)) - 10, self.project.ticks(sec[-1]) + 10
                grid = np.arange(ga, gb, 2.0)
                line = self._lines[k] = (np.interp(sec, self.project.seconds(grid), grid), midi)
                if len(self._lines) > 4 * self.renderer.KEEP:
                    self._lines.clear()
            m = (line[0] >= t0 - 480) & (line[0] <= t1 + 480)
            if m.any():
                out.append((line[0][m], line[1][m]))
        return out

    def _check_waiting(self):
        """Start a waiting Play once the phrase now under the playhead is ready
        (its key changes if the notes were edited while waiting)."""
        if not self._waiting:
            return
        _, up = self._upcoming(self.roll.playhead)
        if not up:
            self._waiting = None
            self.play_act.setText("▶ Play")
            self.status.setText("nothing to sing after the playhead")
        elif up[0][0] in self.renderer.cache:
            self._waiting = None
            self._start_play()
        else:
            self._waiting = up[0][0]

    def _phrase_ready(self, key):
        self.roll.update()
        if self._waiting:
            self._check_waiting()
        elif not self.playing and not self.renderer.busy():
            self.status.setText("rendered")

    def _phrase_failed(self, key, err):
        self.roll.update()
        self.status.setText(f"render failed: {err}")
        if self._waiting == key:
            self._waiting = None
            self.play_act.setText("▶ Play")

    # -- playback --------------------------------------------------------------
    def _profile(self):
        from .. import voiceprint
        return voiceprint.load(self.track.profile) if self.track.profile else None

    def _upcoming(self, tick):
        t = self.project.seconds(tick)
        return t, [x for x in self._phrases if x[5] > t]

    def toggle_play(self):
        if self.roll.editor.isVisible() or self.lyric_edit.hasFocus():
            return
        if self.playing or self._waiting:
            self.e.stop()
            self.playing, self._waiting = False, None
            self.play_act.setText("▶ Play")
            return
        if self._render_timer.isActive() or not self._phrases:
            self._render_timer.stop()
            self.schedule_render()
        t, up = self._upcoming(self.roll.playhead)
        if not up:
            self.status.setText("nothing to sing after the playhead")
            return
        first = up[0][0]
        if first not in self.renderer.cache:          # wait for the first phrase only
            self._waiting = first
            self.play_act.setText("■ Stop")
            self.status.setText("rendering …")
            return
        self._start_play()

    def _start_play(self):
        from .engine import PhrasePlayer
        t, up = self._upcoming(self.roll.playhead)
        if not up:
            return
        self._play_t0 = t
        self.player = PhrasePlayer([(x[4], x[0]) for x in up], self.renderer.cache, t, max(x[5] for x in up))
        self.e.play_phrases(self.player)
        self.playing = True
        self.play_act.setText("■ Stop")
        self.status.setText("playing")

    def _tick(self):
        if not self.playing:
            return
        pl = self.e.phrase_player
        t = self.player.time - self.e.output_latency       # what is being heard now
        if pl is None and (not self.player.done or t >= self.player.end):
            self.playing = False                            # finished, or stopped elsewhere
            self.play_act.setText("▶ Play")
            return
        if self.player.missing:
            self.status.setText("playing (a phrase wasn't rendered in time)")
        tick = int(self.project.ticks(max(t, self._play_t0)))
        self.roll.playhead = tick
        if tick > self.roll.xt(self.roll.width()) - 40 / self.roll.zoom:   # follow
            self.roll.x0 = tick - 100 / self.roll.zoom
            self.roll.view_moved.emit()
        self.roll.update()
        self.lane.update()
        self.timing_lane.update()

    def _seek(self, tick):
        self.roll.playhead = tick
        self.roll.update()
        self.lane.update()

    def render_wav(self):
        import soundfile as sf
        start = os.path.join(ROOT, "out", "editor", f"{self.project.name}_{self.track.name}.wav")
        os.makedirs(os.path.dirname(start), exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Render track to WAV", start, "WAV (*.wav)")
        if not path:
            return
        from ..constants import FS_OUT
        self._render_timer.stop()
        self.schedule_render()
        keys = [x[0] for x in self._phrases]
        while self.renderer.busy() and not all(k in self.renderer.cache or k in self.renderer.errors for k in keys):
            done = sum(k in self.renderer.cache for k in keys)
            self.status.setText(f"rendering … {done}/{len(keys)} phrases")
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 100)
        bad = [k for k in keys if k not in self.renderer.cache]
        if bad or not keys:
            self.status.setText("render failed: " + (self.renderer.errors.get(bad[0], "?") if bad else "nothing to sing"))
            return
        end = max(x[5] for x in self._phrases)
        a = np.zeros(int(end * FS_OUT) + 1)
        for k, *_ in self._phrases:
            t0, audio, _ = self.renderer.cache[k]
            i = int(round(t0 * FS_OUT))
            j = max(i, 0)
            seg = audio[j - i:]
            a[j:j + len(seg)] += seg[:len(a) - j]
        sf.write(path, a / (np.max(np.abs(a)) or 1) * 0.9, FS_OUT)
        self.status.setText(f"wrote {path} ({end:.1f} s)")
