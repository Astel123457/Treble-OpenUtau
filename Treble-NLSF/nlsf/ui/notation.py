"""Phone notation for every view: IPA or X-SAMPA, remembered between runs
(QSettings) and shared by the main window and the song editor."""
from PySide6 import QtCore, QtWidgets

from .. import ipa

MODES = [("ipa", "IPA"), ("xsampa", "X-SAMPA")]


class _Notation(QtCore.QObject):
    changed = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self._s = QtCore.QSettings("Treble", "NLSF")
        m = self._s.value("notation", "ipa")
        self.mode = m if m in dict(MODES) else "ipa"

    def set(self, mode):
        if mode != self.mode and mode in dict(MODES):
            self.mode = mode
            self._s.setValue("notation", mode)
            self.changed.emit(mode)

    def label(self, sym):
        return ipa.label(sym, self.mode)

    def seq(self, syms):
        return " ".join(self.label(s) for s in syms)


_N = None


def notation():
    global _N
    if _N is None:
        _N = _Notation()
    return _N


def selector(parent=None):
    """A combo box bound to the shared notation."""
    box = QtWidgets.QComboBox(parent)
    for k, name in MODES:
        box.addItem(name, k)
    n = notation()
    box.setCurrentIndex([k for k, _ in MODES].index(n.mode))
    box.setToolTip("How phones are written everywhere")
    box.currentIndexChanged.connect(lambda i: n.set(box.itemData(i)))
    n.changed.connect(lambda m: (box.blockSignals(True),
                                 box.setCurrentIndex([k for k, _ in MODES].index(m)),
                                 box.blockSignals(False)))
    return box
