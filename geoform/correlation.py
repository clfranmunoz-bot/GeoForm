"""Correlación de sondajes (estilo Leapfrog "Drillhole Correlation"): una columna por sondaje
con litología (bloques rotulados), ley en barras y curva, alineados por profundidad o por
cota del collar. Los sondajes se eligen de una lista; el orden de selección es el del panel.
"""
import numpy as np
from PySide6 import QtCore, QtWidgets

from . import scene, theme


def hole_logs(project, hid):
    """(litología [(from, to, lith)], leyes [(from, to, valor)], cota del collar)."""
    rows = (project.assays or {}).get(hid, [])
    return project.intervals.get(hid, []), rows, project.collars[hid][2] * -1  # collar z motor -> elevación


def draw_correlation(fig, project, holes, by_elevation=False, max_depth=None):
    """Dibuja el panel en `fig` (matplotlib). Devuelve los ejes por sondaje."""
    from matplotlib.ticker import MultipleLocator

    fig.clear()
    if not holes:
        return []
    el = f"{project.cfg['element']} ({project.cfg['unit']})"
    from matplotlib import colormaps

    vmax = scene.grade_clim(project)[1] if project.assays else 1.0  # escala común a todo el proyecto
    cmap = colormaps[scene.GRADE_CMAP]
    axes = fig.subplots(1, len(holes), sharey=True, squeeze=False)[0]
    for ax, hid in zip(axes, holes):
        lith, assays, z0 = hole_logs(project, hid)
        sgn, off = (-1, z0) if by_elevation else (1, 0.0)  # eje y: profundidad o cota
        y = lambda d: off + sgn * d  # noqa: E731
        for f, t, l in lith:  # columna litológica (0..1 del eje x)
            c = scene.unit_color(project, l) if l in project.units else theme.TEXT3
            ax.fill_between([0, 0.32], y(f), y(t), color=c, lw=0)
            ax.plot([0, 0.32], [y(f)] * 2, color=theme.TEXT, lw=0.6)
            if t - f >= 6:
                ax.text(0.16, y((f + t) / 2), f"{l}\n{t - f:.1f}", ha="center", va="center", fontsize=7,
                        color=theme.TEXT)
        if assays:
            a = np.array(assays, float)
            w = 0.3 * np.clip(a[:, 2] / vmax, 0, 1)  # barras de ley (0.36..0.66)
            for (f, t, g), wi in zip(a, w):
                ax.fill_between([0.36, 0.36 + max(wi, 0.004)], y(f), y(t), color=cmap(min(g / vmax, 1.0)), lw=0)
            mid = (a[:, 0] + a[:, 1]) / 2  # curva suavizada (0.70..1)
            ax.plot(0.70 + 0.3 * np.clip(np.convolve(a[:, 2], np.ones(3) / 3, "same") / vmax, 0, 1), y(mid),
                    color=theme.SERIES[1], lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0.16, 0.51, 0.85], ["Litología", el, "Curva"], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_title(hid, loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_minor_locator(MultipleLocator(5))
    a0 = axes[0]
    a0.set_ylabel("Elevación (m)" if by_elevation else "Profundidad (m)")
    if not by_elevation:
        a0.invert_yaxis()
        if max_depth:
            a0.set_ylim(max_depth, 0)
    return list(axes)


class CorrelationView(QtWidgets.QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(12, 8, 12, 8)
        side = QtWidgets.QVBoxLayout()
        side.addWidget(QtWidgets.QLabel("SONDAJES", objectName="SectionTitle"))
        self.search = QtWidgets.QLineEdit(placeholderText="Filtrar…")
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list.setFixedWidth(170)
        self.align = QtWidgets.QComboBox()
        self.align.addItems(["Alinear por profundidad", "Alinear por cota (collar)"])
        self.depth = QtWidgets.QSpinBox(minimum=0, maximum=5000, value=0, suffix=" m", specialValueText="Prof. completa")
        self.reassign_btn = QtWidgets.QPushButton("Reasignar tramo…")
        self.reassign_btn.setToolTip("Cambiar la litología de un tramo del sondaje (el CSV no se modifica)")
        self.reassign_btn.clicked.connect(self.reassign)
        for w in (self.search, self.list, self.align, self.depth, self.reassign_btn):
            side.addWidget(w)
        side.addWidget(QtWidgets.QLabel("Ctrl/Shift + clic para varios (máx. 8)", objectName="Muted"))
        h.addLayout(side)
        self.fig, self.canvas = self.win._figure(12, 7)
        h.addWidget(self.canvas, 1)
        self.search.textChanged.connect(self._filter)
        self.list.itemSelectionChanged.connect(self.draw)
        self.align.currentIndexChanged.connect(self.draw)
        self.depth.valueChanged.connect(self.draw)

    def refresh(self):
        p = self.win.project
        keep = {it.text() for it in self.list.selectedItems()} & set(p.intervals)  # al recalcular sigue la selección
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems(sorted(p.intervals))
        best = keep or sorted(p.intervals,
                              key=lambda h: -np.mean([r[2] for r in (p.assays or {}).get(h, [])] or [0]))[:5]
        for i in range(self.list.count()):  # vista inicial: los 5 sondajes de mayor ley media
            self.list.item(i).setSelected(self.list.item(i).text() in best)
        self.list.blockSignals(False)
        self.draw()

    def _filter(self, text):
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(text.lower() not in it.text().lower())

    def draw(self):
        p = self.win.project
        if p is None:
            return
        holes = [it.text() for it in self.list.selectedItems()][:8]
        draw_correlation(self.fig, p, holes, self.align.currentIndex() == 1, self.depth.value() or None)
        self.canvas.draw_idle()

    def reassign(self):
        p = self.win.project
        if p is None or not hasattr(p, "intervals"):
            return
        cur, sel = self.list.currentItem(), self.list.selectedItems()
        d = ReassignDialog(p, cur.text() if cur and cur.isSelected() else sel[0].text() if sel else None, self)
        if d.exec() and d.edits() != p.cfg["interval_edits"]:
            p.cfg["interval_edits"] = d.edits()  # lista nueva: nunca se modifica la de DEFAULTS
            self.win.rebuild()  # cambian los datos de entrada: modelo completo


class ReassignDialog(QtWidgets.QDialog):
    """Cambia la litología de un tramo de sondaje [desde, hasta) sin tocar el CSV (cfg["interval_edits"],
    aplicado por app.edit_intervals al cargar) y lista las ediciones guardadas para quitarlas."""

    def __init__(self, project, hole, parent):
        super().__init__(parent)
        self.setWindowTitle("Reasignar tramo")
        self.resize(520, 460)
        self.saved = list(project.cfg["interval_edits"])
        v = QtWidgets.QVBoxLayout(self)
        f = QtWidgets.QFormLayout()
        self.hole = QtWidgets.QComboBox()
        self.hole.addItems(sorted(project.intervals))
        self.hole.setCurrentText(hole or "")
        self.lo, self.hi = (QtWidgets.QDoubleSpinBox(minimum=0, maximum=10000, decimals=2, suffix=" m") for _ in range(2))
        self.lith = QtWidgets.QComboBox(editable=True)  # unidades del modelo y códigos del CSV; se puede escribir otra
        self.lith.addItems(list(dict.fromkeys([*project.units, *project.lith_counts])))
        for label, w in (("Sondaje", self.hole), ("Desde", self.lo), ("Hasta", self.hi), ("Litología", self.lith)):
            f.addRow(label, w)
        v.addLayout(f)
        v.addWidget(QtWidgets.QLabel("Una litología nueva entra al modelo como una unidad más. Deja Desde y Hasta "
                                     "en 0 para solo quitar ediciones.", objectName="Muted", wordWrap=True))
        v.addWidget(QtWidgets.QLabel("EDICIONES DEL PROYECTO · en orden, la última manda", objectName="SectionTitle"))
        self.table = QtWidgets.QTableWidget(len(self.saved), 4)
        self.table.setHorizontalHeaderLabels(["Sondaje", "Desde", "Hasta", "Litología"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        for r, e in enumerate(self.saved):
            for j, k in enumerate(("hole", "from", "to", "lithology")):
                self.table.setItem(r, j, QtWidgets.QTableWidgetItem(str(e.get(k))))
            self.table.item(r, 0).setData(QtCore.Qt.UserRole, r)  # índice en self.saved: viaja con la fila
        v.addWidget(self.table, 1)
        rm = QtWidgets.QPushButton("Quitar seleccionada")
        rm.clicked.connect(lambda: self.table.removeRow(self.table.currentRow()))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(rm)
        row.addStretch()
        v.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _ok(self):
        lo, hi = self.lo.value(), self.hi.value()
        if (lo or hi) and (hi <= lo or not self.lith.currentText().strip()):
            QtWidgets.QMessageBox.warning(self, "GeoForm", "El tramo necesita Hasta mayor que Desde y una litología.")
            return
        self.accept()

    def edits(self):
        """Ediciones que quedan en la tabla + el tramo del formulario (si Hasta > Desde), en ese orden."""
        out = [self.saved[self.table.item(r, 0).data(QtCore.Qt.UserRole)] for r in range(self.table.rowCount())]
        if self.hi.value() > self.lo.value():
            out.append({"hole": self.hole.currentText(), "from": self.lo.value(), "to": self.hi.value(),
                        "lithology": self.lith.currentText().strip()})
        return out
