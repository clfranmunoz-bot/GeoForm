"""Diálogo «Sondajes planificados»: tabla editable de sondajes propuestos y, para el seleccionado, su pronóstico
(planning.prognosis) en una tabla de tramos y una columna tipo strip-log. Aceptar guarda cfg["planned_holes"] y
refresca la escena sin recalcular el modelo."""
import math

import numpy as np
from PySide6 import QtCore, QtWidgets

from . import scene, theme
from .planning import planned_csv, prognosis

COLS = [("name", "Nombre"), ("x", "X"), ("y", "Y"), ("elev", "Cota"), ("azimuth", "Azimut"),
        ("dip", "Inclinación"), ("length", "Largo"), ("lift", "Levante\n°/100 m"), ("drift", "Deriva\n°/100 m")]
OPTIONAL = ("lift", "drift")  # vacías o 0 = recto: la clave no se guarda


def draw_strip(fig, project, res):
    """Columna del pronóstico (profundidad hacia abajo) coloreada por unidad; aire y fuera del modelo rayados."""
    fig.clear()
    ax = fig.add_subplot()
    L = res["tramos"][-1][1]
    for f, t, u, g in res["tramos"]:
        unit = u in project.units
        ax.fill_between([0, 1], f, t, facecolor=scene.unit_color(project, u) if unit else theme.BG1,
                        edgecolor=theme.TEXT3, hatch=None if unit else "//", lw=0)
        ax.plot([0, 1], [t, t], color=theme.TEXT, lw=0.6)
        if t - f >= 0.05 * L:
            ax.text(0.5, (f + t) / 2, u + (f"\n{g:.2f}" if np.isfinite(g) else ""), ha="center", va="center",
                    fontsize=8, color=theme.TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(L, 0)
    ax.set_xticks([])
    ax.grid(visible=False)
    ax.set_ylabel("Largo (m)")
    ax.set_title(res["name"], fontsize=10)


class PlanningDialog(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win, self.p = win, win.project
        self.setWindowTitle("Sondajes planificados")
        self.resize(1240, 660)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(
            "Propón sondajes y revisa, antes de perforar, qué unidades del modelo cortarían, a qué largo y con qué ley "
            "estimada en el dominio. Cota vacía = terreno; inclinación negativa hacia abajo (−90 = vertical). "
            "Desviación esperada (vacía = recto): levante + = el sondaje se aplana; deriva + = gira en sentido horario.",
            objectName="Muted", wordWrap=True))
        h = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        self.t = QtWidgets.QTableWidget(0, len(COLS))
        self.t.setHorizontalHeaderLabels([lab for _k, lab in COLS])
        self.t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.t.verticalHeader().hide()
        self.t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        for hole in self.p.cfg["planned_holes"]:
            self._add(["" if hole.get(k) is None else str(hole[k]) if k == "name" else f"{hole[k]:.12g}"
                       for k, _lab in COLS])
        left.addWidget(self.t, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Agregar", self._new), ("Quitar", self._remove), ("Duplicar", self._duplicate)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        left.addLayout(row)
        h.addLayout(left, 5)
        right = QtWidgets.QVBoxLayout()
        self.summary = QtWidgets.QLabel(wordWrap=True)
        right.addWidget(self.summary)
        self.prog = QtWidgets.QTableWidget(0, 4)
        self.prog.setHorizontalHeaderLabels(["Desde", "Hasta", "Unidad", f"Ley {self.p.cfg['element']} "
                                                                        f"({self.p.cfg['unit']})"])
        self.prog.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.prog.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.prog.verticalHeader().hide()
        self.prog.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        right.addWidget(self.prog, 1)
        h.addLayout(right, 3)
        self.fig, self.canvas = win._figure(2.4, 6)
        self.canvas.setMinimumWidth(190)
        h.addWidget(self.canvas, 1)
        v.addLayout(h, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Aceptar")
        bb.button(QtWidgets.QDialogButtonBox.Cancel).setText("Cancelar")
        bb.addButton("Exportar CSV…", QtWidgets.QDialogButtonBox.ActionRole).clicked.connect(self._export)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.t.itemSelectionChanged.connect(self._show)
        self.t.itemChanged.connect(self._show)
        if self.t.rowCount():
            self.t.selectRow(0)
        self._show()

    # -- tabla de sondajes ----------------------------------------------------------
    def _add(self, texts):
        r = self.t.rowCount()
        self.t.blockSignals(True)
        self.t.insertRow(r)
        for j, s in enumerate(texts):
            self.t.setItem(r, j, QtWidgets.QTableWidgetItem(s))
        self.t.blockSignals(False)
        self.t.selectRow(r)

    def _new(self):
        x, y, _z = np.reshape(self.p.model.grid.bounds, (3, 2)).mean(axis=1)  # centro del modelo, cota del terreno
        self._add([f"PLAN-{self.t.rowCount() + 1:02d}", f"{x:.1f}", f"{y:.1f}", "", "0", "-60", "300"])

    def _remove(self):
        if self.t.currentRow() >= 0:
            self.t.removeRow(self.t.currentRow())
            self._show()

    def _duplicate(self):
        r = self.t.currentRow()
        if r >= 0:
            texts = [self.t.item(r, j).text() if self.t.item(r, j) else "" for j in range(len(COLS))]
            self._add([texts[0] + "-b"] + texts[1:])

    def _hole(self, r):
        """Fila -> {name, x, y, elev, azimuth, dip, length[, lift, drift]}; ValueError si un número no es válido."""
        txt = [(self.t.item(r, j).text().strip() if self.t.item(r, j) else "") for j in range(len(COLS))]
        h = {"name": txt[0] or f"PLAN-{r + 1:02d}"}
        for (k, lab), s in zip(COLS[1:], txt[1:]):
            if k in OPTIONAL and not s:
                continue
            try:
                h[k] = None if k == "elev" and not s else float(s.replace(",", "."))
            except ValueError:
                raise ValueError(f"Fila {r + 1}: «{lab.replace(chr(10), ' ')}» no es un número.") from None
            if k in OPTIONAL and h[k] == 0:
                del h[k]
        if not all(math.isfinite(x) for x in h.values() if isinstance(x, float)) or not h["length"] > 0 \
                or not -90 <= h["dip"] <= 90:
            raise ValueError(f"Fila {r + 1}: el largo debe ser > 0 y la inclinación entre −90 y 90.")
        return h

    def holes(self):
        return [self._hole(r) for r in range(self.t.rowCount())]

    # -- pronóstico -----------------------------------------------------------------
    def _show(self):
        r = self.t.currentRow()
        self.prog.setRowCount(0)
        self.fig.clear()
        self.canvas.draw_idle()
        self.summary.setStyleSheet("")
        if r < 0:
            self.summary.setText("Agrega o selecciona un sondaje para ver su pronóstico.")
            return
        try:
            res = prognosis(self.p, self._hole(r))
        except ValueError as e:
            self.summary.setText(str(e))
            self.summary.setStyleSheet(f"color: {theme.RED}")
            return
        self.prog.setRowCount(len(res["tramos"]))
        for i, (f, t, u, g) in enumerate(res["tramos"]):
            for j, val in enumerate((f"{f:.1f}", f"{t:.1f}", u, f"{g:.3f}" if np.isfinite(g) else "—")):
                it = QtWidgets.QTableWidgetItem(val)
                if j != 2:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.prog.setItem(i, j, it)
        x, y, e = res["collar"]
        dom, un = self.p.cfg["domain"], self.p.cfg["unit"]
        parts = [f"Collar {x:.1f} E · {y:.1f} N · cota {e:.1f} m"] + [f"{u} {m:.0f} m" for u, m in res["metros"].items()]
        if res["aire"]:
            parts.append(f"aire {res['aire']:.0f} m")
        if res["fuera"]:
            parts.append(f"fuera del modelo {res['fuera']:.0f} m")
        if dom:
            parts.append(f"dominio {dom}: {res['dominio']:.0f} m" + (f" a {res['ley']:.3f} {un}" if np.isfinite(res["ley"]) else ""))
        self.summary.setText(" · ".join(parts))
        draw_strip(self.fig, self.p, res)
        self.canvas.draw_idle()

    def _export(self):
        try:
            holes = self.holes()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "GeoForm", str(e))
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exportar pronóstico", "pronostico.csv", "CSV (*.csv)")
        if path:
            for f in planned_csv(self.p, path, holes):
                self.win.log(f"Exportado: {f}")

    def accept(self):
        try:
            self.p.cfg["planned_holes"] = self.holes()  # lista nueva (no muta DEFAULTS)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "GeoForm", str(e))
            return
        refresh_scene(self.win)
        super().accept()


def refresh_scene(win):
    """Capas de sondajes planificados nuevas, visibles, sin recalcular el modelo (las demás conservan su caché)."""
    win.layer_defs = {k: (g, lab, b) for k, g, lab, b in scene.layers(win.project)}
    plan = {k for k in win.layer_defs if k.startswith("plan:")}
    for k in [k for k in win.base_kw if k.startswith("plan:")]:
        del win.base_kw[k]
    win.visible = {k for k in win.visible if not k.startswith("plan:")} | plan
    win._fill_tree()
    win.render_all()


def open_planning(win):
    if win.project is not None and win.project.model is not None:
        PlanningDialog(win).exec()
    else:
        QtWidgets.QMessageBox.information(win, "GeoForm", "Calcula el modelo primero.")
