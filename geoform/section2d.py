"""Perfil 2D: corte vertical del modelo con sondajes, superficies de contacto y trazado
de contactos a mano (clic). Los puntos trazados van a cfg["picks"] y entran a la
interpolación del techo de la unidad al recalcular (F5).
"""
import numpy as np
from PySide6 import QtCore, QtWidgets

from . import scene, theme


def _chord(origin, along, lo, hi):
    """(t0, t1): tramo de la línea origin + t·along dentro de la planta [lo, hi] (t0 > t1 = no la corta)."""
    with np.errstate(divide="ignore", invalid="ignore"):  # componente 0 -> ±inf: ese eje no limita
        t = np.sort([(lo[:2] - origin[:2]) / along[:2], (hi[:2] - origin[:2]) / along[:2]], axis=0)
    return np.nanmax(t[0]), np.nanmin(t[1])


def section_grid(model, origin, along, n=260):
    """Malla (h, elev) del perfil y puntos 3D en coordenadas del motor (z = -elev). La línea pasa por
    `origin` (x, y) con dirección horizontal `along` (scene.section_plane); h = distancia sobre la línea
    desde `origin`, recortada a la planta del modelo (origin debe caer dentro)."""
    lo, hi = np.array(model.grid.bounds).reshape(3, 2).T
    origin = np.array([*np.clip(origin[:2], lo[:2], hi[:2]), 0.0])  # redondeos de la GUI en el borde
    h = np.linspace(*_chord(origin, along, lo, hi), n)
    elev = np.linspace(-hi[2], -lo[2], n)
    H, E = np.meshgrid(h, elev)
    P = np.asarray(origin, float) + H.reshape(-1, 1) * np.asarray(along, float)
    P[:, 2] = -E.ravel()
    return H, E, P


def section_series(sec, n, step, bounds, taken=()):
    """`n` secciones paralelas a `sec` cada `step` m en perpendicular, repartidas a ambos lados de ella.
    Se omiten las que quedan fuera de la planta del modelo; el punto de cada una va al medio de su tramo
    dentro de la planta (section_grid exige que caiga dentro). Nombres «S-01», «S-02»… que no estén en
    `taken`. -> [{name, x, y, azimuth, width}]"""
    normal, o, along = scene.section_plane(sec, bounds)
    lo, hi = np.array(bounds).reshape(3, 2).T
    side = np.array([[x, y, 0.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]) @ normal - o @ normal
    out, k = [], 1
    for d in (np.arange(n) - (n - 1) / 2) * step:
        if not side.min() + 1e-6 < d < side.max() - 1e-6:  # la línea no corta la planta (o solo el borde)
            continue
        q = o + d * normal
        q = q + along * np.mean(_chord(q, along, lo, hi))
        while f"S-{k:02d}" in taken:
            k += 1
        out.append({"name": f"S-{k:02d}", "x": float(q[0]), "y": float(q[1]),
                    "azimuth": float(sec["azimuth"]), "width": float(sec["width"])})
        k += 1
    return out


# -- secciones quebradas (fence): sección vertical que sigue una polilínea en planta, desplegada --------
def fence_segments(points, bounds):
    """Tramos de la polilínea `points` [[x, y], ...] recortados a la planta del modelo (como _chord) ->
    (A inicio recortado, U dirección unitaria, L largo recortado, S0 distancia acumulada al inicio), uno por
    tramo y en orden; un tramo fuera de la planta queda con L = 0 (los índices siguen a los vértices)."""
    lo, hi = np.array(bounds).reshape(3, 2).T
    v = np.array([[*q[:2], 0.0] for q in points], float)
    A, U, L = [], [], []
    for a, b in zip(v[:-1], v[1:]):
        d = np.linalg.norm(b - a)
        u = (b - a) / d if d > 0 else np.array([1.0, 0.0, 0.0])
        t0, t1 = _chord(a, u, lo, hi)
        t0, t1 = max(t0, 0.0), min(t1, d)
        A.append(a + t0 * u if t1 > t0 else a)
        U.append(u)
        L.append(max(t1 - t0, 0.0))
    L = np.array(L)
    return np.array(A), np.array(U), L, np.concatenate([[0.0], np.cumsum(L)[:-1]])


def fence_xy(segs, h):
    """Distancia(s) acumulada(s) h -> puntos (x, y, 0) sobre la polilínea recortada."""
    A, U, L, S0 = segs
    k = np.flatnonzero(L > 0)
    h = np.atleast_1d(np.asarray(h, float))
    i = k[np.clip(np.searchsorted(S0[k], h, side="right") - 1, 0, len(k) - 1)]
    return A[i] + (h - S0[i])[:, None] * U[i]


def fence_project(segs, q, tol):
    """Proyecta puntos q (n, 3) al tramo más cercano (distancia al segmento en planta) -> (h acumulada,
    máscara de los que quedan a menos de `tol`)."""
    A, U, L, S0 = segs
    q = np.asarray(q, float).reshape(-1, 3)
    best, h = np.full(len(q), np.inf), np.full(len(q), np.nan)
    for a, u, l, s0 in zip(A, U, L, S0):
        if l <= 0:
            continue
        t = np.clip((q[:, :2] - a[:2]) @ u[:2], 0.0, l)  # acotado: no se pierde el lado exterior de un quiebre
        d = np.linalg.norm(q[:, :2] - (a[:2] + t[:, None] * u[:2]), axis=1)
        k = d < best
        best[k], h[k] = d[k], s0 + t[k]
    return h, best < tol


def fence_grid(model, points, n=260):
    """Malla del corte desplegado: H = distancia acumulada a lo largo de la polilínea (desde 0), E = cota y
    P = puntos 3D del motor (z = -elev), como section_grid; + distancias de los quiebres (una por vértice
    interior, en orden, para rotularlos B, C…)."""
    lo, hi = np.array(model.grid.bounds).reshape(3, 2).T
    segs = fence_segments(points, model.grid.bounds)
    total = segs[2].sum()
    if total <= 0:
        raise ValueError("la sección quebrada no corta la planta del modelo")
    H, E = np.meshgrid(np.linspace(0.0, total, n), np.linspace(-hi[2], -lo[2], n))
    P = fence_xy(segs, H.ravel())
    P[:, 2] = -E.ravel()
    return H, E, P, segs[3][1:]


def fence_traces(project, segs, tol):
    """[(array [h, elev], lith)] tramos de sondaje a menos de `tol` m de la polilínea, desplegados."""
    from .model import _point_at_depth, hole_path

    out = []
    for hid, ints in project.intervals.items():
        x, y, z, az, dip = project.collars[hid]
        mds, path = hole_path(x, y, z, az, dip, project.surveys.get(hid, []))
        for f, t, lith in ints:
            q = np.array([_point_at_depth(mds, path, d) for d in np.linspace(f, t, max(2, int((t - f) / 2)))])
            h, near = fence_project(segs, q, tol)
            if near.any():
                out.append((np.c_[h[near], -q[near, 2]], lith))
    return out


def fence_section(name, points, width):
    """Sección guardada quebrada; x/y/azimut = primer vértice y rumbo del primer tramo (compatibilidad)."""
    pts = [[float(x), float(y)] for x, y in points]
    dx, dy = np.subtract(pts[1], pts[0])
    return {"name": name, "x": pts[0][0], "y": pts[0][1], "azimuth": float(np.degrees(np.arctan2(dx, dy)) % 360),
            "width": float(width), "points": pts}


def parse_vertices(text):
    """Vértices «x, y» uno por línea (tabulador, «;» o coma; con «;» o tabulador vale la coma decimal; desde
    la 3.ª columna se ignora, p. ej. el nombre del sondaje). Salta filas que no empiezan con dos números y
    vértices repetidos seguidos. -> [[x, y], ...]"""
    out = []
    for line in text.splitlines():
        sep = "\t" if "\t" in line else ";" if ";" in line else ","
        parts = [v.strip().replace(",", ".") if sep != "," else v.strip() for v in line.split(sep)]
        try:
            q = [float(v) for v in parts[:2]]
        except ValueError:
            continue
        if len(q) == 2 and (not out or q != out[-1]):
            out.append(q)
    return out


def hole_traces(project, origin, normal, tol):
    """[(puntos en elevación proyectados al plano, lith)] tramos de sondaje a menos de `tol` m del plano."""
    from .model import _point_at_depth, hole_path

    out = []
    for hid, ints in project.intervals.items():
        x, y, z, az, dip = project.collars[hid]
        mds, path = hole_path(x, y, z, az, dip, project.surveys.get(hid, []))
        for f, t, lith in ints:
            q = np.array([_point_at_depth(mds, path, d) for d in np.linspace(f, t, max(2, int((t - f) / 2)))])
            d = (q - origin) @ normal  # normal horizontal: la z no cuenta
            near = np.abs(d) < tol
            if near.any():
                out.append(((q[near] - np.outer(d[near], normal)) * [1, 1, -1], lith))
    return out


class VolumeDialog(QtWidgets.QDialog):
    """Volumen de roca entre dos superficies elegidas."""

    def __init__(self, surfaces, parent):
        super().__init__(parent)
        self.setWindowTitle("Volumen entre superficies")
        f = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit("Volumen 1")
        self.top, self.bottom = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.top.addItems(surfaces)
        self.bottom.addItems(surfaces)
        self.bottom.setCurrentIndex(len(surfaces) - 1)
        f.addRow("Nombre", self.name)
        f.addRow("Superficie techo", self.top)
        f.addRow("Superficie base", self.bottom)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self):
        if self.top.currentText() == self.bottom.currentText() or not self.name.text().strip():
            QtWidgets.QMessageBox.warning(self, "GeoForm", "Elige un nombre y dos superficies distintas.")
            return
        self.accept()

    def value(self):
        return {"name": self.name.text().strip(), "top": self.top.currentText(), "bottom": self.bottom.currentText()}


class SectionView(QtWidgets.QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 8)
        bar = QtWidgets.QHBoxLayout()
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["Perfil Este-Oeste (Y fijo)", "Perfil Norte-Sur (X fijo)", "Perfil oblicuo (azimut)"])
        self.az = QtWidgets.QDoubleSpinBox(minimum=0, maximum=360, value=90, decimals=0, suffix="°", wrapping=True)
        self.az.setToolTip("Rumbo de la línea del perfil (90 = Este-Oeste, 180 = Norte-Sur)")
        self.x, self.y = (QtWidgets.QDoubleSpinBox(minimum=-1e7, maximum=1e7, decimals=0, prefix=f"{c} ")
                          for c in "XY")
        for w in (self.az, self.x, self.y):
            w.setKeyboardTracking(False)  # redibujar al confirmar, no en cada tecla
        self.x.setToolTip("Punto por donde pasa el perfil")
        self.y.setToolTip("Punto por donde pasa el perfil")
        self.pos = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=0, maximum=100, value=50)
        self.pos.setMinimumWidth(120)
        self.pos.setToolTip("Desplaza el perfil en perpendicular a su línea")
        self.tol = QtWidgets.QDoubleSpinBox(minimum=2, maximum=200, value=25, suffix=" m", decimals=0)
        self.tol.setToolTip("Sondajes a menos de esta distancia del perfil")
        self.pick = QtWidgets.QToolButton(checkable=True, text="Trazar contacto")
        self.pick.setIcon(theme.icon("pen"))
        self.pick.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.pick.setToolTip("Clic en el perfil = punto de contacto del techo de la unidad elegida")
        self.unit = QtWidgets.QComboBox()
        undo = QtWidgets.QPushButton("Deshacer")
        clear = QtWidgets.QPushButton("Borrar trazos")
        vol = QtWidgets.QPushButton("Volumen entre superficies…", objectName="Primary")
        for w in (self.axis, QtWidgets.QLabel("Azimut"), self.az, self.x, self.y, QtWidgets.QLabel("Posición"),
                  self.pos, QtWidgets.QLabel("Ancho"), self.tol):
            bar.addWidget(w)
        bar.addStretch(1)
        v.addLayout(bar)
        bar2 = QtWidgets.QHBoxLayout()  # dos filas: en una sola la ventana no cabía en pantallas de 1440 px
        for w in (self.pick, self.unit, undo, clear):
            bar2.addWidget(w)
        bar2.addStretch(1)
        bar2.addWidget(vol)
        v.addLayout(bar2)
        bar3 = QtWidgets.QHBoxLayout()  # secciones guardadas (cfg["sections"]), en serie y lámina PDF
        self.saved = QtWidgets.QComboBox(minimumContentsLength=12, placeholderText="— ninguna —")
        self.saved.setToolTip("Secciones guardadas: elegir una la vuelve la sección activa")
        save = QtWidgets.QPushButton("Guardar sección…")
        drop = QtWidgets.QPushButton("Quitar")
        series = QtWidgets.QPushButton("Serie…")
        series.setToolTip("Secciones paralelas a la activa, cada N m, dentro de la planta del modelo")
        sheet = QtWidgets.QPushButton("Lámina PDF…")
        sheet.setToolTip("Lámina para imprimir (A4 apaisado, escala 1:N, sin exageración vertical)")
        self.series = series
        fence = QtWidgets.QPushButton("Quebrada…")
        fence.setToolTip("Sección vertical que sigue una polilínea en planta (p. ej. por varios sondajes), desplegada")
        for w in (QtWidgets.QLabel("Secciones"), self.saved, save, drop, series, fence):
            bar3.addWidget(w)
        bar3.addStretch(1)
        bar3.addWidget(sheet)
        v.addLayout(bar3)
        self.saved.activated.connect(self._use_section)
        save.clicked.connect(self._save_section)
        drop.clicked.connect(self._drop_section)
        series.clicked.connect(self._series)
        fence.clicked.connect(self._new_fence)
        sheet.clicked.connect(self._export_sheet)
        from pyvistaqt import QtInteractor

        self.ve = QtWidgets.QDoubleSpinBox(minimum=1, maximum=5, singleStep=0.5, value=1, decimals=1, prefix="V ×")
        self.ve.setToolTip("Exageración vertical del perfil")
        bar.insertWidget(9, self.ve)
        self.view = QtInteractor(self)  # perfil renderizado con VTK (como el corte de Leapfrog)
        v.addWidget(self.view, 1)
        self.view.track_click_position(self._click, side="left")
        self.hint = QtWidgets.QLabel("", objectName="Muted", wordWrap=True)
        v.addWidget(self.hint)

        self.axis.currentIndexChanged.connect(self._preset)
        self.axis.activated.connect(self._leave_fence)  # salida de una quebrada: elegir un perfil recto
        self.az.valueChanged.connect(self._az_changed)
        self.x.valueChanged.connect(self._point_changed)
        self.y.valueChanged.connect(self._point_changed)
        self.pos.sliderReleased.connect(self._slide)  # redibujar al soltar, no en cada paso
        self.pos.valueChanged.connect(lambda _: None if self.pos.isSliderDown() else self._slide())
        self.tol.valueChanged.connect(self.draw)
        self.ve.valueChanged.connect(self.draw)
        undo.clicked.connect(self._undo)
        clear.clicked.connect(self._clear_picks)
        vol.clicked.connect(self._new_volume)
        self._history = []

    # -- datos ----------------------------------------------------------------------
    def refresh(self):
        p = self.win.project
        self._fill_sections(self.saved.currentText())
        self.unit.clear()
        self.unit.addItems(p.strat[1:])
        if p.model is not None:  # sección guardada en el proyecto (x/y None = centro del modelo)
            sec = p.cfg["section"]
            _n, o, _u = scene.section_plane(sec, p.model.grid.bounds)
            lo, hi = np.array(p.model.grid.bounds).reshape(3, 2).T
            for w, v in ((self.x, 0), (self.y, 1)):  # el punto queda dentro de la planta del modelo
                w.blockSignals(True)
                w.setRange(lo[v], hi[v])
                w.setValue(o[v])
                w.blockSignals(False)
            for w, v in ((self.az, sec["azimuth"]), (self.tol, sec["width"])):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self._az_changed(draw=False)
        self._lock()
        self.draw()

    def _fence(self):
        """Vértices de la sección activa si es quebrada (cfg["section"]["points"]), si no None."""
        p = self.win.project
        return p.cfg["section"].get("points") if p is not None else None

    def _lock(self):
        """Con una quebrada activa, X/Y/azimut, posición y serie no aplican (el ancho sí)."""
        for w in (self.x, self.y, self.az, self.pos, self.series):
            w.setEnabled(not self._fence())

    def _leave_fence(self, i):
        p = self.win.project
        if p is None or p.model is None or not self._fence():
            return
        p.cfg["section"] = {k: v for k, v in p.cfg["section"].items() if k != "points"}
        self._lock()
        self._preset(i)

    def _plane(self):
        """(normal, origen, dirección) de la sección de los controles; la guarda en cfg["section"]."""
        p = self.win.project
        old = p.cfg["section"]
        if old.get("points"):  # quebrada: x/y/azimut = 1.er tramo (fijos); solo cambia el ancho
            p.cfg["section"] = {**old, "width": self.tol.value()}
            return scene.section_plane(p.cfg["section"], p.model.grid.bounds)
        # X/Y muestran metros enteros: si siguen mostrando el punto guardado, se conserva el exacto (el del PDF)
        x, y = (old[k] if old.get(k) is not None and abs(w.value() - old[k]) <= 0.5 else w.value()
                for k, w in (("x", self.x), ("y", self.y)))
        sec = {"x": x, "y": y, "azimuth": self.az.value(), "width": self.tol.value()}
        p.cfg["section"] = sec
        return scene.section_plane(sec, p.model.grid.bounds)

    def _preset(self, i):
        if self._fence():  # lo resuelve _leave_fence (activated llega después)
            return
        if i < 2:  # E-O y N-S son azimut 90 y 180 (mismo lado de cámara que antes: sur / oeste)
            self.az.blockSignals(True)
            self.az.setValue((90, 180)[i])
            self.az.blockSignals(False)
            self._sync_slider()
        self.draw()

    def _az_changed(self, _v=None, draw=True):
        self.axis.blockSignals(True)
        self.axis.setCurrentIndex({90: 0, 180: 1}.get(round(self.az.value()) % 360, 2))
        self.axis.blockSignals(False)
        self._sync_slider()
        if draw:
            self.draw()

    def _point_changed(self, _v=None):
        self._sync_slider()
        self.draw()

    def _offset_range(self):
        """Centro de la planta y desplazamiento máximo en perpendicular a la línea."""
        b = np.array(self.win.project.model.grid.bounds).reshape(3, 2)
        n = self._plane()[0]
        c = np.array([*b[:2].mean(axis=1), 0.0])
        return n, c, abs(n[0]) * np.ptp(b[0]) / 2 + abs(n[1]) * np.ptp(b[1]) / 2

    def _sync_slider(self):
        p = self.win.project
        if p is None or p.model is None:
            return
        n, c, half = self._offset_range()
        d = (np.array([self.x.value(), self.y.value(), 0.0]) - c) @ n
        self.pos.blockSignals(True)
        self.pos.setValue(int(round(50 * (1 + d / half))))
        self.pos.blockSignals(False)

    def _slide(self):
        """Mueve el punto en perpendicular a la línea: 0 = un borde de la planta, 50 = centro, 100 = el otro."""
        p = self.win.project
        if p is None or p.model is None:
            return
        n, c, half = self._offset_range()
        o = np.array([self.x.value(), self.y.value(), 0.0])
        q = o + ((c - o) @ n + (self.pos.value() / 50 - 1) * half) * n
        for w, v in ((self.x, q[0]), (self.y, q[1])):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.draw()

    def draw(self, keep_camera=False):
        """Corte ortogonal con VTK: caras de cada unidad, contactos finos, topografía, falla,
        sondajes cercanos con puntos de contacto, rótulos y marco del modelo."""
        import pyvista as pv

        p = self.win.project
        if p is None or p.model is None:
            return
        if self._fence():
            if fence_segments(self._fence(), p.model.grid.bounds)[2].sum() > 0:
                return self._draw_fence(keep_camera)
            # el modelo cambió y la quebrada ya no lo corta: se vuelve al perfil recto
            p.cfg["section"] = {k: v for k, v in p.cfg["section"].items() if k != "points"}
            self._lock()
        m, (normal, origin, along) = p.model, self._plane()
        toward = -1.0  # la cámara mira hacia +normal, desde el lado negativo (sur en E-O / oeste en N-S)
        off = np.array(normal) * toward  # desplaza líneas hacia la cámara: siempre sobre las caras
        cam = self.view.camera_position if keep_camera and self.view.renderer.actors else None
        pl = self.view
        pl.clear()
        sc = scene.colors()  # mismos fondo y texto que la escena 3D ("Fondo" alterna)
        pl.set_background(sc["bg"][0], top=sc["bg"][1])
        g = scene.flip(m.grid)
        for u, face in scene.section_faces(p, normal, origin):
            pl.add_mesh(face, color=scene.unit_color(p, u), lighting=False, name=f"f:{u}")
            edge = face.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
            if edge.n_points:
                pl.add_mesh(edge.translate(off * 0.5, inplace=False), color=theme.SCENE_EDGE, line_width=1.0, opacity=0.6)
        for i, fv in enumerate(m.fault_values):  # campos en la grilla antes de cortar
            g.point_data[f"f{i}"] = fv
        for k, (name, field) in enumerate(m.custom.items()):
            g.point_data[f"c{k}"] = field
        sl = g.slice(normal=normal, origin=origin)
        topo = sl.contour([0.0], scalars="topo")
        if topo.n_points:
            pl.add_mesh(topo.translate(off, inplace=False), color=sc["text"], line_width=2.2)
        for i in range(len(m.fault_values)):
            tr = sl.contour([0.0], scalars=f"f{i}")
            if tr.n_points:
                pl.add_mesh(tr.translate(off, inplace=False), color="#e11d48", line_width=2.6)
        for k in range(len(m.custom)):
            tr = sl.contour([0.0], scalars=f"c{k}")
            if tr.n_points:
                pl.add_mesh(tr.translate(off, inplace=False), color=theme.AMBER, line_width=2.0)
        # sondajes a menos de `ancho` del plano, proyectados sobre él
        pts, cols = [], []
        for P3, lith in hole_traces(p, origin, normal, self.tol.value()):
            P3 = P3 + off * 2
            pl.add_mesh(pv.lines_from_points(P3), color=sc["text"], line_width=1.6, opacity=0.9)
            pts += [P3[0], P3[-1]]
            cols += [scene.unit_color(p, lith) if lith in p.units else theme.TEXT3] * 2
        if pts:
            cp = pv.PolyData(np.array(pts))
            cp["rgb"] = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in cols], np.uint8)
            pl.add_mesh(cp, scalars="rgb", rgb=True, point_size=7, render_points_as_spheres=True)
        for unit, q in p.cfg["picks"].items():
            q = np.asarray(q, float).reshape(-1, 3)
            q = q[np.abs((q - origin) @ normal) < self.tol.value()]
            if len(q) and unit in p.units:
                pl.add_mesh(pv.PolyData(q + off * 3), color=scene.unit_color(p, unit), point_size=13,
                            render_points_as_spheres=True)
        # rótulos en el punto más interior de cada unidad
        H, E, P = section_grid(m, origin, along, n=160)
        lab_pts, labs = [], []
        for u in p.units:
            f = m.field_at(m.solids[u], P)
            if (f > 0).sum() > 25:
                k = int(np.argmax(f))
                lab_pts.append(P[k] * [1, 1, -1] + off * 4)
                labs.append(u)
        if labs:
            pl.add_point_labels(np.array(lab_pts), labs, font_size=13, text_color="white", bold=True,
                                shape=None, show_points=False, always_visible=True, font_family="arial",
                                shadow=True)
        top = float(E[m.field_at(m.surfaces["Topografía"], P).reshape(H.shape) > 0].max())
        ends = P[[0, H.shape[1] - 1]] * [1, 1, 0]  # extremos de la línea en planta
        frame = ends[[0, 1, 1, 0, 0]]
        frame[:, 2] = [E.min(), E.min(), top, top, E.min()]
        pl.add_mesh(pv.lines_from_points(frame + off * 2), color="#a21caf", line_width=1.6)
        pl.set_scale(zscale=self.ve.value())
        pl.enable_parallel_projection()
        pl.enable_anti_aliasing("fxaa")
        pl.add_text(f"{self.axis.currentText().split(' (')[0]}  ·  X {self.x.value():,.0f}  Y {self.y.value():,.0f}  ·  "
                    f"azimut {self.az.value():.0f}°  ·  ancho {self.tol.value():.0f} m  ·  V ×{self.ve.value():g}",
                    position="upper_left", font_size=8, color=sc["text"], font="arial")
        if cam:
            pl.camera_position = cam
        else:
            c = ends.mean(axis=0)
            c[2] = (E.min() + top) / 2 * self.ve.value()
            pl.camera.focal_point = c
            pl.camera.position = c + np.array(normal) * toward * 5000
            pl.camera.up = (0, 0, 1)
            pl.reset_camera()
            wpx, hpx = max(self.view.width(), 1), max(self.view.height(), 1)
            half_h = (top - E.min()) * self.ve.value() / 2
            half_w = np.ptp(H) / 2
            pl.camera.parallel_scale = 1.15 * max(half_h, half_w * hpx / wpx)  # la sección llena la vista
        pl.render()
        n = sum(len(v) for v in p.cfg["picks"].values())
        self.hint.setText(f"Rueda = zoom · clic derecho/medio = desplazar · línea superior = topografía · rosa = falla · "
                          f"ámbar = volúmenes · magenta = límite del modelo · {n} puntos trazados. "
                          f"«Trazar contacto» + clic; F5 recalcula.")
        w = self.win
        if w.slice_on.isChecked() and w.slice_dir.currentIndex() == 3:  # el corte 3D sigue a este perfil
            w._apply_slicer()

    def _draw_fence(self, keep_camera=False):
        """Sección quebrada desplegada en un plano «E-O» propio: x = distancia acumulada, y = 0, z = cota.
        Campos evaluados en la malla desplegada (fence_grid); quiebres con línea punteada y letra.
        shortcut: el corte 3D («Sección del Perfil 2D») no la sigue (usa el 1.er tramo); hacerlo si se pide."""
        import pyvista as pv

        p = self.win.project
        m = p.model
        self._plane()  # toma el ancho
        pts, tol, ve = self._fence(), self.tol.value(), self.ve.value()
        segs = fence_segments(pts, m.grid.bounds)
        H, E, P = fence_grid(m, pts, n=200)[:3]
        breaks = segs[3][1:]
        total = float(segs[2].sum())
        off = np.array([0.0, -1.0, 0.0])  # hacia la cámara (mira hacia +y)
        cam = self.view.camera_position if keep_camera and self.view.renderer.actors else None
        pl = self.view
        pl.clear()
        sc = scene.colors()
        pl.set_background(sc["bg"][0], top=sc["bg"][1])
        g = pv.StructuredGrid(H, np.zeros_like(H), E)
        q = fence_xy(segs, g.points[:, 0])  # puntos de la malla desplegada -> motor
        q[:, 2] = -g.points[:, 2]
        g.point_data["topo"] = m.field_at(m.surfaces["Topografía"], q)
        for u in p.units:
            g.point_data[f"s:{u}"] = m.field_at(m.solids[u], q)
        for i, fv in enumerate(m.fault_values):
            g.point_data[f"f{i}"] = m.field_at(fv, q)
        for k, field in enumerate(m.custom.values()):
            g.point_data[f"c{k}"] = m.field_at(field, q)
        g = g.triangulate()  # como el corte de section_faces: diferencias lineales en cada triángulo
        for u, face in scene.unit_faces(p, g):
            pl.add_mesh(face, color=scene.unit_color(p, u), lighting=False, name=f"f:{u}")
            edge = face.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
            if edge.n_points:
                pl.add_mesh(edge.translate(off * 0.5, inplace=False), color=theme.SCENE_EDGE, line_width=1.0, opacity=0.6)
        for name, color, lw in ([("topo", sc["text"], 2.2)] + [(f"f{i}", "#e11d48", 2.6) for i in range(len(m.fault_values))]
                                + [(f"c{k}", theme.AMBER, 2.0) for k in range(len(m.custom))]):
            tr = g.contour([0.0], scalars=name)
            if tr.n_points:
                pl.add_mesh(tr.translate(off, inplace=False), color=color, line_width=lw)
        cp, cols = [], []
        for he, lith in fence_traces(p, segs, tol):
            P3 = np.c_[he[:, 0], np.zeros(len(he)), he[:, 1]] + off * 2
            pl.add_mesh(pv.lines_from_points(P3), color=sc["text"], line_width=1.6, opacity=0.9)
            cp += [P3[0], P3[-1]]
            cols += [scene.unit_color(p, lith) if lith in p.units else theme.TEXT3] * 2
        if cp:
            c = pv.PolyData(np.array(cp))
            c["rgb"] = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in cols], np.uint8)
            pl.add_mesh(c, scalars="rgb", rgb=True, point_size=7, render_points_as_spheres=True)
        for unit, q3 in p.cfg["picks"].items():  # guardados como (x, y, cota): se proyectan como los sondajes
            q3 = np.asarray(q3, float).reshape(-1, 3)
            h, near = fence_project(segs, q3, tol)
            if near.any() and unit in p.units:
                pl.add_mesh(pv.PolyData(np.c_[h[near], np.zeros(near.sum()), q3[near, 2]] + off * 3),
                            color=scene.unit_color(p, unit), point_size=13, render_points_as_spheres=True)
        lab_pts, labs = [], []
        for u in p.units:
            f = m.field_at(m.solids[u], P)
            if (f > 0).sum() > 25:
                k = int(np.argmax(f))
                lab_pts.append([H.ravel()[k], 0.0, E.ravel()[k]] + off * 4)
                labs.append(u)
        top = float(E[m.field_at(m.surfaces["Topografía"], P).reshape(H.shape) > 0].max())
        lo_e = float(E.min())
        frame = np.array([[0, 0, lo_e], [total, 0, lo_e], [total, 0, top], [0, 0, top], [0, 0, lo_e]], float)
        pl.add_mesh(pv.lines_from_points(frame + off * 2), color="#a21caf", line_width=1.6)
        dash = (top - lo_e) / 60  # línea punteada a mano (trazos sueltos), como planned_mesh
        z0 = np.arange(lo_e, top, 2 * dash)
        letters = [chr(ord("B") + i) for i in range(len(breaks))]
        for b in breaks:
            seg = np.c_[np.full(2 * len(z0), b), np.zeros(2 * len(z0)), np.c_[z0, np.minimum(z0 + dash, top)].ravel()]
            lines = np.c_[np.full(len(z0), 2), np.arange(0, 2 * len(z0), 2), np.arange(1, 2 * len(z0), 2)].ravel()
            pl.add_mesh(pv.PolyData(seg + off * 3, lines=lines), color=sc["text"], line_width=1.2)
        ends = [(0.0, "A"), *zip(breaks, letters), (total, "A'")]
        pl.add_point_labels(np.array([[h, 0, top] for h, _ in ends]) + off * 4, [s for _, s in ends], font_size=14,
                            text_color=sc["text"], bold=True, shape=None, show_points=False, always_visible=True,
                            font_family="arial")
        if labs:
            pl.add_point_labels(np.array(lab_pts), labs, font_size=13, text_color="white", bold=True,
                                shape=None, show_points=False, always_visible=True, font_family="arial", shadow=True)
        pl.set_scale(zscale=ve)
        pl.enable_parallel_projection()
        pl.enable_anti_aliasing("fxaa")
        pl.add_text(f"Sección quebrada  ·  {len(pts) - 1} tramos  ·  largo {total:,.0f} m  ·  ancho {tol:.0f} m  ·  "
                    f"V ×{ve:g}  ·  línea punteada = quiebre", position="upper_left", font_size=8, color=sc["text"],
                    font="arial")
        if cam:
            pl.camera_position = cam
        else:
            c = np.array([total / 2, 0.0, (lo_e + top) / 2 * ve])
            pl.camera.focal_point = c
            pl.camera.position = c + off * 5000
            pl.camera.up = (0, 0, 1)
            pl.reset_camera()
            wpx, hpx = max(self.view.width(), 1), max(self.view.height(), 1)
            pl.camera.parallel_scale = 1.15 * max((top - lo_e) * ve / 2, total / 2 * hpx / wpx)
        pl.render()
        n = sum(len(v) for v in p.cfg["picks"].values())
        self.hint.setText(f"Sección quebrada desplegada: distancia a lo largo de la polilínea (A → A'), quiebres B, C… · "
                          f"el corte 3D no la sigue · {n} puntos trazados. Elige un perfil recto en la lista para salir.")

    # -- edición --------------------------------------------------------------------
    def _click(self, xyz):
        """Clic en el perfil (coordenadas de mundo en elevación) -> punto de contacto en el plano."""
        p = self.win.project
        if not self.pick.isChecked() or not self.unit.currentText() or p is None or p.model is None:
            return
        normal, origin, _ = self._plane()
        q = np.array(xyz, float)
        q[2] /= self.ve.value()  # deshace la exageración vertical
        if self._fence():  # quebrada: x de la vista = distancia acumulada -> (x, y) real sobre la polilínea
            q = [*fence_xy(fence_segments(self._fence(), p.model.grid.bounds), q[0])[0, :2], q[2]]
        else:
            q = (q - ((q - origin) @ normal) * normal).tolist()  # al plano del perfil
        unit = self.unit.currentText()
        p.cfg["picks"].setdefault(unit, []).append([round(v, 2) for v in q])
        self._history.append(unit)
        self.win.log(f"Contacto trazado (techo {unit}): {q[0]:,.1f}, {q[1]:,.1f}, {q[2]:,.1f}")
        self.draw(keep_camera=True)

    def _undo(self):
        if self._history:
            u = self._history.pop()
            self.win.project.cfg["picks"][u].pop()
            self.draw(keep_camera=True)

    def _clear_picks(self):
        if QtWidgets.QMessageBox.question(self, "GeoForm", "¿Borrar todos los contactos trazados?") \
                == QtWidgets.QMessageBox.Yes:
            self.win.project.cfg["picks"] = {}
            self._history.clear()
            self.draw()

    def _new_volume(self):
        p = self.win.project
        if p is None or p.model is None:
            return
        d = VolumeDialog(list(p.model.surfaces), self)
        if d.exec():
            vols = [v for v in p.cfg["volumes"] if v["name"] != d.value()["name"]]
            p.cfg["volumes"] = vols + [d.value()]
            self.win.log(f"Volumen {d.value()['name']}: {d.value()['top']} → {d.value()['bottom']}")
            self.win.rebuild()

    # -- secciones guardadas --------------------------------------------------------
    def _fill_sections(self, keep=""):
        names = [s["name"] for s in self.win.project.cfg["sections"]]
        self.saved.blockSignals(True)
        self.saved.clear()
        self.saved.addItems(names)
        self.saved.setCurrentIndex(names.index(keep) if keep in names else -1)
        self.saved.blockSignals(False)

    def _use_section(self, i):
        p = self.win.project
        if p is None or p.model is None or i < 0:
            return
        s = p.cfg["sections"][i]
        p.cfg["section"] = {k: s[k] for k in ("x", "y", "azimuth", "width") + (("points",) if "points" in s else ())}
        unit = self.unit.currentText()  # refresh() rellena la lista de unidades: conservar la de «Trazar contacto»
        self.refresh()
        self.unit.setCurrentText(unit)

    def _store(self, new):
        """Agrega secciones; la de un nombre que ya existe lo reemplaza. Lista nueva: no toca DEFAULTS."""
        p, names = self.win.project, {s["name"] for s in new}
        p.cfg["sections"] = [s for s in p.cfg["sections"] if s["name"] not in names] + new
        self._fill_sections(new[0]["name"] if len(new) == 1 else self.saved.currentText())

    def _save_section(self):
        p = self.win.project
        if p is None or p.model is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Guardar sección", "Nombre (si ya existe, se reemplaza):",
                                                  text=self.saved.currentText() or f"Sección {len(p.cfg['sections']) + 1}")
        if ok and name.strip():
            self._plane()
            self._store([{"name": name.strip(), **p.cfg["section"]}])
            self.win.log(f"Sección guardada: {name.strip()}")

    def _drop_section(self):
        p, name = self.win.project, self.saved.currentText()
        if p is None or self.saved.currentIndex() < 0:
            return
        p.cfg["sections"] = [s for s in p.cfg["sections"] if s["name"] != name]
        self._fill_sections()
        self.win.log(f"Sección quitada: {name}")

    def _series(self):
        p = self.win.project
        if p is None or p.model is None:
            return
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Serie de secciones")
        f = QtWidgets.QFormLayout(d)
        n = QtWidgets.QSpinBox(minimum=2, maximum=99, value=5)
        step = QtWidgets.QDoubleSpinBox(minimum=1, maximum=1e5, value=50, decimals=0, suffix=" m")
        f.addRow(QtWidgets.QLabel("Paralelas a la sección activa, repartidas a ambos lados de ella.\n"
                                  "Se omiten las que caen fuera de la planta del modelo.", objectName="Muted"))
        f.addRow("Número de secciones", n)
        f.addRow("Separación", step)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if not d.exec():
            return
        self._plane()
        new = section_series(p.cfg["section"], n.value(), step.value(), p.model.grid.bounds,
                             [s["name"] for s in p.cfg["sections"]])
        if new:
            self._store(new)
        self.win.log(f"Serie: {len(new)} secciones cada {step.value():g} m"
                     + (f" ({new[0]['name']} a {new[-1]['name']})" if new else "")
                     + (f"; {n.value() - len(new)} fuera del modelo" if len(new) < n.value() else ""))

    def _new_fence(self):
        """Diálogo de sección quebrada: vértices «x, y» en orden (a mano, pegados o desde los collares)."""
        p = self.win.project
        if p is None or p.model is None:
            return
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Sección quebrada")
        f = QtWidgets.QFormLayout(d)
        name = QtWidgets.QLineEdit(f"Quebrada {len(p.cfg['sections']) + 1}")
        holes = QtWidgets.QListWidget(selectionMode=QtWidgets.QAbstractItemView.ExtendedSelection)
        holes.addItems(sorted(p.collars))
        holes.setMaximumHeight(150)
        add = QtWidgets.QPushButton("Agregar sondajes seleccionados ↓")
        text = QtWidgets.QPlainTextEdit()
        text.setPlaceholderText("x, y   (un vértice por línea, en orden; desde la 3.ª columna se ignora)")
        width = QtWidgets.QDoubleSpinBox(minimum=2, maximum=200, value=self.tol.value(), decimals=0, suffix=" m")

        def append(items):
            for it in items:
                x, y = p.collars[it.text()][:2]
                text.appendPlainText(f"{x:.2f}, {y:.2f}, {it.text()}")

        add.clicked.connect(lambda: append(sorted(holes.selectedItems(), key=holes.row)))
        holes.itemDoubleClicked.connect(lambda it: append([it]))
        f.addRow(QtWidgets.QLabel("Doble clic en un sondaje lo agrega al final; el orden de las líneas es el de la "
                                  "polilínea.\nLa sección se dibuja desplegada (distancia acumulada).", objectName="Muted"))
        f.addRow("Nombre", name)
        f.addRow("Collares", holes)
        f.addRow("", add)
        f.addRow("Vértices", text)
        f.addRow("Ancho de proyección", width)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.rejected.connect(d.reject)
        f.addRow(bb)

        def ok():
            pts = parse_vertices(text.toPlainText())
            if len(pts) < 2 or not name.text().strip():
                QtWidgets.QMessageBox.warning(d, "GeoForm", "Escribe un nombre y al menos dos vértices distintos.")
            elif fence_segments(pts, p.model.grid.bounds)[2].sum() <= 0:
                QtWidgets.QMessageBox.warning(d, "GeoForm", "La polilínea no corta la planta del modelo.")
            else:
                d.accept()

        bb.accepted.connect(ok)
        if not d.exec():
            return
        sec = fence_section(name.text().strip(), parse_vertices(text.toPlainText()), width.value())
        self._store([sec])
        self._use_section(self.saved.currentIndex())
        self.win.log(f"Sección quebrada guardada: {sec['name']} ({len(sec['points']) - 1} tramos)")

    def _export_sheet(self):
        p = self.win.project
        if p is None or p.model is None:
            return
        self._plane()
        cur, keys = p.cfg["section"], ("x", "y", "azimuth", "width")
        sel = next((s for s in p.cfg["sections"] if s["name"] == self.saved.currentText()), None)
        # la elegida, si no se movió desde entonces (los controles redondean al metro)
        if sel is None or sel.get("points") != cur.get("points") \
                or not np.allclose([sel[k] for k in keys], [cur[k] for k in keys], rtol=0, atol=0.51):
            sel = {"name": "Sección activa", **cur}
        secs = [sel]
        if p.cfg["sections"]:
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "Lámina PDF",
                                        "¿Qué secciones exportar? Una página por sección.", parent=self)
            one = box.addButton(sel["name"], QtWidgets.QMessageBox.AcceptRole)
            every = box.addButton(f"Todas las guardadas ({len(p.cfg['sections'])})", QtWidgets.QMessageBox.AcceptRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() is every:
                secs = p.cfg["sections"]
            elif box.clickedButton() is not one:
                return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Lámina PDF", "secciones.pdf", "PDF (*.pdf)")
        if not path:
            return
        from .section_sheet import export_sections_pdf

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            export_sections_pdf(p, secs, path)
            err = None
        except OSError as e:  # p. ej. el PDF está abierto en otro programa
            err = e
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if err:
            QtWidgets.QMessageBox.critical(self, "GeoForm", f"No se pudo escribir el PDF: {err}")
            return
        self.win.log(f"Lámina PDF ({len(secs)} {'página' if len(secs) == 1 else 'páginas'}): {path}")


def demo():
    """Sección oblicua: azimut 90 = E-O de siempre, 180 = N-S, 45 corta y tiene caras."""
    from .project import Project, demo_project

    assert Project(None).cfg["section"] == {"x": None, "y": None, "azimuth": 90.0, "width": 25.0}  # .geoform antiguos
    p = demo_project().load()
    p.cfg["cell"] = 15.0
    p.log = lambda *_: None
    p.build(estimate=False)
    b = p.model.grid.bounds
    lo, hi = np.array(b).reshape(3, 2).T
    y = (lo[1] + hi[1]) / 2 + 37.0
    for az, old_n, old_o in ((90, (0, 1, 0), (0, y, 0)), (180, (1, 0, 0), (lo[0] + 81.0, 0, 0))):
        n, o, u = scene.section_plane({"x": old_o[0] or None, "y": old_o[1] or None, "azimuth": az}, b)
        old, new = scene.section_faces(p, old_n, old_o), scene.section_faces(p, n, o)
        assert old and [k for k, _ in old] == [k for k, _ in new], (az, old, new)
        assert all(f.n_points == g.n_points and np.allclose(f.points, g.points) for (_, f), (_, g) in zip(old, new)), az
        H, E, P = section_grid(p.model, o, u)
        ax = 0 if az == 90 else 1  # eje horizontal del perfil antiguo
        assert np.isclose(P[:, ax].min(), lo[ax]) and np.isclose(P[:, ax].max(), hi[ax]), az
        assert np.allclose(P[:, 1 - ax], old_o[1 - ax]), az
        assert hole_traces(p, o, n, 25.0), az
    n, o, u = scene.section_plane({"x": None, "y": None, "azimuth": 45.0}, b)
    faces = scene.section_faces(p, n, o)
    assert faces and sum(f.area for _, f in faces) > 0, faces
    assert all(np.abs((f.points - o) @ n).max() < 1e-6 for _, f in faces)  # las caras están en el plano
    H, E, P = section_grid(p.model, o, u)
    assert np.allclose((P - o)[:, :2] @ n[:2], 0) and np.ptp(H) > 0
    tr = hole_traces(p, o, n, 25.0)
    assert tr and all(np.abs((q - o) @ n).max() < 1e-6 for q, _ in tr)
    # serie: 5 cada 50 m desde azimut 90 (normal = norte) -> paralelas, a 50 m exactos, centradas en la activa
    s0 = {"x": None, "y": None, "azimuth": 90.0, "width": 25.0}
    ser = section_series(s0, 5, 50.0, b)
    assert [s["name"] for s in ser] == ["S-01", "S-02", "S-03", "S-04", "S-05"], ser
    assert all(s["azimuth"] == 90.0 and s["width"] == 25.0 for s in ser)
    assert np.allclose([s["y"] for s in ser], (lo[1] + hi[1]) / 2 + np.array([-100, -50, 0, 50, 100]), atol=1e-9)
    assert all(lo[0] < s["x"] < hi[0] for s in ser)  # el punto queda dentro: section_grid no lo mueve
    # la planta mide 570 m en Y: de 15 cada 50 m solo 11 quedan a menos de 285 m del centro
    assert np.isclose(hi[1] - lo[1], 570.0) and len(section_series(s0, 15, 50.0, b)) == 11
    assert [s["name"] for s in section_series(s0, 2, 50.0, b, taken={"S-01", "S-03"})] == ["S-02", "S-04"]
    ob = section_series({"x": None, "y": None, "azimuth": 30.0, "width": 10.0}, 4, 75.0, b)  # oblicua
    n30 = scene.section_plane(ob[0], b)[0]
    assert len(ob) == 4 and np.allclose(np.diff([[s["x"], s["y"], 0.0] @ n30 for s in ob]), 75.0, atol=1e-9)
    assert all(lo[0] < s["x"] < hi[0] and lo[1] < s["y"] < hi[1] for s in ob)
    # activar una sección guardada oblicua con punto no entero: la vista conserva el punto exacto (el del PDF)
    from types import SimpleNamespace

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = SimpleNamespace(project=p, log=lambda *_: None, slice_on=SimpleNamespace(isChecked=lambda: False))
    view = SectionView(win)
    q = {"name": "Q", "x": lo[0] + 216.56, "y": lo[1] + 300.123, "azimuth": 45.0, "width": 25.0}
    p.cfg["sections"] = [q]
    view.refresh()
    view._use_section(0)
    assert p.cfg["section"] == {k: q[k] for k in ("x", "y", "azimuth", "width")}, p.cfg["section"]
    view._sync_slider()  # pasa por _plane: sigue exacto
    assert (p.cfg["section"]["x"], p.cfg["section"]["y"]) == (q["x"], q["y"])
    view.x.setValue(view.x.value() + 3)  # mover el control sí cambia el punto
    assert p.cfg["section"]["x"] == round(q["x"]) + 3, p.cfg["section"]
    view.view.close()
    app.processEvents()

    # -- secciones quebradas --------------------------------------------------------------------------
    m = p.model
    # (a) 2 vértices alineados con la recta a 45°, más allá de la planta: misma grilla y mismas unidades
    n45, o45, u45 = scene.section_plane({"x": None, "y": None, "azimuth": 45.0}, b)
    Hs, Es, Ps = section_grid(m, o45, u45)
    Hf, Ef, Pf, br = fence_grid(m, [(o45 - 3000 * u45)[:2], (o45 + 3000 * u45)[:2]])
    assert len(br) == 0 and np.array_equal(Ef, Es) and np.allclose(Hf, Hs - Hs[0, 0], rtol=0, atol=1e-6)
    assert np.allclose(Pf, Ps, rtol=0, atol=1e-6) and np.array_equal(m.label_at(Pf), m.label_at(Ps))
    # (b) L: 1.er tramo de 400 m que nace 100 m fuera de la planta (queda en 300) y 2.º de 300 m al norte
    L_pts = [[lo[0] - 100, lo[1] + 100], [lo[0] + 300, lo[1] + 100], [lo[0] + 300, lo[1] + 400]]
    segs = fence_segments(L_pts, b)
    assert np.allclose(segs[2], [300, 300]) and np.allclose(segs[3], [0, 300])
    H, E, P, br = fence_grid(m, L_pts)
    assert np.isclose(H.max(), 600) and H.min() == 0 and np.allclose(br, [300])
    two = H.ravel() > 300 + 1e-9  # los puntos del 2.º tramo están sobre x = lo + 300, a y = lo + 100 + (h - 300)
    assert np.allclose(P[two, 0], lo[0] + 300) and np.allclose(P[two, 1], lo[1] + 100 + H.ravel()[two] - 300)
    h, near = fence_project(segs, [[lo[0] + 300, lo[1] + 250, 0.0]], 1.0)
    assert near[0] and np.isclose(h[0], 450) and np.allclose(fence_xy(segs, h)[0, :2], [lo[0] + 300, lo[1] + 250])
    # (c) sondajes sintéticos: vertical a 10 m del 2.º tramo (h = 300 + 150), otro a 40 m (fuera de ±25 m) y
    # uno en la esquina exterior del quiebre (14,1 m del vértice: h = 300)
    fake = SimpleNamespace(collars={k: (x, y, 0.0, 0.0, -90.0) for k, x, y in (
        ("V", lo[0] + 310, lo[1] + 250), ("Lejos", lo[0] + 340, lo[1] + 250), ("Esq", lo[0] + 310, lo[1] + 90))},
        surveys={k: [(100.0, 0.0, -90.0)] for k in ("V", "Lejos", "Esq")},
        intervals={k: [(0.0, 100.0, "Porfido")] for k in ("V", "Lejos", "Esq")})
    ftr = fence_traces(fake, segs, 25.0)
    assert len(ftr) == 2 and np.allclose(ftr[0][0][:, 0], 450) and np.allclose(ftr[1][0][:, 0], 300), ftr
    assert np.isclose(np.ptp(ftr[0][0][:, 1]), 100)  # vertical: 100 m de cota
    # vértices pegados y sección guardada; (d) guardar/abrir conserva los puntos
    assert parse_vertices("x, y\n1, 2, DDH-1\n1, 2\n3;4,5\n\n7\t8") == [[1, 2], [3, 4.5], [7, 8]]
    fs = fence_section("L", L_pts, 25)
    assert fs["points"] == L_pts and np.isclose(fs["azimuth"], 90) and (fs["x"], fs["y"]) == tuple(L_pts[0])
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        q = Project.open(Project(None, sections=[q, fs]).save(os.path.join(tmp, "f.geoform")))
        assert q.cfg["sections"][1] == fs and "points" not in q.cfg["sections"][0]
    # vista: una quebrada guardada se dibuja desplegada y bloquea X/Y/azimut; un perfil recto la deja
    view = SectionView(win)
    p.cfg["sections"] = [q.cfg["sections"][0], fs]
    view.refresh()
    view._use_section(1)
    assert p.cfg["section"]["points"] == L_pts and not view.az.isEnabled() and not view.x.isEnabled()
    view.tol.setValue(30)  # el ancho sí cambia y conserva la polilínea
    assert p.cfg["section"]["width"] == 30 and p.cfg["section"]["points"] == L_pts
    acts = view.view.renderer.actors
    assert any(k.startswith("f:") for k in acts), list(acts)
    view._leave_fence(0)
    assert "points" not in p.cfg["section"] and view.az.isEnabled() and view.az.value() == 90
    view._use_section(0)
    assert "points" not in p.cfg["section"]
    # una quebrada que ya no corta el modelo (p. ej. el modelo se achicó): draw() vuelve al perfil recto sin fallar
    p.cfg["section"] = {**p.cfg["section"], "points": [[lo[0] - 900, lo[1] - 900], [lo[0] - 500, lo[1] - 900]]}
    view.draw()
    assert "points" not in p.cfg["section"] and view.az.isEnabled()
    view.view.close()
    app.processEvents()
    print(f"section2d: OK  quebrada en L: 600 m, quiebre a 300 m, {len(ftr)} sondajes proyectados")
    print(f"section2d: OK  caras a 45°: {len(faces)} unidades, {len(tr)} tramos de sondaje; serie de {len(ser)}")


if __name__ == "__main__":
    demo()
