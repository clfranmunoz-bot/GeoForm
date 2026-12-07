"""GUI de GeoForm: árbol de proyecto (alto completo) | escena 3D con su franja de herramientas,
y abajo capas | propiedades.

Pestañas centrales: Escena 3D, Perfil 2D, Variograma, Recursos. El cálculo del modelo
corre en un hilo aparte (QThread) con un velo de progreso sobre el área central.
"""
import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor

from . import scene, theme
from .estimation import parse_cutoffs
from .geomodel import check_affects
from .project import Project
from .scene import DEFAULT_ON


STYLES = ["Sólido", "Sólido + aristas", "Malla (alambre)", "Translúcido", "Puntos"]


class Overlay(QtWidgets.QWidget):
    """Velo con progreso sobre el área central mientras corre el cálculo."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("Overlay")
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setAlignment(QtCore.Qt.AlignCenter)
        box = QtWidgets.QFrame(objectName="Card")
        box.setFixedWidth(440)
        b = QtWidgets.QVBoxLayout(box)
        b.setContentsMargins(28, 24, 28, 24)
        b.setSpacing(12)
        b.addWidget(QtWidgets.QLabel("Calculando modelo", objectName="OverlayTitle"))
        self.msg = QtWidgets.QLabel("", objectName="Muted")
        self.msg.setWordWrap(True)
        b.addWidget(self.msg)
        b.addWidget(QtWidgets.QProgressBar(minimum=0, maximum=0, textVisible=False))
        lay.addWidget(box)
        self.hide()

    def show_over(self, text):
        self.msg.setText(text)
        self.setGeometry(self.parent().rect())
        self.raise_()
        self.show()

    def eventFilter(self, obj, ev):  # sigue el tamaño del padre
        if ev.type() == QtCore.QEvent.Resize:
            self.setGeometry(obj.rect())
        return False


def card(label, value, sub="", accent=None):
    f = QtWidgets.QFrame(objectName="Card")
    v = QtWidgets.QVBoxLayout(f)
    v.setContentsMargins(18, 14, 18, 14)
    v.setSpacing(2)
    v.addWidget(QtWidgets.QLabel(label.upper(), objectName="KpiLabel", wordWrap=True))
    val = QtWidgets.QLabel(value, objectName="KpiValue")
    if accent:
        val.setStyleSheet(f"color: {accent};")
    v.addWidget(val)
    v.addWidget(QtWidgets.QLabel(sub, objectName="KpiSub", wordWrap=True))
    return f


def spacer(w):
    x = QtWidgets.QWidget()
    x.setFixedWidth(w)
    return x


class BuildThread(QtCore.QThread):
    done = QtCore.Signal(object)
    message = QtCore.Signal(str)

    def __init__(self, project, estimate_only=False):
        super().__init__()
        self.project = project
        self.estimate_only = estimate_only  # variograma/búsqueda: el modelo geológico no cambia

    def run(self):
        try:
            p = self.project
            p.log = self.message.emit
            if self.estimate_only:
                p.blocks = p.vario = p.comp = p.all_comp = p.pit = p.xval = p.sims = None
                p.estimate()
            else:
                p.load().build()
            self.done.emit(None)
        except Exception as e:  # el error se muestra en la consola, la GUI sigue viva
            self.done.emit(e)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, project=None):
        super().__init__()
        # Tamaño responsive: 90 % de la pantalla disponible, con mínimos
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        w = min(1680, int(screen.width() * 0.9))
        h = min(1000, int(screen.height() * 0.9))
        self.resize(max(w, 1024), max(h, 700))
        self.setWindowIcon(QtGui.QIcon(os.path.join(os.path.dirname(theme.CHECK), "geoform.ico")))
        self.project = project
        self.layer_defs, self.base_kw, self.actors = {}, {}, {}
        self.styles = {}  # key -> (estilo, sombreado) elegido en la barra de capas; sobrevive a render_all
        self.visible = set()
        self.clip = None
        self._thread = None

        # escena central + pestañas
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setIconSize(QtCore.QSize(16, 16))
        self.plotter = QtInteractor(self)
        self.scene_tab = QtWidgets.QWidget()  # franja de herramientas + visor 3D
        sv = QtWidgets.QVBoxLayout(self.scene_tab)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)
        sv.addWidget(self._build_scene_bar())
        sv.addWidget(self.plotter, 1)
        self.tabs.addTab(self.scene_tab, theme.icon("scene"), "Escena 3D")
        from .section2d import SectionView
        self.section = SectionView(self)
        self.tabs.addTab(self.section, theme.icon("section"), "Perfil 2D")
        from .correlation import CorrelationView
        from .stats_view import StatsView
        self.correlation = CorrelationView(self)
        self.tabs.addTab(self.correlation, theme.icon("drill"), "Correlación")
        self.vario_tab = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self.vario_tab).setContentsMargins(20, 16, 20, 16)
        # con desplazamiento: su alto mínimo (~720 px) no debe aplastar la banda de capas
        self.tabs.addTab(QtWidgets.QScrollArea(widget=self.vario_tab, widgetResizable=True,
                                               frameShape=QtWidgets.QFrame.NoFrame), theme.icon("vario"), "Variograma")
        self.stats = StatsView(self)
        # ancho mínimo ~1090 px tras calcular: con desplazamiento la ventana cabe en 1280 px
        self.tabs.addTab(QtWidgets.QScrollArea(widget=self.stats, widgetResizable=True,
                                               frameShape=QtWidgets.QFrame.NoFrame), theme.icon("report"), "Estadística")
        self.report_tab = QtWidgets.QScrollArea(widgetResizable=True, frameShape=QtWidgets.QFrame.NoFrame)
        self.tabs.addTab(self.report_tab, theme.icon("report"), "Recursos")
        self.setCentralWidget(self.tabs)
        self.overlay = Overlay(self.tabs)
        self.tabs.installEventFilter(self.overlay)

        # árbol de proyecto
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setIconSize(QtCore.QSize(16, 16))
        self.tree.itemChanged.connect(self._tree_toggled)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree_filter = QtWidgets.QLineEdit(placeholderText="Filtrar…", clearButtonEnabled=True)
        self.tree_filter.textChanged.connect(self._filter_tree)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        lv.addWidget(self._panel_header("Proyecto", self.tree_filter))
        lv.addWidget(self.tree, 1)
        self._dock("Proyecto", left, QtCore.Qt.LeftDockWidgetArea).setMinimumWidth(260)
        self.setCorner(QtCore.Qt.BottomLeftCorner, QtCore.Qt.LeftDockWidgetArea)  # el árbol baja hasta el fondo

        # banda inferior: capas (o consola) | propiedades de la capa elegida
        self.shape_list = QtWidgets.QListWidget(objectName="Layers")
        self.shape_list.currentItemChanged.connect(
            lambda it, _prev: it is not None and it.data(QtCore.Qt.UserRole) and self._show_props(it.data(QtCore.Qt.UserRole)))
        self.console = QtWidgets.QPlainTextEdit(readOnly=True, objectName="Console")
        stack = QtWidgets.QStackedWidget()
        layers = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(layers)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._layer_row(None, [QtWidgets.QLabel(t, objectName="ColHead") for t in
                                             ("", "Capa", "Color", "Estilo", "Sombreado", "Opacidad")]))
        lay.addWidget(self.shape_list, 1)
        stack.addWidget(layers)
        stack.addWidget(self.console)
        cons_btn = QtWidgets.QToolButton(text="Consola", checkable=True, objectName="HeaderToggle")
        cons_btn.setToolTip("Ver el registro de cálculo en lugar de las capas")
        cons_btn.toggled.connect(lambda c: stack.setCurrentIndex(int(c)))
        bl = QtWidgets.QWidget()
        bv = QtWidgets.QVBoxLayout(bl)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(0)
        bv.addWidget(self._panel_header("Capas", cons_btn))
        bv.addWidget(stack, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(bl)
        split.addWidget(self._build_props())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([900, 320])
        d_layers = self._dock("Capas", split, QtCore.Qt.BottomDockWidgetArea)
        # las capas solo importan en la escena 3D: las demás pestañas usan todo el alto
        self.tabs.currentChanged.connect(lambda i: d_layers.setVisible(i == 0))

        self._build_toolbar()
        self.zlabel = QtWidgets.QLabel("Z ×1.0")
        self.cam_label = QtWidgets.QLabel("")
        self.status_dot = QtWidgets.QLabel("Listo")
        self.statusBar().addWidget(self.status_dot)
        self.statusBar().addPermanentWidget(self.cam_label)
        self.statusBar().addPermanentWidget(self.zlabel)
        self.plotter.iren.add_observer("EndInteractionEvent", lambda *_: self._update_cam_label())
        if project is not None:
            self.rebuild()

    # -- construcción de la UI ------------------------------------------------------
    def _dock(self, title, widget, area):
        d = QtWidgets.QDockWidget(title, self)
        d.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
        d.setTitleBarWidget(QtWidgets.QWidget())  # cada panel trae su propio encabezado
        d.setWidget(widget)
        d.setObjectName(title)
        self.addDockWidget(area, d)
        return d

    @staticmethod
    def _panel_header(title, *widgets):
        """Franja oscura plana con el título del panel y controles a la derecha."""
        f = QtWidgets.QFrame(objectName="PanelHeader")
        f.setFixedHeight(34)  # mismo alto con o sin controles: las franjas vecinas quedan alineadas
        h = QtWidgets.QHBoxLayout(f)
        h.setContentsMargins(12, 4, 6, 4)
        h.setSpacing(8)
        h.addWidget(QtWidgets.QLabel(title.upper(), objectName="PanelTitle"))
        h.addStretch()
        for w in widgets:
            h.addWidget(w)
        return f

    LAYER_COLS = (18, 190, 44, 140, 90, 130)  # visible, capa, color, estilo, sombreado, opacidad

    def _layer_row(self, row, cells):
        """Fila de la lista de capas con columnas de ancho fijo (encabezado o capa)."""
        row = row or QtWidgets.QFrame(objectName="LayerHead")
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(10, 1, 10, 1)
        h.setSpacing(10)
        for w, cw in zip(cells, self.LAYER_COLS):
            w.setFixedWidth(cw)
            h.addWidget(w)
        h.addStretch()
        return row

    def _build_toolbar(self):
        tb = QtWidgets.QToolBar("Header", objectName="Header")
        tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(18, 18))
        self.addToolBar(QtCore.Qt.TopToolBarArea, tb)
        logo = QtWidgets.QLabel()
        logo.setPixmap(theme.icon("logo", theme.HEADER_TEXT, 24).pixmap(24, 24))
        tb.addWidget(spacer(8))
        tb.addWidget(logo)
        tb.addWidget(QtWidgets.QLabel(" GeoForm", objectName="Brand"))
        tb.addWidget(spacer(12))
        self.chip = QtWidgets.QLabel("", objectName="ProjectChip")
        tb.addWidget(self.chip)
        tb.addWidget(spacer(16))

        def btn(text, ic, fn, tip, primary=False):
            b = QtWidgets.QToolButton()
            b.setIcon(theme.icon(ic, theme.ON_ACCENT if primary else theme.HEADER_TEXT2))
            b.setText(text)
            b.setToolTip(tip)
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            if primary:
                b.setObjectName("Primary")
            b.clicked.connect(fn)
            tb.addWidget(b)

        btn("Nuevo", "new", self.new_project, "Nuevo proyecto desde CSV")
        btn("Abrir", "open", self.open_project, "Abrir proyecto .geoform (Ctrl+O)")
        btn("Guardar", "save", self.save_project, "Guardar proyecto (Ctrl+S)")
        tb.addSeparator()
        btn("Parámetros", "params", self.edit_parameters, "Estratigrafía, fallas, dominio y grillas")
        btn("Validación", "drill", self.show_validation, "Validación de sondajes: solapes, huecos, sondajes sin "
            "collar o sin survey, collars duplicados, profundidades > max_depth")
        btn("Planificar", "target", self.plan_holes, "Sondajes planificados: unidades y ley pronosticadas antes de perforar")
        btn("Exportar", "export", self.export, "DXF / OBJ / block model CSV / reporte")
        QtGui.QShortcut(QtGui.QKeySequence.Open, self, self.open_project)
        QtGui.QShortcut(QtGui.QKeySequence.Save, self, self.save_project)
        QtGui.QShortcut(QtGui.QKeySequence("F5"), self, self.rebuild)

        stretch = QtWidgets.QWidget()
        stretch.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        tb.addWidget(stretch)
        btn("Recalcular", "run", self.rebuild, "Recalcular modelo y estimación (F5)", primary=True)
        tb.addWidget(spacer(8))

    def _build_scene_bar(self):
        """Franja de una fila sobre el visor 3D: vistas, Z ×, fondo, captura y corte."""
        bar = QtWidgets.QFrame(objectName="SceneBar")
        h = QtWidgets.QHBoxLayout(bar)
        h.setContentsMargins(8, 3, 8, 3)
        h.setSpacing(4)

        def tool(text, ic, fn, tip):
            b = QtWidgets.QToolButton(text=text, toolTip=tip)
            b.setIcon(theme.icon(ic))
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            b.clicked.connect(fn)
            return b

        def sep():
            s = QtWidgets.QFrame(objectName="VSep")
            s.setFixedSize(1, 20)
            return s

        seg = QtWidgets.QFrame(objectName="SegGroup")
        sh = QtWidgets.QHBoxLayout(seg)
        sh.setContentsMargins(1, 1, 1, 1)
        sh.setSpacing(0)
        for text, ic, view in [("Planta", "plan", (180, 89.9)), ("Norte", "north", (0, 0.1)),
                               ("Este", "east", (90, 0.1)), ("3D", "iso", (225, 30))]:
            b = tool(text, ic, lambda _=False, v=view: self.set_view(v), f"Vista {text}")
            b.setObjectName("Seg")
            sh.addWidget(b)
        b.setStyleSheet("border-right: none;")  # el marco del grupo ya cierra el último
        h.addWidget(seg)
        h.addSpacing(6)
        h.addWidget(QtWidgets.QLabel("Z ×", objectName="Muted"))
        self.zscale = QtWidgets.QDoubleSpinBox(minimum=0.5, maximum=5.0, singleStep=0.5, value=1.0, decimals=1)
        self.zscale.setFixedWidth(48)
        self.zscale.setToolTip("Exageración vertical")
        self.zscale.valueChanged.connect(self._set_zscale)
        h.addWidget(self.zscale)
        h.addWidget(tool("Fondo", "contrast", self._toggle_bg, "Alternar escena clara / oscura"))
        h.addWidget(tool("Captura", "camera", self.screenshot, "Guardar la vista 3D como PNG"))
        h.addWidget(sep())
        h.addSpacing(4)
        self.slice_on = QtWidgets.QCheckBox("Corte")
        self.slice_on.setToolTip("Cortar la escena con un plano")
        self.slice_on.toggled.connect(self._apply_slicer)
        h.addWidget(self.slice_on)
        self.slice_dir = QtWidgets.QComboBox()  # el orden de los ítems lo usan _apply_slicer y section2d
        self.slice_dir.addItems(["Norte-Sur (Y)", "Este-Oeste (X)", "Horizontal (Z)", "Perfil 2D (azimut)"])
        self.slice_dir.setToolTip("Orientación del corte. La sección del Perfil 2D admite cualquier azimut; "
                                  "se define en esa pestaña")
        self.slice_dir.currentIndexChanged.connect(self._apply_slicer)
        h.addWidget(self.slice_dir)
        self.slice_pos = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=0, maximum=100, value=50)
        self.slice_pos.setToolTip("Posición del corte")
        self.slice_pos.setMinimumWidth(70)
        self.slice_pos.setMaximumWidth(200)
        self.slice_pos.sliderReleased.connect(self._apply_slicer)
        h.addWidget(self.slice_pos, 1)
        self.slice_flip = QtWidgets.QCheckBox("Invertir")
        self.slice_flip.setToolTip("Invertir el lado que se quita")
        self.slice_flip.toggled.connect(self._apply_slicer)
        h.addWidget(self.slice_flip)
        h.addStretch()
        return bar

    def _build_props(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._panel_header("Propiedades"))
        body = QtWidgets.QWidget(objectName="PropsBody")
        b = QtWidgets.QVBoxLayout(body)
        b.setContentsMargins(14, 10, 14, 10)
        b.setSpacing(6)
        self.prop_title = QtWidgets.QLabel("Ninguna capa", objectName="PropTitle")
        b.addWidget(self.prop_title)
        self.prop_info = QtWidgets.QLabel("Elige una capa en la lista o en el proyecto para ver sus propiedades.",
                                          objectName="Muted")
        self.prop_info.setWordWrap(True)
        b.addWidget(self.prop_info)
        b.addStretch()
        v.addWidget(QtWidgets.QScrollArea(widget=body, widgetResizable=True, frameShape=QtWidgets.QFrame.NoFrame), 1)
        return w

    def _filter_tree(self, text):
        """Oculta las filas del árbol que no contienen el texto (un grupo queda si coincide algún hijo)."""
        t = text.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            g = self.tree.topLevelItem(i)
            g_hit = t in g.text(0).lower()
            any_child = False
            for j in range(g.childCount()):
                c = g.child(j)
                hit = g_hit or t in c.text(0).lower()
                c.setHidden(not hit)
                any_child |= hit
            g.setHidden(not (g_hit or any_child))

    # -- proyecto -------------------------------------------------------------------
    def log(self, msg):
        self.console.appendPlainText(str(msg))

    def _status(self, color, text):
        self.status_dot.setText(f"<span style='color:{color}'>●</span>&nbsp; {text}")

    def rebuild(self, estimate_only=False):
        if self.project is None or (self._thread is not None and self._thread.isRunning()):
            return
        self.setWindowTitle(f"GeoForm — {self.project.cfg['name']}")
        self.chip.setText(self.project.cfg["name"])
        self._status(theme.AMBER, "Calculando…")
        self.overlay.show_over("Estimando leyes por kriging con el variograma y la búsqueda elegidos." if estimate_only
                               else "Interpolando contactos, fallas e intrusivos y estimando leyes por kriging.")
        self._thread = BuildThread(self.project, estimate_only)
        self._thread.message.connect(self.log)
        self._thread.message.connect(self.overlay.msg.setText)
        self._thread.done.connect(self._built)
        self._thread.start()

    def _built(self, err):
        self.overlay.hide()
        self._status(theme.ACCENT if err is None else theme.RED, "Modelo actualizado" if err is None else "Error")
        if err is not None:
            self.log(f"ERROR: {err}")
            QtWidgets.QMessageBox.critical(self, "GeoForm", str(err))
            return
        p = self.project
        self.setWindowTitle(f"GeoForm — {p.cfg['name']}  [{p.path or 'sin guardar'}]")
        self.log(p.report())
        self.layer_defs = {k: (g, lab, b) for k, g, lab, b in scene.layers(p)}
        self.resizeDocks([self.findChild(QtWidgets.QDockWidget, "Capas")], [240], QtCore.Qt.Vertical)
        self.base_kw.clear()
        self.visible = {k for k in self.layer_defs if k.startswith(DEFAULT_ON)}
        self._fill_tree()
        self.render_all()
        scene.set_view(self.plotter, p)
        self.section.refresh()
        self.correlation.refresh()
        self.stats.refresh()
        self._fill_variogram()
        self._fill_report()

    def _fill_tree(self):
        p = self.project
        self.tree.blockSignals(True)
        self.tree.clear()
        groups = {}

        def group(name):
            if name not in groups:
                groups[name] = QtWidgets.QTreeWidgetItem([name])
                groups[name].setIcon(0, theme.icon(theme.GROUP_ICON.get(name, "folder"), theme.ACCENT))
                fnt = groups[name].font(0)
                fnt.setWeight(QtGui.QFont.DemiBold)
                groups[name].setFont(0, fnt)
                self.tree.addTopLevelItem(groups[name])
            return groups[name]

        data = group("Sondajes")
        for k, n in [("collars", len(p.collars)), ("surveys", len(p.surveys)),
                     ("intervals", sum(len(v) for v in p.intervals.values())),
                     ("assays", sum(len(v) for v in (p.assays or {}).values()))]:
            data.addChild(QtWidgets.QTreeWidgetItem([f"{k}  ({n})"]))
        for key, (g, label, _b) in self.layer_defs.items():
            it = QtWidgets.QTreeWidgetItem([label])
            it.setData(0, QtCore.Qt.UserRole, key)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(0, QtCore.Qt.Checked if key in self.visible else QtCore.Qt.Unchecked)
            if key.startswith("solid:"):
                it.setIcon(0, self._swatch(scene.unit_color(p, key[6:])))
            elif key.startswith(("surface:", "points:")):
                it.setIcon(0, self._swatch(scene.unit_color(p, key.split(" ", 1)[1])))
            group(g).addChild(it)
        if p.vario is not None:
            group("Estimación").addChild(QtWidgets.QTreeWidgetItem([f"Variograma: {p.vario}"]))
        rep = group("Reportes")
        for u, v, t in p.volume_report():
            rep.addChild(QtWidgets.QTreeWidgetItem([f"{u}: {v / 1e6:,.2f} Mm³ · {t / 1e6:,.1f} Mt"]))
        self.tree.expandAll()
        self._filter_tree(self.tree_filter.text())
        self.tree.blockSignals(False)

    @staticmethod
    def _swatch(color):
        pm = QtGui.QPixmap(28, 28)
        pm.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor(color))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(4, 4, 20, 20, 6, 6)
        p.end()
        pm.setDevicePixelRatio(2.0)
        return QtGui.QIcon(pm)

    # -- escena ---------------------------------------------------------------------
    def _kw(self, key):
        if key not in self.base_kw:
            self.base_kw[key] = self.layer_defs[key][2]()
        return dict(self.base_kw[key])

    def render_all(self):
        cam = self.plotter.camera_position if self.actors else None
        self.plotter.clear()
        self.actors.clear()
        for key in self.layer_defs:
            if key in self.visible:
                self._add(key)
        if self.clip:
            for u, face in scene.section_faces(self.project, *self.clip):
                if f"solid:{u}" in self.visible:
                    self.plotter.add_mesh(face, color=scene.unit_color(self.project, u), ambient=0.25, name=f"cut:{u}")
        self.plotter.set_scale(zscale=self.zscale.value())
        scene.decorate(self.plotter, self.project, self.zscale.value())
        self.plotter.add_camera_orientation_widget()
        if cam:
            self.plotter.camera_position = cam
        self._fill_shape_list()
        self.plotter.render()

    def _add(self, key):
        kw = self._kw(key)
        if self.clip and not key.startswith("topo"):
            kw = scene.section(kw, *self.clip)
        mesh = kw.pop("mesh")
        if mesh.n_points:
            self.actors[key] = self.plotter.add_mesh(mesh, name=key, **kw)
            if key in self.styles:
                self._apply_style(key, *self.styles[key])

    def _tree_toggled(self, item, _col):
        key = item.data(0, QtCore.Qt.UserRole)
        if not key:
            return
        if item.checkState(0) == QtCore.Qt.Checked:
            self.visible.add(key)
        else:
            self.visible.discard(key)
        self.render_all()
        self._show_props(key)

    def _fill_shape_list(self):
        self.shape_list.clear()
        for key, actor in self.actors.items():
            eye = QtWidgets.QCheckBox()
            eye.setChecked(bool(actor.GetVisibility()))
            eye.toggled.connect(lambda c, a=actor: (a.SetVisibility(c), self.plotter.render()))
            lbl = QtWidgets.QLabel(self.layer_defs[key][1], toolTip=self.layer_defs[key][1])
            cells = [eye, lbl]
            c = actor.GetProperty().GetColor()
            btn = QtWidgets.QPushButton(objectName="Swatch")
            btn.setFixedHeight(16)
            cmap = self.base_kw.get(key, {}).get("cmap")
            if "scalars" in self.base_kw.get(key, {}):
                stops = ["#30123b", "#4686fb", "#1ae4b6", "#a2fc3c", "#fabb39", "#e4460a", "#7a0403"] \
                    if cmap == "turbo" else [scene.unit_color(self.project, u) for u in self.project.units]
                grad = ", ".join(f"stop:{i / (len(stops) - 1):.2f} {c_}" for i, c_ in enumerate(stops))
                btn.setStyleSheet(f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, {grad});")
                btn.setToolTip(cmap if isinstance(cmap, str) else "categórico")
            else:
                btn.setStyleSheet(f"background: rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)});")
                btn.clicked.connect(lambda _=False, k=key, b=btn: self._pick_color(k, b))
            cells.append(btn)
            if actor.GetMapper().GetInput().GetNumberOfPolys():  # mallas (no puntos/líneas)
                st, sh = self.styles.get(key, ("Sólido", "Suave"))
                style = QtWidgets.QComboBox()
                style.addItems(STYLES)
                style.setCurrentText(st)
                shade = QtWidgets.QComboBox()
                shade.addItems(["Suave", "Plano"])
                shade.setCurrentText(sh)
                for w in (style, shade):
                    w.setFixedHeight(22)
                    w.currentTextChanged.connect(lambda _=None, k=key, a=style, b=shade: self._apply_style(k, a.currentText(), b.currentText()))
                    cells.append(w)
            else:  # puntos/líneas: celdas vacías para que la opacidad quede en su columna
                cells += [QtWidgets.QWidget(), QtWidgets.QWidget()]
            s = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=0, maximum=100)
            s.setValue(int(actor.GetProperty().GetOpacity() * 100))
            s.valueChanged.connect(lambda v, a=actor: (a.GetProperty().SetOpacity(v / 100), self.plotter.render()))
            cells.append(s)
            row = self._layer_row(QtWidgets.QWidget(), cells)
            it = QtWidgets.QListWidgetItem()
            it.setData(QtCore.Qt.UserRole, key)
            it.setSizeHint(QtCore.QSize(row.sizeHint().width(), 28))  # mismo alto con o sin desplegables
            self.shape_list.addItem(it)
            self.shape_list.setItemWidget(it, row)

    def _apply_style(self, key, style, shade):
        """Renderizado por capa (como Leapfrog): sólido, malla de alambre, sólido con aristas,
        puntos o transparente; sombreado suave o plano."""
        self.styles[key] = (style, shade)
        prop = self.actors[key].GetProperty()
        {"Malla (alambre)": prop.SetRepresentationToWireframe,
         "Puntos": prop.SetRepresentationToPoints}.get(style, prop.SetRepresentationToSurface)()
        prop.SetEdgeVisibility(style == "Sólido + aristas")
        prop.SetEdgeColor(0.05, 0.07, 0.09)
        prop.SetLineWidth(1.0)
        prop.SetPointSize(3.0)
        if style == "Translúcido":
            prop.SetOpacity(0.35)
        prop.SetInterpolationToFlat() if shade == "Plano" else prop.SetInterpolationToPhong()
        self.plotter.render()

    def _pick_color(self, key, btn):
        actor = self.actors[key]
        c = actor.GetProperty().GetColor()
        col = QtWidgets.QColorDialog.getColor(QtGui.QColor(*[int(v * 255) for v in c]), self)
        if not col.isValid():
            return
        actor.GetProperty().SetColor(col.redF(), col.greenF(), col.blueF())
        self.base_kw[key]["color"] = col.name()
        if key.startswith("solid:"):
            self.project.cfg["colors"][key[6:]] = col.name()
        btn.setStyleSheet(f"background: {col.name()};")
        self._fill_tree()
        self.plotter.render()

    def _show_props(self, key):
        p = self.project
        self.prop_title.setText(self.layer_defs[key][1])
        info = ""

        def rows(pairs):
            return "<table cellspacing='0' cellpadding='3'>" + "".join(
                f"<tr><td style='color:{theme.TEXT2}'>{k}</td><td style='padding-left:14px'>{v}</td></tr>"
                for k, v in pairs) + "</table>"

        if key.startswith("solid:"):
            u = key[6:]
            v = p.model.volumes()[u]
            info = rows([("Volumen", f"{v / 1e6:,.2f} Mm³"), ("Densidad", f"{p.density(u)} t/m³"),
                         ("Tonelaje", f"{v * p.density(u) / 1e6:,.1f} Mt")])
        elif key == "blocks":
            g = p.blocks.cell_data["grade"]
            g = g[np.isfinite(g)]
            info = rows([("Bloques", f"{len(g):,}"), ("Tamaño", " × ".join(f"{b:g}" for b in p.cfg["block"]) + " m"),
                         ("Ley media", f"{g.mean():.3f} {p.cfg['unit']}"), ("Ley máx.", f"{g.max():.3f} {p.cfg['unit']}"),
                         ("Nugget", f"{p.vario.nugget:.4f}"), ("Alcance H/V", f"{p.vario.range_h:.0f} / {p.vario.range_v:.0f} m")])
        elif key.startswith("fault:"):
            from .geomodel import fault_throw
            f = p.cfg["faults"][int(key[6:])]
            info = rows([("Manteo", f"{f['dip']:.0f}°"), ("Dir. manteo", f"{f['dip_direction']:.0f}°"),
                         ("Punto", ", ".join(f"{c:.0f}" for c in f["point"]))]
                        + [(f"Salto {k}", "no lo desplaza" if v is None else f"{v[0]:.1f} m (RIQ {v[1]:.1f} m, {v[2]} col.)")
                           for k, v in fault_throw(p.model, int(key[6:])).items()])
        elif key.startswith("gshell:"):  # envolvente de indicador: volumen, tonelaje y ley dentro
            s = next((v for c, v in getattr(p, "grade_shell_stats", {}).items() if f"{c:g}" == key[7:]), None)
            if s:
                info = rows([("Volumen", f"{s['volumen'] / 1e6:,.2f} Mm³"), ("Tonelaje", f"{s['t'] / 1e6:,.1f} Mt"),
                             ("Ley media", f"{s['ley']:.3f} {p.cfg['unit']} ({s['frac_ley']:.0%} del volumen con ley)"),
                             ("Metal", f"{s['metal']:,.0f} t")])
        self.prop_info.setText(info)

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        key = item.data(0, QtCore.Qt.UserRole) if item else None
        if not key:
            return
        menu = QtWidgets.QMenu(self)
        menu.addAction("Ver solo esto", lambda: self._solo(key))
        menu.addAction("Propiedades", lambda: self._show_props(key))
        if key.startswith(("solid:", "fault:", "topo", "surface:", "volume:", "gshell:")):
            menu.addAction("Exportar malla...", lambda: self._export_mesh(key))
        if key.startswith("volume:"):
            menu.addAction("Eliminar volumen", lambda: self._delete_volume(key[7:]))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _delete_volume(self, name):
        if QtWidgets.QMessageBox.question(self, "GeoForm", f"¿Eliminar el volumen «{name}»?") != QtWidgets.QMessageBox.Yes:
            return
        self.project.cfg["volumes"] = [v for v in self.project.cfg["volumes"] if v["name"] != name]
        self.rebuild()

    def _solo(self, key):
        self.visible = {key}
        self._fill_tree()
        self.render_all()

    def set_view(self, v):
        if self.project is None or not self.layer_defs:
            return
        scene.set_view(self.plotter, self.project, *v)
        self.plotter.render()
        self._update_cam_label()

    def _toggle_bg(self):
        scene.LIGHT = not scene.LIGHT
        self.base_kw.clear()  # las leyendas guardan el color de texto
        if self.layer_defs:
            self.render_all()

    def _set_zscale(self, z):
        self.zlabel.setText(f"Z ×{z:.1f}")
        if self.layer_defs:
            self.render_all()  # rehace la grilla de ejes con las cotas reales

    def _update_cam_label(self):
        d = np.array(self.plotter.camera.direction)
        plunge = np.degrees(np.arcsin(-d[2]))
        az = np.degrees(np.arctan2(d[0], d[1])) % 360
        self.cam_label.setText(f"Inclinación {plunge:+.0f}°   Azimut {az:.0f}°")

    def _apply_slicer(self):
        if not self.layer_defs:
            return
        if not self.slice_on.isChecked():
            self.clip = None
        else:
            if self.slice_dir.currentIndex() == 3:  # plano vertical en cualquier dirección (la posición no cuenta)
                n, o, _ = scene.section_plane(self.project.cfg["section"], self.project.model.grid.bounds)
                n = n * (np.sign((np.array(self.plotter.camera.position) - o) @ n) or 1.0)
            else:
                b = np.array(self.plotter.bounds).reshape(3, 2)
                ax = [1, 0, 2][self.slice_dir.currentIndex()]
                o = np.zeros(3)
                o[ax] = b[ax, 0] + (b[ax, 1] - b[ax, 0]) * self.slice_pos.value() / 100
                n = np.zeros(3)  # se quita el lado de la cámara -> la cara de corte mira al usuario
                n[ax] = np.sign(self.plotter.camera.position[ax] - o[ax]) or 1.0
            if self.slice_flip.isChecked():
                n = -n
            self.clip = (tuple(n), tuple(o))
        self.render_all()

    # -- pestañas de análisis -------------------------------------------------------
    @staticmethod
    def _figure(w, h):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        theme.apply_mpl()
        fig = Figure(figsize=(w, h), layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        canvas.setStyleSheet(f"background: {theme.BG0};")
        return fig, canvas

    @staticmethod
    def _clear(lay):
        while lay.count():
            it = lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
            elif it.layout():
                MainWindow._clear(it.layout())

    MODELS = {"spherical": "Esférico", "exponential": "Exponencial", "gaussian": "Gaussiano",
              "hole_effect": "Efecto hoyo"}

    def _fill_variogram(self):
        from .estimation import experimental_variogram

        v, p = self.project.vario, self.project
        lay = self.vario_tab.layout()
        self._clear(lay)
        if v is None:
            lay.addWidget(QtWidgets.QLabel("Sin leyes o sin dominio de estimación definido.", objectName="Muted"))
            return
        vc, sc = p.cfg["variogram"], p.cfg["search"]
        r3 = v.range_major * v.aniso_ratios  # alcances (mayor, semi-mayor, menor) en m
        kpis = QtWidgets.QHBoxLayout()
        kpis.setSpacing(12)
        for lab, val, sub in [("Modelo", self.MODELS[v.model_type], f"{p.cfg['element']} en {p.cfg['domain']} · "
                               f"{'manual' if vc['mode'] == 'manual' else 'ajuste automático'}"),
                              ("Nugget", f"{v.nugget:.3f}", f"{v.nugget / v.sill:.0%} del sill"),
                              ("Sill", f"{v.sill:.3f}", f"varianza {v.var:.3f}"),
                              ("Alcances", " / ".join(f"{r:.0f}" for r in r3) + " m", "mayor / semi-mayor / menor"),
                              ("Orientación", f"{vc['bearing']:.0f}° / {vc['plunge']:.0f}° / {vc['dip']:.0f}°",
                               "azimut / inmersión / giro")]:
            kpis.addWidget(card(lab, val, sub))
        lay.addLayout(kpis)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self._vario_editor(v, vc, sc))

        fig, canvas = self._figure(10, 5.5)
        ax = fig.add_subplot(111)
        xyz, vals = p.comp
        hmax = 0.0
        for k, (lab, col) in enumerate([("Mayor", theme.SERIES[0]), ("Semi-mayor", theme.SERIES[1]),
                                        ("Menor", theme.SERIES[2])]):
            lag = v.lag * min(1.0, max(v.aniso_ratios[k], 0.5))  # eje corto: lags más finos
            h, g, n = experimental_variogram(xyz, vals, lag, n_lags=12 if k < 2 else 16, direction=v.rotation_matrix[k])
            if len(h):
                ax.scatter(h, g, s=12 + 70 * n / n.max(), color=col, alpha=0.8, edgecolors="none", zorder=3,
                           label=f"{lab} · experimental")
                hmax = max(hmax, h.max())
            hh = np.linspace(0, max(hmax, r3[0]) * 1.1, 300)
            ax.plot(hh, v.sill - v.cov(hh / v.aniso_ratios[k]), color=col, zorder=2,  # suma de estructuras (γ(0) = 0)
                    label=f"{lab} · modelo ({r3[k]:.0f} m)")
            ax.axvline(r3[k], color=col, lw=1, ls=(0, (2, 4)), alpha=0.6)
        h, g, n = v.omni  # en el espacio del variograma: distancias equivalentes sobre el eje mayor
        ax.scatter(h, g, s=12 + 70 * n / n.max(), color=theme.TEXT3, alpha=0.85, edgecolors="none", marker="D",
                   zorder=3, label="Omnidireccional (espacio isótropo)")
        ax.axhline(v.var, color=theme.TEXT2, lw=1, ls=(0, (1, 3)), label="Varianza")
        ax.set_xlabel("Distancia h (m)")
        ax.set_ylabel("γ(h)")
        ax.set_title(f"Experimental y modelo {self.MODELS[v.model_type].lower()} por eje")
        ax.set_xlim(0, max(hmax, r3[0]) * 1.1)
        ax.set_ylim(bottom=0)
        ax.legend(loc="lower right", ncols=2, fontsize=8)
        row.addWidget(canvas, 1)
        lay.addLayout(row, 1)

    def _vario_editor(self, v, vc, sc):
        """Panel de edición del variograma y la búsqueda; «Aplicar» guarda en cfg y re-estima."""
        w = QtWidgets.QWidget()
        w.setFixedWidth(300)
        f = QtWidgets.QFormLayout(w)
        f.setContentsMargins(0, 0, 0, 0)
        f.setVerticalSpacing(6)

        def spin(val, lo, hi, dec=2, step=1.0, suffix=""):
            s = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, decimals=dec, singleStep=step, suffix=suffix)
            s.setValue(val)
            return s

        f.addRow(QtWidgets.QLabel("VARIOGRAMA", objectName="SectionTitle"))
        mode = QtWidgets.QComboBox()
        mode.addItem("Ajuste automático", "auto")
        mode.addItem("Manual", "manual")
        mode.setCurrentIndex(mode.findData(vc["mode"]))
        model = QtWidgets.QComboBox()
        for k, lab in self.MODELS.items():
            model.addItem(lab, k)
        model.setCurrentIndex(model.findData(vc["model"]))
        nug = spin(v.nugget, 0, 1e6, 4, 0.01)
        sill = spin(v.sill, 1e-6, 1e6, 4, 0.01)
        rng = spin(v.structures[0][2], 1, 1e5, 0, 5, " m")  # alcance de la 1.ª estructura
        # variograma anidado: 2.ª estructura con la misma orientación y razones (meseta parcial y alcance propios)
        nst = QtWidgets.QSpinBox(minimum=1, maximum=2, value=int(vc.get("structures", 1)), objectName="VarioStructures")
        st2 = v.structures[1] if len(v.structures) > 1 else (0.0, (v.sill - v.nugget) / 2, 2 * v.structures[0][2])
        sill2 = spin(st2[1], 0, 1e6, 4, 0.01)
        rng2 = spin(st2[2], 1, 1e5, 0, 5, " m")
        nst.setToolTip("1 = una estructura; 2 = anidado (suma de dos estructuras con la misma orientación y razones)")
        sill2.setToolTip("Meseta parcial de la 2.ª estructura; la 1.ª toma meseta − nugget − esta")
        semi = spin(vc["ratios"][0], 0.01, 1, 2, 0.05)
        minor = spin(vc["ratios"][1], 0.01, 1, 2, 0.05)
        bearing = spin(vc["bearing"], 0, 360, 1, 5, "°")
        plunge = spin(vc["plunge"], -90, 90, 1, 5, "°")
        dip = spin(vc["dip"], -90, 90, 1, 5, "°")
        manual_only = (nug, sill, rng)
        for s in manual_only:
            s.setToolTip("En modo automático muestra el valor ajustado; elige «Manual» para fijarlo")

        def enable(_=None):
            for s in manual_only:
                s.setEnabled(mode.currentData() == "manual")
            for s in (sill2, rng2):
                s.setEnabled(mode.currentData() == "manual" and nst.value() == 2)

        mode.currentIndexChanged.connect(enable)
        nst.valueChanged.connect(enable)
        enable()
        semi.setToolTip("Alcance semi-mayor / mayor (1 = isótropo)")
        minor.setToolTip("Alcance menor / mayor (1 = isótropo)")
        bearing.setToolTip("Azimut del eje mayor desde el norte")
        plunge.setToolTip("Inmersión del eje mayor (positiva hacia abajo)")
        dip.setToolTip("Giro del eje semi-mayor alrededor del mayor")
        for lab, wid in [("Modo", mode), ("Modelo", model), ("Estructuras", nst), ("Nugget", nug), ("Meseta (sill)", sill),
                         ("Alcance mayor", rng), ("Meseta parcial 2.ª", sill2), ("Alcance 2.ª", rng2),
                         ("Semi-mayor / mayor", semi), ("Menor / mayor", minor),
                         ("Azimut eje mayor", bearing), ("Inmersión", plunge), ("Giro (dip)", dip)]:
            f.addRow(lab, wid)
        f.addRow(QtWidgets.QLabel("BÚSQUEDA · ORIENTADA COMO EL VARIOGRAMA", objectName="SectionTitle",
                                  wordWrap=True))
        smin = QtWidgets.QSpinBox(minimum=1, maximum=100, value=sc["min"])
        smax = QtWidgets.QSpinBox(minimum=1, maximum=200, value=sc["max"])
        radii = [spin(r if r < 1e9 else 0, 0, 1e5, 0, 10, " m") for r in (sc["radii"] or (0, 0, 0))]
        for s in radii:
            s.setSpecialValueText("sin límite")
            s.setToolTip("0 = sin límite de radio en este eje")
        for lab, wid in [("Mínimo de muestras", smin), ("Máximo de muestras", smax), ("Radio mayor", radii[0]),
                         ("Radio semi-mayor", radii[1]), ("Radio menor", radii[2])]:
            f.addRow(lab, wid)
        smin.setToolTip("Un bloque con menos muestras dentro del elipsoide queda sin estimar")
        soct = QtWidgets.QSpinBox(minimum=0, maximum=200, value=sc.get("octant", 0), specialValueText="sin límite")
        shole = QtWidgets.QSpinBox(minimum=0, maximum=200, value=sc.get("per_hole", 0), specialValueText="sin límite")
        soct.setToolTip("Máximo de muestras por octante del elipsoide (0 = sin límite)")
        shole.setToolTip("Máximo de muestras de un mismo sondaje (0 = sin límite)")
        f.addRow("Máx. por octante", soct)
        f.addRow("Máx. por sondaje", shole)

        def apply():
            if mode.currentData() == "manual" and nug.value() >= sill.value():
                QtWidgets.QMessageBox.warning(self, "GeoForm", "El nugget debe ser menor que la meseta.")
                return
            two = mode.currentData() == "manual" and nst.value() == 2
            if two and not (0 < sill2.value() and nug.value() + sill2.value() < sill.value()):
                QtWidgets.QMessageBox.warning(self, "GeoForm", "La meseta parcial de la 2.ª estructura debe ser > 0 y "
                                              "nugget + meseta 2.ª menor que la meseta.")
                return
            if smin.value() > smax.value():
                QtWidgets.QMessageBox.warning(self, "GeoForm", "El mínimo de muestras supera al máximo.")
                return
            man = mode.currentData() == "manual"
            self.project.cfg["variogram"] = {
                "mode": mode.currentData(), "model": model.currentData(),
                "nugget": nug.value() if man else None, "sill": sill.value() if man else None,
                "range": rng.value() if man else None, "ratios": [semi.value(), minor.value()],
                "bearing": bearing.value(), "plunge": plunge.value(), "dip": dip.value(), "structures": nst.value(),
                "sill2": sill2.value() if two else None, "range2": rng2.value() if two else None}
            r = [s.value() for s in radii]
            self.project.cfg["search"] = {"min": smin.value(), "max": smax.value(),
                                          "radii": [x or 1e9 for x in r] if any(r) else None,  # 0 = sin límite
                                          **{k: s.value() for k, s in (("octant", soct), ("per_hole", shole))
                                             if s.value()}}  # 0 = sin la clave: la búsqueda de siempre
            self.log(f"Variograma {self.project.cfg['variogram']} · búsqueda {self.project.cfg['search']}")
            self.rebuild(estimate_only=True)

        ok = QtWidgets.QPushButton("Aplicar y re-estimar", objectName="Primary")
        ok.clicked.connect(apply)
        f.addRow(ok)
        return w

    def _fill_report(self):
        p = self.project
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(20, 16, 20, 20)
        lay.setSpacing(14)
        rep = p.volume_report()
        gt = p.grade_tonnage()
        kpis = QtWidgets.QHBoxLayout()
        kpis.setSpacing(12)
        kpis.addWidget(card("Sondajes", f"{len(p.collars)}",
                            f"{sum(len(v) for v in p.intervals.values()):,} intervalos litológicos"))
        kpis.addWidget(card("Volumen modelado", f"{sum(v for _, v, _ in rep) / 1e6:,.0f} Mm³", f"{len(p.units)} unidades"))
        val, _per = p.validation()
        kpis.addWidget(card("Validación", f"{val:.1%}", "metros de sondaje que coinciden con el modelo",
                            theme.ACCENT if val >= 0.9 else theme.AMBER))
        if gt:
            row = gt[min(3, len(gt) - 1)]
            el, un = p.cfg["element"], p.cfg["unit"]
            kpis.addWidget(card(f"Recurso > {row[0]:g}{un} {el}", f"{row[1] / 1e6:,.1f} Mt", f"dominio {p.cfg['domain']}", theme.ACCENT))
            kpis.addWidget(card("Ley media", f"{row[2]:.2f} {un}", f"{el} sobre la ley de corte", theme.AMBER))
            kpis.addWidget(card(f"{el} contenido", f"{row[3] / 1e3:,.0f} kt", "metal fino estimado"))
        if p.sims is not None:
            lo, mid, hi = p.sim_percentiles()
            kpis.addWidget(card(f"SGS · t ≥ {p.sims[0]:g}{p.cfg['unit']}", f"{mid / 1e6:,.1f} Mt",
                                f"P10 {lo / 1e6:,.1f} – P90 {hi / 1e6:,.1f} Mt · {len(p.sims[1])} realiz.", theme.SERIES[3]))
        if p.pit is not None:
            s = p.pit[1]
            kpis.addWidget(card("Pit óptimo", f"{s['t_mineral'] / 1e6:,.1f} Mt",
                                f"razón E/M {s['razon']:.1f} · US$ {s['valor'] / 1e6:,.0f} M", theme.SERIES[1]))
        lay.addLayout(kpis)

        fig, canvas = self._figure(11, 4.6)
        canvas.setMinimumHeight(380)
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
        ax1 = fig.add_subplot(gs[0])
        names = [u for u, _, _ in rep][::-1]
        tons = [t / 1e6 for _, _, t in rep][::-1]
        bars = ax1.barh(names, tons, color=[scene.unit_color(p, u) for u in names], height=0.62)
        ax1.bar_label(bars, labels=[f"{t:,.0f} Mt" for t in tons], padding=6, color=theme.TEXT2, fontsize=9)
        ax1.set_title("Tonelaje por unidad")
        ax1.set_xlabel("Mt")
        ax1.grid(axis="y", visible=False)
        ax1.spines["left"].set_visible(False)
        ax1.set_xlim(0, max(tons) * 1.22)
        if gt:
            ax2 = fig.add_subplot(gs[1])
            c = [r[0] for r in gt]
            t = [r[1] / 1e6 for r in gt]
            ax2.fill_between(c, t, color=theme.SERIES[0], alpha=0.12)
            ax2.plot(c, t, "o-", color=theme.SERIES[0])
            ax2.set_xlabel(f"Ley de corte {p.cfg['element']} ({p.cfg['unit']})")
            ax2.set_ylabel("Toneladas (Mt)")
            ax3 = ax2.twinx()
            ax3.plot(c, [r[2] for r in gt], "s-", color=theme.SERIES[2])
            ax3.set_ylabel(f"Ley media ({p.cfg['unit']})")
            ax3.grid(False)
            ax3.spines["right"].set_visible(True)
            ax2.set_title(f"Curva ley-tonelaje · {p.cfg['domain']}")
            ax2.yaxis.label.set_color(theme.SERIES[0])  # el color del eje hace de leyenda
            ax3.yaxis.label.set_color(theme.SERIES[2])
        lay.addWidget(canvas)

        tables, cells = QtWidgets.QGridLayout(), []  # 2x2: cuatro tablas en fila quedaban truncadas
        def add(w, *_):
            tables.addWidget(w, len(cells) // 2, len(cells) % 2, QtCore.Qt.AlignTop)
            cells.append(w)
        tables.setSpacing(12)
        add(self._table("Unidades", ["Unidad", "Mm³", "t/m³", "Mt"],
                                     [(u, f"{v / 1e6:,.2f}", f"{p.density(u):.2f}", f"{t / 1e6:,.1f}") for u, v, t in rep],
                                     {u: scene.unit_color(p, u) for u, _, _ in rep}), 0, QtCore.Qt.AlignTop)
        if gt:
            add(self._table("Ley-tonelaje", ["Corte", "Mt", f"Ley {p.cfg['unit']}", f"{p.cfg['element']} kt"],
                                         [(f"{c_:.2f}", f"{t_ / 1e6:,.2f}", f"{g_:.3f}", f"{m_ / 1e3:,.1f}") for c_, t_, g_, m_ in gt]),
                             0, QtCore.Qt.AlignTop)
            add(self._table("Clasificación (corte 0)", ["Categoría", "Mt", f"Ley {p.cfg['unit']}", f"{p.cfg['element']} kt"],
                                         [(n, f"{t_ / 1e6:,.2f}", f"{g_:.3f}", f"{m_ / 1e3:,.1f}") for n, t_, g_, m_ in p.classification()],
                                         {"Medido": "#22c55e", "Indicado": "#f59e0b", "Inferido": "#ef4444"}), 0, QtCore.Qt.AlignTop)
        add(self._table("Validación por unidad", ["Unidad", "Acierto"],
                                     [(u, f"{v:.1%}") for u, v in _per.items()],
                                     {u: scene.unit_color(p, u) for u in _per}), 0, QtCore.Qt.AlignTop)
        lay.addLayout(tables)
        lay.addStretch()
        self.report_tab.setWidget(page)

    def _table(self, title, headers, rows, swatches=None):
        f = QtWidgets.QFrame(objectName="Card")
        v = QtWidgets.QVBoxLayout(f)
        v.setContentsMargins(4, 12, 4, 4)
        lab = QtWidgets.QLabel(title.upper(), objectName="KpiLabel")
        lab.setContentsMargins(12, 0, 0, 6)
        v.addWidget(lab)
        t = QtWidgets.QTableWidget(len(rows), len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().hide()
        t.setShowGrid(False)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        t.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        mono = QtGui.QFont("Cascadia Mono", 9)
        for i, r in enumerate(rows):
            for j, val in enumerate(r):
                it = QtWidgets.QTableWidgetItem(val)
                if j:
                    it.setFont(mono)
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                elif swatches:
                    it.setIcon(self._swatch(swatches[val]))
                t.setItem(i, j, it)
            t.setRowHeight(i, 30)
        t.setFixedHeight(40 + 30 * len(rows))
        v.addWidget(t)
        f.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        return f

    # -- acciones -------------------------------------------------------------------
    def new_project(self):
        d = NewProjectDialog(self)
        if d.exec():
            self.project = d.project()
            self.edit_parameters(load_first=True)

    def open_project(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Abrir proyecto", "", "GeoForm (*.geoform)")
        if path:
            self.project = Project.open(path)
            self.rebuild()

    def save_project(self):
        if self.project is None:
            return
        path = self.project.path
        if not path or not os.path.exists(os.path.dirname(path)):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar proyecto", "proyecto.geoform", "GeoForm (*.geoform)")
        if path:
            self.log(f"Proyecto guardado: {self.project.save(path)}")

    def edit_parameters(self, load_first=False):
        if self.project is None:
            return
        try:
            if load_first or not hasattr(self.project, "units"):
                self.project.load()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "GeoForm", f"No se pudieron leer los datos: {e}")
            return
        if load_first and self.project.problems:
            self.show_validation()
        d = ParametersDialog(self.project, self)
        if d.exec():
            d.apply()
            self.rebuild()

    def show_validation(self):
        if self.project is not None and hasattr(self.project, "problems"):
            ValidationDialog(self.project.problems, self).exec()

    def plan_holes(self):
        from .planning_view import open_planning

        open_planning(self)

    def export(self):
        if self.project is None or self.project.model is None:
            return
        menu = QtWidgets.QMenu(self)  # todo a una carpeta (lo de siempre) o el informe técnico
        folder = menu.addAction("Todo a una carpeta (DXF / OBJ / bloques CSV / reporte TXT)…")
        menu.addAction("Informe PDF…", lambda: self._export_report("pdf"))
        menu.addAction("Informe HTML…", lambda: self._export_report("html"))
        menu.addSeparator()  # formatos de texto opcionales (2026-12-07)
        menu.addAction("Grillas ESRI ASCII: topografía y techos (.asc)…", lambda: self._export_extra("asc"))
        menu.addAction("Bloques en texto para importar en Surpac (CSV + LEEME)…", lambda: self._export_extra("surpac"))
        menu.addAction("Bloques en texto para importar en Micromine (CSV)…", lambda: self._export_extra("micromine"))
        if menu.exec(QtGui.QCursor.pos()) is not folder:
            return
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Carpeta de exportación")
        if out:
            from .export import export_all

            for f in export_all(self.project, out):
                self.log(f"Exportado: {f}")

    def _export_extra(self, fmt):
        """Grillas .asc o bloques en texto para Surpac / Micromine, a una carpeta (export.py)."""
        if fmt != "asc" and self.project.blocks is None:
            QtWidgets.QMessageBox.information(self, "GeoForm", "Primero estima el modelo de bloques.")
            return
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Carpeta de exportación")
        if not out:
            return
        from . import export

        try:
            files = {"asc": lambda: export.write_asc_grids(self.project, out),
                     "surpac": lambda: export.write_block_surpac(self.project, os.path.join(out, "block_model_surpac.csv")),
                     "micromine": lambda: [export.write_block_micromine(
                         self.project, os.path.join(out, "block_model_micromine.csv"))]}[fmt]()
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.critical(self, "GeoForm", f"No se pudo exportar: {e}")
            return
        for f in files:
            self.log(f"Exportado: {f}")

    def _export_report(self, ext):
        """Informe técnico del proyecto en PDF o HTML (report_doc)."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, f"Informe {ext.upper()}", f"informe.{ext}",
                                                        f"{ext.upper()} (*.{ext})")
        if not path:
            return
        from . import report_doc

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            (report_doc.export_pdf if ext == "pdf" else report_doc.export_html)(self.project, path)
            self.log(f"Informe exportado: {path}")
        except Exception as e:  # p. ej. el PDF abierto en otro programa: avisar sin cerrar la app
            QtWidgets.QMessageBox.critical(self, "GeoForm", f"No se pudo escribir el informe: {e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _export_mesh(self, key):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exportar malla", key.replace(":", "_"),
                                                        "DXF (*.dxf);;OBJ (*.obj);;STL (*.stl);;PLY (*.ply);;VTK (*.vtk)")
        if path:
            from .export import write_dxf

            mesh = self._kw(key)["mesh"]
            if path.lower().endswith(".dxf"):
                write_dxf(mesh, path, key)
            else:
                mesh.extract_surface(algorithm="dataset_surface").triangulate().save(path)
            self.log(f"Malla exportada: {path}")

    def screenshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar captura", "geoform.png", "PNG (*.png)")
        if path:
            self.plotter.screenshot(path)
            self.log(f"Captura guardada: {path}")


class NewProjectDialog(QtWidgets.QDialog):
    """Archivos de entrada de un proyecto nuevo."""
    FIELDS = [("collars", "Collars (CSV)*"), ("surveys", "Surveys (CSV)*"), ("intervals", "Litología (CSV)*"),
              ("assays", "Leyes (CSV)"), ("topography", "Topografía DEM (.asc)"), ("satellite", "Imagen (PNG/JPG)")]

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Nuevo proyecto")
        self.resize(620, 0)
        f = QtWidgets.QFormLayout(self)
        f.setContentsMargins(20, 18, 20, 18)
        f.setVerticalSpacing(10)
        self.name = QtWidgets.QLineEdit("Proyecto")
        f.addRow("Nombre", self.name)
        self.edits = {}
        for key, label in self.FIELDS:
            e = QtWidgets.QLineEdit()
            b = QtWidgets.QPushButton("Buscar…")
            b.clicked.connect(lambda _=False, e=e: e.setText(QtWidgets.QFileDialog.getOpenFileName(self)[0] or e.text()))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(e)
            row.addWidget(b)
            f.addRow(label, row)
            self.edits[key] = e
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

        self.mappings = {}  # {tabla: {columna: campo}} elegido en el asistente

    def _ok(self):
        """Asistente: un paso por tabla (collars > surveys > intervalos > leyes) con «Anterior»."""
        from .importers.csv_importer import ImportError_

        if not all(self.edits[k].text() for k in ("collars", "surveys", "intervals")):
            return
        files = [(k, self.edits[k].text()) for k in ("collars", "surveys", "intervals", "assays") if self.edits[k].text()]
        k = 0
        while 0 <= k < len(files):
            try:
                d = MappingStep(self, files, k, self.mappings.get(files[k][0]))
            except (OSError, ImportError_) as e:
                QtWidgets.QMessageBox.warning(self, "GeoForm", f"No se pudo leer el archivo: {e}")
                return
            if d.exec():
                self.mappings[files[k][0]] = d.mapping()
                k += 1
            elif d.back:
                k -= 1
            else:
                return
        if k == len(files):
            self.accept()

    def project(self):
        return Project(None, name=self.name.text(), mappings=self.mappings,
                       **{k: e.text() or None for k, e in self.edits.items()})


class MappingStep(QtWidgets.QDialog):
    """Paso del asistente: vista previa del CSV y «Importar como» por columna, precargado con lo detectado
    (alias o mapeo previo). No deja seguir si falta una columna obligatoria o un campo se repite."""
    LABELS = {"hole_id": "Sondaje (ID)", "x": "Este (X)", "y": "Norte (Y)", "z": "Cota (Z)",
              "max_depth": "Profundidad máxima", "depth": "Profundidad", "azimuth": "Azimut", "dip": "Inclinación (dip)",
              "from_depth": "Desde", "to_depth": "Hasta", "lithology": "Litología", "element": "Elemento",
              "value": "Valor"}
    PREVIEW = 50

    def __init__(self, parent, files, k, mapping=None):
        from .importers.csv_importer import FIELDS, columns, read_csv

        super().__init__(parent)
        self.table, path = files[k]
        self.headers, rows = read_csv(path)
        self.back = False
        self.setWindowTitle(f"Importar sondajes · paso {k + 1} de {len(files)}")
        self.resize(1080, 560)
        v = QtWidgets.QVBoxLayout(self)
        steps = [os.path.basename(p) for _t, p in files]
        steps[k] = f"<b>{steps[k]}</b>"
        v.addWidget(QtWidgets.QLabel("Tablas: " + "  ›  ".join(steps)))
        h = QtWidgets.QHBoxLayout()
        self.preview = QtWidgets.QTableWidget(min(len(rows), self.PREVIEW), len(self.headers))
        self.preview.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, row in enumerate(rows[:self.PREVIEW]):
            for j, val in enumerate(row[:len(self.headers)]):
                self.preview.setItem(i, j, QtWidgets.QTableWidgetItem(val))
        box = QtWidgets.QVBoxLayout()
        box.addWidget(QtWidgets.QLabel(f"Vista previa · primeras {self.preview.rowCount()} filas de {len(rows)}",
                                       objectName="Muted"))
        box.addWidget(self.preview)
        h.addLayout(box, 3)
        self.cols = QtWidgets.QTableWidget(len(self.headers), 2)
        self.cols.setHorizontalHeaderLabels(["Columna del archivo", "Importar como"])
        self.cols.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.cols.verticalHeader().hide()
        self.cols.verticalHeader().setDefaultSectionSize(38)  # el desplegable cabe entero
        found = {i: f for f, i in columns(self.headers, self.table, mapping).items()}
        self.combos = []
        for i, name in enumerate(self.headers):
            self.cols.setItem(i, 0, QtWidgets.QTableWidgetItem(name))
            c = QtWidgets.QComboBox()
            c.addItem("No importar", None)
            for f in FIELDS[self.table]:
                c.addItem(self.LABELS[f], f)
            c.setCurrentIndex(max(0, c.findData(found.get(i))))
            c.currentIndexChanged.connect(self._check)
            self.cols.setCellWidget(i, 1, c)
            self.combos.append(c)
        box = QtWidgets.QVBoxLayout()
        box.addWidget(QtWidgets.QLabel("Columnas · obligatorias en negrita", objectName="Muted"))
        box.addWidget(self.cols)
        self.status = QtWidgets.QLabel(wordWrap=True)
        box.addWidget(self.status)
        h.addLayout(box, 2)
        v.addLayout(h, 1)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton("Cancelar", QtWidgets.QDialogButtonBox.RejectRole)
        prev = bb.addButton("Anterior", QtWidgets.QDialogButtonBox.ResetRole)
        self.next = bb.addButton("Terminar" if k == len(files) - 1 else "Siguiente", QtWidgets.QDialogButtonBox.AcceptRole)
        prev.clicked.connect(self._back)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._check()

    def _back(self):
        self.back = True
        self.reject()

    def _check(self):
        from .importers.csv_importer import REQUIRED

        chosen = [c.currentData() for c in self.combos]
        missing = [self.LABELS[f] for f in REQUIRED[self.table] if f not in chosen]
        dups = sorted({self.LABELS[f] for f in chosen if f and chosen.count(f) > 1})
        for j, (name, f) in enumerate(zip(self.headers, chosen)):
            it = QtWidgets.QTableWidgetItem(f"{name}\n→ {self.LABELS[f]}" if f else f"{name}\n(no se importa)")
            font = it.font()
            font.setBold(f in REQUIRED[self.table])
            it.setFont(font)
            self.preview.setHorizontalHeaderItem(j, it)
        self.preview.resizeColumnsToContents()
        for i, c in enumerate(self.combos):
            font = self.cols.item(i, 0).font()
            font.setBold(c.currentData() in REQUIRED[self.table])
            self.cols.item(i, 0).setFont(font)
        msg = ([f"Falta asignar: {', '.join(missing)}."] if missing else []) + \
              ([f"Asignado más de una vez: {', '.join(dups)}."] if dups else [])
        self.status.setText(" ".join(msg) or "Listo: todas las columnas obligatorias están asignadas.")
        self.status.setStyleSheet(f"color: {theme.RED if msg else theme.ACCENT}")
        self.next.setEnabled(not msg)

    def mapping(self):
        return {name: c.currentData() for name, c in zip(self.headers, self.combos)}


class ValidationDialog(QtWidgets.QDialog):
    """Tabla de problemas de la base de sondajes (Project.problems)."""

    def __init__(self, problems, parent):
        super().__init__(parent)
        self.setWindowTitle("Validación de sondajes")
        self.resize(860, 480)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(f"{len(problems)} problemas. Los sondajes fuera de collars y los intervalos con "
                                     "hasta ≤ desde se omiten del modelo; el resto se usa tal cual."
                                     if problems else "Sin problemas en collars, surveys, intervalos ni leyes.",
                                     wordWrap=True))
        t = QtWidgets.QTableWidget(len(problems), 4)
        t.setHorizontalHeaderLabels(["Sondaje", "Tabla", "Fila", "Problema"])
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, row in enumerate(problems):
            for j, val in enumerate(row):
                t.setItem(i, j, QtWidgets.QTableWidgetItem(str(val)))
        t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        v.addWidget(t, 1)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton("Cerrar", QtWidgets.QDialogButtonBox.RejectRole)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)


def parse_points(text):
    """Filas «x, y, elev» pegadas (tabulador, punto y coma o coma; con ; o tabulador vale la coma decimal).
    Las filas que no son tres números (p. ej. encabezados) se saltan. -> [[x, y, elev], ...]"""
    out = []
    for line in text.splitlines():
        sep = "\t" if "\t" in line else ";" if ";" in line else ","
        parts = [v.strip().replace(",", ".") if sep != "," else v.strip() for v in line.split(sep)]
        try:
            out.append([float(v) for v in parts[:3]] if len(parts) >= 3 else None)
        except ValueError:
            continue
        if out[-1] is None:
            out.pop()
    return out


class FaultPointsDialog(QtWidgets.QDialog):
    """Puntos (X, Y, Elev) por donde pasa una falla: ≥ 3 la vuelven superficie curva (geomodel.fault_field)."""

    def __init__(self, points, name, parent):
        super().__init__(parent)
        self.setWindowTitle(f"Puntos de la falla · {name}")
        self.resize(460, 420)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel("Con 3 o más puntos la falla sigue una superficie curva por ellos; sin puntos "
                                     "es el plano de la tabla. El manteo de la tabla indica el bloque colgante.",
                                     objectName="Muted", wordWrap=True))
        self.t = QtWidgets.QTableWidget(0, 3)
        self.t.setHorizontalHeaderLabels(["X", "Y", "Elev"])
        self.t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self._add(points)
        v.addWidget(self.t, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("+ Fila", lambda: self._add([["", "", ""]])),
                         ("− Fila", lambda: self.t.removeRow(self.t.currentRow())),
                         ("Pegar", lambda: self._add(parse_points(QtWidgets.QApplication.clipboard().text()))),
                         ("Desde CSV…", self._csv)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _add(self, rows):
        for p in rows:
            r = self.t.rowCount()
            self.t.insertRow(r)
            for j, val in enumerate(p):
                self.t.setItem(r, j, QtWidgets.QTableWidgetItem(f"{val:.2f}" if isinstance(val, float) else str(val)))

    def _csv(self):
        from .importers.csv_importer import ImportError_, columns, read_csv

        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Puntos de falla", "", "CSV (*.csv *.txt)")
        if not path:
            return
        try:
            headers, rows = read_csv(path)
        except (OSError, ImportError_) as e:
            QtWidgets.QMessageBox.warning(self, "GeoForm", f"No se pudo leer el archivo: {e}")
            return
        cols = columns(headers, "collars")  # alias de X/ESTE, Y/NORTE, ELEV/COTA/Z
        idx = [cols[k] for k in ("x", "y", "z")] if all(k in cols for k in ("x", "y", "z")) else [0, 1, 2]
        self._add(parse_points("\n".join(";".join(r[i] for i in idx) for r in rows if len(r) > max(idx))))

    def points(self):
        out = []
        for r in range(self.t.rowCount()):
            vals = [(self.t.item(r, j).text() if self.t.item(r, j) else "").strip().replace(",", ".") for j in range(3)]
            if any(vals):
                out.append([float(x) for x in vals])  # _ok ya validó
        return out

    def _ok(self):
        try:
            pts = self.points()
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "GeoForm", "Hay celdas que no son números (X, Y y Elev).")
            return
        if 0 < len(pts) < 3:
            QtWidgets.QMessageBox.warning(self, "GeoForm", "Se necesitan al menos 3 puntos (o ninguno para el plano).")
            return
        self.accept()


class ParametersDialog(QtWidgets.QDialog):
    """Orden estratigráfico, intrusivos, fallas, dominio de estimación y grillas."""

    def __init__(self, project, parent):
        super().__init__(parent)
        self.p = project
        self.setWindowTitle("Parámetros del modelo")
        self.resize(700, 920)
        scroll = QtWidgets.QScrollArea(widgetResizable=True)  # con cronología y grupos no cabe en 1080 px
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(QtWidgets.QWidget())
        QtWidgets.QVBoxLayout(self).addWidget(scroll)
        f = QtWidgets.QFormLayout(scroll.widget())
        f.setContentsMargins(20, 18, 20, 18)
        f.setVerticalSpacing(10)
        units = project.strat + [u for u in project.cfg["intrusions"] if u not in project.strat]
        # cronología: joven arriba. Vetas e intrusiones cortan a toda la estratigrafía (la más joven arriba)
        c = project.cfg
        veins = [u for u in project.units if u in c["veins"]]
        rows = ([(u, "vein") for u in veins] + [(u, "intrusion") for u in reversed(c["intrusions"])] +
                [(u, c["contacts"].get(u, "deposit")) for u in project.strat])
        self.chrono = QtWidgets.QTableWidget(len(rows), 2)
        self.chrono.setHorizontalHeaderLabels(["Unidad", "Tipo de contacto"])
        self.chrono.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.chrono.verticalHeader().setDefaultSectionSize(34)
        self.chrono.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        for r, (u, kind) in enumerate(rows):
            self._chrono_row(r, u, kind)
        self.chrono.setMinimumHeight(min(60 + 34 * len(rows), 300))
        bc = QtWidgets.QHBoxLayout()
        for text, d in (("Subir", -1), ("Bajar", 1)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, d=d: self._move_chrono(d))
            bc.addWidget(b)
        bc.addStretch()
        f.addRow(QtWidgets.QLabel("CRONOLOGÍA · joven arriba, techo a base · el tipo es el de la base de la unidad",
                                  objectName="SectionTitle", wordWrap=True))
        f.addRow(self.chrono)
        f.addRow(bc)
        self.groups = QtWidgets.QTableWidget(len(project.lith_counts), 3)
        self.groups.setHorizontalHeaderLabels(["Código del CSV", "Intervalos", "Grupo"])
        self.groups.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for r, code in enumerate(project.lith_counts):  # de somero a profundo
            for j, val in enumerate((code, str(project.lith_counts[code]))):
                it = QtWidgets.QTableWidgetItem(val)
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                self.groups.setItem(r, j, it)
            self.groups.setItem(r, 2, QtWidgets.QTableWidgetItem(c["lith_groups"].get(code, "")))
        self.groups.setMinimumHeight(min(60 + 30 * len(project.lith_counts), 260))
        f.addRow(QtWidgets.QLabel("AGRUPAR LITOLOGÍAS · escribe el mismo grupo en varios códigos (vacío = sin agrupar)",
                                  objectName="SectionTitle", wordWrap=True))
        f.addRow(self.groups)
        self.faults = QtWidgets.QTableWidget(0, 7)
        self.faults.setHorizontalHeaderLabels(["Nombre", "X", "Y", "Elev", "Dir. manteo", "Manteo", "Afecta a"])
        self.faults.horizontalHeaderItem(6).setToolTip(
            "Unidades que la falla desplaza, separadas por coma (vacío = todas). Las demás quedan continuas "
            "a través de ella, p. ej. una cobertura depositada después de la falla. Intrusivos y vetas no se desplazan")
        self.faults.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for fl in project.cfg["faults"]:
            self._add_fault(fl)
        bf = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("+ Falla")
        add.clicked.connect(lambda: self._add_fault(None))
        rm = QtWidgets.QPushButton("− Falla")
        rm.clicked.connect(lambda: self.faults.removeRow(self.faults.currentRow()))
        pts = QtWidgets.QPushButton("Puntos…")
        pts.setToolTip("Puntos por donde pasa la falla (≥ 3): superficie curva; sin puntos = plano")
        pts.clicked.connect(self._fault_points)
        bf.addWidget(add)
        bf.addWidget(rm)
        bf.addWidget(pts)
        bf.addStretch()
        f.addRow(QtWidgets.QLabel("FALLAS · plano por punto + orientación", objectName="SectionTitle"))
        f.addRow(self.faults)
        f.addRow(bf)
        f.addRow(QtWidgets.QLabel("ESTIMACIÓN Y GRILLAS", objectName="SectionTitle"))
        self.domain = QtWidgets.QComboBox()
        self.domain.addItems(["(ninguno)"] + units)
        if project.cfg["domain"] in units:
            self.domain.setCurrentText(project.cfg["domain"])
        f.addRow("Dominio de estimación", self.domain)
        self.element = QtWidgets.QLineEdit(project.cfg["element"])
        f.addRow("Elemento", self.element)
        self.cell = QtWidgets.QDoubleSpinBox(minimum=2.5, maximum=15.0, singleStep=0.5, decimals=1, value=project.cfg["cell"])
        f.addRow("Resolución del modelo (m)", self.cell)
        self.comp = QtWidgets.QDoubleSpinBox(minimum=1, maximum=50, value=project.cfg["composite"])
        f.addRow("Largo de compósito (m)", self.comp)
        self.block = QtWidgets.QDoubleSpinBox(minimum=2, maximum=100, value=project.cfg["block"][0])
        f.addRow("Tamaño de bloque (m)", self.block)
        self.mesh_ref = QtWidgets.QSpinBox(minimum=1, maximum=3, value=project.cfg["mesh_refinement"])
        self.mesh_ref.setToolTip("1 = voxelado (rápido), 2 = Loop (recomendado), 3 = Butterfly (máx. suavizado)")
        f.addRow("Refinamiento de malla", self.mesh_ref)
        f.addRow(QtWidgets.QLabel("INTERPOLANTE · drift y anisotropía de los RBF", objectName="SectionTitle"))
        self.drift = QtWidgets.QComboBox()
        self.drift.addItems(["linear", "quadratic"])
        self.drift.setCurrentText(project.cfg["drift"])
        self.drift.setToolTip("Tendencia del RBF: lineal (estándar) o cuadrática (contactos curvos lejos de los datos)")
        f.addRow("Drift", self.drift)
        self.interp = QtWidgets.QComboBox()
        self.interp.addItem("placa delgada", "thin_plate")
        self.interp.addItem("esferoidal (alcance finito)", "spheroidal")
        self.interp.setCurrentIndex(max(0, self.interp.findData(project.cfg["interpolant"])))
        self.interp.setToolTip("Placa delgada: cada dato influye sin límite. Esferoidal: covarianza esférica, "
                               "un dato no influye más allá del alcance (lejos de los datos manda la tendencia)")
        f.addRow("Interpolante", self.interp)
        self.interp_range = QtWidgets.QDoubleSpinBox(minimum=0, maximum=100000, decimals=0,
                                                     value=project.cfg["interpolant_range"], suffix=" m")
        self.interp_range.setToolTip("Alcance del interpolante esferoidal; 0 = automático (mitad de la diagonal de los datos)")
        f.addRow("Alcance (m)", self.interp_range)
        an = project.cfg["anisotropy"]
        self.bearing = QtWidgets.QDoubleSpinBox(minimum=0, maximum=360, decimals=0, value=an["bearing"], suffix="°")
        f.addRow("Rumbo eje mayor", self.bearing)
        self.plunge = QtWidgets.QDoubleSpinBox(minimum=0, maximum=90, decimals=0, value=an["plunge"], suffix="°")
        f.addRow("Inmersión eje mayor", self.plunge)
        self.ratios = QtWidgets.QLineEdit(", ".join(f"{r:g}" for r in an["ratios"]))
        self.ratios.setToolTip("Alcances relativos mayor, intermedio, menor (p. ej. 3, 2, 1); 1, 1, 1 = isótropo")
        f.addRow("Razones de alcance", self.ratios)
        self.method = QtWidgets.QComboBox()
        self.method.addItems(["kriging", "idw", "nearest"])
        self.method.addItem("kriging simple (media conocida)", "simple_kriging")  # rótulo ≠ clave: va en el dato
        self.method.addItem("kriging universal (deriva lineal)", "universal_kriging")
        self.method.setCurrentIndex(max(0, self.method.findText(project.cfg["method"]),
                                        self.method.findData(project.cfg["method"])))
        self.method.setToolTip("Kriging ordinario, inverso de la distancia, vecino más cercano o kriging simple "
                               "(media conocida = media de los compósitos del dominio)")
        f.addRow("Método de estimación", self.method)
        self.ind_cutoffs = QtWidgets.QLineEdit("; ".join(f"{x:g}" for x in project.cfg["indicator_cutoffs"]))
        self.ind_cutoffs.setToolTip("Leyes de corte del kriging de indicadores, separadas por «;» o espacios: «0.5; 1» "
                                    "o «0,5; 1» (coma o punto decimal; «0,5» es un solo corte). Una coma seguida de "
                                    "espacio también separa («0.5, 1»). Una capa «Probabilidad ≥ corte» y una fila en "
                                    "el reporte por corte. Vacío = no calcular")
        f.addRow("Cortes de indicador", self.ind_cutoffs)
        self.shell_cutoffs = QtWidgets.QLineEdit("; ".join(f"{x:g}" for x in project.cfg["grade_shells"]))
        self.shell_cutoffs.setToolTip("Leyes de corte de las envolventes (RBF del indicador ley ≥ corte, isosuperficie "
                                      "0,5), separadas por «;» o espacios: «0,5; 1». Vacío = no calcular")
        f.addRow("Envolventes de ley (cortes)", self.shell_cutoffs)
        self.sims = QtWidgets.QSpinBox(minimum=0, maximum=200, value=project.cfg["simulations"])
        self.sims.setToolTip("Realizaciones de simulación gaussiana secuencial (0 = no simular); "
                             "da P(ley ≥ primera envolvente) por bloque y P10/P50/P90 del tonelaje")
        f.addRow("Simulaciones SGS", self.sims)
        self.smu = QtWidgets.QSpinBox(minimum=1, maximum=10, value=project.cfg["smu"][0])
        self.smu.setToolTip("Re-bloqueo a SMU: n×n×n bloques promediados (con dilución) para la curva ley-tonelaje")
        f.addRow("SMU (bloques por lado)", self.smu)
        from .pit import DEFAULTS as PIT
        f.addRow(QtWidgets.QLabel("PIT ÓPTIMO · parámetros económicos", objectName="SectionTitle"))
        self.pit = {}
        for key, label, lo, hi, dec in (("price", "Precio del metal (US$/t)", 0, 1e7, 0),
                                        ("recovery", "Recuperación (0-1)", 0, 1, 2),
                                        ("mine_cost", "Costo mina (US$/t)", 0, 1e3, 2),
                                        ("proc_cost", "Costo planta (US$/t)", 0, 1e3, 2),
                                        ("block", "Bloque del pit (m)", 5, 100, 0)):
            w = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, decimals=dec,
                                         value=float(project.cfg["pit"].get(key, PIT[key])))
            self.pit[key] = w
            f.addRow(label, w)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    KINDS = {"deposit": "Depósito", "erosion": "Erosión", "intrusion": "Intrusión", "vein": "Veta"}

    def _chrono_row(self, r, unit, kind):
        it = QtWidgets.QTableWidgetItem(unit)
        it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
        self.chrono.setItem(r, 0, it)
        cb = QtWidgets.QComboBox()
        for k, lab in self.KINDS.items():
            cb.addItem(lab, k)
        cb.setCurrentIndex(max(0, cb.findData(kind)))
        cb.setToolTip("Depósito: se apoya sobre lo existente · Erosión: su base trunca a las unidades más antiguas · "
                      "Intrusión y Veta: cuerpos que cortan a toda la estratigrafía")
        self.chrono.setCellWidget(r, 1, cb)

    def _chrono_rows(self):
        return [(self.chrono.item(r, 0).text(), self.chrono.cellWidget(r, 1).currentData())
                for r in range(self.chrono.rowCount())]

    def _move_chrono(self, d):
        r = self.chrono.currentRow()
        rows = self._chrono_rows()
        if 0 <= r < len(rows) and 0 <= r + d < len(rows):
            rows[r], rows[r + d] = rows[r + d], rows[r]
            for i in (r, r + d):
                self._chrono_row(i, *rows[i])
            self.chrono.selectRow(r + d)

    def _add_fault(self, fl):
        if fl is None:
            c = np.array([v[:3] for v in self.p.collars.values()]).mean(axis=0)
            fl = {"name": f"Falla {self.faults.rowCount() + 1}", "point": [c[0], c[1], -c[2]], "dip_direction": 90, "dip": 70}
        r = self.faults.rowCount()
        self.faults.insertRow(r)
        for j, v in enumerate([fl["name"], *fl["point"], fl["dip_direction"], fl["dip"]]):
            self.faults.setItem(r, j, QtWidgets.QTableWidgetItem(f"{v:.1f}" if j else str(v)))
        self.faults.item(r, 0).setData(QtCore.Qt.UserRole, fl.get("points") or [])  # viaja con la fila
        self.faults.setItem(r, 6, QtWidgets.QTableWidgetItem(", ".join(fl.get("affects") or [])))
        self.faults.item(r, 6).setData(QtCore.Qt.UserRole, fl.get("affects") or [])  # se conserva si el texto no vale
        self.faults.item(r, 6).setToolTip("Unidades del proyecto: " + ", ".join(self.p.units) + " (vacío = todas)")

    def _fault_points(self):
        r = self.faults.currentRow()
        if r < 0:
            QtWidgets.QMessageBox.information(self, "GeoForm", "Elige primero una falla en la tabla.")
            return
        it = self.faults.item(r, 0)
        d = FaultPointsDialog(it.data(QtCore.Qt.UserRole) or [], it.text(), self)
        if d.exec():
            it.setData(QtCore.Qt.UserRole, d.points())

    def apply(self):
        c = self.p.cfg
        old = {k: v for k, v in c["lith_groups"].items() if v}
        new = {self.groups.item(r, 0).text(): self.groups.item(r, 2).text().strip()
               for r in range(self.groups.rowCount()) if self.groups.item(r, 2).text().strip()}

        def regroup(u):  # unidad actual -> nombres con los grupos nuevos (un grupo deshecho vuelve a sus códigos)
            codes = [k for k in self.p.lith_counts if (old.get(k) or k) == u] or [u]
            return list(dict.fromkeys(new.get(k) or k for k in codes))

        rows = {}
        for u, kind in self._chrono_rows():
            names = regroup(u)
            for n in names:  # la base de un grupo es la de su código más profundo: solo ese hereda la erosión
                rows.setdefault(n, "deposit" if kind == "erosion" and n != names[-1] else kind)
        c["lith_groups"] = new
        c["stratigraphy"] = [u for u, k in rows.items() if k in ("deposit", "erosion")]
        c["contacts"] = {u: k for u, k in rows.items() if k == "erosion"}
        c["intrusions"] = [u for u, k in rows.items() if k == "intrusion"][::-1]  # en cfg: la más joven al final
        c["veins"] = [u for u, k in rows.items() if k == "vein"]
        c["faults"] = []
        for r in range(self.faults.rowCount()):
            v = [self.faults.item(r, j).text() for j in range(6)]
            c["faults"].append({"name": v[0], "point": [float(x) for x in v[1:4]],
                                "dip_direction": float(v[4]), "dip": float(v[5])})
            if self.faults.item(r, 0).data(QtCore.Qt.UserRole):  # sin puntos no se escribe la clave
                c["faults"][-1]["points"] = self.faults.item(r, 0).data(QtCore.Qt.UserRole)
            aff = [n for u in self.faults.item(r, 6).text().split(",") if u.strip() for n in regroup(u.strip())]
            bad, moves = check_affects(aff, c["stratigraphy"], c["intrusions"] + c["veins"])
            if bad:  # nombre que no es unidad: se conserva el «Afecta a» anterior (como los cortes no válidos)
                aff = [n for u in self.faults.item(r, 6).data(QtCore.Qt.UserRole) or [] for n in regroup(u)]
                QtWidgets.QMessageBox.warning(self, "GeoForm", f"Falla {v[0]}: «Afecta a» nombra unidades que no "
                                              f"existen ({', '.join(bad)}). Se conserva el valor anterior.")
            elif not moves:
                QtWidgets.QMessageBox.information(self, "GeoForm", f"Falla {v[0]}: con ese «Afecta a» no desplaza "
                                                  "nada (un contacto se desplaza si sus dos unidades están en la lista).")
            if aff:  # vacío = todas: no se escribe la clave
                c["faults"][-1]["affects"] = list(dict.fromkeys(aff))
        c["domain"] = None if self.domain.currentIndex() == 0 else regroup(self.domain.currentText())[0]
        c["element"] = self.element.text()
        c["cell"], c["composite"] = self.cell.value(), self.comp.value()
        c["block"] = [self.block.value()] * 3
        c["mesh_refinement"] = self.mesh_ref.value()
        c["method"] = self.method.currentData() or self.method.currentText()
        t = self.ind_cutoffs.text()
        try:  # «0.5; 1», «0,5; 1», «0.5 1» o el formato antiguo «0.5, 1» (ver estimation.parse_cutoffs)
            c["indicator_cutoffs"] = parse_cutoffs(t)
        except ValueError:  # texto que no es una lista de números: se conservan los cortes anteriores
            QtWidgets.QMessageBox.warning(self, "GeoForm", f"Cortes de indicador no válidos: «{t}». "
                                                           "Escribe p. ej. «0.5; 1» o «0,5; 1».")
        try:
            c["grade_shells"] = parse_cutoffs(self.shell_cutoffs.text())
        except ValueError:  # se conservan los cortes anteriores
            QtWidgets.QMessageBox.warning(self, "GeoForm", f"Envolventes de ley no válidas: «{self.shell_cutoffs.text()}». "
                                                           "Escribe p. ej. «0,5; 1».")
        c["drift"] = self.drift.currentText()
        c["interpolant"], c["interpolant_range"] = self.interp.currentData(), self.interp_range.value()
        r = [float(x) for x in self.ratios.text().replace(";", ",").split(",") if x.strip()]
        c["anisotropy"] = {"bearing": self.bearing.value(), "plunge": self.plunge.value(),
                           "ratios": r if len(r) == 3 and min(r) > 0 else [1.0, 1.0, 1.0]}
        c["simulations"], c["smu"] = self.sims.value(), [self.smu.value()] * 3
        c["pit"] = {k: w.value() for k, w in self.pit.items()}


def run(project, smoke=False):
    import sys

    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("GeoForm")
    theme.apply_qt(app)
    win = MainWindow(project)
    win.show()
    if smoke:  # test headless: espera el cálculo y sale
        loop = QtCore.QEventLoop()
        win._thread.done.connect(lambda *_: QtCore.QTimer.singleShot(500, loop.quit))
        loop.exec()
        return win
    sys.exit(app.exec())
