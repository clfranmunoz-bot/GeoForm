"""Pestaña Estadística: histograma de compósitos con percentiles y top-cut (capping), y swath
plots (validación del kriging: media de compósitos vs. media de bloques por franjas X, Y, Z)."""
import numpy as np
from PySide6 import QtWidgets

from . import theme
from .estimation import stats, swath


def stereonet(ax, faults):
    """Red de Schmidt (igual área, hemisferio inferior): círculo mayor y polo de cada falla."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 1)
    ax.set_yticklabels([])
    ax.set_xticks(np.radians(np.arange(0, 360, 30)))
    ax.grid(True)
    for i, f in enumerate(faults):
        dd, dip = np.radians(f["dip_direction"]), np.radians(f["dip"])
        # círculo mayor: direcciones dentro del plano, de rumbo a rumbo pasando por el manteo
        t = np.linspace(0, np.pi, 90)  # rumbo -> manteo -> rumbo opuesto: siempre hemisferio inferior
        v = np.stack([np.cos(t) * np.sin(dd + np.pi / 2) + np.sin(t) * np.cos(dip) * np.sin(dd),
                      np.cos(t) * np.cos(dd + np.pi / 2) + np.sin(t) * np.cos(dip) * np.cos(dd),
                      np.sin(t) * np.sin(dip)], axis=1)
        plunge = np.arcsin(np.clip(v[:, 2], -1, 1))
        az = np.arctan2(v[:, 0], v[:, 1])
        c = theme.SERIES[(i + 3) % len(theme.SERIES)]
        ax.plot(az, np.sqrt(2) * np.sin((np.pi / 2 - plunge) / 2), color=c, lw=1.6, label=f["name"])
        ax.plot([dd + np.pi], [np.sqrt(2) * np.sin(dip / 2)], "o", color=c, ms=6)  # polo: trend dd+180, plunge 90-dip
    ax.set_title("Estereograma de fallas", loc="left", pad=14)
    if faults:
        ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=7)


class StatsView(QtWidgets.QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(20, 12, 20, 12)
        bar = QtWidgets.QHBoxLayout()
        self.info = QtWidgets.QLabel("", objectName="Muted")
        self.topcut = QtWidgets.QDoubleSpinBox(minimum=0, maximum=1e6, decimals=3, specialValueText="sin top-cut")
        self.topcut.setToolTip("Ley máxima de los compósitos antes del variograma y el kriging")
        apply = QtWidgets.QPushButton("Aplicar top-cut y recalcular", objectName="Primary")
        apply.clicked.connect(self._apply)
        bar.addWidget(self.info, 1)
        bar.addWidget(QtWidgets.QLabel("Top-cut"))
        bar.addWidget(self.topcut)
        bar.addWidget(apply)
        v.addLayout(bar)
        bar2 = QtWidgets.QHBoxLayout()  # análisis de contacto: ley contra distancia al contacto A|B
        self.ca, self.cb = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.ca.setToolTip("Unidad A (lado negativo); por defecto el dominio de estimación")
        self.cb.setToolTip("Unidad B (lado positivo); por defecto la que más contactos tiene con A")
        self.ca.currentIndexChanged.connect(lambda _: self._pick_b() or self.refresh())
        self.cb.currentIndexChanged.connect(lambda _: self.refresh())
        bar2.addWidget(QtWidgets.QLabel("Análisis de contacto (¿borde duro o blando?)", objectName="Muted"))
        for lab, w in (("A", self.ca), ("B", self.cb)):
            bar2.addWidget(QtWidgets.QLabel(lab))
            bar2.addWidget(w)
        self.soft = QtWidgets.QDoubleSpinBox(minimum=0, maximum=1000, decimals=0, singleStep=5, suffix=" m",
                                             specialValueText="0 (duro)")
        self.soft_apply = QtWidgets.QPushButton("Aplicar", objectName="Primary")
        self.soft_apply.setToolTip("Guarda el borde blando hacia B y re-estima (sin rehacer el modelo geológico)")
        self.soft_apply.clicked.connect(self._apply_soft)
        bar2.addWidget(QtWidgets.QLabel("Borde blando (m)"))
        bar2.addWidget(self.soft)
        bar2.addWidget(self.soft_apply)
        bar2.addStretch(1)
        v.addLayout(bar2)
        self.fig, self.canvas = self.win._figure(12, 7)
        v.addWidget(self.canvas, 1)

    def refresh(self):
        p = self.win.project
        self.fig.clear()
        raw = getattr(p, "comp_raw", None)
        if raw is None or p.comp is None:
            self.info.setText("Sin compósitos de ley en el dominio.")
            self.canvas.draw_idle()
            return
        s = stats(raw)
        el = f"{p.cfg['element']} ({p.cfg['unit']})"
        self.topcut.setValue(p.cfg["topcut"] or 0)
        self.info.setText("   ·   ".join(f"{k} {v:,.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
        gs = self.fig.add_gridspec(3, 3, height_ratios=[1.1, 1, 1])
        ax = self.fig.add_subplot(gs[0, 0])
        if p.xval is not None:
            real, est, m = p.xval
            a = self.fig.add_subplot(gs[0, 1])
            a.scatter(real, est, s=8, color=theme.SERIES[1], alpha=0.6)
            lim = [0, max(real.max(), est.max())]
            a.plot(lim, lim, color=theme.TEXT2, lw=1, ls="--")
            a.set_title(f"Validación cruzada\nR {m['R']:.2f} · sesgo {m['sesgo']:+.3f}", loc="left")
            a.set_xlabel(f"Real {el}")
            a.set_ylabel("Estimado (kriging)")
        stereonet(self.fig.add_subplot(gs[0, 2], projection="polar"), p.cfg["faults"])
        ax.hist(raw, bins=50, color=theme.SERIES[0], alpha=0.8)
        for k, c in (("P95", theme.SERIES[2]), ("P99", theme.SERIES[3])):
            ax.axvline(s[k], color=c, ls="--", lw=1.2, label=f"{k} = {s[k]:.3f}")
        if p.cfg["topcut"]:
            ax.axvline(p.cfg["topcut"], color=theme.RED, lw=2, label=f"Top-cut = {p.cfg['topcut']:g}")
        ax.set_title(f"Histograma de compósitos {p.cfg['composite']:g} m\ndominio {p.cfg['domain']}", loc="left")
        ax.set_xlabel(el)
        ax.set_ylabel("Frecuencia")
        ax.legend(loc="upper right", frameon=True, facecolor=theme.BG1, edgecolor=theme.BORDER, framealpha=0.9)
        if p.blocks is not None:
            for i, (name, w) in enumerate((("Este X", 25), ("Norte Y", 25), ("Elevación Z", 20))):
                a = self.fig.add_subplot(gs[1, i])
                c, mc, mb, n = swath(*p.comp, p.blocks, i, w)
                a.bar(c, n / max(n.max(), 1) * np.nanmax(mc) * 0.4, width=w * 0.8, color=theme.TEXT3, alpha=0.35,
                      label="nº compósitos")
                a.plot(c, mc, "o-", color=theme.SERIES[0], ms=3, label="Compósitos")
                a.plot(c, mb, "s-", color=theme.SERIES[2], ms=3, label="Bloques (kriging)")
                a.set_title(f"Swath {name}", loc="left")
                a.set_xlabel(f"{name} (m)")
                if i == 0:
                    a.set_ylabel(el)
                    a.legend(fontsize=7)
        self._contact(p, self.fig.add_subplot(gs[2, :]), el)
        self.canvas.draw_idle()

    def _units(self, p):
        """Llena los desplegables A/B si cambiaron las unidades (A = dominio, B = su vecino más frecuente)."""
        if [self.ca.itemText(i) for i in range(self.ca.count())] == p.units:
            return
        self.ca.blockSignals(True)
        self.ca.clear()
        self.ca.addItems(p.units)
        self.ca.setCurrentText(p.cfg["domain"] if p.cfg["domain"] in p.units else p.units[0])
        self.ca.blockSignals(False)
        self._pick_b()

    def _pick_b(self):
        from .estimation import adjacent_units

        p = self.win.project
        near = adjacent_units(p.intervals, self.ca.currentText()).most_common(1)
        self.cb.blockSignals(True)
        self.cb.clear()
        self.cb.addItems([u for u in p.units if u != self.ca.currentText()])
        if near:
            self.cb.setCurrentText(near[0][0])
        self.cb.blockSignals(False)

    def _contact(self, p, ax, el):
        self._units(p)
        a, b = self.ca.currentText(), self.cb.currentText()
        is_dom = a == p.cfg["domain"]  # el borde blando solo aplica al dominio de estimación
        soft = p.cfg["soft_boundary"].get(b, 0.0) if is_dom else 0.0
        self.soft.setValue(soft)
        for w in (self.soft, self.soft_apply):
            w.setEnabled(is_dom)
        self.soft.setToolTip(f"Compósitos de {b} a menos de esta distancia del contacto entran a estimar {a} "
                             "(no al variograma); 0 = borde duro" if is_dom else
                             f"Solo para el dominio de estimación ({p.cfg['domain']}): elige A = {p.cfg['domain']}")
        _b, c, m, n, nc = p.contact_analysis(a, b)
        if not nc or not n.sum():
            ax.axis("off")
            ax.text(0.5, 0.5, f"No hay contactos entre {a} y {b} en los sondajes." if not nc else
                    f"{nc} contactos entre {a} y {b}, pero sin muestras de ley a menos de {abs(c[0]) + (c[1] - c[0]) / 2:g} m.",
                    ha="center", va="center", transform=ax.transAxes, color=theme.TEXT2)
            return
        w = c[1] - c[0]
        nb = ax.twinx()  # barras atrás, leyes adelante
        nb.bar(c, n, width=w * 0.8, color=theme.TEXT3, alpha=0.35, label="nº de muestras")
        nb.set_ylabel("nº de muestras")
        if soft > 0:  # franja de B que entra a estimar el dominio
            nb.axvspan(0, min(soft, c[-1] + w / 2), color=theme.SERIES[2], alpha=0.12, lw=0,
                       label=f"Borde blando {soft:g} m")
        ax.set_zorder(nb.get_zorder() + 1)
        ax.patch.set_visible(False)
        means = []
        for side, lab, col in ((c < 0, a, theme.SERIES[0]), (c > 0, b, theme.SERIES[2])):
            ax.plot(c[side], m[side], "o-", color=col, ms=4, label=f"Ley media {lab}")
            means.append(np.nansum((m * n)[side]) / max(n[side].sum(), 1))
        ax.axvline(0, color=theme.TEXT2, lw=1.2, ls="--")
        ax.set_title(f"Contacto {a} | {b} · {nc} contactos · media {a} {means[0]:.3f} · media {b} {means[1]:.3f}"
                     + (f" · borde blando {soft:g} m" if soft > 0 else ""), loc="left")
        ax.set_xlabel(f"Distancia al contacto a lo largo del sondaje (m) · − lado {a} · + lado {b}")
        ax.set_ylabel(el)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", fontsize=7)

    def _apply_soft(self):
        """Guarda el borde blando hacia B (0 = duro: quita la entrada) y re-estima."""
        p, b = self.win.project, self.cb.currentText()
        sb = {k: d for k, d in p.cfg["soft_boundary"].items() if k != b}  # dict nuevo: DEFAULTS no se toca
        if self.soft.value() > 0:
            sb[b] = self.soft.value()
        p.cfg["soft_boundary"] = sb
        self.win.log(f"Borde blando {p.cfg['domain']} | {b}: {self.soft.value():g} m")
        self.win.rebuild(estimate_only=True)

    def _apply(self):
        p = self.win.project
        p.cfg["topcut"] = self.topcut.value() or None
        self.win.rebuild()
