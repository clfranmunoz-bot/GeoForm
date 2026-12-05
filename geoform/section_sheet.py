"""Lámina de sección para imprimir: corte vertical del modelo coloreado por unidad, topografía, fallas y
sondajes proyectados, en A4 apaisado a escala 1:N redonda y exacta (sin exageración vertical), con
leyenda, barra de escala gráfica y cajetín. Sin Qt: matplotlib (Figure + PdfPages) con un estilo de
impresión propio, independiente del tema de la GUI (theme.apply_mpl cambia los rcParams globales).
"""
import datetime

import numpy as np
from matplotlib import patheffects, style
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator

from . import scene
from .model import hole_path
from .section2d import hole_traces, section_grid

PAGE = (297.0, 210.0)          # A4 apaisado (mm)
MARGIN = 8.0                   # marco de la lámina (mm)
COLUMN = 218.0                 # borde izquierdo (mm) de la columna de leyenda, escala y cajetín
AREA = (25.0, 25.0, 176.0, 163.0)  # área del corte (x, y, ancho, alto en mm), deja lugar a los rótulos
LABEL = 14.0                   # mm sobre la topografía para los nombres de sondaje
INK, MUTED, FAULT = "#1a1a1a", "#5f6368", "#e11d48"
PRINT = {"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.color": INK, "ytick.color": INK,
         "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "savefig.facecolor": "white",
         "pdf.fonttype": 42}  # texto como TrueType: se puede buscar y copiar en el PDF


def _nice(v, mant=(1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7.5)):
    """Menor número mantisa·10^k ≥ v (escalas 1:N y pasos de grilla redondos)."""
    e = 10.0 ** np.floor(np.log10(v))
    return next(m * e for m in (*mant, 10) if m * e >= v * (1 - 1e-9))


def _n(v):
    """Entero con punto de miles (1.234.567)."""
    return f"{v:,.0f}".replace(",", ".")


def _g(v):
    return f"{v:g}".replace(".", ",")


def _rumbo(az):
    return ("N", "NE", "E", "SE", "S", "SO", "O", "NO")[int((az % 360 + 22.5) // 45) % 8]


def _fit(s, k):
    s = str(s)
    return s if len(s) <= k else s[:k - 1] + "…"


def section_sheet(project, sec, page=None, n=400):
    """Figura de la lámina de una sección {name?, x, y, azimuth, width} de un proyecto con modelo.
    page = (hoja, total) para el cajetín. Guardarla dentro de style.context(["default", PRINT])
    (export_sections_pdf lo hace) para que los rcParams de la GUI no la alteren."""
    with style.context(["default", PRINT]):
        return _sheet(project, sec, page, n)


def _sheet(p, sec, page, n):
    m, (W, Hp) = p.model, PAGE
    fig = Figure(figsize=(W / 25.4, Hp / 25.4), facecolor="white")

    def box(x, y, w, h):  # mm -> fracción de la página
        return [x / W, y / Hp, w / W, h / Hp]

    normal, o, along = scene.section_plane(sec, m.grid.bounds)
    H, E, P = section_grid(m, o, along, n)
    x0 = P[0] * [1, 1, 0]  # extremo izquierdo de la línea (section_grid lleva el punto a la planta)
    hh, shp = H - H[0, 0], H.shape
    t = m.field_at(m.surfaces["Topografía"], P).reshape(shp)  # > 0 bajo la topografía
    top = E[t > 0].max() if (t > 0).any() else E.max()
    y0, dx = E.min(), hh.max()
    # escala 1:N redonda con la que el corte (más LABEL mm sobre la topografía para los nombres de
    # sondaje) cabe en el área; el mismo N en los dos ejes = aspecto 1:1
    N = _nice(1000 * max(dx / AREA[2], (top - y0) / (AREA[3] - LABEL)))
    y1 = top + LABEL * N / 1000
    dy = y1 - y0
    w, h = 1000 * dx / N, 1000 * dy / N
    ax = fig.add_axes(box(AREA[0] + (AREA[2] - w) / 2, AREA[1] + (AREA[3] - h) / 2, w, h))
    ax.set_xlim(0, dx)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")

    # unidades: cada una es la zona donde su campo supera al de todas las demás (bordes suaves, como
    # scene.section_faces), bajo la topografía; las vetas, más delgadas que la grilla, con su campo exacto
    # (como GeoModel.label_at) y encima del resto
    veins = getattr(m, "vein_info", {})
    F = np.stack([m.field_at(m.solids[u], P).reshape(shp) for u in p.units])
    present = []
    for k, u in enumerate(p.units):
        if u in veins:
            d, z = m._vein_field(veins[u], P).reshape(shp), 1.2
        else:
            rest = [j for j, v in enumerate(p.units) if j != k and v not in veins]
            d, z = F[k] - F[rest].max(axis=0, initial=-np.inf), 1.0
        d = np.minimum(d, t)
        if (d > 0).any():
            present.append(u)
            ax.contourf(hh, E, d, levels=[0, np.inf], colors=[scene.unit_color(p, u)], zorder=z)
            ax.contour(hh, E, d, levels=[0], colors=INK, linewidths=0.35, zorder=z + 0.1)
    ax.contour(hh, E, t, levels=[0], colors=INK, linewidths=1.2, zorder=3)
    sym = [Line2D([], [], color=INK, lw=1.2, label="Topografía"),
           Line2D([], [], color=INK, lw=0.35, label="Contacto modelado")]
    for i, (f, fv) in enumerate(zip(m.faults, m.fault_values)):
        v = np.where(t > 0, m.field_at(fv, P).reshape(shp), np.nan)
        if np.nanmin(v) < 0 < np.nanmax(v):
            ax.contour(hh, E, v, levels=[0], colors=FAULT, linewidths=1.4, zorder=3.5)
            sym.append(Line2D([], [], color=FAULT, lw=1.4, label=f.get("name") or f"Falla {i + 1}"))

    # sondajes a menos del ancho, proyectados; color = litología registrada (contraste con el modelo)
    outline = [patheffects.Stroke(linewidth=2.8, foreground=INK), patheffects.Normal()]
    for q, lith in hole_traces(p, x0, normal, sec["width"]):
        ax.plot((q[:, :2] - x0[:2]) @ along[:2], q[:, 2], lw=2.0, solid_capstyle="butt", zorder=4,
                color=scene.unit_color(p, lith) if lith in p.units else "#9e9e9e", path_effects=outline)
    collars = []  # nombre sobre el collar de los sondajes que nacen dentro del ancho
    for hid, (x, y, z, az, dip) in p.collars.items():
        c = hole_path(x, y, z, az, dip, p.surveys.get(hid, []))[1][0]
        hc = (c[:2] - x0[:2]) @ along[:2]
        if abs((c - x0) @ normal) < sec["width"] and 0 <= hc <= dx:
            collars.append((hc, -c[2], hid))
    last = -np.inf
    for hc, zc, hid in sorted(collars):
        if hc - last >= 2.6 * N / 1000:  # sin montar rótulos: al menos 2,6 mm entre uno y otro
            ax.text(hc, zc + 1.2 * N / 1000, hid, rotation=90, ha="center", va="bottom", fontsize=5.5, zorder=5)
            last = hc
    sym.append(Line2D([], [], color="#c8c8c8", lw=2.0, path_effects=outline,
                      label=f"Sondaje a ±{sec['width']:g} m, proyectado\n(color = litología registrada)"))

    # ejes en metros con grilla fina, cota a ambos lados, extremos de la línea con rumbo y coordenadas
    step = _nice(20 * N / 1000, (1, 2, 2.5, 5))  # 20 a 40 mm entre líneas principales
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(MultipleLocator(step))
        a.set_minor_locator(MultipleLocator(step / 5))
    ax.grid(True, which="major", color=INK, alpha=0.3, lw=0.4)
    ax.grid(True, which="minor", color=INK, alpha=0.1, lw=0.3)
    ax.set_axisbelow(False)  # la grilla se ve sobre las unidades
    ax.tick_params(which="both", direction="out", right=True, labelright=True, labelsize=7)
    ax.tick_params(which="minor", length=1.5)
    ax.set_xlabel("Distancia a lo largo de la sección (m)", fontsize=8)
    ax.set_ylabel("Cota (m)", fontsize=8)
    a = float(sec["azimuth"])
    for xa, ha, bearing, pt in ((0, "left", a + 180, x0), (1, "right", a, x0 + along * dx)):
        ax.annotate(_rumbo(bearing), (xa, 1), xycoords="axes fraction", xytext=(0, 11), textcoords="offset points",
                    ha=ha, va="bottom", fontsize=12, fontweight="bold")
        ax.annotate(f"X {_n(pt[0])} · Y {_n(pt[1])}", (xa, 1), xycoords="axes fraction", xytext=(0, 3),
                    textcoords="offset points", ha=ha, va="bottom", fontsize=6.5, color=MUTED)

    # columna derecha: título, leyendas, escala gráfica y cajetín
    cx, name = COLUMN + 4, sec.get("name") or "Sección"
    fig.text(cx / W, 196 / Hp, _fit(name, 19), fontsize=13, fontweight="bold", va="top")
    fig.text(cx / W, 189 / Hp, _fit(p.cfg["name"], 36), fontsize=8, color=MUTED, va="top")
    leg = fig.legend([Patch(facecolor=scene.unit_color(p, u), edgecolor=INK, lw=0.4) for u in present], present,
                     loc="upper left", bbox_to_anchor=(cx / W, 180 / Hp), title="Unidades", alignment="left",
                     ncols=1 if len(present) <= 12 else 2, frameon=False, fontsize=7.5, title_fontsize=8,
                     handlelength=2.2, handleheight=1.2, borderaxespad=0, borderpad=0)
    leg.get_title().set_fontweight("bold")
    sl = fig.legend(handles=sym, loc="lower left", bbox_to_anchor=(cx / W, 82 / Hp), title="Símbolos",
                    alignment="left", frameon=False, fontsize=7, title_fontsize=8, handlelength=2.2,
                    borderaxespad=0, borderpad=0)
    sl.get_title().set_fontweight("bold")
    L = _nice(30 * N / 1000, (1, 2, 2.5, 5))  # barra de 30 a 60 mm
    sb = fig.add_axes(box(cx, 68, 1000 * L / N, 2.2))
    sb.set_xlim(0, L)
    sb.set_ylim(0, 1)
    sb.set_axis_off()
    for i in range(4):
        sb.add_patch(Rectangle((i * L / 4, 0), L / 4, 1, facecolor=INK if i % 2 == 0 else "white", edgecolor=INK,
                               lw=0.5, clip_on=False))  # el borde cae justo en los límites de los ejes
    for v in (0, L / 4, L / 2, L):
        sb.text(v, -0.7, _g(v) + (" m" if v == L else ""), ha="center", va="top", fontsize=6.5)
    sb.text(0, 1.9, f"Escala 1:{_n(N)}", fontsize=8, fontweight="bold", va="bottom")

    rows = [("Proyecto", p.cfg["name"]), ("Sección", name), ("Punto", f"X {_n(o[0])} · Y {_n(o[1])}"),
            ("Azimut línea", f"{a % 360:.0f}° ({_rumbo(a + 180)}–{_rumbo(a)}) · vista al {_rumbo(a - 90)}"),
            ("Ancho proyección", f"±{sec['width']:g} m de la sección"),
            ("Escala", f"1:{_n(N)} (A4 al 100 %)"), ("Exag. vertical", "ninguna (1:1)"),
            ("Fecha", datetime.date.today().isoformat()), ("Hoja", f"{page[0]} de {page[1]}" if page else "1 de 1")]
    nr = len(rows) + 1
    tb = fig.add_axes(box(COLUMN, MARGIN, PAGE[0] - MARGIN - COLUMN, 5.2 * nr))
    tb.set_xlim(0, 1)
    tb.set_ylim(0, nr)
    tb.set_axis_off()
    tb.add_patch(Rectangle((0, nr - 1), 1, 1, facecolor="#eeeeee", edgecolor="none"))
    tb.text(0.04, nr - 0.5, "GeoForm · lámina de sección geológica", fontsize=8, fontweight="bold", va="center")
    for j, (k, v) in enumerate(rows):
        y = nr - 1.5 - j
        tb.text(0.04, y, k, fontsize=6.5, color=MUTED, va="center")
        tb.text(0.40, y, _fit(v, 24 if j < 2 else 28), fontsize=7.5 if j < 2 else 7, va="center",
                fontweight="bold" if j < 2 else "normal")
    for j in range(1, nr):
        tb.axhline(j, color=INK, lw=0.6 if j == nr - 1 else 0.3)
    tb.plot([0.37, 0.37], [0, nr - 1], color=INK, lw=0.3)
    fig.add_artist(Rectangle((MARGIN / W, MARGIN / Hp), 1 - 2 * MARGIN / W, 1 - 2 * MARGIN / Hp,
                             transform=fig.transFigure, fill=False, lw=0.9, edgecolor=INK))
    fig.add_artist(Line2D([COLUMN / W] * 2, [MARGIN / Hp, 1 - MARGIN / Hp], transform=fig.transFigure, lw=0.6, color=INK))
    fig.add_artist(Line2D([COLUMN / W, 1 - MARGIN / W], [(MARGIN + 5.2 * nr) / Hp] * 2, transform=fig.transFigure,
                          lw=0.9, color=INK))
    return fig


def export_sections_pdf(project, sections, path):
    """PDF con una lámina por sección (una página cada una) -> nº de páginas."""
    with style.context(["default", PRINT]), \
            PdfPages(path, metadata={"Title": f"Secciones · {project.cfg['name']}", "Creator": "GeoForm"}) as pdf:
        for i, sec in enumerate(sections, 1):
            pdf.savefig(section_sheet(project, sec, (i, len(sections))))
        return pdf.get_pagecount()


def demo():
    """Láminas del demo: aspecto 1:1 y escala 1:N reales, una entrada de leyenda por unidad del corte
    con su color, relleno del color de la unidad que da el modelo en ese punto, tema de la GUI sin
    efecto y PDF de 3 páginas."""
    import io
    import os
    import re
    import tempfile

    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_hex
    from scipy.ndimage import distance_transform_edt

    from . import theme
    from .project import demo_project

    p = demo_project().load()
    p.log = lambda *_: None
    p.build(estimate=False)
    m, b = p.model, p.model.grid.bounds
    secs = [{"name": "E-O central", **p.cfg["section"]},  # corta el pórfido y la falla
            {"name": "S-01", "x": None, "y": None, "azimuth": 45.0, "width": 25.0},  # más ancha que alta
            {"name": "N-S", "x": None, "y": None, "azimuth": 160.0, "width": 40.0}]  # también corta la veta
    for k, sec in enumerate(secs, 1):
        fig = section_sheet(p, sec, (k, len(secs)))
        ax = fig.axes[0]
        with style.context(["default", PRINT]):
            FigureCanvasAgg(fig).draw()
        # 1:1 de verdad: 100 m en distancia y 100 m en cota miden lo mismo, y en A4 miden 100 m / N
        N = float(re.search(r"1:([\d.]+)", fig.axes[1].texts[-1].get_text()).group(1).replace(".", ""))
        (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (100, 100)])
        assert ax.get_aspect() == 1.0 and np.isclose(x1 - x0, y1 - y0, rtol=1e-6), (x1 - x0, y1 - y0)
        assert np.isclose((x1 - x0) / fig.dpi * 0.0254 * N, 100.0, rtol=1e-3), N
        # leyenda: las unidades que corta el plano (caras de scene.section_faces), con sus colores
        normal, o, along = scene.section_plane(sec, b)
        units = [t.get_text() for t in fig.legends[0].get_texts()]
        assert units == [u for u, _ in scene.section_faces(p, normal, o)], units
        assert [to_hex(h.get_facecolor()) for h in fig.legends[0].legend_handles] == [scene.unit_color(p, u) for u in units]
        # relleno: en el punto más interior de cada unidad según GeoModel.label_at, el color de esa unidad
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        Hs, Es, Ps = section_grid(m, o, along, 120)
        lab = m.label_at(Ps).reshape(Hs.shape)
        for u in units:
            dist = distance_transform_edt(np.pad(lab == p.units.index(u), 1))[1:-1, 1:-1]
            if dist.max() < 4:  # unidad delgada en el corte (cobertura, veta)
                continue
            i, j = np.unravel_index(dist.argmax(), dist.shape)
            px, py = ax.transData.transform((Hs[i, j] - Hs[0, 0], Es[i, j]))
            r, c = int(round(img.shape[0] - py)), int(round(px))
            vals, cnt = np.unique(img[r - 4:r + 5, c - 4:c + 5].reshape(-1, 3), axis=0, return_counts=True)
            assert to_hex(vals[cnt.argmax()] / 255) == scene.unit_color(p, u), (sec["name"], u)
        assert "Escala" in [t.get_text() for t in fig.axes[2].texts] and f"{k} de 3" in [t.get_text() for t in fig.axes[2].texts]

    # el tema de la GUI (rcParams globales) no cambia la lámina
    def png(sec):
        buf = io.BytesIO()
        with style.context(["default", PRINT]):
            section_sheet(p, sec).savefig(buf, format="png", dpi=50)
        return buf.getvalue()

    plain = png(secs[0])
    with matplotlib.rc_context():
        theme.apply_mpl()
        assert png(secs[0]) == plain
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "secciones.pdf")
        assert export_sections_pdf(p, secs, path) == 3
        with open(path, "rb") as fh:
            data = fh.read()
        assert data.startswith(b"%PDF") and len(data) > 20_000, len(data)
        assert len(re.findall(rb"/Type\s*/Page\b", data)) == 3
    print(f"section_sheet: OK  3 láminas, {units}, PDF de {len(data) / 1024:.0f} kB")


if __name__ == "__main__":
    demo()
