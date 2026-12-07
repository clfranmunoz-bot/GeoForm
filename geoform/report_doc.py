"""Informe técnico del proyecto en PDF (páginas carta) y en HTML autocontenido. Sin Qt.

Una sola pasada (`_content`) arma los bloques del informe (portada, indicadores, parámetros, tablas y
gráficos) con lo que el proyecto ya calculó: volume_report, grade_tonnage, classification, validation,
xval, vario, comp, swath, sim_percentiles y pit. `export_pdf` los maqueta con matplotlib (Figure sin
pyplot + PdfPages) y `export_html` los escribe en un único archivo con CSS en línea, tablas HTML y
gráficos PNG en base64. Lo que el proyecto no tiene (leyes, dominio, bloques, pit, simulación) no aparece.
Los números usan los mismos formatos que Project.report().
"""
import base64
import datetime
import html
import io
import re
import textwrap
from collections import defaultdict

import numpy as np

from . import scene, theme

PAGE_W, PAGE_H = 8.5, 11.0       # carta vertical (pulgadas)
MX, TOP, BOTTOM = 0.75, 1.0, 10.15  # margen lateral; el contenido va de TOP a BOTTOM (pulgadas desde arriba)
W = PAGE_W - 2 * MX
GAP = 0.3                        # entre tablas o gráficos de una misma fila
ROW = 0.235                      # alto de fila de tabla
CH = 0.066                       # ancho medio de un carácter a 8 pt (para repartir columnas)
CLASS_COLORS = {"Medido": theme.SERIES[6], "Indicado": theme.AMBER, "Inferido": theme.RED}
MODELS = {"spherical": "Esférico", "exponential": "Exponencial", "gaussian": "Gaussiano", "hole_effect": "Efecto hoyo"}
METHODS = {"kriging": "Kriging ordinario", "simple_kriging": "Kriging simple", "universal_kriging": "Kriging universal (deriva lineal)","idw": "Inverso de la distancia", "nearest": "Vecino más cercano"}
MONTHS = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre")
SWATH = (("Este X", 25), ("Norte Y", 25), ("Elevación Z", 20))  # franjas (m) como en la pestaña Estadística
RC = {"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
      "font.size": 8, "axes.titlesize": 8.5, "axes.titlepad": 6, "axes.labelsize": 7.5,
      "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.pad": 3, "ytick.major.pad": 3,
      "legend.fontsize": 6.5, "lines.linewidth": 1.5, "lines.markersize": 3.5, "pdf.fonttype": 42}


def _style():
    """Estilo de la app (theme) con fondo blanco y tipografía de impresión; usar dentro de rc_context."""
    import matplotlib

    theme.apply_mpl()
    matplotlib.rcParams.update(RC)


def _today():
    d = datetime.date.today()
    return f"{d.day} de {MONTHS[d.month - 1]} de {d.year}"


def _table(title, headers, rows, colors=None, align=None):
    return {"title": title, "headers": headers, "rows": rows, "colors": colors,
            "align": align or "l" + "r" * (len(headers) - 1)}


def _panel(fn, w=1.0, l=0.62, r=0.15, b=0.45, t=0.42, nat=None):
    """Gráfico: fn(ax), peso en el ancho de su fila, márgenes internos (pulgadas) para rótulos y, si va en una
    fila de tablas, su ancho natural `nat` (pulgadas)."""
    return {"fn": fn, "w": w, "l": l, "r": r, "b": b, "t": t, "nat": nat}


def _n(k, word):
    return f"{k} {word}{'' if k == 1 else 's'}"


def _problem_types(problems):
    """[(tipo, tabla, casos, sondajes, ejemplos)]: el tipo es el mensaje sin sus números (filas, metros)."""
    g = defaultdict(list)
    for h, tab, line, msg in problems:
        g[(re.sub(r"-?\d+(?:\.\d+)?", "…", msg), tab)].append((h, line))
    return [(t, tab, len(v), len({h for h, _ in v}), ", ".join(f"{h} fila {line}" for h, line in v[:2]))
            for (t, tab), v in sorted(g.items(), key=lambda kv: -len(kv[1]))]


# -- contenido ------------------------------------------------------------------------------
def _content(p):
    """Bloques del informe, en orden: ('cover'|'h'|'kpis'|'params'|'toc'|'section'|'tables'|'charts'|'note', ...)."""
    from .estimation import stats, swath

    c, el, un, dom = p.cfg, p.cfg["element"], p.cfg["unit"], p.cfg["domain"]
    elu = f"{el} ({un})"
    rep = p.volume_report()
    gt = p.grade_tonnage()
    cls = p.classification() if gt else []
    tot, per = p.validation()
    problems = getattr(p, "problems", None) or []
    v = p.vario
    nint = sum(len(x) for x in p.intervals.values())
    est = p.comp is not None
    vol_units = sum(x for u, x, _ in rep if u in p.units)  # los volúmenes entre superficies se solapan con unidades

    # 1 · portada / resumen
    out = [("cover", "Informe técnico", c["name"],
            f"Modelo geológico y estimación de recursos de {el}" if gt else
            f"Modelo geológico y estadística de leyes de {el}" if est else "Modelo geológico",
            _today() + (f"  ·  {elu} en el dominio {dom}" if est and dom else ""))]
    cards = [("Sondajes", f"{len(p.collars)}", f"{nint:,} intervalos litológicos", theme.TEXT),
             ("Volumen modelado", f"{vol_units / 1e6:,.0f} Mm³", f"{len(p.units)} unidades", theme.TEXT),
             ("Validación en sondajes", f"{tot:.1%}", "metros de sondaje que coinciden con el modelo",
              theme.ACCENT if tot >= 0.9 else theme.AMBER)]
    if gt:
        row = gt[min(3, len(gt) - 1)]  # misma ley de corte que la pestaña Recursos
        cut = f"{row[0]:g}{chr(160)}{un}"  # espacio duro: el número no se separa de su unidad al partir la línea
        cards += [(f"Recurso ≥ {row[0]:g} {un} {el}", f"{row[1] / 1e6:,.1f} Mt", f"dominio {dom}", theme.ACCENT),
                  ("Ley media", f"{row[2]:.3f} {un}", f"{el} sobre la ley de corte {cut}", theme.AMBER),
                  (f"{el} contenido", f"{row[3] / 1e3:,.0f} kt", f"metal fino sobre la ley de corte {cut}",
                   theme.TEXT)]
    if p.sims is not None:
        lo, mid, hi = p.sim_percentiles()
        cards.append((f"SGS · t ≥ {p.sims[0]:g} {un}", f"{mid / 1e6:,.1f} Mt",
                      f"P10 {lo / 1e6:,.1f} – P90 {hi / 1e6:,.1f} Mt · {len(p.sims[1])} realizaciones", theme.SERIES[3]))
    if p.pit is not None:
        s = p.pit[1]
        cards.append(("Pit óptimo", f"{s['t_mineral'] / 1e6:,.1f} Mt",
                      f"razón E/M {s['razon']:.2f} · US$ {s['valor'] / 1e6:,.0f} M", theme.SERIES[1]))
    out += [("h", "Indicadores principales"), ("kpis", cards)]

    intr, veins = c["intrusions"], p.units[len(p.strat) + len(c["intrusions"]):]
    pairs = [("Unidades", f"{len(p.units)}: {_n(len(p.strat), 'estrato')}, {_n(len(intr), 'intrusivo')}, "
                          f"{_n(len(veins), 'veta')}"),
             ("Fallas", f"{len(c['faults'])}"), ("Celda del modelo", f"{c['cell']:g} m"),
             ("Tendencia de los RBF", "cuadrática" if c["drift"] == "quadratic" else "lineal")]
    if c.get("interpolant") == "spheroidal":
        rg = c.get("interpolant_range") or 0
        pairs.append(("Interpolante", f"Esferoidal, alcance {f'{rg:g} m' if rg else 'automático'}"))
    if c["faults"]:
        ff = c.get("fault_filter", 0)
        pairs.append(("Filtro en fallas", f"{ff:g} m" if ff else "sin filtro"))
    if est:
        vc, sc = c["variogram"], c["search"]
        r3 = v.range_major * v.aniso_ratios
        st2 = [(s[-2], s[-1]) for s in v.structures] if len(v.structures) > 1 else []  # [(meseta parcial, alcance)]
        radii = "sin límite de radio" if not sc["radii"] else "radios " + " / ".join(
            "∞" if r >= 1e9 else f"{r:g}" for r in sc["radii"]) + " m"
        pairs += [("Elemento", elu), ("Dominio", dom or "todas las unidades"),
                  ("Compósito", f"{c['composite']:g} m"),
                  ("Top-cut", f"{c['topcut']:g} {un}" if c["topcut"] else "sin top-cut"),
                  ("Variograma", f"{MODELS[v.model_type]}, {'manual' if vc['mode'] == 'manual' else 'ajuste automático'}"),
                  ("Nugget / meseta", f"{v.nugget:.4f} / {v.sill:.4f}"),
                  ("Alcances", " / ".join(f"{r:.0f}" for r in r3)
                   + (" m (mayor/semi/menor, la más larga)" if st2 else " m (mayor / semi / menor)")),
                  ("Orientación", f"az. {vc['bearing']:g}° · inm. {vc['plunge']:g}° · giro {vc['dip']:g}°")]
        if st2:
            pairs.append(("Estructuras", " + ".join(f"{s:.4f} a {r:.0f} m" for s, r in st2)))  # meseta parcial a alcance
        if dom:
            pairs += [("Bloque", " × ".join(f"{b:g}" for b in c["block"]) + " m"),
                      ("Método", METHODS.get(c["method"], c["method"])),
                      ("Búsqueda", f"{sc['min']}–{sc['max']} compósitos, {radii}")]
            if c["soft_boundary"]:
                pairs.append(("Borde blando", ", ".join(f"{u} {m:g} m" for u, m in c["soft_boundary"].items())))
            if c["smu"] != [1, 1, 1]:
                pairs.append(("SMU", " × ".join(map(str, c["smu"])) + " bloques"))
    out += [("h", "Parámetros"), ("params", pairs), ("toc",)]

    # 2 · modelo geológico
    n_sec = 1
    parts = [f"Modelo implícito de {len(p.units)} unidades en una grilla de {c['cell']:g} m, construido con "
             f"{len(p.collars)} sondajes ({nint:,} intervalos). Estratigrafía de techo a base: {', '.join(p.strat)}"]
    parts += [f"intrusivos: {', '.join(intr)}"] if intr else []
    parts += [f"vetas: {', '.join(veins)}"] if veins else []
    parts += [_n(len(c["faults"]), "falla")] if c["faults"] else []
    out.append(("section", f"{n_sec} · Modelo geológico", "; ".join(parts) + ". Volumen por conteo de celdas (las "
                "vetas por su malla cerrada) y tonelaje con la densidad de cada unidad (2.6 t/m³ si no se indica).", False))

    def kind(u):
        if u in p.strat:
            return "Estrato, base erosiva" if c["contacts"].get(u) == "erosion" else "Estrato"
        return "Intrusivo" if u in intr else "Veta" if u in p.units else "Volumen entre superficies"

    out.append(("tables", [_table("Volúmenes y tonelajes por unidad",
                                  ["Unidad", "Tipo", "Volumen (m³)", "Densidad (t/m³)", "Tonelaje (t)"],
                                  [(u, kind(u), f"{x:,.0f}", f"{p.density(u):.2f}", f"{t:,.0f}") for u, x, t in rep],
                                  [scene.unit_color(p, u) for u, _, _ in rep], "llrrr")]))

    def bar_units(ax):
        names = [u for u, _, _ in rep][::-1]
        tons = [t / 1e6 for _, _, t in rep][::-1]
        bars = ax.barh(names, tons, color=[scene.unit_color(p, u) for u in names], height=0.62)
        ax.bar_label(bars, labels=[f"{t:,.1f}" for t in tons], padding=3, color=theme.TEXT2, fontsize=6.5)
        ax.set_title("Tonelaje por unidad (Mt)", loc="left")
        ax.set_xlim(0, max(tons) * 1.22 or 1)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)

    out.append(("charts", 3.55, [_panel(bar_units, 0.8, l=0.85, b=0.35), _panel(_section_fn(p), 1.35, l=0.55, b=0.75)],
                "Izquierda: tonelaje por unidad. Derecha: perfil vertical del modelo (el del Perfil 2D) coloreado por "
                "unidad, con los sondajes a menos del ancho de proyección y las fallas en rojo; escala 1:1."))
    if c["faults"]:
        from .geomodel import fault_throw

        tf = _table("Fallas", ["Falla", "Dir. de manteo", "Manteo", "Geometría", "Afecta a"],
                    [(f["name"], f"{f['dip_direction']:g}°", f"{f['dip']:g}°",
                      f"curva por {len(f['points'])} puntos" if len(f.get("points") or []) >= 3 else "plana",
                      ", ".join(f.get("affects") or []) or "todas") for f in p.model.faults], align="lrrll")
        # una tabla por falla con los números y formatos de FALLAS en Project.report() («—» = no lo desplaza)
        tt = [_table(f"Salto vertical · {f['name']}", ["Techo de", "Salto (m)", "RIQ (m)", "Col."],
                     [(k.removeprefix("Techo "), "—", "", "") if t is None else
                      (k.removeprefix("Techo "), f"{t[0]:.1f}", f"{t[1]:.1f}", f"{t[2]}")
                      for k, t in fault_throw(p.model, i).items()]) for i, f in enumerate(p.model.faults)]
        # al lado de la de fallas si caben sin acortar textos (_Pages.table acorta pasado 1,2 × su ancho); si no, debajo
        side = sum(_widths(tf)) + max(sum(_widths(t)) for t in tt) <= 1.2 * (W - GAP)
        out += [("tables", [tf, tt])] if side else [("tables", [tf]), ("tables", [tt])]

    # 3 · datos y estimación
    if est:
        n_sec += 1
        raw = getattr(p, "comp_raw", p.comp[1])
        st = stats(raw)
        tc = f"; top-cut {c['topcut']:g} {un} ({int((raw > c['topcut']).sum())} compósitos recortados)" if c["topcut"] else ""
        txt = (f"{len(raw):,} compósitos de {c['composite']:g} m de {el} en {('el dominio ' + dom) if dom else 'todas las unidades'}"
               f"{tc}. Variograma {MODELS[v.model_type].lower()} "
               f"({'manual' if c['variogram']['mode'] == 'manual' else 'ajuste automático'}) sobre los compósitos con top-cut.")
        txt += (f" Bloques estimados por {METHODS.get(c['method'], c['method']).lower()}; los swath comparan la media de "
                "compósitos y de bloques por franjas." if p.blocks is not None else
                " Sin dominio de estimación definido: no hay modelo de bloques ni recursos.")
        soft = getattr(p, "soft_comp", None) if p.blocks is not None else None
        if soft:
            txt += (" Borde blando: a los datos de los bloques se suman " + ", ".join(
                f"{k:,} compósitos de {u} a ≤ {c['soft_boundary'][u]:g} m del contacto" for u, k in soft.items())
                + f" ({p.n_est:,} datos de estimación en total; el variograma usa solo los del dominio).")
        out.append(("section", f"{n_sec} · Datos y estimación", txt, False))
        out.append(("tables", [_table(f"Estadística de compósitos · {elu}" + (" · antes del top-cut" if c["topcut"] else ""),
                                      list(st), [tuple(f"{x:,}" if k == "n" else f"{x:.3f}" for k, x in st.items())])]))

        def hist(ax):
            nb = ax.hist(raw, bins=40, color=theme.SERIES[0], alpha=0.85)[0]
            for k, col in (("P95", theme.SERIES[2]), ("P99", theme.SERIES[3])):
                ax.axvline(st[k], color=col, ls="--", lw=1, label=f"{k} = {st[k]:.3f}")
            if c["topcut"]:
                ax.axvline(c["topcut"], color=theme.RED, lw=1.6, label=f"Top-cut = {c['topcut']:g}")
            ax.set_ylim(0, nb.max() * 1.35)  # aire arriba para la leyenda
            ax.set_title(f"Histograma de compósitos\n{len(raw):,} de {c['composite']:g} m", loc="left")
            ax.set_xlabel(elu)
            ax.set_ylabel("Frecuencia")
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=theme.BORDER, framealpha=0.95)

        def vario(ax):
            h, g, n = v.omni
            r3 = v.range_major * v.aniso_ratios
            rr = [r for _s, r in st2] or [r3[0]]  # alcance de cada estructura (una sola: el mayor de siempre)
            hmax = max(h.max() if len(h) else 0.0, *rr) * 1.1
            if len(h):
                ax.scatter(h, g, s=5 + 35 * n / n.max(), color=theme.SERIES[0], alpha=0.85, edgecolors="none",
                           label="Experimental", zorder=3)
            hh = np.linspace(hmax / 400, hmax, 400)
            ax.plot(hh, v.sill - v.cov(hh), color=theme.SERIES[1], label=f"Modelo {MODELS[v.model_type].lower()}")
            ax.axhline(v.var, color=theme.TEXT2, lw=0.8, ls=(0, (1, 2)), label="Varianza")
            for r in rr:
                ax.axvline(r, color=theme.SERIES[1], lw=0.8, ls=(0, (2, 3)))
            ax.set_xlim(0, hmax)
            ax.set_ylim(bottom=0)
            ax.set_title(f"Variograma (omnidireccional)\nnugget {v.nugget:.3f} · meseta {v.sill:.3f} · "
                         f"{' + '.join(f'{r:.0f}' for r in rr)} m", loc="left")
            iso = np.allclose(v.aniso_ratios, 1)
            ax.set_xlabel("Distancia h (m)" if iso else "Distancia equivalente al eje mayor (m)")
            ax.set_ylabel("γ(h)")
            ax.legend(loc="lower right")

        row = [_panel(hist), _panel(vario)]
        if p.xval is not None:
            def xval(ax):
                real, e, m = p.xval
                lim = [min(real.min(), e.min(), 0), max(real.max(), e.max()) * 1.05]
                ax.scatter(real, e, s=5, color=theme.SERIES[1], alpha=0.55, edgecolors="none")
                ax.plot(lim, lim, color=theme.TEXT2, lw=0.9, ls="--")
                ax.set_xlim(lim)
                ax.set_ylim(lim)
                ax.text(0.04, 0.96, f"R {m['R']:.2f}\nsesgo {m['sesgo']:+.3f}\nRMSE {m['RMSE']:.3f}", va="top",
                        transform=ax.transAxes, fontsize=7, color=theme.TEXT2, linespacing=1.4,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
                ax.set_title(f"Validación cruzada\n{len(real)} compósitos", loc="left")
                ax.set_xlabel(f"Real {elu}")
                ax.set_ylabel("Estimado")
            row.append(_panel(xval))
        out.append(("charts", 3.0, row, "Histograma de compósitos con percentiles 95 y 99, variograma experimental "
                    "(punto proporcional al nº de pares) con el modelo ajustado" +
                    (", y validación cruzada (dejar uno fuera, compósitos al azar): estimado contra real con la recta 1:1."
                     if p.xval is not None else ".")))
        if p.blocks is not None:
            def swath_fn(i, name, wd):
                def f(ax):
                    cc, mc, mb, n = swath(*p.comp, p.blocks, i, wd)
                    ax.bar(cc, n / max(n.max(), 1) * np.nanmax(mc) * 0.4, width=wd * 0.8, color=theme.TEXT3, alpha=0.3,
                           label="nº compósitos")
                    ax.plot(cc, mc, "o-", color=theme.SERIES[0], label="Compósitos")
                    ax.plot(cc, mb, "s-", color=theme.SERIES[2], label="Bloques")
                    ax.set_title(f"Swath {name} · {wd} m", loc="left")
                    ax.set_xlabel(f"{name} (m)")
                    ax.set_ylabel(elu if i == 0 else "")
                    if i == 1:  # una leyenda para la fila, bajo el gráfico del medio
                        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=3)
                return f
            out.append(("charts", 2.75, [_panel(swath_fn(i, n, w), t=0.3, b=0.72) for i, (n, w) in enumerate(SWATH)],
                        "Swath plots: media de compósitos (con top-cut) y de bloques por franjas del ancho indicado; barras "
                        "grises = nº de compósitos por franja (escala relativa)."))

    # 4 · recursos
    if gt:
        n_sec += 1
        d, b = p.density(dom), c["block"]
        smu = "" if c["smu"] == [1, 1, 1] else f", curva ley-tonelaje sobre SMU de {'×'.join(map(str, c['smu']))} bloques (dilución)"
        out.append(("section", f"{n_sec} · Recursos", f"Bloques de {b[0]:g} × {b[1]:g} × {b[2]:g} m dentro de {dom}, "
                    f"densidad {d:g} t/m³{smu}. Los bloques sin estimar (menos muestras que el mínimo dentro del "
                    "elipsoide de búsqueda) quedan fuera. Metal en toneladas de " + el + ". La clasificación combina "
                    "varianza de kriging, distancia a los compósitos y número de sondajes (criterio simplificado, no "
                    "reemplaza el juicio de una persona competente).", False))
        right = [_table("Clasificación (corte 0)", ["Categoría", "Toneladas", "Ley media", "Metal (t)"],
                        [(n, f"{t:,.0f}", f"{g:.3f}", f"{m:,.0f}") for n, t, g, m in cls],
                        [CLASS_COLORS[n] for n, *_ in cls])]
        if p.sims is not None:
            lo, mid, hi = p.sim_percentiles()
            right.append(_table(f"Simulación SGS · toneladas ≥ {p.sims[0]:g} {un}",
                                ["Realizaciones", "P10 (t)", "P50 (t)", "P90 (t)"],
                                [(f"{len(p.sims[1])}", f"{lo:,.0f}", f"{mid:,.0f}", f"{hi:,.0f}")], align="rrrr"))
        out.append(("tables", [_table(f"Ley-tonelaje · {dom}", [f"Corte {el} {un}", "Toneladas", "Ley media", "Metal (t)"],
                                      [(f"{x:.2f}", f"{t:,.0f}", f"{g:.3f}", f"{m:,.0f}") for x, t, g, m in gt],
                                      align="rrrr"), right]))

        def gt_curve(ax):
            cc, t = [r[0] for r in gt], [r[1] / 1e6 for r in gt]
            ax.fill_between(cc, t, color=theme.SERIES[0], alpha=0.12)
            ax.plot(cc, t, "o-", color=theme.SERIES[0])
            ax.set_xlabel(f"Ley de corte {elu}")
            ax.set_ylabel("Toneladas (Mt)", color=theme.SERIES[0])
            ax.set_ylim(bottom=0)
            a2 = ax.twinx()
            a2.plot(cc, [r[2] for r in gt], "s-", color=theme.SERIES[2])
            a2.set_ylabel(f"Ley media ({un})", color=theme.SERIES[2])
            a2.grid(False)
            a2.spines["right"].set_visible(True)
            ax.set_title(f"Curva ley-tonelaje · {dom}", loc="left")

        def cls_bars(ax):
            rows = cls[::-1]
            t = [r[1] / 1e6 for r in rows]
            bars = ax.barh([r[0] for r in rows], t, color=[CLASS_COLORS[r[0]] for r in rows], height=0.6)
            ax.bar_label(bars, labels=[f"{x:,.1f} Mt · {r[2]:.2f} {un}" for x, r in zip(t, rows)], padding=3,
                         color=theme.TEXT2, fontsize=6.5)
            ax.set_xlim(0, max(max(t) * 1.6, 1e-6))
            ax.set_xlabel("Mt")
            ax.grid(axis="y", visible=False)
            ax.spines["left"].set_visible(False)
            ax.set_title("Clasificación (corte 0)", loc="left")

        out.append(("charts", 2.5, [_panel(gt_curve, 1.25, r=0.6, t=0.32), _panel(cls_bars, 1, l=0.75, t=0.32)],
                    "Toneladas y ley media sobre cada ley de corte; tonelaje y ley media por categoría."))
        ind, row = p.indicator_probs(), []
        if ind:  # mismos números que la sección KRIGING DE INDICADORES de Project.report()
            bt = float(np.prod(b)) * d
            row.append(_table("Kriging de indicadores · P(ley ≥ corte) por bloque",
                              [f"Corte {el} {un}", "P media", "Bloques P ≥ 0,5", "Proporción", "t con P ≥ 0,5"],
                              [(f"{x:.2f}", f"{np.nanmean(q):.2f}", f"{int((q >= 0.5).sum()):,}",
                                f"{(q >= 0.5).sum() / max(np.isfinite(q).sum(), 1):.1%}", f"{(q >= 0.5).sum() * bt:,.0f}")
                               for x, q in ind], align="rrrrr"))
        if p.grade_shells:  # como ENVOLVENTES DE LEY de Project.report()
            gst = getattr(p, "grade_shell_stats", {})
            row.append(_table("Envolventes de ley (indicador)",
                              [f"Corte {el} {un}", "Volumen (m³)", "Toneladas", "Ley media", "Metal (t)", "% con ley"],
                              [(f"{x:.2f}", f"{vol:,.0f}") + ((f"{gst[x]['t']:,.0f}", f"{gst[x]['ley']:.3f}",
                                                                f"{gst[x]['metal']:,.0f}", f"{gst[x]['frac_ley']:.1%}")
                                                               if x in gst else ("—",) * 4)
                               for x, (_f, vol, _m) in p.grade_shells.items()], align="rrrrrr"))
        if row:
            out.append(("tables", row))
        if p.pit is not None:
            from .pit import DEFAULTS as PIT

            s, k = p.pit[1], {**PIT, **c["pit"]}
            out.append(("tables", [
                _table("Pit óptimo (clausura máxima)", ["Resultado", "Valor"],
                       [("Mineral (t)", f"{s['t_mineral']:,.0f}"), (f"Ley media ({un})", f"{s['ley']:.3f}"),
                        ("Estéril (t)", f"{s['t_esteril']:,.0f}"), ("Razón E/M", f"{s['razon']:.2f}"),
                        ("Valor (US$)", f"{s['valor']:,.0f}")]),
                _table("Parámetros económicos del pit", ["Parámetro", "Valor"],
                       [(f"Precio (US$/t {el})", f"{k['price']:,.0f}"), ("Recuperación", f"{k['recovery']:.0%}"),
                        ("Costo mina (US$/t)", f"{k['mine_cost']:g}"), ("Costo planta (US$/t)", f"{k['proc_cost']:g}"),
                        ("Bloque del pit (m)", f"{k['block']:g}")])]))

    # sondajes planificados (planning.prognosis), si hay
    if c["planned_holes"]:
        from .planning import prognosis

        n_sec += 1
        out.append(("section", f"{n_sec} · Sondajes planificados", "Pronóstico de cada sondaje propuesto, trazado "
                    "desde su collar sobre el modelo (cada 1 m): metros en el dominio y ley media de los bloques "
                    "estimados que atraviesa en él.", True))
        rs = [(h, prognosis(p, h)) for h in c["planned_holes"]]
        out.append(("tables", [_table("Sondajes planificados",
                                      ["Sondaje", "Collar X / Y / cota (m)", "Az. / inc. / largo",
                                       f"m en {dom or 'dominio'}", f"Ley {el} ({un})"],
                                      [(str(h["name"]), " / ".join(f"{x:,.0f}" for x in r["collar"]),
                                        f"{h['azimuth']:g}° / {h['dip']:g}° / {h['length']:g} m", f"{r['dominio']:.0f}",
                                        f"{r['ley']:.3f}" if np.isfinite(r["ley"]) else "—") for h, r in rs],
                                      align="llrrr")]))

    # 5 · validación en sondajes (sigue en la misma página si cabe)
    n_sec += 1
    out.append(("section", f"{n_sec} · Validación en sondajes", f"Fracción de los metros de sondaje cuya unidad en el "
                f"modelo coincide con la registrada: {tot:.1%} en total. " +
                (f"La validación de la base de sondajes encontró {len(problems)} problemas (resumen por tipo abajo); "
                 "los sondajes fuera de collars y los intervalos con hasta ≤ desde se omitieron del modelo."
                 if problems else "La validación de la base de sondajes no encontró problemas en collars, surveys, "
                 "intervalos ni leyes."), True))

    def val_bars(ax):
        names = list(per)[::-1]
        x = [per[u] * 100 for u in names]
        bars = ax.barh(names, x, color=[scene.unit_color(p, u) for u in names], height=0.6)
        ax.bar_label(bars, labels=[f"{per[u]:.1%}" for u in names], padding=3, color=theme.TEXT2, fontsize=6.5)
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("% de metros que coinciden")
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)

    # la tabla con un gráfico al lado (panel con ancho natural en pulgadas)
    out.append(("tables", [_table("Acierto por unidad", ["Unidad", "Metros que coinciden"],
                                  [(u, f"{x:.1%}") for u, x in per.items()], [scene.unit_color(p, u) for u in per]),
                           _panel(val_bars, l=0.85, t=0.3, b=0.38, nat=4.0)]))
    if problems:
        out.append(("tables", [_table("Problemas de la base de sondajes por tipo",
                                      ["Tipo", "Tabla", "Casos", "Sondajes", "Ejemplos"],
                                      _problem_types(problems), align="llrrl")]))
        out.append(("tables", [_table(f"Primeros {min(len(problems), 20)} problemas de {len(problems)}",
                                      ["Sondaje", "Tabla", "Fila", "Problema"],
                                      [(str(h), t, str(line), m) for h, t, line, m in problems[:20]], align="llrl")]))

    notes = [f"Modelo geológico implícito (funciones de base radial, tendencia "
             f"{'cuadrática' if c['drift'] == 'quadratic' else 'lineal'}) interpolado desde los contactos en sondajes"
             + ("; las fallas separan bloques que se modelan por separado." if c["faults"] else ".")]
    if c["faults"]:
        notes.append("Salto vertical aparente de cada falla = cota del techo en el bloque yacente − en el colgante (> 0: "
                     "colgante hundido); mediana, rango intercuartil (RIQ) y nº de columnas de la grilla en la franja de la traza; «—» = la falla no "
                     "desplaza ese techo (columna «Afecta a»).")
    if c.get("interpolant") == "spheroidal":
        notes.append("Interpolante esferoidal: kriging dual con covarianza esférica de alcance finito (más allá del "
                     "alcance el campo vuelve a la tendencia) en lugar de la spline de placa delgada.")
    if est:
        notes.append(f"Compósitos de {c['composite']:g} m; variograma ajustado por mínimos cuadrados ponderados por el "
                     "número de pares" + (" (fijado a mano en este proyecto)." if c["variogram"]["mode"] == "manual" else "."))
    if p.xval is not None:
        notes.append(f"Validación cruzada dejando fuera un compósito a la vez en {len(p.xval[0])} compósitos al azar.")
    if gt:
        notes.append("Clasificación Medido / Indicado / Inferido según la varianza de kriging relativa a la meseta, la "
                     "distancia a los compósitos respecto del alcance y el número de sondajes del vecindario.")
        if p.indicator_probs():
            notes.append("Kriging de indicadores: kriging ordinario del indicador 0/1 (ley ≥ corte) con su propio "
                         "variograma, recortado a [0, 1] y con corrección de relaciones de orden entre cortes (promedio "
                         "de las pasadas hacia arriba y hacia abajo, GSLIB).")
        if p.grade_shells:
            notes.append("Envolventes de ley: RBF lineal del indicador ley ≥ corte (compósitos de todo el modelo), "
                         "isosuperficie 0,5 en la grilla de bloques; volumen = bloques bajo la topografía con campo ≥ 0,5.")
    if p.pit is not None:
        notes.append("Pit óptimo exacto por clausura máxima (flujo máximo, equivalente a Lerchs-Grossmann) con "
                     "precedencia de 3 × 3 bloques en el banco superior (talud de ~45° con bloques cúbicos).")
    notes.append("Informe generado automáticamente por GeoForm con fines académicos: no es una declaración pública de "
                 "recursos (JORC, NI 43-101) sin la revisión de una persona competente.")
    return out + [("h", "Notas"), ("note", notes)]


def _section_fn(p):
    """Perfil vertical del modelo (cfg['section'], el mismo del Perfil 2D) con scene.section_faces: geometría
    pura de pyvista, sin render ni GPU."""
    def draw(ax):
        from matplotlib.collections import LineCollection, PolyCollection
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        from .section2d import hole_traces

        sec, m = p.cfg["section"], p.model
        normal, origin, along = scene.section_plane(sec, m.grid.bounds)

        def hv(q):  # (x, y, elev) -> (distancia sobre la línea, elev)
            q = np.asarray(q, float)
            return np.c_[(q[:, :2] - origin[:2]) @ along[:2], q[:, 2]]

        shown = []
        for u, face in scene.section_faces(p, normal, origin):
            tri = face.triangulate()
            if not tri.n_cells:
                continue
            col = scene.unit_color(p, u)
            ax.add_collection(PolyCollection(hv(tri.points)[tri.faces.reshape(-1, 4)[:, 1:]], facecolors=col,
                                             edgecolors=col, linewidths=0.3, antialiased=False, rasterized=True))
            shown.append(u)
        holes = [hv(q) for q, _ in hole_traces(p, origin, normal, sec["width"])]
        if holes:  # autolim=False: los límites son los del modelo; lo que sale de él se recorta
            ax.add_collection(LineCollection(holes, colors=theme.TEXT, linewidths=0.7), autolim=False)
        g = scene.flip(m.grid)
        for i, fv in enumerate(m.fault_values):
            g.point_data[f"f{i}"] = fv
        sl = g.slice(normal=normal, origin=origin)
        if sl.n_points:
            sl = sl.clip_scalar(scalars="topo", value=0.0, invert=False)  # fallas solo bajo la topografía
        for i in range(len(m.fault_values)):
            tr = sl.contour([0.0], scalars=f"f{i}") if sl.n_points else None
            if tr is not None and tr.n_points:
                a, k, segs = tr.lines, 0, []
                while k < len(a):
                    segs.append(hv(tr.points[a[k + 1:k + 1 + a[k]]]))
                    k += a[k] + 1
                ax.add_collection(LineCollection(segs, colors=theme.RED, linewidths=1.4), autolim=False)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.margins(0)
        ax.grid(False)
        ax.set_title(f"Perfil vertical · azimut {sec['azimuth']:g}° por X {origin[0]:,.0f} · Y {origin[1]:,.0f}", loc="left")
        ax.set_xlabel("Distancia sobre el perfil (m)")
        ax.set_ylabel("Elevación (m)")
        hs = [Patch(color=scene.unit_color(p, u), label=u) for u in shown]
        hs += [Line2D([], [], color=theme.TEXT, lw=0.8, label=f"Sondajes (± {sec['width']:g} m)")]
        hs += [Line2D([], [], color=theme.RED, lw=1.4, label="Falla")] if m.fault_values else []
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=4, handlelength=1.2,
                  columnspacing=1.0)
    return draw


def _place(fig, x, y, w, h, panels):
    """Ejes de una fila de gráficos en la caja (x, y, w, h), pulgadas desde arriba a la izquierda de `fig`."""
    FW, FH = fig.get_size_inches()
    tot, cx = sum(pn["w"] for pn in panels), x
    for pn in panels:
        pw = (w - GAP * (len(panels) - 1)) * pn["w"] / tot
        l, r, b, t = pn["l"], pn["r"], pn["b"], pn["t"]
        pn["fn"](fig.add_axes([(cx + l) / FW, 1 - (y + h - b) / FH, (pw - l - r) / FW, (h - t - b) / FH]))
        cx += pw + GAP


def _widths(t):
    """Ancho natural (pulgadas) de cada columna según su texto más largo."""
    cols = list(zip(t["headers"], *t["rows"]))
    return [max(len(str(s)) for s in col) * CH + 0.2 + (0.17 if j == 0 and t["colors"] else 0)
            for j, col in enumerate(cols)]


def _row(items):
    """Fila de un bloque 'tables': cada ítem es una tabla, una lista de tablas apiladas o un _panel con `nat`.
    -> (columnas [lista de tablas o [panel]], anchos y alto común en pulgadas)."""
    cols = [it if isinstance(it, list) else [it] for it in items]
    h = max(sum(0.54 + ROW * len(t["rows"]) for t in col) + 0.25 * (len(col) - 1) for col in cols if "fn" not in col[0])
    nat = [col[0]["nat"] if "fn" in col[0] else max(sum(_widths(t)) for t in col) for col in cols]
    return cols, [(W - GAP * (len(cols) - 1)) * n / sum(nat) for n in nat], h


# -- PDF -------------------------------------------------------------------------------------
class _Pages:
    """Páginas carta (Figure) con un cursor vertical en pulgadas desde arriba."""

    def __init__(self):
        self.figs, self.toc, self.sections = [], None, []
        self.new()

    def new(self):
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(PAGE_W, PAGE_H))
        self.figs.append(self.fig)
        self.y = TOP

    def need(self, h):
        # shortcut: un bloque más alto que una página (tabla de ~37 filas) no se parte y pisa el pie; partir
        # las tablas si aparecen proyectos con tantas unidades o leyes de corte
        if self.y + h > BOTTOM and self.y > TOP:
            self.new()

    def text(self, x, y, s, size=8, color=theme.TEXT, fig=None, **kw):
        fig = fig or self.fig
        fig.text(x, PAGE_H - y, s, fontsize=size, color=color, transform=fig.dpi_scale_trans, **kw)

    def rect(self, x, y, w, h, fig=None, round_=0.0, **kw):
        from matplotlib.patches import FancyBboxPatch

        fig = fig or self.fig
        fig.add_artist(FancyBboxPatch((x, PAGE_H - y - h), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                      transform=fig.dpi_scale_trans, **kw))

    def hline(self, x0, x1, y, fig=None, **kw):
        from matplotlib.lines import Line2D

        fig = fig or self.fig
        fig.add_artist(Line2D([x0, x1], [PAGE_H - y] * 2, transform=fig.dpi_scale_trans, **kw))

    def table(self, x, y, w, t):
        nat = _widths(t)
        ws = [w * n / sum(nat) for n in nat]
        if sum(nat) > 1.2 * w:  # muy ancha: se acorta solo la columna más ancha (texto con «…»), no las numéricas
            ws, k = list(nat), int(np.argmax(nat))
            ws[k] = max(ws[k] - (sum(nat) - w), 0.6)
        self.text(x, y + 0.12, t["title"].upper(), 6.8, theme.TEXT2, weight="semibold", va="center")
        y0 = y + 0.27
        self.rect(x, y0, w, 0.27, facecolor=theme.BG2, edgecolor="none")
        self.hline(x, x + w, y0 + 0.27, color=theme.BORDER, lw=0.8)
        for i, r in enumerate([t["headers"]] + list(t["rows"])):
            yy = y0 + (0.135 if i == 0 else 0.27 + ROW * (i - 0.5))
            if i:
                self.hline(x, x + w, yy + ROW / 2, color="#e6eaee", lw=0.5)
            cx = x
            for j, (s, cw) in enumerate(zip(r, ws)):
                sw = 0.17 if j == 0 and t["colors"] and i else 0.0
                if sw:
                    self.rect(cx + 0.08, yy - 0.045, 0.09, 0.09, round_=0.02, facecolor=t["colors"][i - 1], edgecolor="none")
                s, n = str(s), int((cw - 0.16 - sw) / 0.055)  # ancho real de un carácter (CH reparte con holgura)
                s = s if len(s) <= n else s[:max(n - 1, 1)] + "…"
                right = t["align"][j] == "r"
                self.text(cx + cw - 0.08 if right else cx + 0.08 + sw, yy, s, 6.8 if i == 0 else 7.5,
                          theme.TEXT2 if i == 0 else theme.TEXT, ha="right" if right else "left", va="center",
                          weight="semibold" if i == 0 else "normal")
                cx += cw
        return 0.27 + 0.27 + ROW * len(t["rows"])

    def para(self, s, size=8, color=theme.TEXT2, width=135):
        lines = textwrap.wrap(s, width)
        self.text(MX, self.y, "\n".join(lines), size, color, va="top", linespacing=1.45)
        return 0.17 * len(lines) * size / 8


def _pdf_pages(blocks, p):
    """Bloques -> páginas (Figure) con encabezado y pie."""
    pg, el = _Pages(), p.cfg["element"]
    for b in blocks:
        kind = b[0]
        if kind == "cover":
            _, kicker, title, sub, meta = b
            pg.text(MX, pg.y + 0.1, kicker.upper(), 7.5, theme.ACCENT, weight="bold", va="center")
            pg.text(MX, pg.y + 0.5, title, 22, theme.TEXT, weight="semibold", va="center")
            pg.text(MX, pg.y + 0.88, sub, 11, theme.TEXT2, va="center")
            pg.text(MX, pg.y + 1.15, meta, 8, theme.TEXT3, va="center")
            pg.hline(MX, MX + W, pg.y + 1.38, color=theme.ACCENT, lw=1.6)
            pg.y += 1.55
        elif kind == "h":
            pg.need(0.7)
            pg.text(MX, pg.y + 0.15, b[1], 10.5, theme.TEXT, weight="semibold", va="center")
            pg.y += 0.38
        elif kind == "kpis":
            per, ch = 4, 1.0
            cw = (W - 0.12 * (per - 1)) / per
            for r0 in range(0, len(b[1]), per):
                pg.need(ch)
                for k, (lab, val, sub, col) in enumerate(b[1][r0:r0 + per]):
                    x = MX + k * (cw + 0.12)
                    pg.rect(x, pg.y, cw, ch, round_=0.07, facecolor=theme.BG2, edgecolor=theme.BORDER, lw=0.6)
                    pg.text(x + 0.13, pg.y + 0.19, lab.upper(), 6.2, theme.TEXT2, weight="semibold", va="center")
                    pg.text(x + 0.13, pg.y + 0.45, val, 14, col, weight="semibold", va="center")
                    pg.text(x + 0.13, pg.y + 0.66, "\n".join(textwrap.wrap(sub, 36)), 6.2, theme.TEXT3, va="top",
                            linespacing=1.35)
                pg.y += ch + 0.12
            pg.y += 0.12
        elif kind == "params":
            pairs = b[1]
            half = (len(pairs) + 1) // 2
            colw = (W - 0.3) / 2
            for i in range(half):
                cells = [pairs[i]] + ([pairs[half + i]] if half + i < len(pairs) else [])
                wrapped = [textwrap.wrap(v, 44) for _, v in cells]
                rh = 0.09 + 0.15 * max(len(w_) for w_ in wrapped)
                pg.need(rh)
                for j, ((k, _), lines) in enumerate(zip(cells, wrapped)):
                    x = MX + j * (colw + 0.3)
                    pg.text(x, pg.y + 0.16, k, 7.5, theme.TEXT2, va="baseline")
                    for m, s in enumerate(lines):  # una línea por texto: misma línea base que la clave
                        pg.text(x + 1.25, pg.y + 0.16 + 0.15 * m, s, 7.5, theme.TEXT, va="baseline")
                    pg.hline(x, x + colw, pg.y + rh, color="#e6eaee", lw=0.5)
                pg.y += rh
            pg.y += 0.2
        elif kind == "toc":
            n = sum(1 for x in blocks if x[0] == "section")
            pg.need(0.4 + 0.24 * n)
            pg.toc = (pg.fig, pg.y)
            pg.y += 0.4 + 0.24 * n
        elif kind == "section":
            _, title, intro, soft = b
            nl = len(textwrap.wrap(intro, 135))
            h = 0.5 + 0.17 * nl
            if not soft or pg.y + h + 2.5 > BOTTOM:
                pg.new()
            pg.sections.append((title, len(pg.figs)))
            pg.rect(MX, pg.y + 0.02, 0.06, 0.3, facecolor=theme.ACCENT, edgecolor="none")
            pg.text(MX + 0.16, pg.y + 0.17, title, 14, theme.TEXT, weight="semibold", va="center")
            pg.y += 0.5
            pg.y += pg.para(intro) + 0.15
        elif kind == "tables":
            cols, ws, h = _row(b[1])
            pg.need(h)
            x = MX
            for col, w in zip(cols, ws):
                if "fn" in col[0]:
                    _place(pg.fig, x, pg.y, w, h, col)
                else:
                    yy = pg.y
                    for t in col:
                        yy += pg.table(x, yy, w, t) + 0.25
                x += w + GAP
            pg.y += h + 0.25
        elif kind == "note":
            for s in b[1]:
                lines = textwrap.wrap(s, 130)
                pg.need(0.17 * len(lines))
                pg.text(MX + 0.03, pg.y, "•", 8, theme.TEXT3, va="top")
                pg.text(MX + 0.18, pg.y, "\n".join(lines), 8, theme.TEXT2, va="top", linespacing=1.45)
                pg.y += 0.17 * len(lines) + 0.07
        elif kind == "charts":
            _, h, panels, cap = b
            lines = textwrap.wrap(cap, 150) if cap else []
            pg.need(h + 0.15 * len(lines))
            _place(pg.fig, MX, pg.y, W, h, panels)
            pg.y += h
            if lines:
                pg.text(MX, pg.y, "\n".join(lines), 7, theme.TEXT3, va="top", linespacing=1.4)
                pg.y += 0.15 * len(lines)
            pg.y += 0.22
    if pg.toc:  # índice en la portada, con el número de página de cada sección
        fig, y = pg.toc
        pg.text(MX, y + 0.15, "Contenido", 10.5, theme.TEXT, fig=fig, weight="semibold", va="center")
        for i, (title, page) in enumerate(pg.sections):
            yy = y + 0.5 + 0.24 * i
            pg.text(MX, yy, title, 8.5, theme.TEXT, fig=fig, va="center")
            pg.text(MX + W, yy, str(page), 8.5, theme.TEXT2, fig=fig, ha="right", va="center")
            pg.hline(MX, MX + W, yy + 0.12, fig=fig, color="#e6eaee", lw=0.5)
    n, today = len(pg.figs), _today()
    for i, fig in enumerate(pg.figs, 1):
        pg.rect(MX, 0.47, 0.05, 0.2, fig=fig, facecolor=theme.ACCENT, edgecolor="none")
        pg.text(MX + 0.12, 0.57, p.cfg["name"], 8.5, theme.TEXT, fig=fig, weight="semibold", va="center")
        pg.text(MX + W, 0.57, f"Informe técnico · {el}" if p.comp is not None else "Informe técnico · modelo geológico",
                7.5, theme.TEXT3, fig=fig, ha="right", va="center")
        pg.hline(MX, MX + W, 0.78, fig=fig, color=theme.BORDER, lw=0.6)
        pg.hline(MX, MX + W, PAGE_H - 0.62, fig=fig, color=theme.BORDER, lw=0.6)
        pg.text(MX, PAGE_H - 0.43, f"Generado con GeoForm  ·  {today}", 7, theme.TEXT3, fig=fig, va="center")
        pg.text(MX + W, PAGE_H - 0.43, f"Página {i} de {n}", 7, theme.TEXT2, fig=fig, ha="right", va="center")
    return pg.figs


def export_pdf(project, path):
    """Informe PDF multipágina (carta vertical) del proyecto ya construido. -> número de páginas."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    with matplotlib.rc_context():
        _style()
        figs = _pdf_pages(_content(project), project)
        with PdfPages(path, metadata={"Title": f"Informe técnico · {project.cfg['name']}", "Creator": "GeoForm"}) as pdf:
            for f in figs:
                pdf.savefig(f, dpi=200)  # dpi solo afecta a lo rasterizado (caras del perfil)
    return len(figs)


# -- HTML ------------------------------------------------------------------------------------
CSS = f"""
@page {{ size: letter; margin: 16mm 15mm; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: {theme.BG0}; color: {theme.TEXT}; font: 14px/1.5 {theme.SANS}; }}
main {{ max-width: 980px; margin: 24px auto; background: {theme.BG1}; padding: 40px 48px 32px;
       border: 1px solid {theme.BORDER}; border-radius: 12px; }}
.doc-head {{ display: flex; justify-content: space-between; color: {theme.TEXT3}; font-size: 12px;
            border-bottom: 1px solid {theme.BORDER}; padding-bottom: 8px; margin-bottom: 28px; }}
.doc-head b {{ color: {theme.TEXT}; border-left: 4px solid {theme.ACCENT}; padding-left: 8px; }}
.kicker {{ color: {theme.ACCENT}; font-weight: 700; font-size: 12px; letter-spacing: .12em; text-transform: uppercase; }}
h1 {{ font-size: 32px; font-weight: 600; margin: 4px 0 2px; }}
.cover .sub {{ font-size: 17px; color: {theme.TEXT2}; margin: 0; }}
.cover .meta {{ font-size: 13px; color: {theme.TEXT3}; margin: 4px 0 0; padding-bottom: 16px;
               border-bottom: 2px solid {theme.ACCENT}; }}
h2 {{ font-size: 22px; font-weight: 600; margin: 44px 0 6px; border-left: 5px solid {theme.ACCENT}; padding-left: 12px; }}
h3 {{ font-size: 16px; font-weight: 600; margin: 28px 0 12px; }}
p.intro {{ color: {theme.TEXT2}; margin: 0 0 18px; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
.card {{ background: {theme.BG2}; border: 1px solid {theme.BORDER}; border-radius: 10px; padding: 12px 14px; }}
.card .lab {{ font-size: 10.5px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {theme.TEXT2}; }}
.card .val {{ font-size: 24px; font-weight: 600; line-height: 1.3; font-variant-numeric: tabular-nums; }}
.card .sub {{ font-size: 11.5px; color: {theme.TEXT3}; }}
dl.params {{ display: grid; grid-template-columns: max-content 1fr max-content 1fr; gap: 0 18px; margin: 0; }}
dl.params dt, dl.params dd {{ margin: 0; padding: 5px 0; border-bottom: 1px solid #e6eaee; }}
dl.params dt {{ color: {theme.TEXT2}; }}
.tables {{ display: flex; flex-wrap: wrap; gap: 18px 28px; align-items: flex-start; margin: 8px 0 22px; }}
.tables > div {{ min-width: 0; overflow-x: auto; }}
.tables > div > div + div {{ margin-top: 18px; }}
.tables img {{ width: 100%; height: auto; display: block; }}
.tcap {{ font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {theme.TEXT2};
        margin-bottom: 6px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th {{ background: {theme.BG2}; color: {theme.TEXT2}; font-weight: 600; font-size: 12px; text-align: right;
     padding: 6px 10px; border-bottom: 1px solid {theme.BORDER}; white-space: nowrap; }}
td {{ padding: 5px 10px; border-bottom: 1px solid #e6eaee; text-align: right; font-variant-numeric: tabular-nums; }}
th.l, td.l {{ text-align: left; }}
.sw {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; vertical-align: -1px; }}
figure {{ margin: 8px 0 24px; }}
figure img {{ width: 100%; height: auto; display: block; }}
figcaption {{ font-size: 12px; color: {theme.TEXT3}; margin-top: 4px; }}
ul.notes {{ color: {theme.TEXT2}; padding-left: 20px; margin: 0; }}
ul.notes li {{ margin-bottom: 4px; }}
footer {{ margin-top: 36px; padding-top: 8px; border-top: 1px solid {theme.BORDER}; font-size: 12px; color: {theme.TEXT3}; }}
@media print {{
  body {{ background: #fff; font-size: 12px; }}
  main {{ max-width: none; margin: 0; padding: 0; border: none; border-radius: 0; }}
  section {{ break-before: page; }}
  section.soft {{ break-before: auto; }}
  .card, figure, .tables > div, dl.params {{ break-inside: avoid; }}
  h2, h3 {{ break-after: avoid; }}
}}
@media (max-width: 720px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }}
  dl.params {{ grid-template-columns: max-content 1fr; }} main {{ padding: 24px 18px; }} }}
"""


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _html_table(t):
    e = html.escape
    al = ["l" if a == "l" else "" for a in t["align"]]
    head = "".join(f'<th class="{a}">{e(h)}</th>' for a, h in zip(al, t["headers"]))
    rows = []
    for i, r in enumerate(t["rows"]):
        cells = []
        for j, (a, s) in enumerate(zip(al, r)):
            sw = f'<span class="sw" style="background:{t["colors"][i]}"></span>' if j == 0 and t["colors"] else ""
            cells.append(f'<td class="{a}">{sw}{e(str(s))}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div><div class="tcap">{e(t["title"])}</div><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _html(blocks, p):
    from matplotlib.figure import Figure

    e, name = html.escape, html.escape(p.cfg["name"])
    el = p.cfg["element"]
    out, in_sec = [], False
    for b in blocks:
        kind = b[0]
        if kind == "cover":
            out.append(f'<header class="cover"><div class="kicker">{e(b[1])}</div><h1>{e(b[2])}</h1>'
                       f'<p class="sub">{e(b[3])}</p><p class="meta">{e(b[4])}</p></header>')
        elif kind == "h":
            out.append(f"<h3>{e(b[1])}</h3>")
        elif kind == "kpis":
            out.append('<div class="kpis">' + "".join(
                f'<div class="card"><div class="lab">{e(lab)}</div><div class="val" style="color:{col}">{e(val)}</div>'
                f'<div class="sub">{e(sub)}</div></div>' for lab, val, sub, col in b[1]) + "</div>")
        elif kind == "params":
            out.append('<dl class="params">' + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in b[1]) + "</dl>")
        elif kind == "section":
            out.append(("</section>" if in_sec else "") + f'<section class="{"soft" if b[3] else ""}"><h2>{e(b[1])}</h2>'
                       + (f'<p class="intro">{e(b[2])}</p>' if b[2] else ""))
            in_sec = True
        elif kind == "note":
            out.append('<ul class="notes">' + "".join(f"<li>{e(s)}</li>" for s in b[1]) + "</ul>")
        elif kind == "tables":
            cols, ws, h = _row(b[1])
            parts = []
            for col, w in zip(cols, ws):
                if "fn" in col[0]:
                    fig = Figure(figsize=(w + 0.2, h))  # 0.2" a la derecha: rótulos que pasan del último eje
                    _place(fig, 0.0, 0.0, w, h, col)
                    inner = f'<img alt="Gráfico" src="data:image/png;base64,{_png(fig)}">'
                else:
                    inner = "".join(_html_table(t) for t in col)
                parts.append(f'<div style="flex: {w:.2f} 1 280px">{inner}</div>')
            out.append('<div class="tables">' + "".join(parts) + "</div>")
        elif kind == "charts":
            _, h, panels, cap = b
            fig = Figure(figsize=(W + 0.2, h))
            _place(fig, 0.0, 0.0, W, h, panels)
            out.append(f'<figure><img alt="{e(cap or "Gráfico")}" src="data:image/png;base64,{_png(fig)}">'
                       + (f"<figcaption>{e(cap)}</figcaption>" if cap else "") + "</figure>")
    out.append("</section>" if in_sec else "")
    title = f"Informe técnico · {name}"
    head = (f'<div class="doc-head"><b>{name}</b><span>Informe técnico · '
            f'{e(el) if p.comp is not None else "modelo geológico"}</span></div>')
    return (f'<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>'
            f'<style>{CSS}</style></head><body><main>{head}{"".join(out)}'
            f"<footer>Generado con GeoForm · {e(_today())}</footer></main></body></html>\n")


def export_html(project, path):
    """Informe en un único HTML autocontenido (CSS en línea, gráficos PNG en base64). -> path."""
    import matplotlib

    with matplotlib.rc_context():
        _style()
        doc = _html(_content(project), project)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return path


# -- pruebas ---------------------------------------------------------------------------------
def demo():
    import json
    import os
    import tempfile

    import matplotlib

    from .project import demo_project

    def pdf_pages(path):
        data = open(path, "rb").read()
        return data, len(re.findall(rb"/Type\s*/Page\b", data))

    def rows(doc):
        return re.findall(r"<tr>(.*?)</tr>", doc)

    p = demo_project().load()
    p.cfg["cell"] = 15.0
    p.log = lambda *_: None
    p.build()
    cfg0, rep0, rc0 = json.dumps(p.cfg, sort_keys=True), p.report(), dict(matplotlib.rcParams)
    with tempfile.TemporaryDirectory() as tmp:
        # (a) PDF: cabecera %PDF, al menos 4 páginas (tantas como figuras) y > 20 kB
        pdf, html_ = os.path.join(tmp, "informe.pdf"), os.path.join(tmp, "informe.html")
        n = export_pdf(p, pdf)
        data, pages = pdf_pages(pdf)
        assert data.startswith(b"%PDF") and pages == n >= 4 and len(data) > 20_000, (data[:8], pages, n, len(data))
        export_html(p, html_)
        doc = open(html_, encoding="utf-8").read()
        # (b) nombre, una fila por unidad con su tonelaje como en report(), una fila por ley de corte, sin archivos externos
        assert html.escape(p.cfg["name"]) in doc
        for u, _v, t in p.volume_report():
            assert sum(f"{u}</td>" in r and f">{t:,.0f}</td>" in r for r in rows(doc)) == 1, u
        gt = p.grade_tonnage()
        for c, t, g, m in gt:
            assert sum(r.startswith(f'<td class="">{c:.2f}</td><td class="">{t:,.0f}</td><td class="">{g:.3f}</td>')
                       for r in rows(doc)) == 1, c
        srcs = re.findall(r'src="([^"]*)"', doc)
        assert srcs and all(s.startswith("data:image/png;base64,") for s in srcs), srcs[:3]
        low = doc.lower()
        assert not any(k in low for k in ("href=", "url(", "file:", "src=\"http", "c:\\", "c:/", "/users/")), "externo"
        assert "1 · Modelo geológico" in doc and "3 · Recursos" in doc and "Pit óptimo" in doc
        # (d) números de Project.report() en la fila que corresponde del HTML
        lines = rep0.splitlines()
        dom = p.cfg["domain"]
        tok = next(l for l in lines if l.startswith(dom)).split()  # [unidad, m3, t]
        assert any(f"{dom}</td>" in r and f">{tok[1]}</td>" in r and f">{tok[2]}</td>" in r for r in rows(doc)), tok
        tok = next(l for l in lines if l.startswith("Medido")).split()  # [Medido, t, ley, metal]
        assert any("Medido</td>" in r and all(f">{x}</td>" in r for x in tok[1:]) for r in rows(doc)), tok
        val = re.search(r"VALIDACIÓN EN SONDAJES: ([\d.]+%)", rep0).group(1)
        u, pct = lines[-1].split()  # última unidad de la validación por unidad
        assert f"{val} en total" in doc and any(f"{u}</td>" in r and f">{pct}</td>" in r for r in rows(doc)), (u, pct)
        mt = f"{gt[3][1] / 1e6:,.1f} Mt"  # tarjeta del recurso = la 4.ª ley de corte, como la pestaña Recursos
        assert f">{mt}<" in doc, mt
        # problemas de validación: resumen por tipo con conteos conocidos
        p.problems = [("DH1", "intervals", 5, "hueco de 10 a 12 m"), ("DH2", "intervals", 9, "hueco de 3.5 a 4 m"),
                      ("DH2", "intervals", 14, "se solapa con la fila 13 (20 < 22)"),
                      ("DH9", "collars", 3, "sin survey: se traza recto con el azimut y dip del collar")]
        assert _problem_types(p.problems)[0] == ("hueco de … a … m", "intervals", 2, 2, "DH1 fila 5, DH2 fila 9")
        export_html(p, html_)
        doc = open(html_, encoding="utf-8").read()
        assert "4 problemas" in doc and any("hueco de … a … m</td>" in r and ">2</td><td" in r for r in rows(doc))
        assert any("se solapa con la fila … (… &lt; …)</td>" in r for r in rows(doc))
        p.problems = []
        # simulación: tarjeta y tabla P10/P50/P90 con los mismos números que report()
        p.cfg["simulations"] = 2
        p.simulate()
        export_html(p, html_)
        doc = open(html_, encoding="utf-8").read()
        lo, mid, hi = p.sim_percentiles()
        assert any(f">{lo:,.0f}</td>" in r and f">{mid:,.0f}</td>" in r and f">{hi:,.0f}</td>" in r for r in rows(doc))
        assert f"P50 {mid:,.0f}" in p.report()
        n_sim = export_pdf(p, pdf)
        assert pdf_pages(pdf)[1] == n_sim >= n
        p.cfg["simulations"], p.sims = 0, None
        # (e) exportar no cambia el proyecto, sus números ni el estilo de matplotlib de la GUI
        assert json.dumps(p.cfg, sort_keys=True) == cfg0 and p.report() == rep0 and dict(matplotlib.rcParams) == rc0

        # (f) funciones nuevas en el informe. Por defecto: mismas 5 páginas que antes de agregarlas y ninguna sección
        # nueva; la falla del demo sí suma «Afecta a» y su salto con los números de FALLAS en report()
        new = ("Kriging de indicadores", "Envolventes de ley", "Sondajes planificados", "Borde blando", "Esferoidal",
               "Estructuras")
        export_html(p, html_)
        doc = open(html_, encoding="utf-8").read()
        assert n == 5 and not any(k in doc for k in new), [k for k in new if k in doc]
        assert any("Falla Principal</td>" in r and ">todas</td>" in r for r in rows(doc))

        def throw_rows(rep, doc):  # cada techo de FALLAS en report() tiene su fila en el HTML con los mismos números
            k = 0
            for ln in rep.splitlines():
                m = re.match(r"\s{4}Techo (\S+)\s+(?:(no lo desplaza)|([-\d.]+) m\s+\(RIQ ([\d.]+) m, (\d+) columnas\))", ln)
                if m:
                    cells = [m.group(1), "—"] if m.group(2) else [m.group(1), *m.group(3, 4, 5)]
                    assert any(all(f">{x}</td>" in r for x in cells) for r in rows(doc)), cells
                    k += 1
            return k
        assert throw_rows(rep0, doc) == 3
        # activadas: indicadores y envolventes (baratos, sin reconstruir), un planificado, borde blando, esferoidal
        # y variograma de 2 estructuras (solo textos: los cálculos los prueban sus módulos)
        hid = max(p.collars, key=lambda h: sum(t - f for f, t, u in p.intervals[h] if u == p.cfg["domain"]))
        x, y, z, az, dip = p.collars[hid]  # junto al sondaje con más metros en el dominio
        hole = {"name": "PL-1", "x": x + 20, "y": y, "elev": None, "azimuth": az, "dip": dip, "length": 300.0}
        p.cfg.update(indicator_cutoffs=[0.5, 1.0], grade_shells=[0.5, 1.0], planned_holes=[hole],
                     soft_boundary={"Volcanico": 30.0}, interpolant="spheroidal")
        p.indicators()
        p.envelopes()
        p.soft_comp, n_est0 = {"Volcanico": 110}, p.n_est
        p.n_est = len(p.comp[1]) + 110
        cfg1, rep1 = json.dumps(p.cfg, sort_keys=True), p.report()
        n2 = export_pdf(p, pdf)
        data2, pages2 = pdf_pages(pdf)
        assert data2.startswith(b"%PDF") and pages2 == n2 > n, (pages2, n2)
        export_html(p, html_)
        doc = open(html_, encoding="utf-8").read()
        assert all(k in doc for k in new[:5]), [k for k in new if k not in doc]
        sec = rep1.split("KRIGING DE INDICADORES")[1].split("ENVOLVENTES DE LEY")[0].splitlines()[2:4]
        sec += rep1.split("ENVOLVENTES DE LEY")[1].split("PIT ÓPTIMO")[0].splitlines()[2:4]
        assert len(sec) == 4
        for ln in sec:  # [corte, P media, t con P ≥ 0,5] y [corte, volumen]
            assert sum(r.startswith(f'<td class="">{ln.split()[0]}</td>') and all(f">{t}</td>" in r for t in ln.split())
                       for r in rows(doc)) == 1, ln
        q05 = dict(p.indicator_probs())[0.5]
        frac = f"{(q05 >= 0.5).sum() / np.isfinite(q05).sum():.1%}"
        assert any(r.startswith('<td class="">0.50</td>') and f">{frac}</td>" in r for r in rows(doc)), frac
        from .planning import prognosis
        r_ = prognosis(p, hole)
        assert r_["dominio"] > 0 and np.isfinite(r_["ley"]), r_["tramos"]
        assert any("PL-1</td>" in r and f">{r_['dominio']:.0f}</td>" in r and f">{r_['ley']:.3f}</td>" in r
                   for r in rows(doc)), r_["ley"]
        assert "110 compósitos de Volcanico a ≤ 30 m" in doc and f"{p.n_est:,} datos de estimación" in doc
        assert "Esferoidal, alcance automático" in doc and "Filtro en fallas" in doc
        assert "isosuperficie 0,5" in doc and "relaciones de orden" in doc and "covarianza esférica" in doc
        # variograma de 2 estructuras: fila con cada estructura y el gráfico sin asumir una sola
        from .estimation import Variogram
        v0, p.vario = p.vario, Variogram(*p.comp, n_structures=2)
        export_html(p, html_)
        doc = open(html_, encoding="utf-8").read()
        assert "Estructuras" in doc and all(f"a {r:.0f} m" in doc for *_s, r in p.vario.structures), p.vario.structures
        assert export_pdf(p, pdf) == pdf_pages(pdf)[1]
        # (c) exportar no cambió el proyecto ni el estilo; se deja todo como estaba
        assert json.dumps(p.cfg, sort_keys=True) == cfg1 and dict(matplotlib.rcParams) == rc0
        p.vario, p.n_est, p.soft_comp, p.grade_shells = v0, n_est0, {}, {}
        for k in [k for k in p.blocks.cell_data if k.startswith("prob_")]:
            del p.blocks.cell_data[k]
        for k in ("indicator_cutoffs", "grade_shells", "planned_holes", "soft_boundary", "interpolant"):
            p.cfg[k] = json.loads(cfg0)[k]
        assert json.dumps(p.cfg, sort_keys=True) == cfg0 and p.report() == rep0

        # (c) proyecto solo geológico: PDF y HTML sin las secciones de estimación
        q = demo_project()
        q.cfg["cell"] = 15.0
        q.log = lambda *_: None
        q.load().build(estimate=False)
        nq = export_pdf(q, pdf)
        data, pages = pdf_pages(pdf)
        assert data.startswith(b"%PDF") and pages == nq and 2 <= nq < n, (pages, nq)
        export_html(q, html_)
        doc = open(html_, encoding="utf-8").read()
        assert "Modelo geológico" in doc and "Validación en sondajes" in doc
        assert not any(k in doc for k in ("Datos y estimación", "Recursos", "Variograma", "Ley-tonelaje", "Pit óptimo"))
        for u, _v, t in q.volume_report():
            assert any(f"{u}</td>" in r and f">{t:,.0f}</td>" in r for r in rows(doc)), u
        # leyes sin dominio: estadística y variograma, sin bloques ni recursos
        q.cfg["domain"] = None
        q.estimate()
        export_html(q, html_)
        doc = open(html_, encoding="utf-8").read()
        assert "2 · Datos y estimación" in doc and "Variograma" in doc and "Recursos" not in doc
        assert "Swath" not in doc and "3 · Validación en sondajes" in doc
        export_pdf(q, pdf)
        # «Afecta a»: la falla solo desplaza los dos techos más profundos; el salto del HTML = FALLAS de report()
        q.cfg["faults"] = [{**q.cfg["faults"][0], "affects": q.strat[-2:]}]
        q.build(estimate=False)
        export_html(q, html_)
        doc, rq = open(html_, encoding="utf-8").read(), q.report()
        assert rq.count("no lo desplaza") == len(q.strat) - 2 and throw_rows(rq, doc) == 3, rq
        assert any(f">{', '.join(q.strat[-2:])}</td>" in r for r in rows(doc)) and ">todas</td>" not in doc
    print(f"report_doc: OK  PDF del demo {n} páginas; solo geología {nq} páginas ({len(data):,} B)")


if __name__ == "__main__":
    demo()
