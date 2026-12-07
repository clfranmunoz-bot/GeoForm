"""Escena 3D a partir de un Project construido.

Cada capa es (key, grupo, etiqueta, builder); el builder devuelve los kwargs de
add_mesh. La GUI usa layers() para el árbol de proyecto; plot_project() hace el
render headless. Todo se dibuja en elevación (z motor = -elev -> flip).
"""
import numpy as np

from . import theme

PALETTE = ["#d9b25f", "#8a63c9", "#3f8fc9", "#cf6b3a", "#d64545", "#3fa66a", "#1f9e94", "#d65a9a"]
GRADE_CMAP = "turbo"
DEFAULT_ON = ("solid:", "fault:", "holes:grade", "plan:")  # capas visibles al abrir / render por defecto
SOLID = dict(smooth_shading=True, split_sharp_edges=True, feature_angle=35, ambient=0.16, diffuse=0.88, specular=0.35, specular_power=28)
_ZFLIP = np.diag([1.0, 1.0, -1.0, 1.0])
LIGHT = True  # por defecto casi blanca; "Fondo" alterna al azul noche


def colors():
    return theme.SCENE_LIGHT if LIGHT else theme.SCENE_DARK


def sbar(title):
    """Leyenda de color sobria, a la derecha, en la paleta del tema."""
    # tope en 0.64 (antes 0.78): el título no choca con los ejes de orientación en visores bajos
    return {"title": title + "\n", "vertical": True, "position_x": 0.91, "position_y": 0.08, "width": 0.028,
            "height": 0.56, "n_labels": 6, "fmt": "%.2f", "color": colors()["text"], "font_family": "arial",
            "title_font_size": 15, "label_font_size": 12, "shadow": False, "bold": False}


def flip(mesh):
    return mesh.transform(_ZFLIP, inplace=False)


def unit_color(project, unit):
    c = project.cfg.get("colors", {}).get(unit)
    if c or unit not in project.units:  # volúmenes del usuario: ámbar salvo color propio
        return c or "#fbbf24"
    return PALETTE[project.units.index(unit) % len(PALETTE)]


def grade_clim(project):
    v = np.concatenate([[r[2] for r in rows] for rows in project.assays.values()])
    return 0.0, float(np.percentile(v, 98))


# -- constructores de mallas -------------------------------------------------------------
def terrain(project):
    import pyvista as pv

    xs, ys, Z = project.dem
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    s = pv.StructuredGrid(X, Y, Z).extract_surface(algorithm="dataset_surface")
    s["Elevation"] = s.points[:, 2]
    return s


def holes_mesh(project, mode="lith", radius=2.5):
    """Todos los sondajes como un solo tubo con escalar por tramo ('lith' o 'grade')."""
    import pyvista as pv

    from .grade import composite
    from .model import _point_at_depth, hole_path

    pts, lines, vals = [], [], []
    for hid, ints in project.intervals.items():
        x, y, z, az, dip = project.collars[hid]
        mds, path = hole_path(x, y, z, az, dip, project.surveys.get(hid, []))
        if mode == "grade":
            rows = project.assays.get(hid) if project.assays else None
            if not rows:
                continue
            f, t, v = composite(*zip(*rows), 5.0)
            segs = [(a, b, g) for a, b, g in zip(f, t, v) if np.isfinite(g)]
        else:
            segs = [(a, b, project.units.index(l)) for a, b, l in ints if l in project.units]
        for a, b, val in segs:
            n0 = len(pts)
            pts += [_point_at_depth(mds, path, a), _point_at_depth(mds, path, b)]
            lines += [2, n0, n0 + 1]
            vals.append(val)
    poly = pv.PolyData(np.asarray(pts, float), lines=np.asarray(lines))
    poly.cell_data["value"] = np.asarray(vals, float)
    return flip(poly).tube(radius=radius, n_sides=10, capping=False)


def planned_mesh(project, hole, radius=2.5, dash=6.0, gap=3.0):
    """Sondaje planificado en elevación: tubo en trazos de `dash` m coloreado por la unidad pronosticada
    (índice en 'value'; aire y fuera del modelo NaN) y una esfera en el collar, para no confundirlo con los reales."""
    import pyvista as pv

    from .model import _point_at_depth
    from .planning import prognosis

    r = prognosis(project, hole)
    mds, path = r["traza"]
    pts, lines, vals = [], [], []
    for f, t, u, _g in r["tramos"]:
        s = f - f % (dash + gap)  # trazos fijos a lo largo del sondaje, cortados en los contactos
        while s < t:
            a, b = max(s, f), min(s + dash, t)
            if b > a:
                pts += [_point_at_depth(mds, path, a), _point_at_depth(mds, path, b)]
                lines += [2, len(pts) - 2, len(pts) - 1]
                vals.append(project.units.index(u) if u in project.units else np.nan)
            s += dash + gap
    poly = pv.PolyData(np.asarray(pts, float), lines=np.asarray(lines))
    poly.cell_data["value"] = np.asarray(vals, float)
    ball = pv.Sphere(radius=2.4 * radius, center=path[0] * [1, 1, -1])
    ball.cell_data["value"] = np.full(ball.n_cells, np.nan)
    return flip(poly).tube(radius=radius, n_sides=10, capping=False).merge(ball)


def contact_points(project, unit):
    """Puntos de contacto (sondajes + trazos a mano) del techo de `unit`, en elevación."""
    import pyvista as pv

    from .geomodel import hole_samples

    below = set(project.strat[project.strat.index(unit):])
    pts, vals = hole_samples(project.collars, project.surveys, project.intervals,
                             lambda l: l in below, lambda l: l in project.strat)
    q = np.vstack([pts[vals == 0] * [1, 1, -1],
                   np.asarray(project.cfg["picks"].get(unit, []), float).reshape(-1, 3)])
    return pv.PolyData(q)


# -- capas ------------------------------------------------------------------------------
def layers(project):
    """[(key, grupo, etiqueta, builder)] según lo que haya en el proyecto."""
    from matplotlib.colors import ListedColormap

    out = []
    if project.dem is not None:
        def topo():
            t = terrain(project)
            if project.file("satellite"):
                from .topography import texture_from_image
                tex = texture_from_image(project.file("satellite"))
                t = t.texture_map_to_plane(inplace=False)
                return dict(mesh=t, texture=tex, opacity=0.95, smooth_shading=True)
            return dict(mesh=t, scalars="Elevation", cmap="gist_earth", smooth_shading=True,
                        scalar_bar_args=sbar("Elevación (m)"))
        out.append(("topo", "Topografía", "Topografía", topo))
        out.append(("topo:elev", "Topografía", "Topografía (elevación)", lambda: dict(
            mesh=terrain(project), scalars="Elevation", cmap="turbo", smooth_shading=True,
            scalar_bar_args=sbar("Elevación (m)"))))

        def contours():
            t = terrain(project)
            z = t["Elevation"]
            lines = t.contour(np.arange(np.floor(z.min() / 10) * 10, z.max(), 10.0), scalars="Elevation")
            if project.model is not None:  # solo sobre el modelo, no en el margen del DEM
                b = project.model.grid.bounds
                lines = lines.clip_box((b[0], b[1], b[2], b[3], -1e5, 1e5), invert=False)
            return dict(mesh=lines.translate((0, 0, 1.5), inplace=False), color=theme.SCENE_EDGE, line_width=1.4, opacity=0.7)
        out.append(("topo:contours", "Topografía", "Curvas de nivel (10 m)", contours))

    cmap_lith = ListedColormap([unit_color(project, u) for u in project.units])
    out.append(("holes:lith", "Sondajes", "Litología", lambda: dict(
        mesh=holes_mesh(project, "lith"), scalars="value", cmap=cmap_lith,
        clim=(-0.5, len(project.units) - 0.5), show_scalar_bar=False)))
    if project.assays:
        el = f"{project.cfg['element']} ({project.cfg['unit']})"
        out.append(("holes:grade", "Sondajes", f"Ley {el}", lambda: dict(
            mesh=holes_mesh(project, "grade", radius=1.6), scalars="value", cmap=GRADE_CMAP, clim=grade_clim(project),
            scalar_bar_args=sbar(el))))

    m = project.model
    if m is not None:
        for u in project.units:
            out.append((f"solid:{u}", "Volúmenes de salida", u, lambda u=u: dict(
                mesh=flip(m.solid_mesh(u)), color=unit_color(project, u), **SOLID)))
        for n in m.surfaces:
            if n != "Topografía":
                u = n.split(" ", 1)[1]
                out.append((f"surface:{n}", "Cronología de superficies", n, lambda n=n, u=u: dict(
                    mesh=flip(m.surface_mesh(n)), color=unit_color(project, u), opacity=0.6, **SOLID)))
                out.append((f"points:{n}", "Cronología de superficies", f"Contactos {u}", lambda u=u: dict(
                    mesh=contact_points(project, u), color=unit_color(project, u), point_size=6,
                    render_points_as_spheres=True)))
        for v in m.custom:
            out.append((f"volume:{v}", "Volúmenes de salida", v, lambda v=v: dict(
                mesh=flip(m.solid_mesh(v)), color=unit_color(project, v), **SOLID)))
        for i, f in enumerate(project.cfg["faults"]):
            out.append((f"fault:{i}", "Sistema de fallas", f["name"], lambda i=i: dict(
                mesh=flip(m.fault_mesh(i)), color="#f43f5e", opacity=0.55, smooth_shading=True)))
        for i, h in enumerate(project.cfg["planned_holes"]):  # por índice: los nombres pueden repetirse
            out.append((f"plan:{i}", "Sondajes planificados", h["name"], lambda h=h: dict(
                mesh=planned_mesh(project, h), scalars="value", cmap=cmap_lith, clim=(-0.5, len(project.units) - 0.5),
                nan_color=theme.SCENE_EDGE, show_scalar_bar=False)))

    if project.comp is not None:
        def comps():
            import pyvista as pv
            xyz, vals = project.comp
            pc = pv.PolyData(xyz * [1, 1, -1])
            pc["grade"] = vals
            return dict(mesh=pc, scalars="grade", cmap=GRADE_CMAP, clim=grade_clim(project),
                        point_size=7, render_points_as_spheres=True, show_scalar_bar=False)
        out.append(("composites", "Compósitos", f"Compósitos {project.cfg['domain']}", comps))
    if getattr(project, "all_comp", None) is not None and m is not None:
        from .estimation import grade_shell
        shell_cols = ["#facc15", "#f97316", "#dc2626", "#7c3aed"]
        for i, c in enumerate(project.cfg["shells"]):
            out.append((f"shell:{c}", "Modelos numéricos", f"Envolvente {project.cfg['element']} ≥ {c:g}",
                        lambda c=c, i=i: dict(mesh=flip(grade_shell(m, *project.all_comp, c)),
                                              color=shell_cols[i % 4], opacity=0.45 + 0.15 * i, **SOLID)))
    if getattr(project, "pit", None) is not None:
        from .pit import pit_shell
        out.append(("pit", "Planificación minera", "Pit óptimo", lambda: dict(
            mesh=flip(pit_shell(project.pit[0])), color="#94a3b8", opacity=0.55, show_edges=True,
            edge_color="#475569", line_width=0.3, **SOLID)))
    if project.blocks is not None:
        def blocks():
            b = project.blocks.threshold(0.5, scalars="domain")
            return dict(mesh=flip(b), scalars="grade", cmap=GRADE_CMAP, clim=grade_clim(project),
                        show_edges=True, edge_color=theme.SCENE_EDGE, line_width=0.4, show_scalar_bar=False)
        def classes():
            from matplotlib.colors import ListedColormap
            b = project.blocks.threshold(0.5, scalars="domain")
            return dict(mesh=flip(b), scalars="class", cmap=ListedColormap(["#22c55e", "#f59e0b", "#ef4444"]),
                        clim=(0.5, 3.5), show_edges=True, edge_color=theme.SCENE_EDGE, line_width=0.4,
                        scalar_bar_args={**sbar("1 Medido · 2 Indicado · 3 Inferido"), "n_labels": 3, "fmt": "%.0f"})
        out.append(("blocks:class", "Modelos de bloques", "Clasificación de recursos", classes))
        if "prob" in project.blocks.cell_data:
            def prob():
                b = project.blocks.threshold(0.5, scalars="domain")
                return dict(mesh=flip(b), scalars="prob", cmap="magma", clim=(0, 1), show_edges=True,
                            edge_color=theme.SCENE_EDGE, line_width=0.4,
                            scalar_bar_args=sbar(f"P({project.cfg['element']} ≥ {project.sims[0]:g})"))
            out.append(("blocks:prob", "Modelos de bloques", f"Probabilidad SGS ≥ {project.sims[0]:g}", prob))
        for c, _p in project.indicator_probs():  # kriging de indicadores, una capa por corte
            def ind(c=c):
                b = project.blocks.threshold(0.5, scalars="domain")
                return dict(mesh=flip(b), scalars=f"prob_{c:g}", cmap="magma", clim=(0, 1), show_edges=True,
                            edge_color=theme.SCENE_EDGE, line_width=0.4,
                            scalar_bar_args=sbar(f"P({project.cfg['element']} ≥ {c:g})"))
            out.append((f"blocks:ind:{c:g}", "Modelos de bloques", f"Probabilidad {project.cfg['element']} ≥ {c:g}", ind))
        out.append(("blocks", "Modelos de bloques", f"Kriging {project.cfg['element']} en {project.cfg['domain']}", blocks))
    # envolventes de ley por RBF de indicador (cfg["grade_shells"]); "shell:" ya es de las envolventes numéricas
    for i, (c, (_f, _v, mesh)) in enumerate(getattr(project, "grade_shells", {}).items()):
        if mesh.n_points:  # corte sobre todas las leyes: sin envolvente que dibujar
            out.append((f"gshell:{c:g}", "Envolventes de ley", f"Envolvente indicador {project.cfg['element']} ≥ {c:g}",
                        lambda mesh=mesh, i=i: dict(mesh=flip(mesh), color=theme.SERIES[i % len(theme.SERIES)],
                                                    opacity=0.45, **SOLID)))
    return out


def section(kw, normal, origin):
    """Aplica un corte (slicer) a los kwargs de una capa (malla abierta; la cara la pinta section_faces)."""
    mesh = kw["mesh"]
    return {**kw, "mesh": mesh.clip(normal=normal, origin=origin)} if mesh.n_points else kw


def section_plane(sec, bounds):
    """Sección vertical {x, y, azimuth} -> (normal, origen, dirección) horizontales; x/y None = centro de
    `bounds`. azimuth = rumbo de la línea (90 = E-O mirando al norte, 180 = N-S mirando al este); la normal
    apunta hacia donde mira la cámara, así la dirección de la línea queda a la derecha."""
    a = np.radians(sec["azimuth"])
    b = np.array(bounds).reshape(3, 2)
    o = np.array([b[0].mean() if sec.get("x") is None else sec["x"], b[1].mean() if sec.get("y") is None else sec["y"], 0.0])
    return np.round([-np.cos(a), np.sin(a), 0.0], 12), o, np.round([np.sin(a), np.cos(a), 0.0], 12)


def section_faces(project, normal, origin):
    """Cara de corte por unidad (tapa del slicer) -> [(unidad, malla)] en elevación.
    Cada unidad se recorta contra cada otra por la diferencia de sus campos: en cada triángulo del
    corte las diferencias son lineales, así que las caras teselan el plano exacto, sin huecos ni
    escalones de vóxel en los puntos triples."""
    m = project.model
    g = flip(m.grid)
    for u in project.units:
        g.point_data[f"s:{u}"] = m.solids[u]
    sl = g.slice(normal=normal, origin=origin)
    if not sl.n_points:
        return []
    return unit_faces(project, sl)


def unit_faces(project, sl):
    """Caras por unidad de una superficie de corte con los campos "topo" y "s:<unidad>" en sus puntos
    (el plano de section_faces o el corte desplegado de una sección quebrada)."""
    sl = sl.clip_scalar(scalars="topo", value=0.0, invert=False)
    out = []
    for u in project.units:
        f = sl
        for v in project.units:
            if v != u and f.n_points:
                f = f.copy()
                f.point_data["d"] = f.point_data[f"s:{u}"] - f.point_data[f"s:{v}"]
                f = f.clip_scalar(scalars="d", value=0.0, invert=False)
        if f.n_points:
            out.append((u, f.extract_surface(algorithm="dataset_surface")))
    return out


def set_view(plotter, project, azimuth=225.0, elevation=30.0, zoom=1.0):
    """Cámara mirando al centro del modelo desde (azimut, altura) en grados."""
    b = np.array(plotter.bounds).reshape(3, 2)
    c = b.mean(axis=1)
    r = np.linalg.norm(b[:, 1] - b[:, 0]) * 2.0 / zoom
    a, e = np.radians(azimuth), np.radians(elevation)
    plotter.camera.focal_point = c
    plotter.camera.position = c + r * np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    plotter.camera.up = (0, 0, 1)


def _nice(lo, hi, target=5):
    """Límites y nº de marcas en valores redondos (paso 1, 2 o 5 × 10^k) que cubren [lo, hi]."""
    raw = max(hi - lo, 1e-9) / target
    mag = 10 ** np.floor(np.log10(raw))
    step = mag * min((1, 2, 5, 10), key=lambda m: abs(m * mag - raw))
    lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
    return lo, hi, int(round((hi - lo) / step)) + 1


def decorate(plotter, project, zscale=1.0):
    import pyvista as pv
    from vtkmodules.vtkCommonCore import vtkStringArray

    c = colors()
    plotter.set_background(c["bg"][0], top=c["bg"][1])
    b = plotter.bounds
    (x0, x1, nx), (y0, y1, ny) = _nice(b[0], b[1]), _nice(b[2], b[3])
    z0, z1, nz = _nice(b[4] / zscale, b[5] / zscale, 4)  # cotas reales con exageración vertical
    # caja en coordenadas redondas, grilla fina solo en las caras de atrás y rótulos 2D (nítidos, sin rotar)
    grid = plotter.show_bounds(bounds=[x0, x1, y0, y1, z0 * zscale, z1 * zscale], axes_ranges=[x0, x1, y0, y1, z0, z1],
                               # la unidad va en cada rótulo; " " y no "": un título vacío deja un vtkVectorText
                               # sin texto que llena la consola de «Text is not set!» en cada redibujo
                               xtitle=" ", ytitle=" ", ztitle=" ", color=c["grid"],
                               location="outer", grid="back", ticks="outside", minor_ticks=False,
                               use_3d_text=False, bold=False, font_family="arial", font_size=12, fmt="%.0f",
                               n_xlabels=nx, n_ylabels=ny, n_zlabels=nz)
    rgb = pv.Color(c["text"]).float_rgb  # rótulos en color de texto: el gris de la grilla no se lee sobre blanco
    for i in range(3):
        grid.GetTitleTextProperty(i).SetColor(rgb)
        grid.GetLabelTextProperty(i).SetColor(rgb)
    for i, (lo, hi, n, suf) in enumerate(((x0, x1, nx, " E"), (y0, y1, ny, " N"), (z0, z1, nz, " m"))):
        labels = vtkStringArray()
        for v in np.linspace(lo, hi, n):
            labels.InsertNextValue(f"{v:.0f}{suf}")
        grid.SetAxisLabels(i, labels)
    grid.SetUse2DMode(True)  # rótulos horizontales en pantalla (en 3D salen girados e ilegibles)
    plotter.add_axes(color=c["text"], line_width=2)
    plotter.enable_anti_aliasing("fxaa")  # ssaa renderiza 4x: muy lento al rotar


def plot_project(project, keys=None, screenshot=None, clip=None, view=None, size=(1600, 1000), opacity=None, zscale=1.0):
    """Render de las capas `keys` (None = DEFAULT_ON). clip = (normal, origin) en elevación;
    view = (azimut, altura[, zoom])."""
    import pyvista as pv

    p = pv.Plotter(off_screen=screenshot is not None, window_size=size)
    for key, _g, _label, build in layers(project):
        if (key not in keys) if keys is not None else not key.startswith(DEFAULT_ON):
            continue
        kw = build()
        if opacity and key in opacity:
            kw["opacity"] = opacity[key]
        if clip and not key.startswith("topo"):
            kw = section(kw, *clip)
        mesh = kw.pop("mesh")
        if mesh.n_points:
            p.add_mesh(mesh, name=key, **kw)
    if clip and project.model is not None:
        for u, face in section_faces(project, *clip):
            if (f"solid:{u}" in keys) if keys is not None else True:
                p.add_mesh(face, color=unit_color(project, u), name=f"cut:{u}", ambient=0.25)
    p.set_scale(zscale=zscale)
    decorate(p, project, zscale)
    set_view(p, project, *(view or (225.0, 30.0)))
    if screenshot:
        p.screenshot(screenshot)
        p.close()
        return screenshot
    p.show()
