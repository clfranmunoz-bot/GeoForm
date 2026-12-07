"""Exportación: mallas a DXF (3DFACE, sin dependencias) / OBJ / STL / PLY, block model a CSV y reporte.
Formatos adicionales: GOCAD TSurf, VTK, Parquet, CSV mejorado."""
import csv
import os
import json

import numpy as np

from .scene import flip


def write_dxf(mesh, path, layer="GEOFORM"):
    """Malla triangulada -> DXF ASCII con entidades 3DFACE (lo leen AutoCAD, Vulcan, Datamine...)."""
    tri = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    pts = np.asarray(tri.points)
    faces = tri.faces.reshape(-1, 4)[:, 1:]
    layer = layer.replace(":", "_")
    with open(path, "w") as fh:
        fh.write("0\nSECTION\n2\nENTITIES\n")
        for a, b, c in faces:
            fh.write(f"0\n3DFACE\n8\n{layer}\n")
            for k, i in enumerate((a, b, c, c)):  # 4ª esquina = 3ª (triángulo)
                x, y, z = pts[i]
                fh.write(f"1{k}\n{x:.3f}\n2{k}\n{y:.3f}\n3{k}\n{z:.3f}\n")
        fh.write("0\nENDSEC\n0\nEOF\n")
    return path


def write_tsurf(mesh, path, name="GEOFORM"):
    """Malla -> GOCAD TSurf (formato ASCII, lo leen Leapfrog, Surpac, Datamine, Micromine)."""
    tri = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    pts = np.asarray(tri.points)
    faces = tri.faces.reshape(-1, 4)[:, 1:]
    
    with open(path, "w") as fh:
        fh.write("GOCAD TSurf 1\n")
        fh.write(f"HEADER {{\n  name:{name}\n}}\n")
        fh.write("TFACE\n")
        fh.write(f"VRTX {len(pts)}\n")
        for i, (x, y, z) in enumerate(pts):
            fh.write(f"{i+1} {x:.6f} {y:.6f} {z:.6f}\n")
        fh.write(f"TRGL {len(faces)}\n")
        for i, (a, b, c) in enumerate(faces):
            fh.write(f"{i+1} {a+1} {b+1} {c+1}\n")
        fh.write("END\n")
    return path


def write_vtk(mesh, path):
    """Malla -> VTK (legacy ASCII), legible por ParaView, VisIt, Leapfrog, etc."""
    tri = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    tri.save(path)
    return path


def write_block_csv(project, path):
    """Block model: centro (X, Y, Elev), tamaño, litología y ley estimada."""
    b = project.blocks
    centers = np.asarray(b.cell_centers().points)
    grade = b.cell_data["grade"]
    lith = project.model.label_at(centers)
    sx, sy, sz = project.cfg["block"]
    ind = project.indicator_probs()  # kriging de indicadores: una columna prob_<corte> por corte (sin cortes, nada)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["X", "Y", "Z", "DX", "DY", "DZ", "LITO", project.cfg["element"], "DENSIDAD"]
                   + [f"prob_{c:g}" for c, _ in ind])
        for i, ((x, y, z), k, g) in enumerate(zip(centers, lith, grade)):
            if k < 0 or not np.isfinite(g):
                continue
            u = project.units[k]
            w.writerow([f"{x:.2f}", f"{y:.2f}", f"{-z:.2f}", sx, sy, sz, u, f"{g:.4f}", project.density(u)]
                       + [f"{q[i]:.4f}" for _, q in ind])
    return path


def write_block_parquet(project, path):
    """Block model -> Parquet (columnar, eficiente, con metadatos)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError("pyarrow requerido: pip install pyarrow")
    
    b = project.blocks
    centers = np.asarray(b.cell_centers().points)
    grade = b.cell_data["grade"]
    domain = b.cell_data.get("domain", np.zeros(len(centers), dtype=bool))
    cls = b.cell_data.get("class", np.zeros(len(centers), dtype=np.uint8))
    lith = project.model.label_at(centers)
    sx, sy, sz = project.cfg["block"]
    
    # Filtrar solo bloques dentro del dominio
    mask = (lith >= 0) & np.isfinite(grade) & (domain > 0)
    
    table = pa.table({
        "X": centers[mask, 0],
        "Y": centers[mask, 1],
        "Z": -centers[mask, 2],  # elevación
        "DX": np.full(mask.sum(), sx),
        "DY": np.full(mask.sum(), sy),
        "DZ": np.full(mask.sum(), sz),
        "LITO": [project.units[k] for k in lith[mask]],
        project.cfg["element"]: grade[mask],
        "CLASS": cls[mask],  # 1=Medido, 2=Indicado, 3=Inferido
        "DENSIDAD": [project.density(project.units[k]) for k in lith[mask]],
        **{f"prob_{c:g}": q[mask] for c, q in project.indicator_probs()},
    })
    
    # Metadatos del proyecto
    metadata = {
        "project_name": project.cfg["name"],
        "element": project.cfg["element"],
        "unit": project.cfg["unit"],
        "cell_size": project.cfg["cell"],
        "block_size": project.cfg["block"],
        "date": str(np.datetime64('now')),
    }
    table = table.replace_schema_metadata({b"geoform": json.dumps(metadata).encode()})
    
    pq.write_table(table, path)
    return path


def write_block_vtk(project, path):
    """Block model -> VTK ImageData (structured grid) para visualización 3D."""
    import pyvista as pv
    b = project.blocks
    # El bloque ya es un ImageData, solo guardamos
    b.save(path)
    return path


def export_all(project, out_dir, formats=("dxf", "obj", "stl", "ply", "tsurf", "csv", "parquet", "vtk")):
    """Exporta todo en múltiples formatos.
    formats: subconjunto de ('dxf', 'obj', 'stl', 'ply', 'tsurf', 'csv', 'parquet', 'vtk')"""
    os.makedirs(out_dir, exist_ok=True)
    out = []
    m = project.model
    
    for u in project.units:
        mesh = flip(m.solid_mesh(u))
        if "dxf" in formats:
            out.append(write_dxf(mesh, os.path.join(out_dir, f"{u}.dxf"), u))
        for ext in ("obj", "stl", "ply"):  # pyvista elige el escritor por la extensión
            if ext in formats:
                p = os.path.join(out_dir, f"{u}.{ext}")
                mesh.extract_surface(algorithm="dataset_surface").triangulate().save(p)
                out.append(p)
        if "tsurf" in formats:
            out.append(write_tsurf(mesh, os.path.join(out_dir, f"{u}.ts"), u))
        if "vtk" in formats:
            out.append(write_vtk(mesh, os.path.join(out_dir, f"{u}.vtk")))
    
    for i, f in enumerate(project.cfg["faults"]):
        fault_mesh = flip(m.fault_mesh(i))
        if "dxf" in formats:
            out.append(write_dxf(fault_mesh, os.path.join(out_dir, f"{f['name']}.dxf"), f["name"]))
        if "tsurf" in formats:
            out.append(write_tsurf(fault_mesh, os.path.join(out_dir, f"{f['name']}.ts"), f["name"]))
        if "vtk" in formats:
            out.append(write_vtk(fault_mesh, os.path.join(out_dir, f"{f['name']}.vtk")))

    # envolventes de ley por RBF de indicador (project.grade_shells): una malla por corte, en cota (flip)
    for c, (_f, _v, gmesh) in getattr(project, "grade_shells", {}).items():
        if not gmesh.n_points:  # corte sobre todas las leyes: sin envolvente
            continue
        name, gmesh = f"envolvente_indicador_{project.cfg['element']}_{c:g}", flip(gmesh)
        if "dxf" in formats:
            out.append(write_dxf(gmesh, os.path.join(out_dir, f"{name}.dxf"), name))
        for ext in ("obj", "stl", "ply"):
            if ext in formats:
                p = os.path.join(out_dir, f"{name}.{ext}")
                gmesh.extract_surface(algorithm="dataset_surface").triangulate().save(p)
                out.append(p)
        if "tsurf" in formats:
            out.append(write_tsurf(gmesh, os.path.join(out_dir, f"{name}.ts"), name))
        if "vtk" in formats:
            out.append(write_vtk(gmesh, os.path.join(out_dir, f"{name}.vtk")))

    if project.blocks is not None:
        if "csv" in formats:
            out.append(write_block_csv(project, os.path.join(out_dir, "block_model.csv")))
        if "parquet" in formats:
            try:
                out.append(write_block_parquet(project, os.path.join(out_dir, "block_model.parquet")))
            except ImportError:  # pyarrow es opcional (pip install geoform[parquet])
                pass
        if "vtk" in formats:
            out.append(write_block_vtk(project, os.path.join(out_dir, "block_model.vtk")))
    # opcionales, fuera del conjunto por defecto: "asc" (grillas), "surpac" y "micromine" (bloques en texto)
    if "asc" in formats:
        out += write_asc_grids(project, out_dir)
    if project.blocks is not None and "surpac" in formats:
        out += write_block_surpac(project, os.path.join(out_dir, "block_model_surpac.csv"))
    if project.blocks is not None and "micromine" in formats:
        out.append(write_block_micromine(project, os.path.join(out_dir, "block_model_micromine.csv")))

    path = os.path.join(out_dir, "reporte.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(project.report())
    out.append(path)
    
    return out


# -- grillas ESRI ASCII y bloques en texto para Surpac / Micromine (2026-12-07) ---------------------
ASC_NODATA = -9999
FONDO = "-99"  # valor de fondo de los atributos sin dato en los archivos para Surpac / Micromine


def write_asc(path, values, x0, y0, cell):
    """values[ix, iy] en nodos (x0 + ix·cell, y0 + iy·cell) -> ESRI ASCII Grid. Cada nodo es el centro de
    una celda, así que la esquina inferior izquierda es (x0 − cell/2, y0 − cell/2); fila 0 = norte; NaN -> NODATA."""
    v = np.where(np.isfinite(values), values, ASC_NODATA)
    nx, ny = v.shape
    with open(path, "w") as fh:
        fh.write(f"ncols {nx}\nnrows {ny}\nxllcorner {x0 - cell / 2:.6f}\nyllcorner {y0 - cell / 2:.6f}\n"
                 f"cellsize {cell:.6f}\nNODATA_value {ASC_NODATA}\n")
        for r in range(ny):
            fh.write(" ".join(f"{z:.3f}" for z in v[:, ny - 1 - r]) + "\n")
    return path


def write_asc_grids(project, out_dir):
    """Topografía y techo (cota) de cada unidad del modelo en la grilla x-y del modelo, en .asc.
    Techo = cota del borde superior del primer vóxel de la unidad bajo el terreno en cada columna
    (precisión ± media celda vertical; si la unidad reaparece más abajo, solo cuenta la primera vez)."""
    m = project.model
    sp, (nx, ny, nz) = m.spacing, m.grid.dimensions
    if sp[0] != sp[1]:
        raise ValueError(f"La grilla del modelo no tiene celda cuadrada en planta ({sp[0]} × {sp[1]} m)")
    x0, y0, z0 = m.grid.origin
    xy = np.asarray(m.grid.points)[:nx * ny, :2]
    os.makedirs(out_dir, exist_ok=True)
    topo = m.topo(np.column_stack([xy, np.zeros(len(xy))]))  # T = z + cota => cota = T(z = 0)
    out = [write_asc(os.path.join(out_dir, "topografia.asc"), topo.reshape(nx, ny, order="F"), x0, y0, sp[0])]
    L = np.asarray(m.labels).reshape(nx, ny, nz, order="F")
    for k, u in enumerate(m.units):
        hit = L == k
        iz = np.argmax(hit, axis=2).astype(float)
        iz[~hit.any(axis=2)] = np.nan
        out.append(write_asc(os.path.join(out_dir, f"techo_{u}.asc"), -(z0 + (iz - 0.5) * sp[2]), x0, y0, sp[0]))
    return out


def _block_table(project):
    """Tabla de write_block_csv (mismo cálculo y formato) leída de vuelta: (encabezado, filas)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        with open(write_block_csv(project, os.path.join(tmp, "b.csv")), newline="") as fh:
            rows = list(csv.reader(fh))
    return rows[0], [[FONDO if v.strip().lower() in ("", "nan") else v for v in r] for r in rows[1:]]


def _attr(name):
    """Nombre de atributo: minúsculas, solo [a-z0-9_], que empiece con letra, máx. 30 caracteres."""
    import re

    s = re.sub(r"[^a-z0-9_]", "_", name.lower())
    return (s if s[:1].isalpha() else "a_" + s)[:30]


def write_block_surpac(project, path):
    """Bloques en CSV de centroides para IMPORTAR en Surpac (no es su formato nativo): y, x, z (cota)
    y atributos; más un LEEME .txt con origen, extensión y tamaño de bloque para crear el modelo vacío."""
    head, rows = _block_table(project)
    attrs = [_attr(h) for h in head[6:]]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["y", "x", "z"] + attrs)
        w.writerows([r[1], r[0], r[2]] + r[6:] for r in rows)
    b = project.blocks
    (xa, xb, ya, yb, za, zb), (sx, sy, sz) = b.bounds, project.cfg["block"]
    tipo = {attrs[0]: "texto (carácter)"}
    readme = os.path.splitext(path)[0] + "_LEEME.txt"
    with open(readme, "w", encoding="utf-8") as fh:
        fh.write("\n".join([
            f"Modelo de bloques exportado por GeoForm para importar en Surpac: {os.path.basename(path)}",
            "Es un archivo de TEXTO delimitado por comas, no el formato nativo de Surpac.",
            "La convención exacta de importación (orden de columnas, tipos) debe verificarse en la versión",
            "del programa que se use.",
            "",
            "Coordenadas: centroides de bloque; z = cota (elevación, m). Sin rotación.",
            f"Origen (esquina mínima del modelo): X {xa:.3f}  Y {ya:.3f}  Z {-zb:.3f}",
            f"Extensión (esquina máxima):         X {xb:.3f}  Y {yb:.3f}  Z {-za:.3f}",
            f"Tamaño de bloque:                   X {sx:g}  Y {sy:g}  Z {sz:g}  (sin sub-bloques)",
            f"Bloques exportados: {len(rows)} (solo los estimados dentro de la geología; el resto no está en el archivo)",
            "",
            "Columnas: y, x, z, " + ", ".join(attrs),
            "Atributos (crear en el modelo vacío antes de importar):",
            *[f"  {a:<30} {tipo.get(a, 'real')}" for a in attrs],
            f"Valor de fondo / sin dato: {FONDO}",
            "",
        ]))
    return [path, readme]


def write_block_micromine(project, path):
    """Bloques en CSV para IMPORTAR en Micromine (no es su formato nativo): EAST, NORTH, RL (centroide,
    RL = cota), _EAST, _NORTH, _RL (tamaño de bloque) y atributos. Verificar la convención en la versión."""
    head, rows = _block_table(project)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["EAST", "NORTH", "RL", "_EAST", "_NORTH", "_RL"] + [_attr(h).upper() for h in head[6:]])
        w.writerows(rows)  # mismo orden que el CSV de bloques: X, Y, Z, DX, DY, DZ, atributos
    return path


def demo():
    import tempfile

    import pyvista as pv

    with tempfile.TemporaryDirectory() as tmp:
        p = write_dxf(pv.Cube(), os.path.join(tmp, "c.dxf"))
        txt = open(p).read()
        assert txt.count("3DFACE") == 12 and txt.endswith("EOF\n"), txt.count("3DFACE")
        for ext in ("stl", "ply"):
            q = os.path.join(tmp, f"c.{ext}")
            pv.Cube().triangulate().save(q)
            assert pv.read(q).n_cells == 12, ext
    print("export: OK  DXF 3DFACE (cubo = 12 triángulos)")

    # -- ASC / Surpac / Micromine sobre el proyecto demo (2026-12-07) --
    from .project import demo_project
    from .topography import read_asc

    p = demo_project().load()
    p.cfg["cell"] = 15.0
    p.log = lambda *_: None
    p.build()
    m = p.model
    (nx, ny, nz), (x0, y0, z0), sp = m.grid.dimensions, m.grid.origin, m.spacing
    with tempfile.TemporaryDirectory() as tmp:
        # (d) sin pedir los formatos nuevos: exactamente los archivos de siempre
        names = sorted(os.path.basename(f) for f in export_all(p, tmp))
        faults = [f["name"] for f in p.cfg["faults"]]
        want = [f"{u}.{e}" for u in p.units for e in ("dxf", "obj", "stl", "ply", "ts", "vtk")] \
            + [f"{f}.{e}" for f in faults for e in ("dxf", "ts", "vtk")] + ["block_model.csv", "block_model.vtk", "reporte.txt"]
        want += ["block_model.parquet"] if "block_model.parquet" in names else []
        assert names == sorted(want) and sorted(os.listdir(tmp)) == names, (names, want)
        new = export_all(p, os.path.join(tmp, "n"), formats=("asc", "surpac", "micromine"))
        assert sorted(os.path.basename(f) for f in new) == sorted(
            ["topografia.asc"] + [f"techo_{u}.asc" for u in m.units] + ["block_model_surpac.csv",
             "block_model_surpac_LEEME.txt", "block_model_micromine.csv", "reporte.txt"]), new
        d = os.path.join(tmp, "n")

        # (a) topografía ida y vuelta con read_asc: esquina = nodo − media celda, fila 0 = norte
        X, Y, Z = read_asc(os.path.join(d, "topografia.asc"))
        assert Z.shape == (nx, ny) and np.isclose(X[1, 0] - X[0, 0], sp[0]), Z.shape
        for ix, iy in ((2, 7), (nx - 3, 1), (nx // 3, ny - 2)):
            x, y = x0 + ix * sp[0], y0 + iy * sp[1]
            r = ny - 1 - iy  # columna r de read_asc = fila r del archivo (norte primero)
            assert np.isclose(X[ix, r] + sp[0] / 2, x) and np.isclose(Y[ix, r] + sp[1] / 2, y), (X[ix, r], Y[ix, r])
            e = m.topo(np.array([[x, y, 0.0]]))[0]
            assert abs(Z[ix, r] - e) < 1e-3, (Z[ix, r], e)
            # el modelo es aire media celda sobre esa cota y roca media celda bajo ella
            assert m.label_at([[x, y, -e - sp[2]]])[0] == -1 and m.label_at([[x, y, -e + sp[2]]])[0] >= 0
        first = open(os.path.join(d, "topografia.asc")).read().splitlines()[6].split()
        top_row = m.topo(np.column_stack([x0 + sp[0] * np.arange(nx), np.full(nx, y0 + (ny - 1) * sp[1]), np.zeros(nx)]))
        assert np.allclose([float(v) for v in first], top_row, atol=1e-3)  # 1.ª fila de datos = y máximo

        # (b) techo de cada unidad = cambio de unidad de label_at en la columna (± media celda vertical);
        # NODATA (NaN) exactamente donde la columna no tiene la unidad
        L = np.asarray(m.labels).reshape(nx, ny, nz, order="F")
        for k, u in enumerate(m.units):
            _, _, T = read_asc(os.path.join(d, f"techo_{u}.asc"))
            T = T[:, ::-1]  # -> [ix, iy]
            assert np.array_equal(np.isnan(T), ~(L == k).any(axis=2)), u
            ii = np.argwhere(np.isfinite(T))
            for ix, iy in ii[:: max(1, len(ii) // 25)]:
                x, y, dz = x0 + ix * sp[0], y0 + iy * sp[1], -T[ix, iy]
                assert m.label_at([[x, y, dz - sp[2] / 2]])[0] != k and m.label_at([[x, y, dz + sp[2] / 2]])[0] == k, (u, ix, iy)
        # el techo del 2.º estrato coincide con la superficie de contacto del modelo (algún bloque de falla)
        # donde se apoya sobre el 1.º: diferencia ≤ media celda vertical
        u = m.strat[1]
        _, _, T = read_asc(os.path.join(d, f"techo_{u}.asc"))
        T = T[:, ::-1].ravel(order="F")
        iz = np.argmax(L == 1, axis=2).ravel(order="F")
        above = L.reshape(nx * ny, nz, order="F")[np.arange(nx * ny), np.maximum(iz - 1, 0)] == 0
        ok = np.isfinite(T) & above & (iz > 0)
        diff = np.min(np.abs(m.contact_depth[f"Techo {u}"] + T), axis=0)[ok]
        assert ok.sum() > 50 and np.all(diff <= sp[2] / 2 + 1e-6), (ok.sum(), diff.max())

        # (c) Surpac / Micromine: mismas filas, centroides y leyes que el CSV de bloques, sin celdas vacías
        ref = list(csv.reader(open(os.path.join(tmp, "block_model.csv"), newline="")))
        sur = list(csv.reader(open(os.path.join(d, "block_model_surpac.csv"), newline="")))
        mic = list(csv.reader(open(os.path.join(d, "block_model_micromine.csv"), newline="")))
        el = _attr(p.cfg["element"])
        assert sur[0][:6] == ["y", "x", "z", "lito", el, "densidad"], sur[0]
        assert mic[0][:9] == ["EAST", "NORTH", "RL", "_EAST", "_NORTH", "_RL", "LITO", el.upper(), "DENSIDAD"], mic[0]
        assert len(sur) == len(mic) == len(ref) > 100 and len(sur[0]) == len(ref[0]) - 3 and len(mic[0]) == len(ref[0])
        for a, s, q in zip(ref[1:], sur[1:], mic[1:]):
            assert s[:3] == [a[1], a[0], a[2]] and s[3:5] == a[6:8] and q[:8] == a[:8], (a, s, q)
        assert all(v.strip() and v.lower() != "nan" for r in sur + mic for v in r)
        assert all(_attr(h) == h and len(h) <= 30 for h in sur[0])
        # LEEME: origen = esquina mínima de la grilla de bloques (en cota) y tamaño de bloque del proyecto
        txt = open(os.path.join(d, "block_model_surpac_LEEME.txt"), encoding="utf-8").read()
        b, (sx, sy, sz) = p.blocks, p.cfg["block"]
        ox, oy, oz = b.bounds[0], b.bounds[2], -b.bounds[5]
        assert f"X {ox:.3f}  Y {oy:.3f}  Z {oz:.3f}" in txt and f"X {sx:g}  Y {sy:g}  Z {sz:g}" in txt, txt
        c = np.array([[float(r[1]), float(r[0]), float(r[2])] for r in sur[1:]])
        g = (c - [ox, oy, oz]) / [sx, sy, sz] - 0.5  # centroides en la grilla que declara el LEEME
        assert np.allclose(g, np.round(g), atol=1e-3), np.abs(g - np.round(g)).max()
    print(f"export: OK  ASC ida y vuelta (topografía + {len(m.units)} techos), Surpac/Micromine = CSV de bloques "
          f"({len(ref) - 1} bloques), export_all por defecto sin cambios")


if __name__ == "__main__":
    demo()
