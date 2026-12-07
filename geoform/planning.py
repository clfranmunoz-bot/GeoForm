"""Planificación de sondajes: qué unidades del modelo cortaría un sondaje propuesto, a qué profundidades y
con qué ley estimada, antes de perforarlo. Funciones puras, sin Qt.

Sondaje planificado (cfg["planned_holes"]): {name, x, y, elev, azimuth, dip, length} y, opcionales, lift y
drift (desviación esperada en °/100 m; faltan o 0 = recto); elev None = cota del terreno del modelo en (x, y);
dip negativo hacia abajo, como en collars. Motor: z = profundidad = -elevación.
"""
import csv
import os

import numpy as np

from .model import _point_at_depth, hole_path

AIRE, FUERA = "(aire)", "(fuera del modelo)"  # tramos que no cuentan en los metros por unidad


def collar(project, hole):
    """(x, y, cota) del collar; cota None = terreno del modelo en (x, y)."""
    x, y, e = float(hole["x"]), float(hole["y"]), hole.get("elev")
    if e is None:  # topo(x, y, 0) = profundidad bajo el terreno del punto a cota 0 = cota del terreno (con o sin DEM)
        e = project.model.topo(np.array([[x, y, 0.0]]))[0]
    return x, y, float(e)


def trajectory(project, hole):
    """Traza (mds, puntos del motor) con el desurvey de siempre (curvatura mínima). Recto (sin `lift` ni `drift`):
    una sola estación al fondo. Con desviación esperada: estaciones cada ≤ 2 m con la inclinación y el azimut
    variando linealmente con el largo (lift °/100 m, + = se aplana; drift °/100 m, + = horario), dip en [−90, 90]."""
    L, az, dip = float(hole["length"]), float(hole["azimuth"]), float(hole["dip"])
    if not L > 0:
        raise ValueError(f"sondaje {hole.get('name')}: el largo debe ser > 0")
    lift, drift = float(hole.get("lift") or 0.0), float(hole.get("drift") or 0.0)
    x, y, e = collar(project, hole)
    if not (lift or drift):
        return hole_path(x, y, -e, az, dip, [(L, az, dip)])
    mds = np.linspace(0.0, L, int(np.ceil(L / 2.0)) + 1)[1:]
    return hole_path(x, y, -e, az, dip, [(d, az + drift * d / 100, min(90.0, max(-90.0, dip + lift * d / 100)))
                                         for d in mds])


def prognosis(project, hole, step=1.0):
    """Pronóstico de un sondaje planificado: muestrea project.model.label_at en el centro de cada paso de
    `step` m y funde las muestras contiguas iguales; cada cambio de unidad se refina por bisección entre los dos
    centros hasta ≤ 0,05 m (se conserva el borde del paso si cae dentro de ese intervalo). -> dict con
      tramos  [(desde, hasta, unidad, ley)]: ley = media de los bloques estimados atravesados en los tramos
              del dominio (NaN fuera del dominio o sin bloques; una muestra del dominio en un bloque sin ley
              toma el bloque estimado más cercano a ≤ 1 diagonal de bloque); unidad AIRE sobre el terreno,
              FUERA fuera de la grilla del modelo (label_at extendería el borde)
      metros  {unidad: m} sin aire ni fuera del modelo; aire, fuera (m)
      dominio m en la unidad del dominio, ley media ahí (NaN si no hay); collar (x, y, cota); traza (mds, pts)."""
    m, L, units, dom = project.model, float(hole["length"]), project.units, project.cfg["domain"]
    mds, path = trajectory(project, hole)
    edges = np.minimum(np.arange(int(np.ceil(L / step - 1e-9)) + 1) * step, L)
    w = np.diff(edges)  # metros de cada muestra (el último paso puede ser más corto)
    b = np.reshape(m.grid.bounds, (3, 2))

    def at(ds):
        return np.array([_point_at_depth(mds, path, d) for d in ds]).reshape(-1, 3)

    def labels(pts):
        lab = np.where(((pts >= b[:, 0]) & (pts <= b[:, 1])).all(axis=1), np.asarray(m.label_at(pts)), -2)
        lab[m.topo(pts) <= 0] = -1  # sobre el terreno es aire aunque quede sobre la grilla del modelo
        return lab

    mid = (edges[:-1] + edges[1:]) / 2
    pts = at(mid)
    lab = labels(pts)
    cut = edges.copy()  # bordes de los tramos; en los cambios de unidad, el contacto refinado
    k = np.flatnonzero(lab[1:] != lab[:-1])
    if len(k):
        lo, hi = mid[k], mid[k + 1]
        while (hi - lo).max() > 0.05:  # solo en los cambios: ~5 evaluaciones de label_at con paso 1 m
            c = (lo + hi) / 2
            same = labels(at(c)) == lab[k]
            lo, hi = np.where(same, c, lo), np.where(same, hi, c)
        e = edges[k + 1]
        cut[k + 1] = np.where((lo <= e) & (e <= hi), e, (lo + hi) / 2)
    g = np.full(len(pts), np.nan)
    name = [{-1: AIRE, -2: FUERA}.get(int(v)) or units[v] for v in lab]
    if project.blocks is not None and "grade" in project.blocks.cell_data:
        grade = np.asarray(project.blocks.cell_data["grade"])
        c = project.blocks.find_containing_cell(pts)
        g = np.where(c >= 0, grade[np.maximum(c, 0)], np.nan)
        need, ok = np.isnan(g) & (np.array(name) == dom), np.isfinite(grade)
        if need.any() and ok.any():  # borde del dominio: el centro del bloque cae fuera aunque el punto esté dentro
            from scipy.spatial import cKDTree

            d, i = cKDTree(project.blocks.cell_centers().points[ok]).query(
                pts[need], distance_upper_bound=float(np.linalg.norm(project.blocks.spacing)))
            g[need] = np.where(np.isfinite(d), grade[ok][np.minimum(i, ok.sum() - 1)], np.nan)
    g[np.array(name) != dom] = np.nan  # ley solo en el dominio de estimación

    def mean(s):
        ok = np.isfinite(g[s])
        return float(np.average(g[s][ok], weights=w[s][ok])) if ok.any() else float("nan")

    tramos, i = [], 0
    for j in range(1, len(name) + 1):
        if j == len(name) or name[j] != name[i]:
            tramos.append((float(cut[i]), float(cut[j]), name[i], mean(slice(i, j))))
            i = j

    def largo(u):  # metros por unidad con los contactos refinados
        return float(sum(t - f for f, t, v, _g in tramos if v == u))

    metros = {u: largo(u) for u in units if u in name}
    x, y, z = map(float, path[0])
    return {"name": hole.get("name"), "collar": (x, y, -z), "traza": (mds, path), "tramos": tramos,
            "metros": metros, "aire": largo(AIRE), "fuera": largo(FUERA),
            "dominio": metros.get(dom, 0.0), "ley": mean(slice(None))}


def planned_csv(project, path, holes=None, step=1.0):
    """Pronóstico de los sondajes planificados (holes None = cfg["planned_holes"]) en `path` (sondaje, desde,
    hasta, unidad, ley estimada) y sus collars en `<path>_collars.csv` con las columnas del importador de
    collars (z = cota), para entregar a perforación. -> (path, ruta de collars)."""
    holes = project.cfg["planned_holes"] if holes is None else holes
    cpath = os.path.splitext(path)[0] + "_collars.csv"
    with open(path, "w", newline="", encoding="utf-8") as fp, open(cpath, "w", newline="", encoding="utf-8") as fc:
        wp, wc = csv.writer(fp), csv.writer(fc)
        wp.writerow(["sondaje", "desde", "hasta", "unidad", f"ley_{project.cfg['element']}"])
        wc.writerow(["hole_id", "x", "y", "z", "max_depth", "azimuth", "dip", "lift", "drift"])  # °/100 m
        for h in holes:
            r = prognosis(project, h, step)
            x, y, e = r["collar"]
            wc.writerow([h["name"], f"{x:.2f}", f"{y:.2f}", f"{e:.2f}", h["length"], h["azimuth"], h["dip"],
                         h.get("lift") or 0, h.get("drift") or 0])
            wp.writerows([h["name"], f"{f:.2f}", f"{t:.2f}", u, f"{g:.4f}" if np.isfinite(g) else ""]
                         for f, t, u, g in r["tramos"])
    return path, cpath


def demo():
    import json
    import tempfile
    from types import SimpleNamespace

    import pyvista as pv

    from . import scene, synth
    from .importers.csv_importer import read_table
    from .project import Project, demo_project

    # (b) modelo falso con respuesta conocida: aire sobre z = 0, A hasta 50 m de profundidad, B debajo;
    # grilla del modelo hasta z = 140 y bloques de ley 1 (z 50-75) y 2 (z 75-100) en el dominio B
    blocks = pv.ImageData(dimensions=(2, 2, 5), spacing=(1000.0, 1000.0, 25.0), origin=(-500.0, -500.0, 0.0))
    blocks.cell_data["grade"] = [np.nan, np.nan, 1.0, 2.0]
    model = SimpleNamespace(label_at=lambda q: np.where(q[:, 2] < 0, -1, np.where(q[:, 2] < 50, 0, 1)),
                            topo=lambda q: q[:, 2],  # terreno en z = 0
                            grid=pv.ImageData(dimensions=(2, 2, 2), spacing=(1000.0, 1000.0, 150.0),
                                              origin=(-500.0, -500.0, -10.0)))
    fake = SimpleNamespace(model=model, units=["A", "B"], blocks=blocks, cfg={"domain": "B", "element": "Cu"})
    hole = {"name": "V", "x": 0.0, "y": 0.0, "elev": 0.0, "azimuth": 0.0, "dip": -90.0, "length": 100.0}
    r = prognosis(fake, hole)
    assert [t[:3] for t in r["tramos"]] == [(0.0, 50.0, "A"), (50.0, 100.0, "B")], r["tramos"]
    assert np.isnan(r["tramos"][0][3]) and r["tramos"][1][3] == 1.5 and r["ley"] == 1.5, r["tramos"]  # 25 m a 1 y 25 a 2
    r = prognosis(fake, {**hole, "azimuth": 90.0, "dip": -60.0})
    assert abs(r["tramos"][0][1] - 50 / np.sin(np.radians(60))) <= 1.0, r["tramos"]  # contacto a 57,7 m de largo
    assert np.allclose(r["traza"][1][-1], [100 * np.cos(np.radians(60)), 0, 100 * np.sin(np.radians(60))])  # al este
    # (c) collar 30 m sobre el terreno (20 m sobre la grilla: sigue siendo aire) y 180 m de largo: 30 aire, 50 A,
    # 90 B, 10 bajo la grilla; los metros por unidad suman el largo bajo el terreno dentro del modelo
    r = prognosis(fake, {**hole, "elev": 30.0, "length": 180.0})
    assert [t[2] for t in r["tramos"]] == [AIRE, "A", "B", FUERA] and r["tramos"][0][1] == 30.0, r["tramos"]
    assert (r["aire"], r["fuera"], r["metros"], r["dominio"]) == (30.0, 10.0, {"A": 50.0, "B": 90.0}, 90.0), r
    assert sum(r["metros"].values()) == 180.0 - r["aire"] - r["fuera"]
    fake.blocks = None  # sin modelo de bloques: ley NaN
    assert np.isnan(prognosis(fake, hole)["tramos"][1][3])

    # (a) en el demo: un sondaje vertical planificado sobre un sondaje real vertical del dominio pronostica sus
    # unidades registradas (> 90 % de los metros) y ley estimada en el pórfido
    p = demo_project().load()
    p.log = lambda *_: None
    p.build()
    dom = p.cfg["domain"]
    hid = max((h for h, c in p.collars.items() if c[4] == -90.0),  # el vertical con más metros en el dominio
              key=lambda h: sum(t - f for f, t, u in p.intervals[h] if u == dom))
    x, y, z, az, dip = p.collars[hid]
    real = {"name": "P-1", "x": x, "y": y, "elev": -z, "azimuth": az, "dip": dip, "length": p.surveys[hid][-1][0]}
    r = prognosis(p, real)
    hit = sum(max(0.0, min(t, T) - max(f, F)) for f, t, u, _ in r["tramos"] for F, T, U in p.intervals[hid] if u == U)
    logged = sum(T - F for F, T, _ in p.intervals[hid])
    assert hit / logged > 0.9, (hid, hit / logged, r["tramos"])
    assert r["dominio"] > 100 and np.isfinite(r["ley"]) and all(np.isnan(t[3]) for t in r["tramos"] if t[2] != dom)
    a = np.array([v for F, T, v in p.assays[hid] if any(f <= (F + T) / 2 < t for f, t, u, _ in r["tramos"] if u == dom)])
    ley = r["ley"]
    assert abs(ley - a.mean()) < 0.25 * a.mean(), (ley, a.mean())  # kriging cerca de las leyes del sondaje
    # (d) cota None: el collar queda sobre el terreno (DEM del demo vs. superficie verdadera) y casi sin aire
    free = {"name": "P-2", "x": 1290.0, "y": 2290.0, "elev": None, "azimuth": 120.0, "dip": -60.0, "length": 300.0}
    r = prognosis(p, free)
    assert abs(r["collar"][2] - synth.topo_elev(1290.0, 2290.0)) < 1.0, r["collar"]
    assert r["aire"] <= p.model.spacing[2] and r["fuera"] == 0.0, (r["aire"], r["fuera"])
    assert abs(sum(r["metros"].values()) + r["aire"] - 300.0) < 1e-9 and r["metros"].get(dom, 0) > 50, r["metros"]

    # (g) capas: sin planificados las de siempre; con dos, una más por sondaje (tubo + collar, unidad por tramo)
    keys = [k for k, *_ in scene.layers(p)]
    assert not any(k.startswith("plan:") for k in keys)
    p.cfg["planned_holes"] = [real, free]  # lista nueva: DEFAULTS no se toca
    lay = {k: b for k, _g, _l, b in scene.layers(p)}
    assert [k for k in lay if not k.startswith("plan:")] == keys and len(lay) == len(keys) + 2, list(lay)
    mesh = lay["plan:1"]()["mesh"]
    v = mesh.cell_data["value"]
    assert mesh.n_points and set(v[np.isfinite(v)]) == {p.units.index(u) for u in r["metros"]}, set(v)

    with tempfile.TemporaryDirectory() as tmp:
        # (e) CSV del pronóstico (una fila por tramo) y collars que el importador lee tal cual
        out, cpath = planned_csv(p, os.path.join(tmp, "plan.csv"))
        with open(out, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        exp = [(h["name"], t) for h in (real, free) for t in prognosis(p, h)["tramos"]]
        fmt = [[n, f"{t[0]:.2f}", f"{t[1]:.2f}", t[2], f"{t[3]:.4f}" if np.isfinite(t[3]) else ""] for n, t in exp]
        assert [list(row.values()) for row in rows] == fmt and any(row["ley_Cu"] for row in rows), rows[:3]
        col = [rec for _n, rec in read_table(cpath, "collars")]
        assert [c["hole_id"] for c in col] == ["P-1", "P-2"] and abs(col[0]["z"] - real["elev"]) < 0.01, col
        assert abs(col[1]["z"] - r["collar"][2]) < 0.01 and col[1]["max_depth"] == 300.0 and col[1]["dip"] == -60.0
        # (f) guardar y abrir conserva los sondajes planificados; un .geoform sin la clave los deja vacíos
        q = Project.open(p.save(os.path.join(tmp, "plan.geoform")))
        assert q.cfg["planned_holes"] == [real, free], q.cfg["planned_holes"]
        old = {k: v for k, v in q.cfg.items() if k != "planned_holes"}
        with open(os.path.join(tmp, "viejo.geoform"), "w", encoding="utf-8") as fh:
            json.dump(old, fh)
        assert Project.open(fh.name).cfg["planned_holes"] == []

    # ---- 2026-12-07: desviación esperada (lift/drift), contactos refinados, ley en los bordes, diálogo ----
    # (b) a mano: desde (0, 0, 0), −60°, azimut 90, 300 m; el fondo contra la integral fina de la tangente
    def ends(path):  # azimut e inclinación de la última cuerda (a 299 m)
        d = path[-1] - path[-2]
        return np.degrees(np.arctan2(d[0], d[1])) % 360, -np.degrees(np.arcsin(d[2] / np.linalg.norm(d)))

    def fine(lift, drift, n=200_000):  # regla del punto medio sobre la tangente, z = profundidad
        s = (np.arange(n) + 0.5) * 300.0 / n
        inc, az = np.radians(90 - 60 + lift * s / 100), np.radians(90 + drift * s / 100)
        return np.array([np.sin(inc) * np.sin(az), np.sin(inc) * np.cos(az), np.cos(inc)]).sum(axis=1) * 300.0 / n

    base = {"name": "D", "x": 0.0, "y": 0.0, "elev": 0.0, "azimuth": 90.0, "dip": -60.0, "length": 300.0}
    mds0, recto = trajectory(fake, base)
    assert len(mds0) == 2 and all(np.array_equal(u, v) for u, v in
                                  zip(trajectory(fake, {**base, "lift": 0, "drift": 0.0}), (mds0, recto)))
    _m, lev = trajectory(fake, {**base, "lift": 2.0})
    az_f, dip_f = ends(lev)
    assert abs(dip_f + 54) < 0.05 and abs(az_f - 90) < 1e-9, (az_f, dip_f)  # −60 + 2·3 = −54
    assert lev[-1, 2] < recto[-1, 2] - 5 and lev[-1, 0] > recto[-1, 0] + 5, (lev[-1], recto[-1])  # más somero y lejos
    assert np.linalg.norm(lev[-1] - fine(2, 0)) < 0.5, (lev[-1], fine(2, 0))
    _m, der = trajectory(fake, {**base, "drift": 3.0})
    az_f, dip_f = ends(der)
    assert abs(az_f - 99) < 0.05 and abs(dip_f + 60) < 1e-4, (az_f, dip_f)  # 90 + 3·3 = 99 (horario = hacia el sur)
    assert der[-1, 1] < -5 and np.linalg.norm(der[-1] - fine(0, 3)) < 0.5, (der[-1], fine(0, 3))
    # (d) borde del dominio: B desde z = 40, pero el bloque z 25-50 no tiene ley (su centro cae en A): los 10 m de
    # B en ese bloque toman el bloque estimado más cercano (z 50-75, ley 1) en vez de NaN
    fake.blocks = blocks
    fake.model = SimpleNamespace(**{**vars(model), "label_at": lambda q: np.where(
        q[:, 2] < 0, -1, np.where(q[:, 2] < 40, 0, 1))})
    t = prognosis(fake, hole)["tramos"]
    assert t[1][:3] == (40.0, 100.0, "B") and abs(t[1][3] - (35 * 1 + 25 * 2) / 60) < 1e-12, t
    # (c) contactos refinados en el demo, en un sondaje curvo: label_at cambia a < 0,1 m del contacto
    cur = {**free, "lift": 2.0, "drift": 3.0}
    r = prognosis(p, cur)
    mds, path = r["traza"]
    n = 0
    for (_f, c, u, _g), (_f2, _t2, u2, _g2) in zip(r["tramos"], r["tramos"][1:]):
        if u in p.units and u2 in p.units:
            q = np.array([_point_at_depth(mds, path, c - 0.1), _point_at_depth(mds, path, c + 0.1)])
            assert [p.units[k] for k in p.model.label_at(q)] == [u, u2], (c, u, u2)
            n += 1
    assert n >= 2 and abs(sum(r["metros"].values()) + r["aire"] + r["fuera"] - 300.0) < 1e-9, (n, r["metros"])
    # capa 3D: el tubo sigue la curva (llega al fondo curvo, no al recto)
    pm = scene.planned_mesh(p, cur).points
    rb = trajectory(p, free)[1][-1] * [1, 1, -1]
    assert np.linalg.norm(pm - path[-1] * [1, 1, -1], axis=1).min() < 7 < np.linalg.norm(rb - path[-1] * [1, 1, -1])
    # (e) guardar/abrir conserva lift/drift; el CSV de collars trae las columnas
    p.cfg["planned_holes"] = [real, cur]
    with tempfile.TemporaryDirectory() as tmp:
        assert Project.open(p.save(os.path.join(tmp, "dev.geoform"))).cfg["planned_holes"] == [real, cur]
        _out, cpath = planned_csv(p, os.path.join(tmp, "dev.csv"))
        with open(cpath, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [(row["lift"], row["drift"]) for row in rows] == [("0", "0"), ("2.0", "3.0")], rows
    # (f) diálogo (offscreen): levante 2 en la tabla -> lift 2.0; celdas vacías -> sin clave; sin modelo, aviso
    from PySide6 import QtWidgets

    from . import planning_view
    from .gui import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = QtWidgets.QWidget()
    win.project, win._figure, win.log = p, MainWindow._figure, lambda *_: None
    dlg = planning_view.PlanningDialog(win)
    j = [k for k, _l in planning_view.COLS].index("lift")
    hs = dlg.holes()
    assert "lift" not in hs[0] and "drift" not in hs[0] and (hs[1]["lift"], hs[1]["drift"]) == (2.0, 3.0), hs
    dlg.t.setItem(0, j, QtWidgets.QTableWidgetItem("2"))
    assert dlg.holes()[0]["lift"] == 2.0 and "drift" not in dlg.holes()[0]
    dlg.t.setItem(0, j, QtWidgets.QTableWidgetItem("0"))
    assert "lift" not in dlg.holes()[0]
    seen, info = [], QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = lambda *a: seen.append(a[2])
    try:
        planning_view.open_planning(SimpleNamespace(project=None))
    finally:
        QtWidgets.QMessageBox.information = info
    assert seen == ["Calcula el modelo primero."], seen
    dlg.deleteLater()
    del app
    print(f"planning: OK  {hid}: {hit / logged:.1%} de los metros coinciden con lo registrado; "
          f"ley pronosticada en {dom} {ley:.3f} contra {a.mean():.3f} de sus leyes")


if __name__ == "__main__":
    demo()
