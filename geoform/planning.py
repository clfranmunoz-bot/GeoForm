"""Planificación de sondajes: qué unidades del modelo cortaría un sondaje propuesto, a qué profundidades y
con qué ley estimada, antes de perforarlo. Funciones puras, sin Qt.

Sondaje planificado (cfg["planned_holes"]): {name, x, y, elev, azimuth, dip, length}; elev None = cota del
terreno del modelo en (x, y); dip negativo hacia abajo, como en collars. Motor: z = profundidad = -elevación.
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
    """Traza recta (mds, puntos del motor) con el desurvey de siempre: una sola estación al fondo."""
    L, az, dip = float(hole["length"]), float(hole["azimuth"]), float(hole["dip"])
    if not L > 0:
        raise ValueError(f"sondaje {hole.get('name')}: el largo debe ser > 0")
    x, y, e = collar(project, hole)
    return hole_path(x, y, -e, az, dip, [(L, az, dip)])


def prognosis(project, hole, step=1.0):
    """Pronóstico de un sondaje planificado: muestrea project.model.label_at en el centro de cada paso de
    `step` m y funde las muestras contiguas iguales. -> dict con
      tramos  [(desde, hasta, unidad, ley)]: ley = media de los bloques estimados atravesados en los tramos
              del dominio (NaN fuera del dominio o sin bloques); unidad AIRE sobre el terreno, FUERA fuera de
              la grilla del modelo (label_at extendería el borde)
      metros  {unidad: m} sin aire ni fuera del modelo; aire, fuera (m)
      dominio m en la unidad del dominio, ley media ahí (NaN si no hay); collar (x, y, cota); traza (mds, pts)."""
    m, L, units, dom = project.model, float(hole["length"]), project.units, project.cfg["domain"]
    mds, path = trajectory(project, hole)
    edges = np.minimum(np.arange(int(np.ceil(L / step - 1e-9)) + 1) * step, L)
    w = np.diff(edges)  # metros de cada muestra (el último paso puede ser más corto)
    pts = np.array([_point_at_depth(mds, path, d) for d in (edges[:-1] + edges[1:]) / 2])
    b = np.reshape(m.grid.bounds, (3, 2))
    lab = np.where(((pts >= b[:, 0]) & (pts <= b[:, 1])).all(axis=1), np.asarray(m.label_at(pts)), -2)
    lab[m.topo(pts) <= 0] = -1  # sobre el terreno es aire aunque quede sobre la grilla del modelo
    g = np.full(len(pts), np.nan)
    if project.blocks is not None and "grade" in project.blocks.cell_data:
        c = project.blocks.find_containing_cell(pts)
        g = np.where(c >= 0, np.asarray(project.blocks.cell_data["grade"])[np.maximum(c, 0)], np.nan)
    name = [{-1: AIRE, -2: FUERA}.get(int(k)) or units[k] for k in lab]
    g[np.array(name) != dom] = np.nan  # ley solo en el dominio de estimación

    def mean(s):
        ok = np.isfinite(g[s])
        return float(np.average(g[s][ok], weights=w[s][ok])) if ok.any() else float("nan")

    tramos, i = [], 0
    for j in range(1, len(name) + 1):
        if j == len(name) or name[j] != name[i]:
            tramos.append((float(edges[i]), float(edges[j]), name[i], mean(slice(i, j))))
            i = j
    metros = {u: float(w[lab == k].sum()) for k, u in enumerate(units) if (lab == k).any()}
    x, y, z = map(float, path[0])
    return {"name": hole.get("name"), "collar": (x, y, -z), "traza": (mds, path), "tramos": tramos,
            "metros": metros, "aire": float(w[lab == -1].sum()), "fuera": float(w[lab == -2].sum()),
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
        wc.writerow(["hole_id", "x", "y", "z", "max_depth", "azimuth", "dip"])
        for h in holes:
            r = prognosis(project, h, step)
            x, y, e = r["collar"]
            wc.writerow([h["name"], f"{x:.2f}", f"{y:.2f}", f"{e:.2f}", h["length"], h["azimuth"], h["dip"]])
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
    print(f"planning: OK  {hid}: {hit / logged:.1%} de los metros coinciden con lo registrado; "
          f"ley pronosticada en {dom} {ley:.3f} contra {a.mean():.3f} de sus leyes")


if __name__ == "__main__":
    demo()
