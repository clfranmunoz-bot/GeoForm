"""Carga de datos de sondajes (CSV -> SQLite en memoria -> estructuras del motor).

Convención: los CSV traen la cota del collar en elevación; el motor trabaja en
profundidad (z = -elevación). La escena 3D está en geoform.scene y la GUI en geoform.gui.
"""
import os

import numpy as np

from .db import create_db
from .importers.csv_importer import _check_interval, insert, orphans, read_table, validate

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_project(collars_csv, surveys_csv, intervals_csv, mappings=None, problems=None):
    """CSVs -> (collars, surveys, intervals, units) en la estructura del modelador.
    mappings = {tabla: {columna: campo}}; los problemas de validate() se agregan a `problems` y lo que
    rompería el modelo (sondajes fuera de collars, intervalos con to <= from) se omite."""
    m = mappings or {}
    c, s, i = (read_table(p, t, m.get(t)) for p, t in ((collars_csv, "collars"), (surveys_csv, "surveys"),
                                                       (intervals_csv, "intervals")))
    if problems is not None:
        problems += validate(c, s, i)
    known = {r["hole_id"] for _, r in c}
    conn = create_db(":memory:")
    insert(conn, "collars", c)
    insert(conn, "surveys", [(n, r) for n, r in s if r["hole_id"] in known])
    insert(conn, "intervals", [(n, r) for n, r in i if r["hole_id"] in known and r["to_depth"] > r["from_depth"]])

    collars = {  # CSV z = elevación; motor z = profundidad = -elevación
        r[0]: (r[1], r[2], -r[3],
               r[4] if r[4] is not None else 0.0,
               r[5] if r[5] is not None else -90.0)
        for r in conn.execute("SELECT hole_id,x,y,z,azimuth,dip FROM collars")
    }
    surveys = {}
    for r in conn.execute("SELECT hole_id,depth,azimuth,dip FROM surveys ORDER BY depth"):
        hid, d, az, dip = r
        surveys.setdefault(hid, []).append(
            (d, az if az is not None else 0.0, dip if dip is not None else -90.0)
        )
    intervals = {}
    for r in conn.execute("SELECT hole_id,from_depth,to_depth,lithology FROM intervals ORDER BY from_depth"):
        hid, f, t, lith = r
        intervals.setdefault(hid, []).append((f, t, lith))
    for hid, md in conn.execute("SELECT hole_id, max_depth FROM collars"):  # sin survey: recto desde el collar
        md = md or max((t for _f, t, _l in intervals.get(hid, [])), default=0.0)
        if hid not in surveys and md > 0:
            surveys[hid] = [(md, collars[hid][3], collars[hid][4])]

    conn.close()
    return collars, surveys, intervals, unit_order(intervals)


def unit_order(intervals):
    """Litologías ordenadas por profundidad media de su techo (somero -> profundo)."""
    tops = {}
    for ints in intervals.values():
        for f, _t, lith in ints:
            tops.setdefault(lith, []).append(f)
    return sorted(tops, key=lambda u: float(np.mean(tops[u])))


def group_intervals(intervals, groups):
    """Litologías agrupadas {código: grupo} (grupo vacío = sin agrupar); los intervalos contiguos de un
    sondaje que quedan con la misma unidad se funden en uno. No modifica `intervals`."""
    out = {}
    for hid, ints in intervals.items():
        merged = []
        for f, t, lith in ints:
            lith = groups.get(lith) or lith
            if merged and merged[-1][2] == lith and abs(merged[-1][1] - f) < 1e-6:
                merged[-1] = (merged[-1][0], t, lith)
            else:
                merged.append((f, t, lith))
        out[hid] = merged
    return out


def edit_intervals(intervals, edits, problems=None):
    """Reasigna tramos [{hole, from, to, lithology}] en orden (la última edición manda): el tramo [from, to) toma
    la litología y parte los intervalos que cruza; en el sondaje editado se funden los contiguos de igual unidad.
    Solo cambia lo logueado (no inventa intervalos en huecos ni bajo el fondo). Una edición de un sondaje
    inexistente, con hasta <= desde o sin litología se omite y va a `problems` como
    (sondaje, "interval_edits", nº de edición, descripción). No modifica `intervals`."""
    out = dict(intervals)
    for k, e in enumerate(edits, 1):
        h, f, t, lith = (e.get(c) for c in ("hole", "from", "to", "lithology"))
        num = all(isinstance(v, (int, float)) for v in (f, t))
        msg = ("el sondaje no existe" if h not in out else f"hasta ({t}) <= desde ({f})" if not (num and t > f)
               else "sin litología" if not lith else None)
        if msg:
            if problems is not None:
                problems.append((h, "interval_edits", k, f"edición omitida: {msg}"))
            continue
        f, t = float(f), float(t)
        ints = [(lo, hi, u) for a, b, l in out[h]
                for lo, hi, u in ((a, min(b, f), l), (max(a, f), min(b, t), lith), (max(a, t), b, l)) if hi > lo]
        out[h] = group_intervals({h: ints}, {})[h]
    return out


def load_assays(assays_csv, element=None, mapping=None, holes=None, problems=None):
    """CSV de assays -> {hole_id: [(from_depth, to_depth, value), ...]} (filtrado por element).
    Con `holes` (ids de collars) se omiten los demás sondajes y se reportan en `problems`."""
    recs = read_table(assays_csv, "assays", mapping)
    for line, r in recs:
        _check_interval(assays_csv, line, r["from_depth"], r["to_depth"])
    if holes is not None:
        if problems is not None:
            problems += orphans("assays", recs, holes)
        recs = [(n, r) for n, r in recs if r["hole_id"] in holes]
    conn = create_db(":memory:")
    insert(conn, "assays", recs)
    assays = {}
    q = "SELECT hole_id,from_depth,to_depth,value FROM assays" + (" WHERE element=?" if element else "") + " ORDER BY from_depth"
    for r in conn.execute(q, (element,) if element else ()):
        hid, f, t, v = r
        if v is not None:
            assays.setdefault(hid, []).append((f, t, v))
    conn.close()
    return assays
