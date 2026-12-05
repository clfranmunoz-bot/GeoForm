"""Schema SQLite + importadores CSV: carga correcta y rechazo de datos inválidos.

python -m tests.test_db_import
"""
import os
import tempfile

import numpy as np

from geoform.app import load_assays, load_project
from geoform.db import create_db
from geoform.importers.csv_importer import (ImportError_, import_assays, import_collars, import_intervals,
                                            import_surveys, read_table, validate)
from geoform.model import _point_at_depth, hole_path


def _w(dir_, name, text, encoding="utf-8"):
    p = os.path.join(dir_, name)
    with open(p, "w", encoding=encoding, newline="") as fh:
        fh.write(text)
    return p


def _raises(fn, *a):
    try:
        fn(*a)
    except ImportError_ as e:
        return str(e)
    raise AssertionError(f"{fn.__name__} debía rechazar los datos")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        conn = create_db(":memory:")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"collars", "surveys", "intervals", "assays"} <= tables, tables

        # encabezados en mayúsculas y con BOM: se aceptan
        c = _w(tmp, "c.csv", "﻿HOLE_ID,X,Y,Z,MAX_DEPTH,AZIMUTH,DIP\nH1,0,0,500,100,0,-90\nH2,10,0,505,,,\n")
        assert import_collars(conn, c) == 2
        assert conn.execute("SELECT dip FROM collars WHERE hole_id='H2'").fetchone()[0] is None
        s = _w(tmp, "s.csv", "hole_id,depth,azimuth,dip\nH1,0,0,-90\nH1,100,0,-90\n")
        assert import_surveys(conn, s) == 2
        i = _w(tmp, "i.csv", "hole_id,from_depth,to_depth,lithology\nH1,0,20,Grava\nH1,20,100,Andesita\n")
        assert import_intervals(conn, i) == 2
        a = _w(tmp, "a.csv", "hole_id,from_depth,to_depth,element,value\nH1,0,10,Cu,0.5\nH1,10,20,Cu,\n")
        assert import_assays(conn, a) == 2

        # validación en la frontera: columna faltante, texto en número, intervalo invertido
        assert "faltan columnas" in _raises(import_collars, conn, _w(tmp, "b1.csv", "hole_id,x,y\nH,0,0\n"))
        assert "no es numérico" in _raises(import_collars, conn, _w(tmp, "b2.csv", "hole_id,x,y,z\nH,a,0,0\n"))
        msg = _raises(import_intervals, conn, _w(tmp, "b3.csv", "hole_id,from_depth,to_depth,lithology\nH,5,5,X\n"))
        assert "b3.csv:2" in msg, msg
        conn.close()

        # importador tolerante: ; + coma decimal + latin-1 + BHID/FROM/TO (y tabulador) = CSV estándar
        std = [_w(tmp, "sc.csv", "hole_id,x,y,z,max_depth,azimuth,dip\nH1,0.5,0,500,100,0,-90\nH2,10.25,0,505,80,90,-60\n"),
               _w(tmp, "ss.csv", "hole_id,depth,azimuth,dip\nH1,0,0,-90\nH1,100,0,-90\nH2,80,90.5,-60\n"),
               _w(tmp, "si.csv", "hole_id,from_depth,to_depth,lithology\nH1,0,20.5,Grava\nH1,20.5,100,Andesítica\n"
                                 "H2,0,80,Grava\n")]
        messy = [_w(tmp, "mc.csv", "BHID;ESTE;NORTE;COTA;PROF_MAX;AZIMUT;INCLINACIÓN\r\nH1;0,5;0;500;100;0;-90\r\n"
                                   "H2;10,25;0;505;80;90;-60\r\n", "latin-1"),
                 _w(tmp, "ms.csv", "HoleID\tAT\tAZ\tDIP\nH1\t0\t0\t-90\nH1\t100\t0\t-90\nH2\t80\t90,5\t-60\n", "cp1252"),
                 _w(tmp, "mi.csv", "BHID;FROM;TO;LITO\nH1;0;20,5;Grava\nH1;20,5;100;Andesítica\nH2;0;80;Grava\n",
                    "latin-1")]
        a, b = load_project(*std), load_project(*messy)
        assert a == b, (a, b)
        assert a[2]["H1"][1] == (20.5, 100.0, "Andesítica") and a[0]["H2"][0] == 10.25, a
        msg = _raises(load_project, std[0], std[1], _w(tmp, "b4.csv", "hole_id,from_depth,to_depth,lithology\nH1,0,5,\n"))
        assert "b4.csv:2" in msg and "litología vacía" in msg, msg

        # mapeo explícito {columna: campo}: manda sobre los alias (X se ignora aunque sea alias de x)
        mc = _w(tmp, "map.csv", "SONDA,ESTE_LOCAL,X,N,H\nH1,10,999,20,500\n")
        assert "faltan columnas" in _raises(read_table, mc, "collars")
        r = read_table(mc, "collars", {"SONDA": "hole_id", "ESTE_LOCAL": "x", "X": None, "N": "y", "H": "z"})
        assert r == [(2, {"hole_id": "H1", "x": 10.0, "y": 20.0, "z": 500.0, "max_depth": None, "azimuth": None,
                          "dip": None})], r

        # validación: datos sucios -> exactamente un problema esperado por cada caso
        dirty = [_w(tmp, "dc.csv", "hole_id,x,y,z,max_depth,azimuth,dip\nH1,0,0,500,100,0,-90\nH2,50,0,500,80,90,-60\n"
                                   "H1,0,0,505,100,0,-90\nH3,100,0,500,50,90,-45\n"),
                 _w(tmp, "ds.csv", "hole_id,depth,azimuth,dip\nH1,0,0,-90\nH1,120,0,-90\nH2,0,90,-60\nHX,0,0,-90\n"),
                 _w(tmp, "di.csv", "hole_id,from_depth,to_depth,lithology\nH1,0,10,A\nH1,10,30,B\nH1,25,40,A\n"
                                   "H1,50,60,B\nH2,0,20,A\nH2,20,20,B\nH2,20,90,B\nHY,0,5,A\nH3,0,50,A\n")]
        da = _w(tmp, "da.csv", "hole_id,from_depth,to_depth,element,value\nHZ,0,1,Cu,0.1\nH1,0,1,Cu,0.2\n")
        found = validate(*(read_table(p, t) for p, t in zip(dirty, ("collars", "surveys", "intervals"))),
                         read_table(da, "assays"))
        expected = {("H1", "collars", 4, "duplicado"), ("HX", "surveys", 5, "no existe"),
                    ("HY", "intervals", 9, "no existe"), ("HZ", "assays", 2, "no existe"),
                    ("H3", "collars", 5, "sin survey"), ("H1", "surveys", 3, "max_depth"),
                    ("H2", "intervals", 8, "max_depth"), ("H1", "intervals", 4, "solapa"),
                    ("H1", "intervals", 5, "hueco"), ("H2", "intervals", 7, "to (20) <= from")}
        assert len(found) == len(expected) and all(any(e[:3] == f[:3] and e[3] in f[3] for f in found)
                                                   for e in expected), found

        # el modelo carga igual: huérfanos e intervalos invertidos se omiten y se reportan
        problems = []
        collars, surveys, intervals, _ = load_project(*dirty, problems=problems)
        assert problems == [f for f in found if f[1] != "assays"], problems  # assays se carga aparte
        assert "HY" not in intervals and "HX" not in surveys and len(intervals["H2"]) == 2, intervals
        assert load_assays(da, holes=collars, problems=problems) == {"H1": [(0.0, 1.0, 0.2)]}
        assert problems[-1][:3] == ("HZ", "assays", 2), problems

        # sondaje sin survey: recto con el azimut y dip del collar hasta max_depth (antes colapsaba al collar)
        mds, path = hole_path(*collars["H3"], surveys["H3"])
        end = np.array([100 + 50 * np.cos(np.radians(45)), 0.0, -500 + 50 * np.sin(np.radians(45))])
        assert np.allclose(_point_at_depth(mds, path, 50.0), end), path
        assert np.allclose(_point_at_depth(mds, path, 25.0), (path[0] + end) / 2), path
    print("OK: schema + importadores CSV (carga, formatos tolerantes, mapeo y validación de sondajes)")


if __name__ == "__main__":
    main()
