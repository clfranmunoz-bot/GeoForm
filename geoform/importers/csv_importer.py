"""Importadores CSV -> SQLite. Tolerantes: detectan codificación (utf-8 / cp1252 / latin-1), separador
(coma, punto y coma, tabulador) y coma decimal; aceptan alias de columnas sin distinguir mayúsculas ni
tildes y un mapeo explícito {columna: campo} que manda sobre los alias. Validan en la frontera (columnas
obligatorias, números, from < to) y reportan archivo y fila. validate() revisa la base de sondajes."""
import csv
import io
import unicodedata


class ImportError_(ValueError):
    """Error de datos de entrada con archivo y fila."""


# tabla -> campos en el orden del schema (db.py); obligatorios = columnas que deben existir
FIELDS = {
    "collars": ["hole_id", "x", "y", "z", "max_depth", "azimuth", "dip"],
    "surveys": ["hole_id", "depth", "azimuth", "dip"],
    "intervals": ["hole_id", "from_depth", "to_depth", "lithology"],
    "assays": ["hole_id", "from_depth", "to_depth", "element", "value"],
}
REQUIRED = {"collars": FIELDS["collars"][:4], "surveys": FIELDS["surveys"][:2],
            "intervals": FIELDS["intervals"], "assays": FIELDS["assays"]}
TEXT = {"hole_id", "lithology", "element"}
EMPTY_OK = {"max_depth", "azimuth", "dip", "value"}  # pueden venir vacíos (None)
ALIASES = {  # en orden de preferencia; se comparan en minúsculas y sin tildes
    "hole_id": ["hole_id", "holeid", "hole", "bhid", "dhid", "sondaje", "pozo", "id_sondaje"],
    "x": ["x", "east", "este", "easting", "xcollar"],
    "y": ["y", "north", "norte", "northing", "ycollar"],
    "z": ["z", "elev", "elevation", "elevacion", "cota", "rl", "zcollar"],
    "max_depth": ["max_depth", "maxdepth", "depth", "total_depth", "prof_max", "profundidad", "largo", "length"],
    "depth": ["depth", "prof", "profundidad", "at", "md", "distance"],
    "azimuth": ["azimuth", "azimut", "az", "azi", "brg", "bearing"],
    "dip": ["dip", "inclinacion", "incl", "inc"],
    "from_depth": ["from_depth", "from", "desde", "depth_from", "mfrom"],
    "to_depth": ["to_depth", "to", "hasta", "depth_to", "mto"],
    "lithology": ["lithology", "lith", "lito", "litologia", "rock", "rocktype", "unidad", "unit", "geology"],
    "element": ["element", "elemento"],
    "value": ["value", "valor", "ley", "grade"],
}


def _norm(name):
    s = unicodedata.normalize("NFKD", name.strip().lower())
    return "".join(c for c in s if not unicodedata.combining(c)).replace(" ", "_").replace("-", "_")


def read_csv(path):
    """(encabezados, filas) con codificación y separador detectados."""
    with open(path, "rb") as fh:
        raw = fh.read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):  # latin-1 nunca falla
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.lstrip("﻿").split("\n", 1)[0]
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=max(",;\t", key=first.count)))
    if not rows or not any(h.strip() for h in rows[0]):
        raise ImportError_(f"{path}: archivo vacío")
    return [h.strip() for h in rows[0]], rows[1:]


def columns(headers, table, mapping=None):
    """{campo: índice de columna}. mapping {columna: campo o None} manda; luego los alias."""
    mapping = mapping or {}
    out = {f: headers.index(c) for c, f in mapping.items() if f in FIELDS[table] and c in headers}
    free = {_norm(h): i for i, h in enumerate(headers) if h not in mapping and i not in out.values()}
    for f in FIELDS[table]:
        for a in ALIASES[f]:
            if f not in out and a in free and free[a] not in out.values():
                out[f] = free[a]
    return out


def _num(path, line, row, key, optional=False):
    v = row.get(key, "")
    if v == "":
        if optional:
            return None
        raise ImportError_(f"{path}:{line}: '{key}' vacío")
    try:
        return float(v.replace(",", ".") if "." not in v else v)  # coma decimal
    except ValueError:
        raise ImportError_(f"{path}:{line}: '{key}'={v!r} no es numérico") from None


def read_table(path, table, mapping=None):
    """[(fila, {campo: valor})] con números convertidos; error con archivo y fila."""
    headers, rows = read_csv(path)
    cols = columns(headers, table, mapping)
    missing = [c for c in REQUIRED[table] if c not in cols]
    if missing:
        raise ImportError_(f"{path}: faltan columnas {missing}")
    out = []
    for line, row in enumerate(rows, start=2):
        if not any(v.strip() for v in row):
            continue
        r = {f: (row[i].strip() if i < len(row) else "") for f, i in cols.items()}
        rec = {f: r.get(f, "") if f in TEXT else _num(path, line, r, f, f in EMPTY_OK) for f in FIELDS[table]}
        if not rec["hole_id"]:
            raise ImportError_(f"{path}:{line}: 'hole_id' vacío")
        if table == "intervals" and not rec["lithology"]:
            raise ImportError_(f"{path}:{line}: litología vacía")
        out.append((line, rec))
    return out


def insert(conn, table, recs):
    """Registros de read_table -> tabla SQLite (collars y surveys: el último repetido manda)."""
    cols = FIELDS[table]
    verb = "INSERT OR REPLACE" if table in ("collars", "surveys") else "INSERT"
    conn.executemany(f"{verb} INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                     [tuple(r[c] for c in cols) for _, r in recs])
    conn.commit()
    return len(recs)


def _check_interval(path, line, f, t):
    if t <= f:
        raise ImportError_(f"{path}:{line}: to_depth ({t}) <= from_depth ({f})")


def import_collars(conn, path, mapping=None):
    return insert(conn, "collars", read_table(path, "collars", mapping))


def import_surveys(conn, path, mapping=None):
    return insert(conn, "surveys", read_table(path, "surveys", mapping))


def import_intervals(conn, path, mapping=None):
    recs = read_table(path, "intervals", mapping)
    for line, r in recs:
        _check_interval(path, line, r["from_depth"], r["to_depth"])
    return insert(conn, "intervals", recs)


def import_assays(conn, path, mapping=None):
    recs = read_table(path, "assays", mapping)
    for line, r in recs:
        _check_interval(path, line, r["from_depth"], r["to_depth"])
    return insert(conn, "assays", recs)


# -- validación (pura: sin Qt ni SQLite) -----------------------------------------------
def orphans(table, recs, known):
    """Sondajes de `table` que no están en collars: un problema por sondaje (su primera fila)."""
    out, seen = [], set()
    for line, r in recs:
        h = r["hole_id"]
        if h not in known and h not in seen:
            seen.add(h)
            out.append((h, table, line, "el sondaje no existe en collars: se omite"))
    return out


def validate(collars, surveys, intervals, assays=()):
    """Problemas [(sondaje, tabla, fila, descripción)] de tablas [(fila, registro)] de read_table:
    collars duplicados, sondajes que no están en collars, sondajes sin survey, intervalos con to <= from,
    solapados o con huecos, e intervalos o surveys más profundos que max_depth."""
    out, first, maxd = [], {}, {}
    for line, r in collars:
        h = r["hole_id"]
        if h in first:
            out.append((h, "collars", line, f"collar duplicado (primera vez en la fila {first[h]}): manda la última fila"))
        first.setdefault(h, line)
        maxd[h] = r["max_depth"]
    for table, recs in (("surveys", surveys), ("intervals", intervals), ("assays", assays)):
        out += orphans(table, recs, first)
    has_survey = {r["hole_id"] for _, r in surveys}
    out += [(h, "collars", line, "sin survey: se traza recto con el azimut y dip del collar")
            for h, line in first.items() if h not in has_survey]
    for table, recs, key in (("surveys", surveys, "depth"), ("intervals", intervals, "to_depth")):
        for line, r in recs:
            m = maxd.get(r["hole_id"])
            if m is not None and r[key] > m + 1e-6:
                out.append((r["hole_id"], table, line, f"profundidad {r[key]:g} mayor que max_depth {m:g}"))
    holes = {}
    for line, r in intervals:
        if r["to_depth"] <= r["from_depth"]:
            out.append((r["hole_id"], "intervals", line, f"to ({r['to_depth']:g}) <= from ({r['from_depth']:g}): se omite"))
        else:
            holes.setdefault(r["hole_id"], []).append((r["from_depth"], r["to_depth"], line))
    for h, ints in holes.items():
        ints.sort()
        for (_f0, t0, l0), (f1, _t1, l1) in zip(ints, ints[1:]):
            if f1 < t0 - 1e-6:
                out.append((h, "intervals", l1, f"se solapa con la fila {l0} ({f1:g} < {t0:g})"))
            elif f1 > t0 + 1e-6:
                out.append((h, "intervals", l1, f"hueco de {t0:g} a {f1:g} m"))
    return out
