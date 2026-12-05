"""Proyecto GeoForm (.geoform, JSON): rutas de datos + parámetros del modelo.

Rutas relativas al archivo del proyecto. build() corre todo el pipeline:
datos -> modelo geológico -> compósitos -> variograma -> block model -> reportes.
"""
import json
import os
from collections import Counter

import numpy as np

from .app import DATA_DIR, group_intervals, load_assays, load_project, unit_order

DEFAULTS = {
    "name": "Proyecto",
    "collars": "collars.csv", "surveys": "surveys.csv", "intervals": "intervals.csv",
    "mappings": {},                # {tabla: {columna del CSV: campo o None}} del asistente; vacío = alias
    "assays": None, "topography": None, "satellite": None,
    "stratigraphy": None,          # techo -> base; None = orden por profundidad media
    "intrusions": [],
    "veins": [],                   # litologías modeladas como veta (techo/piso sobre plano medio)
    "contacts": {},                # {unidad de la estratigrafía: "deposit" | "erosion"} tipo de su BASE; falta = deposit
    "lith_groups": {},             # {código de litología del CSV: grupo}; se agrupa al cargar (vacío = sin agrupar)
    "faults": [],                  # [{name, point [x,y,elev], dip_direction, dip}]
    "cell": 10.0,
    "element": "Cu", "unit": "%",
    "domain": None,                # litología donde se estima la ley
    "composite": 10.0,
    "block": [10.0, 10.0, 10.0],
    "density": {},                 # {litología: t/m3}; default 2.6
    "cutoffs": [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5],
    "colors": {},
    "picks": {},                   # {unidad: [[x,y,elev]]} contactos trazados en el perfil 2D
    "volumes": [],                 # [{name, top, bottom}] volúmenes entre superficies
    "section": {"x": None, "y": None, "azimuth": 90.0, "width": 25.0},  # perfil 2D: punto (None = centro), rumbo, ancho

    "topcut": None,                # ley máxima de compósitos (capping); None = sin recorte
    "shells": [0.5, 1.0],          # leyes de corte de las envolventes de ley (modelo numérico)
    "pit": {},                     # parámetros económicos del pit (ver pit.DEFAULTS)
    "drift": "linear",             # tendencia de los RBF del modelo geológico: linear | quadratic
    "anisotropy": {"bearing": 0.0, "plunge": 0.0, "ratios": [1.0, 1.0, 1.0]},  # elipsoide de los RBF
    "method": "kriging",           # estimación de bloques: kriging | simple_kriging | idw | nearest
    # variograma de la ley: auto = ajuste (con el modelo y las direcciones elegidas); manual = nugget,
    # meseta y alcance mayor del usuario. ratios = semi-mayor/mayor y menor/mayor. bearing = azimut del
    # eje mayor, plunge = inmersión, dip = giro del semi-mayor (grados). Por defecto: isótropo automático.
    "variogram": {"mode": "auto", "model": "spherical", "nugget": None, "sill": None, "range": None,
                  "ratios": [1.0, 1.0], "bearing": 0.0, "plunge": 0.0, "dip": 0.0},
    # búsqueda del kriging de bloques: min/max compósitos y radios (mayor, semi-mayor, menor) del
    # elipsoide, orientado como el variograma; radii None = sin límite
    "search": {"min": 1, "max": 24, "radii": None},
    "indicator_cutoffs": [],       # kriging de indicadores: P(ley ≥ corte) por bloque, una por corte (vacío = no calcula)
    "simulations": 0,              # realizaciones SGS (0 = no simular); ~3 s c/u en el demo
    "smu": [1, 1, 1],              # re-bloqueo a SMU en bloques (fx, fy, fz) para la curva ley-tonelaje
    "mesh_refinement": 1,          # 1=sin subdividir (rápido), 2=Loop, 3=Butterfly (suaviza contactos voxel)
}
FILE_KEYS = ("collars", "surveys", "intervals", "assays", "topography", "satellite")


class Project:
    def __init__(self, path=None, **cfg):
        self.path = path
        self.cfg = {**DEFAULTS, **cfg}
        self.model = self.blocks = self.vario = None
        self.pit = self.xval = self.sims = None
        self.comp = self.all_comp = None
        self.log = print

    # -- E/S ------------------------------------------------------------------------
    @classmethod
    def open(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls(os.path.abspath(path), **json.load(fh))

    def save(self, path=None):
        new = os.path.abspath(path or self.path)
        if self.path and os.path.dirname(new) != os.path.dirname(self.path):
            for k in FILE_KEYS:
                if self.cfg.get(k):  # rutas relativas -> absolutas al mover el proyecto
                    self.cfg[k] = self.file(k)
        self.path = new
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self.cfg, fh, indent=2, ensure_ascii=False)
        return self.path

    def file(self, key):
        p = self.cfg.get(key)
        if not p:
            return None
        return p if os.path.isabs(p) else os.path.join(os.path.dirname(self.path or DATA_DIR + os.sep), p)

    # -- pipeline -------------------------------------------------------------------
    def load(self):
        mp, self.problems = self.cfg["mappings"], []  # problems: [(sondaje, tabla, fila, descripción)]
        self.collars, self.surveys, self.intervals, units = load_project(
            self.file("collars"), self.file("surveys"), self.file("intervals"), mp, self.problems)
        n = Counter(l for ints in self.intervals.values() for *_, l in ints)
        self.lith_counts = {u: n[u] for u in units}  # códigos del CSV, de somero a profundo
        groups = {k: v for k, v in self.cfg["lith_groups"].items() if v}
        if groups:  # agrupación: la configuración pasa a nombrar los grupos
            self.intervals = group_intervals(self.intervals, groups)
            units = unit_order(self.intervals)
            c, tr = self.cfg, lambda u: groups.get(u) or u
            for key in ("stratigraphy", "intrusions", "veins"):
                if c[key]:
                    c[key] = list(dict.fromkeys(map(tr, c[key])))
            c["domain"] = c["domain"] and tr(c["domain"])
            c["contacts"] = {tr(u): t for u, t in c["contacts"].items()}
        intr, veins = self.cfg["intrusions"], self.cfg["veins"]
        self.strat = [u for u in (self.cfg["stratigraphy"] or units) if u not in intr and u not in veins]
        self.units = self.strat + list(intr) + [v for v in veins if v in units]
        self.assays = load_assays(self.file("assays"), self.cfg["element"], mp.get("assays"), self.collars,
                                  self.problems) if self.file("assays") else None
        if self.problems:
            self.log(f"Validación de sondajes: {len(self.problems)} problemas")
            for h, t, line, msg in self.problems[:50]:
                self.log(f"  {h} · {t} fila {line}: {msg}")
            if len(self.problems) > 50:
                self.log(f"  … y {len(self.problems) - 50} más (botón «Validación»)")
        self.dem = None
        if self.file("topography"):
            from .topography import load_dem
            self.dem = load_dem(self.file("topography"))
        return self

    def build(self, estimate=True):
        from .geomodel import GeoModel

        self.log(f"Modelo geológico: {len(self.collars)} sondajes, unidades {', '.join(self.units)}")
        self.model = GeoModel(self.collars, self.surveys, self.intervals, self.strat,
                              self.cfg["intrusions"], self.cfg["faults"], self.dem, self.cfg["cell"],
                              self.cfg["picks"], self.cfg["volumes"], self.units[len(self.strat) + len(self.cfg["intrusions"]):],
                              mesh_refinement=self.cfg["mesh_refinement"], drift=self.cfg["drift"],
                              anisotropy=self.cfg["anisotropy"], contacts=self.cfg["contacts"]).build()
        self.blocks = self.vario = self.comp = self.all_comp = self.pit = self.xval = self.sims = None
        if estimate and self.assays:
            self.estimate()
        return self

    def estimate(self):
        from .estimation import Variogram, domain_block_model, domain_composites

        dom = self.cfg["domain"]
        xyz, vals, hids = domain_composites(self.collars, self.surveys, self.intervals, self.assays,
                                         dom, self.cfg["composite"])
        if len(vals) < 10:
            self.log(f"Estimación omitida: solo {len(vals)} compósitos en {dom or 'todo'}")
            return None
        self.comp_raw = vals
        if self.cfg["topcut"]:
            n = int((vals > self.cfg["topcut"]).sum())
            vals = np.minimum(vals, self.cfg["topcut"])
            self.log(f"Top-cut {self.cfg['topcut']}: {n} compósitos recortados")
        self.comp = (xyz, vals)
        self.all_comp = domain_composites(self.collars, self.surveys, self.intervals, self.assays,
                                          None, self.cfg["composite"])[:2]
        vc = self.cfg["variogram"]
        self.vario = Variogram(xyz, vals, model=vc["model"], bearing=vc["bearing"], plunge=vc["plunge"], dip=vc["dip"],
                               aniso_ratios=(1.0, *vc["ratios"]),
                               manual=(vc["nugget"], vc["sill"], vc["range"]) if vc["mode"] == "manual" else None)
        self.log(f"Variograma ({len(vals)} compósitos en {dom or 'todo'}): {self.vario}")
        if dom:
            from .estimation import cross_validate
            from .pit import optimize

            self.blocks = domain_block_model(self.model, dom, xyz, vals, hids, tuple(self.cfg["block"]), self.vario, self.cfg["method"],
                                             self.cfg["search"])
            self.xval = cross_validate(xyz, vals, self.vario)
            self.log("Validación cruzada: " + ", ".join(f"{k} {v:.3f}" for k, v in self.xval[2].items()))
            self.indicators()
            if self.cfg["simulations"]:
                self.simulate()
            self.pit = optimize(self, self.cfg["pit"])
            s = self.pit[1]
            self.log(f"Pit óptimo: {s['t_mineral'] / 1e6:.1f} Mt mineral a {s['ley']:.2f}, razón E/M {s['razon']:.2f}")
        return self.blocks

    def simulate(self):
        """SGS en los bloques del dominio: cell_data 'prob' = P(ley ≥ primera envolvente) y
        self.sims = (corte, toneladas por realización sobre el corte)."""
        from .estimation import sgs

        b, n = self.blocks, self.cfg["simulations"]
        m = b.cell_data["domain"] > 0
        self.log(f"SGS: {n} realizaciones en {int(m.sum()):,} bloques")
        s = sgs(*self.comp, np.asarray(b.cell_centers().points)[m], self.vario, n_real=n)
        c = self.cfg["shells"][0]
        prob = np.full(b.n_cells, np.nan)
        prob[m] = (s >= c).mean(axis=1)
        b.cell_data["prob"] = prob
        bt = float(np.prod(self.cfg["block"])) * self.density(self.cfg["domain"])
        self.sims = (c, (s >= c).sum(axis=0) * bt)
        self.log("SGS t ≥ {:g}: P10 {:,.0f} · P50 {:,.0f} · P90 {:,.0f}".format(c, *self.sim_percentiles()))

    def sim_percentiles(self):
        return np.percentile(self.sims[1], [10, 50, 90])

    def indicators(self):
        """Kriging de indicadores en los bloques del dominio: cell_data 'prob_<corte>' = P(ley ≥ corte) por cada corte
        de cfg["indicator_cutoffs"] (vacío = nada). Usa las leyes sin top-cut: el indicador no lo necesita y un corte
        sobre el top-cut daría 0 en todo."""
        from .estimation import indicator_kriging

        b = self.blocks
        m = b.cell_data["domain"] > 0
        centers = np.asarray(b.cell_centers().points)[m]
        for c in self.cfg["indicator_cutoffs"]:
            p = np.full(b.n_cells, np.nan)
            p[m] = indicator_kriging(self.comp[0], self.comp_raw, centers, c, self.vario, self.cfg["search"])
            b.cell_data[f"prob_{c:g}"] = p
            self.log(f"Kriging de indicadores {self.cfg['element']} ≥ {c:g}: probabilidad media {np.nanmean(p):.2f}")

    def indicator_probs(self):
        """[(corte, P(ley ≥ corte) por bloque)] de los cortes de indicador ya estimados en el modelo de bloques."""
        b = self.blocks
        return [(c, b.cell_data[f"prob_{c:g}"]) for c in self.cfg["indicator_cutoffs"]
                if b is not None and f"prob_{c:g}" in b.cell_data]

    # -- reportes -------------------------------------------------------------------
    def density(self, unit):
        return float(self.cfg["density"].get(unit, 2.6))

    def volume_report(self):
        """[(unidad, m3, t)]"""
        out = [(u, v, v * self.density(u)) for u, v in self.model.volumes().items()]
        return out + [(n, self.model.custom_volume(n), self.model.custom_volume(n) * self.density(n)) for n in self.model.custom]

    def contact_analysis(self, a, b=None):
        """Ley contra distancia al contacto a|b (estimation.contact_analysis) con los intervalos ya agrupados,
        el largo de compósito y el top-cut de la estimación; franjas de un compósito hasta 10 compósitos.
        b None = la unidad con más contactos con `a`. -> (b, centros, ley media, nº muestras, nº contactos)."""
        from .estimation import adjacent_units, contact_analysis

        if b is None:
            near = adjacent_units(self.intervals, a).most_common(1)
            b = near[0][0] if near else None
        L = self.cfg["composite"]
        return (b, *contact_analysis(self.intervals, self.assays or {}, a, b, L, L, 10 * L, self.cfg["topcut"]))

    def grade_tonnage(self):
        """Curva ley-tonelaje; con smu != [1,1,1] sobre bloques SMU diluidos (re-bloqueo)."""
        from .estimation import grade_tonnage, regularize

        if self.blocks is None:
            return []
        g, f = self.blocks.cell_data["grade"], self.cfg["smu"]
        if f != [1, 1, 1]:
            g, inside = regularize(g, np.array(self.blocks.dimensions) - 1, f)
            g[inside == 0] = np.nan
        bv = float(np.prod(self.cfg["block"])) * np.prod(f)
        return grade_tonnage(g, bv, self.density(self.cfg["domain"]), self.cfg["cutoffs"], self.cfg["unit"])

    def classification(self, cutoff=0.0):
        """[(categoría, t, ley, metal)] sobre la ley de corte (metal en t, según la unidad de ley)."""
        from .estimation import CLASSES, metal_factor

        if self.blocks is None:
            return []
        g, c = self.blocks.cell_data["grade"], self.blocks.cell_data["class"]
        bt = float(np.prod(self.cfg["block"])) * self.density(self.cfg["domain"])
        k = metal_factor(self.cfg["unit"])
        out = []
        for i, name in enumerate(CLASSES, 1):
            m = (c == i) & (g >= cutoff)
            out.append((name, m.sum() * bt, float(g[m].mean()) if m.any() else 0.0, float(g[m].sum()) * bt * k))
        return out

    def validation(self):
        """Acierto del modelo en los sondajes: fracción de metros cuya unidad modelada coincide con
        la registrada -> (total, {unidad: fracción})."""
        from .model import _point_at_depth, hole_path

        hit, tot = {}, {}
        for hid, ints in self.intervals.items():
            x, y, z, az, dip = self.collars[hid]
            mds, path = hole_path(x, y, z, az, dip, self.surveys.get(hid, []))
            for f, t, lith in ints:
                if lith not in self.units or t <= f:
                    continue
                d = np.arange(f + 1.0, t, 2.0) if t - f > 2 else np.array([(f + t) / 2])
                lab = self.model.label_at(np.array([_point_at_depth(mds, path, v) for v in d]))
                hit[lith] = hit.get(lith, 0.0) + float((lab == self.units.index(lith)).mean()) * (t - f)
                tot[lith] = tot.get(lith, 0.0) + (t - f)
        return sum(hit.values()) / max(sum(tot.values()), 1e-9), {u: hit[u] / tot[u] for u in tot}

    def report(self):
        el, un = self.cfg["element"], self.cfg["unit"]
        lines = ["VOLÚMENES Y TONELAJES POR UNIDAD", f"{'Unidad':<14}{'Volumen (m3)':>16}{'Tonelaje (t)':>16}"]
        lines += [f"{u:<14}{v:>16,.0f}{t:>16,.0f}" for u, v, t in self.volume_report()]
        gt = self.grade_tonnage()
        if gt:
            smu = "" if self.cfg["smu"] == [1, 1, 1] else f"  SMU {'x'.join(map(str, self.cfg['smu']))} bloques"
            lines += ["", f"CURVA LEY-TONELAJE  dominio {self.cfg['domain']}{smu}  ({self.vario})",
                      f"{'Corte ' + el + un:>12}{'Toneladas':>16}{'Ley media':>12}{'Metal (t)':>14}"]
            lines += [f"{c:>12.2f}{t:>16,.0f}{g:>12.3f}{m:>14,.0f}" for c, t, g, m in gt]
            lines += ["", "CLASIFICACIÓN (corte 0)", f"{'Categoría':<12}{'Toneladas':>16}{'Ley media':>12}{'Metal (t)':>14}"]
            lines += [f"{n:<12}{t:>16,.0f}{g:>12.3f}{m:>14,.0f}" for n, t, g, m in self.classification()]
        if self.sims is not None:
            lines += ["", "SIMULACIÓN SGS ({} realizaciones): toneladas ≥ {:g}  P10 {:,.0f} · P50 {:,.0f} · P90 {:,.0f}".format(
                len(self.sims[1]), self.sims[0], *self.sim_percentiles())]
        ind = self.indicator_probs()
        if ind:
            bt = float(np.prod(self.cfg["block"])) * self.density(self.cfg["domain"])
            lines += ["", "KRIGING DE INDICADORES  P(ley ≥ corte) por bloque",
                      f"{'Corte ' + el + un:>12}{'P media':>10}{'t con P ≥ 0,5':>18}"]
            lines += [f"{c:>12.2f}{np.nanmean(p):>10.2f}{(p >= 0.5).sum() * bt:>18,.0f}" for c, p in ind]
        if self.pit is not None:
            s = self.pit[1]
            lines += ["", "PIT ÓPTIMO (clausura máxima / Lerchs-Grossmann)",
                      f"  Mineral {s['t_mineral']:,.0f} t a {s['ley']:.3f}  ·  estéril {s['t_esteril']:,.0f} t  ·  "
                      f"razón E/M {s['razon']:.2f}  ·  valor US$ {s['valor']:,.0f}"]
        tot, per = self.validation()
        lines += ["", f"VALIDACIÓN EN SONDAJES: {tot:.1%} de los metros coinciden con el modelo"]
        lines += [f"  {u:<14}{v:>8.1%}" for u, v in per.items()]
        return "\n".join(lines)


def demo_project():
    """Proyecto del yacimiento sintético (geoform/data); genera los datos si faltan."""
    from . import synth

    path = os.path.join(DATA_DIR, "demo.geoform")
    if not os.path.exists(os.path.join(DATA_DIR, "collars.csv")):
        synth.generate(DATA_DIR)
    if os.path.exists(path):
        return Project.open(path)
    p = Project(path, name="Demo Pórfido Cu", assays="assays.csv", topography="terrain.asc",
                satellite="satellite.png", stratigraphy=synth.STRAT, intrusions=[synth.INTRUSION],
                veins=[synth.VEIN], faults=[synth.FAULT], domain=synth.INTRUSION,
                density={"Porfido": 2.7, "Cobertura": 2.0, "Veta": 2.9})
    p.save()
    return p


def demo():
    import tempfile

    p = demo_project().load()
    p.cfg["cell"] = 15.0
    p.log = lambda *_: None
    p.build()
    # sin agrupar y todos los contactos de depósito = volúmenes de antes (2026-12-05, celda 15)
    before = {"Cobertura": 5913000.0, "Volcanico": 44546625.0, "Sedimentario": 34458750.0,
              "Basamento": 63448312.5, "Porfido": 15103125.0, "Veta": 303649.6412912625}
    vm = p.model.volumes()
    assert list(vm) == list(before) and np.allclose(list(vm.values()), list(before.values()), rtol=1e-9), vm
    # análisis de contacto dominio | vecino con más contactos: muestras a ambos lados, pórfido más rico
    b, c, m, n, nc = p.contact_analysis(p.cfg["domain"])
    assert b == "Volcanico" and nc > 0 and n[c < 0].sum() > 0 and n[c > 0].sum() > 0, (b, nc, n)
    assert np.nanmean(m[c < 0]) > 2 * np.nanmean(m[c > 0]), m  # borde duro en el demo
    # agrupar dos litologías: desaparecen, aparece el grupo (~ suma de volúmenes) y los intervalos contiguos se funden
    q = demo_project()
    q.cfg.update(cell=15.0, lith_groups={"Volcanico": "Secuencia", "Sedimentario": "Secuencia"})
    q.log = lambda *_: None
    q.load().build(estimate=False)
    vq, n0 = q.model.volumes(), sum(p.lith_counts.values())
    assert "Volcanico" not in vq and "Sedimentario" not in vq and q.strat[1] == "Secuencia", (vq, q.strat)
    assert abs(vq["Secuencia"] - before["Volcanico"] - before["Sedimentario"]) < 0.05 * vq["Secuencia"], vq
    assert q.lith_counts == p.lith_counts and sum(len(v) for v in q.intervals.values()) < n0  # CSV intacto, se funden
    assert not any(a[2] == b[2] and a[1] == b[0] for v in q.intervals.values() for a, b in zip(v, v[1:]))
    # variograma y búsqueda por defecto = pipeline anterior (Variogram(xyz, vals) isótropo, 24 vecinos sin radio)
    from .estimation import Variogram, domain_block_model, domain_composites

    v, g = p.vario, p.blocks.cell_data["grade"]
    assert np.allclose([v.nugget, v.sill, v.range_major], [0.031065353522925988, 0.16518223724089096,
                                                           130.07726381488112], rtol=1e-6), v  # cifras de 2026-12-04
    assert np.isfinite(g).sum() == 15129 and np.isclose(np.nansum(g), 18650.3251127566, rtol=1e-6), np.nansum(g)
    xyz, vals, hids = domain_composites(p.collars, p.surveys, p.intervals, p.assays, p.cfg["domain"], p.cfg["composite"])
    old = Variogram(xyz, vals)
    assert (old.nugget, old.sill, old.range_major) == (v.nugget, v.sill, v.range_major)
    assert np.array_equal(domain_block_model(p.model, p.cfg["domain"], xyz, vals, hids, tuple(p.cfg["block"]), old)
                          .cell_data["grade"], g, equal_nan=True)
    # búsqueda: mínimo alto + radio chico -> bloques sin estimar (NaN, sin clase, fuera de reportes); radio enorme no
    for radii, some_nan in (([20.0, 20.0, 10.0], True), ([1e6, 1e6, 1e6], False)):
        b = domain_block_model(p.model, p.cfg["domain"], xyz, vals, hids, tuple(p.cfg["block"]), v, "kriging",
                               {"min": 12, "max": 24, "radii": radii})
        nan = np.isnan(b.cell_data["grade"]) & (b.cell_data["domain"] == 1)
        assert nan.any() == some_nan and not b.cell_data["class"][nan].any(), (radii, nan.sum())
    # modo manual: los parámetros del .geoform llegan intactos al kriging
    p.cfg["variogram"] = {"mode": "manual", "model": "gaussian", "nugget": 0.02, "sill": 0.2, "range": 90.0,
                          "ratios": [0.6, 0.3], "bearing": 45.0, "plunge": 15.0, "dip": 0.0}
    p.cfg["search"] = {"min": 4, "max": 20, "radii": [150.0, 90.0, 45.0]}
    p.estimate()
    kw = p.vario.kriging_kwargs()
    assert (kw["nugget"], kw["sill"], kw["range_"], kw["model_type"]) == (0.02, 0.2, 90.0, "gaussian"), kw
    assert np.allclose(kw["aniso_ratios"], [1, 0.6, 0.3]) and np.allclose(kw["rotation_matrix"][0][2],
                                                                           np.sin(np.radians(15))), kw
    p.cfg["variogram"], p.cfg["search"] = DEFAULTS["variogram"], DEFAULTS["search"]
    p.estimate()
    assert np.array_equal(p.blocks.cell_data["grade"], g, equal_nan=True)  # de vuelta a los valores por defecto
    # por defecto sin indicadores: misma curva ley-tonelaje que antes del kriging simple / de indicadores (2026-12-05)
    gt0 = p.grade_tonnage()
    assert p.indicator_probs() == [] and not any(k.startswith("prob_") for k in p.blocks.cell_data), p.blocks.cell_data
    assert np.allclose([r[1:3] for r in gt0], [[40848300.0, 1.2327533288886638]] * 5 + [  # (t, ley) cortes 0 a 1,5
        [40589100.0, 1.2369409398840687], [36944100.0, 1.2889830375270293], [31857300.0, 1.3487008463404546],
        [22285800.0, 1.4531753301745542], [7681500.0, 1.666282233141302]], rtol=1e-9), gt0
    # kriging de indicadores (cortes 0,5 y 1): dos probabilidades en [0, 1], P(≥ 1) ≤ P(≥ 0,5) y crecen con la ley
    from . import scene

    p.cfg["indicator_cutoffs"] = [0.5, 1.0]
    p.estimate()
    probs = dict(p.indicator_probs())
    ok = np.isfinite(g)
    assert {"prob_0.5", "prob_1"} <= set(p.blocks.cell_data.keys()) and list(probs) == [0.5, 1.0], probs
    assert all(0 <= np.nanmin(q) and np.nanmax(q) <= 1 for q in probs.values())
    assert np.nanmean(probs[1.0]) <= np.nanmean(probs[0.5]), [np.nanmean(q) for q in probs.values()]
    assert all(np.corrcoef(g[ok], q[ok])[0, 1] > 0 for q in probs.values())
    assert np.array_equal(p.blocks.cell_data["grade"], g, equal_nan=True) and "KRIGING DE INDICADORES" in p.report()
    assert {lab for _k, _g, lab, _b in scene.layers(p) if lab.startswith("Probabilidad Cu")} == {
        "Probabilidad Cu ≥ 0.5", "Probabilidad Cu ≥ 1"}
    # kriging simple (media = media de los compósitos): flujo completo; ley media de bloques cerca del ordinario
    from .kriging import simple_kriging_3d

    p.cfg["indicator_cutoffs"], p.cfg["method"] = [], "simple_kriging"
    p.estimate()
    sk = p.blocks.cell_data["grade"]
    assert np.array_equal(np.isfinite(sk), ok) and not np.allclose(sk[ok], g[ok]), np.nanmean(sk)
    assert abs(np.nanmean(sk) - np.nanmean(g)) < 0.02 * np.nanmean(g), (np.nanmean(sk), np.nanmean(g))
    i = np.flatnonzero(ok)[::997]  # muestra de bloques: lo mismo que kriging simple directo (no cae en IDW)
    assert np.allclose(sk[i], simple_kriging_3d(*p.comp, np.asarray(p.blocks.cell_centers().points)[i],
                                                n_neighbors=24, **p.vario.kriging_kwargs()))
    p.cfg["method"] = "kriging"
    p.estimate()
    assert np.array_equal(p.blocks.cell_data["grade"], g, equal_nan=True)
    vols = dict((u, v) for u, v, _ in p.volume_report())
    assert all(v > 0 for v in vols.values()), vols
    gt = p.grade_tonnage()
    assert gt[0][1] >= gt[-1][1] and gt[-1][2] >= gt[0][2], gt  # corte sube -> menos t, más ley
    cls = p.classification()
    assert abs(sum(t for _, t, _, _ in cls) - gt[0][1]) / gt[0][1] < 0.01, (cls, gt[0])  # categorías suman el total
    assert p.validation()[0] > 0.9, p.validation()
    p.cfg["smu"] = [2, 2, 2]
    smu = p.grade_tonnage()
    assert abs(smu[0][1] - gt[0][1]) / gt[0][1] < 0.3 and smu[0][2] <= gt[0][2], (smu[0], gt[0])  # dilución
    p.cfg["simulations"] = 2
    p.simulate()
    lo, _, hi = p.sim_percentiles()
    assert lo <= hi and 0 <= np.nanmin(p.blocks.cell_data["prob"]) <= np.nanmax(p.blocks.cell_data["prob"]) <= 1
    with tempfile.TemporaryDirectory() as tmp:
        q = Project.open(p.save(os.path.join(tmp, "x.geoform")))
        assert json.dumps(q.cfg["faults"]) == json.dumps(p.cfg["faults"]) and os.path.exists(q.file("collars"))
        # .geoform antiguo, sin las claves nuevas: toma los valores por defecto y carga igual
        old = {k: v for k, v in q.cfg.items() if k not in ("contacts", "lith_groups")}
        with open(os.path.join(tmp, "viejo.geoform"), "w", encoding="utf-8") as fh:
            json.dump(old, fh)
        o = Project.open(fh.name)
        o.log = lambda *_: None
        assert o.cfg["contacts"] == {} and o.cfg["lith_groups"] == {} and o.load().units == p.units, o.units
        assert all("points" not in f for f in o.cfg["faults"])  # fallas planas: sin la clave nueva
        # falla por puntos: guardar y abrir los conserva tal cual
        pts = [[1300.0, 2250.0, 450.0], [1360.0, 2300.0, 380.0], [1320.0, 2330.0, 300.0], [1280.0, 2260.0, 330.0]]
        o.cfg["faults"] = [{**o.cfg["faults"][0], "points": pts}]
        r = Project.open(o.save(os.path.join(tmp, "curva.geoform")))
        assert r.cfg["faults"][0]["points"] == pts, r.cfg["faults"]
    print("project: OK\n" + p.report())


if __name__ == "__main__":
    demo()
