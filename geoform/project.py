"""Proyecto GeoForm (.geoform, JSON): rutas de datos + parámetros del modelo.

Rutas relativas al archivo del proyecto. build() corre todo el pipeline:
datos -> modelo geológico -> compósitos -> variograma -> block model -> reportes.
"""
import json
import os
from collections import Counter

import numpy as np

from .app import DATA_DIR, edit_intervals, group_intervals, load_assays, load_project, unit_order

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
    "soft_boundary": {},           # {unidad vecina: m} borde blando: sus compósitos a ≤ m del contacto entran a
                                   # estimar el dominio (no al variograma); vacío = borde duro con todas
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
    "interval_edits": [],          # [{hole, from, to, lithology}] tramos reasignados al cargar (el CSV no cambia)
    "planned_holes": [],           # [{name, x, y, elev (None = terreno), azimuth, dip, length}] sondajes propuestos
    "indicator_cutoffs": [],       # kriging de indicadores: P(ley ≥ corte) por bloque, una por corte (vacío = no calcula)
    "sections": [],                # [{name, x, y, azimuth, width}] secciones guardadas del Perfil 2D (la activa es "section")
    "fault_filter": 3.0,           # m: descarta contactos de sondaje a menos de esto de una falla que los desplaza (0 = no)
    "interpolant": "thin_plate", "interpolant_range": 0.0,  # RBF del modelo geológico: thin_plate | spheroidal (alcance m, 0 = auto)
    "grade_shells": [],            # envolventes de ley por RBF de indicador: cortes de ley (vacío = no calcula)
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
        self.grade_shells = {}  # {corte: (campo por bloque, volumen m³, malla)} envolventes de indicador
        self.grade_shell_stats = {}  # {corte: grade_shell.shell_stats} tonelaje y ley dentro de cada envolvente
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
        csv_units = units
        if self.cfg["interval_edits"]:  # tramos reasignados (el CSV no cambia), antes de agrupar
            self.intervals = edit_intervals(self.intervals, self.cfg["interval_edits"], self.problems)
            units = unit_order(self.intervals)
        n = Counter(l for ints in self.intervals.values() for *_, l in ints)
        self.lith_counts = {u: n[u] for u in units}  # códigos del CSV, de somero a profundo
        groups = {k: v for k, v in self.cfg["lith_groups"].items() if v}
        new = {groups.get(u) or u for u in units if u not in csv_units}  # litologías que solo crean las ediciones
        if groups:  # agrupación: la configuración pasa a nombrar los grupos
            self.intervals = group_intervals(self.intervals, groups)
            units = unit_order(self.intervals)
            c, tr = self.cfg, lambda u: groups.get(u) or u
            for key in ("stratigraphy", "intrusions", "veins"):
                if c[key]:
                    c[key] = list(dict.fromkeys(map(tr, c[key])))
            c["domain"] = c["domain"] and tr(c["domain"])
            c["contacts"] = {tr(u): t for u, t in c["contacts"].items()}
            c["soft_boundary"] = {tr(u): d for u, d in c["soft_boundary"].items()}
            c["faults"] = [{**f, "affects": list(dict.fromkeys(map(tr, f["affects"])))} if f.get("affects") else f
                           for f in c["faults"]]
        intr, veins = self.cfg["intrusions"], self.cfg["veins"]
        self.strat = [u for u in (self.cfg["stratigraphy"] or units) if u not in intr and u not in veins]
        for u in units:  # unidad nueva de una edición: entra a la estratigrafía según la profundidad media de su techo
            if u in new and u not in self.strat and u not in intr and u not in veins:
                self.strat.insert(next((i for i, s in enumerate(self.strat)
                                        if s in units and units.index(s) > units.index(u)), len(self.strat)), u)
        self.units = self.strat + list(intr) + [v for v in veins if v in units]
        from .geomodel import check_affects

        for f in self.cfg["faults"]:  # «Afecta a» mal escrito o de una sola capa: la falla no desplazaría nada, sin aviso
            bad, moves = check_affects(f.get("affects") or [], self.strat, self.units[len(self.strat):])
            if bad:
                self.log(f"Falla {f['name']}: «Afecta a» nombra unidades que no existen ({', '.join(bad)})")
            if not moves:
                self.log(f"Falla {f['name']}: no desplaza nada (un contacto se desplaza si sus dos unidades están en «Afecta a»)")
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
                              anisotropy=self.cfg["anisotropy"], contacts=self.cfg["contacts"],
                              fault_filter=self.cfg["fault_filter"],
                              interpolant=self.cfg["interpolant"], interpolant_range=self.cfg["interpolant_range"]).build()
        self.blocks = self.vario = self.comp = self.all_comp = self.pit = self.xval = self.sims = None
        self.grade_shells = {}
        self.grade_shell_stats = {}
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
        self.comp_hids = hids  # sondaje de cada compósito de self.comp (búsqueda con máximo por sondaje)
        self.all_comp = domain_composites(self.collars, self.surveys, self.intervals, self.assays,
                                          None, self.cfg["composite"])[:2]
        vc = self.cfg["variogram"]
        # claves opcionales (falta = 1 estructura): "structures" 1 | 2 y, en manual, "sill2"/"range2" de la 2.ª
        ns = int(vc.get("structures", 1))
        man = (vc["nugget"], vc["sill"], vc["range"]) + ((vc.get("sill2"), vc.get("range2")) if ns > 1 else ())
        self.vario = Variogram(xyz, vals, model=vc["model"], bearing=vc["bearing"], plunge=vc["plunge"], dip=vc["dip"],
                               aniso_ratios=(1.0, *vc["ratios"]), n_structures=ns,
                               manual=man if vc["mode"] == "manual" else None)
        self.log(f"Variograma ({len(vals)} compósitos en {dom or 'todo'}): {self.vario}")
        if dom:
            from .estimation import cross_validate, soft_boundary_composites
            from .pit import optimize

            ex, ev, eh = xyz, vals, hids  # datos de estimación = dominio + vecinas de borde blando
            self.soft_comp = {}
            if self.cfg["soft_boundary"]:
                sx, sv, sh, self.soft_comp = soft_boundary_composites(
                    self.collars, self.surveys, self.intervals, self.assays, dom, self.cfg["soft_boundary"],
                    self.cfg["composite"])
                self.log("Borde blando: " + ", ".join(f"{u} +{n} compósitos (≤ {self.cfg['soft_boundary'][u]:g} m)"
                                                     for u, n in self.soft_comp.items()))
                if len(sv):
                    sv = np.minimum(sv, self.cfg["topcut"]) if self.cfg["topcut"] else sv
                    ex, ev, eh = np.vstack([xyz, sx]), np.concatenate([vals, sv]), np.concatenate([hids, sh])
            self.n_est = len(ev)
            self.blocks = domain_block_model(self.model, dom, ex, ev, eh, tuple(self.cfg["block"]), self.vario,
                                             self.cfg["method"], self.cfg["search"])
            # validación cruzada solo con compósitos del dominio: valida el variograma, que se ajusta con ellos
            # misma búsqueda y método que los bloques; kriging simple con la media de los bloques (la de ev)
            self.xval = cross_validate(xyz, vals, self.vario, search=self.cfg["search"], method=self.cfg["method"],
                                       mean=float(np.mean(ev)), hole_ids=hids)
            self.log("Validación cruzada: " + ", ".join(f"{k} {v:.3f}" for k, v in self.xval[2].items()))
            if len(self.xval[0]) == 0:  # la búsqueda no estimó ningún compósito: sin gráfico de validación
                self.xval = None
            self.indicators()
            self.envelopes()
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
        from .estimation import indicator_kriging, order_relations

        b = self.blocks
        m = b.cell_data["domain"] > 0
        centers = np.asarray(b.cell_centers().points)[m]
        cuts = sorted(set(self.cfg["indicator_cutoffs"]))  # la corrección de orden pide cortes crecientes
        raw = np.full((b.n_cells, len(cuts)), np.nan)
        for j, c in enumerate(cuts):
            raw[m, j] = indicator_kriging(self.comp[0], self.comp_raw, centers, c, self.vario, self.cfg["search"],
                                          self.comp_hids)
        fixed = order_relations(raw)
        if len(cuts) > 1:
            d = np.abs(fixed - raw)
            self.log(f"Relaciones de orden entre cortes: {int((np.nan_to_num(d) > 0).any(axis=1).sum())} bloques "
                     f"corregidos, corrección máxima {np.nanmax(d, initial=0):.3f}")
        for j, c in enumerate(cuts):
            p = fixed[:, j].copy()  # columna contigua para VTK
            b.cell_data[f"prob_{c:g}"] = p
            self.log(f"Kriging de indicadores {self.cfg['element']} ≥ {c:g}: probabilidad media {np.nanmean(p):.2f}")

    def envelopes(self):
        """Envolventes de ley por RBF de indicador (grade_shell.indicator_shell), una por corte de cfg["grade_shells"]
        (vacío = nada). Compósitos de TODO el modelo sin top-cut (self.all_comp, como las envolventes numéricas): los
        del dominio son casi todos ≥ corte en el demo y no cerrarían la envolvente. Anisotropía de los RBF geológicos.
        Grilla de bloques del proyecto; el volumen cuenta solo los bloques bajo la topografía."""
        from .grade_shell import indicator_shell

        c = np.asarray(self.blocks.cell_centers().points)
        under = self.model.topo(c) >= 0
        self.grade_shells = {}
        for k in self.cfg["grade_shells"]:
            self.grade_shells[k] = indicator_shell(*self.all_comp, k, self.blocks, under, A=self.model.A)
            self.log(f"Envolvente de ley {self.cfg['element']} ≥ {k:g} (RBF de indicador): "
                     f"{self.grade_shells[k][1]:,.0f} m³")
        # tonelaje y ley dentro de cada envolvente: densidad de la unidad de cada bloque (label_at en el centro;
        # fuera del modelo, la de por defecto) y ley de los bloques estimados (dominio)
        self.grade_shell_stats = {}
        if self.grade_shells:
            from .grade_shell import shell_stats

            d = np.array([self.density(u) for u in self.units] + [self.density(None)])
            dens = d[self.model.label_at(c)]  # label -1 -> último = densidad por defecto
            bv = float(np.prod(self.blocks.spacing))
            for k, (f, _v, _m) in self.grade_shells.items():
                s = self.grade_shell_stats[k] = shell_stats(f, bv, dens, self.blocks.cell_data["grade"], self.cfg["unit"])
                self.log(f"  {s['t']:,.0f} t; ley media {s['ley']:.3f} {self.cfg['unit']} en el {s['frac_ley']:.0%} "
                         f"con ley estimada; metal {s['metal']:,.0f} t")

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
        if self.model.faults:
            from .geomodel import fault_throw
            lines += ["", "FALLAS · salto vertical aparente = cota yacente - colgante (> 0 colgante hundido)"]
            for i, f in enumerate(self.model.faults):
                lines += [f"  {f['name']}"] + [f"    {k:<24}" + ("no lo desplaza" if v is None else
                                                             f"{v[0]:>7.1f} m  (RIQ {v[1]:.1f} m, {v[2]} columnas)")
                                               for k, v in fault_throw(self.model, i).items()]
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
        if self.grade_shells:
            lines += ["", "ENVOLVENTES DE LEY  RBF de indicador, isosuperficie 0,5 (compósitos de todo el modelo)",
                      f"{'Corte ' + el + un:>12}{'Volumen (m3)':>16}{'Toneladas':>16}{'Ley media':>12}{'Metal (t)':>14}"
                      f"{'% con ley':>11}"]
            st = getattr(self, "grade_shell_stats", {})
            lines += [f"{c:>12.2f}{v:>16,.0f}" + ("" if c not in st else
                      f"{st[c]['t']:>16,.0f}{st[c]['ley']:>12.3f}{st[c]['metal']:>14,.0f}{st[c]['frac_ley']:>11.1%}")
                      for c, (_f, v, _m) in self.grade_shells.items()]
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
    before = {"Cobertura": 5913000.0, "Volcanico": 44487562.5, "Sedimentario": 34396312.5,  # con fault_filter 3 m
              "Basamento": 63569812.5, "Porfido": 15103125.0, "Veta": 303649.6412912625}
    vm = p.model.volumes()
    assert p.cfg["interval_edits"] == []  # sin tramos reasignados: mismos volúmenes
    assert list(vm) == list(before) and np.allclose(list(vm.values()), list(before.values()), rtol=1e-9), vm
    # sin fallas: volúmenes de antes de "affects" y fault_filter (2026-12-05, celda 15)
    s = demo_project()
    s.cfg.update(cell=15.0, faults=[])
    s.log = lambda *_: None
    vs = s.load().build(estimate=False).model.volumes()
    assert np.allclose(list(vs.values()), [5926500.0, 44420062.5, 34565062.5, 63455062.5, 15103125.0,
                                           303649.6412912625], rtol=1e-9), vs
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
    # tramos reasignados: 300 m de pórfido de DDH-120 pasan a Volcanico (30 compósitos de 10 m menos en el dominio),
    # una litología nueva entra a la estratigrafía según su profundidad y una edición inválida se reporta
    from .estimation import domain_composites as dc

    e = demo_project()
    e.cfg.update(cell=15.0, interval_edits=[{"hole": "DDH-120", "from": 100.0, "to": 400.0, "lithology": "Volcanico"},
                                            {"hole": "DDH-000", "from": 100.0, "to": 134.0, "lithology": "Andesita"},
                                            {"hole": "NO-EXISTE", "from": 0.0, "to": 10.0, "lithology": "Volcanico"}])
    e.log = lambda *_: None
    e.load()
    assert e.intervals["DDH-120"] == [(0.0, 12.0, "Cobertura"), (12.0, 42.0, "Volcanico"), (42.0, 100.0, "Porfido"),
                                      (100.0, 400.0, "Volcanico"), (400.0, 436.0, "Porfido")], e.intervals["DDH-120"]
    ncomp = lambda r: len(dc(r.collars, r.surveys, r.intervals, r.assays, "Porfido", r.cfg["composite"])[1])  # noqa: E731
    assert ncomp(p) - ncomp(e) == 30, (ncomp(p), ncomp(e))
    assert [x[:3] for x in e.problems if x[1] == "interval_edits"] == [("NO-EXISTE", "interval_edits", 3)], e.problems
    assert e.strat == ["Cobertura", "Volcanico", "Andesita", "Sedimentario", "Basamento"] and "Andesita" in e.units
    e.build(estimate=False)
    assert e.model.volumes()["Andesita"] > 0 and "Andesita" in e.validation()[1], e.model.volumes()
    # variograma y búsqueda por defecto = pipeline anterior (Variogram(xyz, vals) isótropo, 24 vecinos sin radio)
    from .estimation import Variogram, domain_block_model, domain_composites

    v, g = p.vario, p.blocks.cell_data["grade"]
    assert np.allclose([v.nugget, v.sill, v.range_major], [0.031065353522925988, 0.16518223724089096,
                                                           130.07726381488112], rtol=1e-6), v  # cifras de 2026-12-04
    assert np.isfinite(g).sum() == 15129 and np.isclose(np.nansum(g), 18650.3251127566, rtol=1e-6), np.nansum(g)
    gt0 = p.grade_tonnage()  # ley-tonelaje de 2026-12-05 (corte 0, 1.0 y 1.5) con borde duro
    assert np.allclose([gt0[0][1:3], gt0[7][1:3], gt0[9][1:3]], [[40848300.0, 1.2327533288886638],
                       [31857300.0, 1.3487008463404546], [7681500.0, 1.666282233141302]], rtol=1e-9), gt0
    assert p.soft_comp == {} and p.n_est == len(p.comp[1])  # borde duro: solo compósitos del dominio
    # borde blando de 30 m hacia el vecino con más contactos: más datos, mismo variograma, ley media más baja
    nb = p.contact_analysis(p.cfg["domain"])[0]
    p.cfg["soft_boundary"] = {nb: 30.0}  # dict nuevo: el de DEFAULTS no se toca
    p.estimate()
    gs = p.blocks.cell_data["grade"]
    assert p.soft_comp[nb] > 0 and p.n_est == len(p.comp[1]) + p.soft_comp[nb], (p.soft_comp, p.n_est)
    assert (p.vario.nugget, p.vario.sill, p.vario.range_major) == (v.nugget, v.sill, v.range_major)
    assert np.nanmean(gs) < np.nanmean(g) and np.isfinite(gs).sum() >= np.isfinite(g).sum(), np.nanmean(gs)
    soft_mean, p.cfg["soft_boundary"] = np.nanmean(gs), {}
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
        p.cfg["sections"] = [{"name": "S-01", "x": 1250.5, "y": 2300.25, "azimuth": 45.0, "width": 30.0}]
        q = Project.open(p.save(os.path.join(tmp, "x.geoform")))
        assert json.dumps(q.cfg["faults"]) == json.dumps(p.cfg["faults"]) and os.path.exists(q.file("collars"))
        assert q.cfg["sections"] == p.cfg["sections"] and DEFAULTS["sections"] == []  # secciones guardadas
        # .geoform antiguo, sin las claves nuevas: toma los valores por defecto y carga igual
        old = {k: v for k, v in q.cfg.items() if k not in ("contacts", "lith_groups", "soft_boundary", "interval_edits", "sections")}
        with open(os.path.join(tmp, "viejo.geoform"), "w", encoding="utf-8") as fh:
            json.dump(old, fh)
        o = Project.open(fh.name)
        o.log = lambda *_: None
        assert o.cfg["contacts"] == {} and o.cfg["lith_groups"] == {} and o.load().units == p.units, o.units
        assert o.cfg["interval_edits"] == [] and o.intervals == p.intervals
        # tramos reasignados: guardar y abrir los conserva y vuelven a aplicarse al cargar
        o.cfg["interval_edits"] = e.cfg["interval_edits"][:2]
        r = Project.open(o.save(os.path.join(tmp, "tramos.geoform")))
        r.log = lambda *_: None
        assert r.cfg["interval_edits"] == e.cfg["interval_edits"][:2] and r.load().intervals == e.intervals
        assert o.cfg["sections"] == []
        assert all("points" not in f for f in o.cfg["faults"])  # fallas planas: sin la clave nueva
        # falla por puntos: guardar y abrir los conserva tal cual
        pts = [[1300.0, 2250.0, 450.0], [1360.0, 2300.0, 380.0], [1320.0, 2330.0, 300.0], [1280.0, 2260.0, 330.0]]
        o.cfg["faults"] = [{**o.cfg["faults"][0], "points": pts}]
        assert o.cfg["soft_boundary"] == {}  # .geoform sin la clave: borde duro
        o.cfg["soft_boundary"] = {"Volcanico": 30.0}
        r = Project.open(o.save(os.path.join(tmp, "curva.geoform")))
        assert r.cfg["faults"][0]["points"] == pts and r.cfg["soft_boundary"] == {"Volcanico": 30.0}, r.cfg
        # affects: guardar y abrir la conserva; al agrupar litologías pasa a nombrar los grupos
        aff = ["Volcanico", "Sedimentario", "Basamento"]
        o.cfg["faults"] = [{**o.cfg["faults"][0], "affects": aff}]
        r = Project.open(o.save(os.path.join(tmp, "afecta.geoform")))
        assert r.cfg["faults"][0]["affects"] == aff, r.cfg["faults"]
        r.cfg["lith_groups"], r.log = {"Volcanico": "Secuencia", "Sedimentario": "Secuencia"}, lambda *_: None
        assert r.load().cfg["faults"][0]["affects"] == ["Secuencia", "Basamento"], r.cfg["faults"]
        msgs = []  # con unidades contiguas no avisa; un nombre mal escrito (queda una sola capa) sí
        r.log = msgs.append
        r.cfg["faults"] = [{**r.cfg["faults"][0], "affects": r.strat[-2:]}]
        r.load()
        assert not any("Afecta" in m or "desplaza" in m for m in msgs), (msgs, r.strat)
        r.cfg["faults"] = [{**r.cfg["faults"][0], "affects": ["Secuensia", "Basamento"]}]
        r.load()
        assert sum("no existen (Secuensia)" in m for m in msgs) == 1 and sum("no desplaza nada" in m for m in msgs) == 1, msgs
        r.log = lambda *_: None
        with open(os.path.join(tmp, "sin_filtro.geoform"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in old.items() if k != "fault_filter"}, fh)
        assert Project.open(fh.name).cfg["fault_filter"] == 3.0
    # interpolante esferoidal: el demo construye, acierta en sondajes como el thin-plate (96,8 % con celda 15; el
    # esferoidal mide 96,9 %, umbral 90 %) y sus volúmenes quedan a < 3 % de los de `before` (medido: Veta −1,6 %, resto < 1 %).
    # Con el valor por defecto (thin_plate) los volúmenes son los de `before` (assert de arriba, rtol 1e-9).
    assert DEFAULTS["interpolant"] == "thin_plate" and DEFAULTS["interpolant_range"] == 0.0
    e = demo_project()
    e.cfg.update(cell=15.0, interpolant="spheroidal")
    e.log = lambda *_: None
    ve = e.load().build(estimate=False).model.volumes()
    acc_e = e.validation()[0]
    assert acc_e >= 0.90 and list(ve) == list(before), (acc_e, ve)
    assert all(abs(ve[u] - v) < 0.03 * v for u, v in before.items()), ve
    with tempfile.TemporaryDirectory() as tmp:  # guardar/abrir conserva las claves; un .geoform sin ellas toma el TPS
        e.cfg["interpolant_range"] = 250.0
        r = Project.open(e.save(os.path.join(tmp, "esf.geoform")))
        assert (r.cfg["interpolant"], r.cfg["interpolant_range"]) == ("spheroidal", 250.0), r.cfg
        with open(os.path.join(tmp, "sin_interp.geoform"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in r.cfg.items() if k not in ("interpolant", "interpolant_range")}, fh)
        assert (Project.open(fh.name).cfg["interpolant"], Project.open(fh.name).cfg["interpolant_range"]) == ("thin_plate", 0.0)
    print(f"project: esferoidal acierto en sondajes {acc_e:.1%}; "
          + ", ".join(f"{u} {ve[u] / v - 1:+.2%}" for u, v in before.items()))
    rep = p.report()
    assert "FALLAS" in rep and "Techo Sedimentario" in rep, rep
    # kriging de indicadores: orden entre cortes y columnas prob_<corte> en el CSV de bloques (2026-12-05)
    import csv

    from .export import write_block_csv

    with tempfile.TemporaryDirectory() as tmp:
        with open(write_block_csv(p, os.path.join(tmp, "sin.csv")), newline="") as fh:
            assert next(csv.reader(fh)) == ["X", "Y", "Z", "DX", "DY", "DZ", "LITO", "Cu", "DENSIDAD"]  # como antes
        p.cfg["indicator_cutoffs"] = [1.0, 0.5]  # desordenados a propósito: se corrigen ordenados, el cfg no cambia
        p.indicators()
        assert p.cfg["indicator_cutoffs"] == [1.0, 0.5]
        pr = np.column_stack([p.blocks.cell_data["prob_0.5"], p.blocks.cell_data["prob_1"]])
        gk = p.blocks.cell_data["grade"]
        assert np.isfinite(pr[np.isfinite(gk)]).all() and np.nanmin(pr) >= 0 and np.nanmax(pr) <= 1
        assert (pr[np.isfinite(gk), 0] >= pr[np.isfinite(gk), 1]).all()  # P(≥ 0,5) ≥ P(≥ 1) en cada bloque
        with open(write_block_csv(p, os.path.join(tmp, "con.csv")), newline="") as fh:
            rows = list(csv.reader(fh))
        assert rows[0][:9] == ["X", "Y", "Z", "DX", "DY", "DZ", "LITO", "Cu", "DENSIDAD"]
        assert sorted(rows[0][9:]) == ["prob_0.5", "prob_1"], rows[0]
        keep = (p.model.label_at(np.asarray(p.blocks.cell_centers().points)) >= 0) & np.isfinite(gk)
        for col in ("prob_0.5", "prob_1"):
            v = np.array([float(r[rows[0].index(col)]) for r in rows[1:]])
            assert len(v) == keep.sum() and np.allclose(v, p.blocks.cell_data[col][keep], atol=5e-5), col
        p.cfg["indicator_cutoffs"] = []
    # envolventes de ley por RBF de indicador: por defecto nada (sin capas ni sección); con 0,5 y 1 la de mayor corte
    # cabe en la de menor (volumen menor o igual), ambas cerradas, y las leyes de bloques no cambian
    assert DEFAULTS["grade_shells"] == [] and p.grade_shells == {} and "ENVOLVENTES DE LEY" not in rep
    keys0 = [k for k, *_ in scene.layers(p)]
    assert not any(k.startswith("gshell:") for k in keys0), keys0
    g1 = p.blocks.cell_data["grade"].copy()
    p.cfg["grade_shells"] = [0.5, 1.0]
    p.envelopes()
    (f05, v05, m05), (f1, v1, m1) = p.grade_shells[0.5], p.grade_shells[1.0]
    box = p.blocks.n_cells * float(np.prod(p.cfg["block"]))
    assert 0 < v1 <= v05 < box and m05.n_open_edges == 0 == m1.n_open_edges, (v05, v1, box)
    assert np.array_equal(p.blocks.cell_data["grade"], g1, equal_nan=True) and "ENVOLVENTES DE LEY" in p.report()
    assert [k for k, *_ in scene.layers(p)] == keys0 + ["gshell:0.5", "gshell:1"], [k for k, *_ in scene.layers(p)]
    with tempfile.TemporaryDirectory() as tmp:  # guardar y abrir conserva los cortes; sin la clave = []
        q = Project.open(p.save(os.path.join(tmp, "envolventes.geoform")))
        assert q.cfg["grade_shells"] == [0.5, 1.0], q.cfg["grade_shells"]
        with open(os.path.join(tmp, "sin_envolventes.geoform"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in q.cfg.items() if k != "grade_shells"}, fh)
        assert Project.open(fh.name).cfg["grade_shells"] == []
    print(f"envolventes de ley: ≥ 0,5 {v05:,.0f} m³ · ≥ 1 {v1:,.0f} m³")
    # envolventes: tonelaje, ley media y metal (2026-12-07). Corte más alto -> envolvente interior: menos t, más ley.
    # Ley media ≥ corte: la envolvente encierra donde la mayoría de los compósitos supera el corte y la ley es
    # asimétrica positiva (media ≥ mediana), así que su media debe superarlo; holgura de 10 % por el suavizado del
    # kriging en el borde. Metal con la convención de grade_tonnage: t con ley × ley × metal_factor("%") = / 100.
    st = p.grade_shell_stats
    s05, s1 = st[0.5], st[1.0]
    assert list(st) == [0.5, 1.0] and (s05["volumen"], s1["volumen"]) == (v05, v1), st
    assert 0 < s1["t"] <= s05["t"] and s1["ley"] >= s05["ley"], (s05, s1)
    assert all(st[c]["ley"] >= 0.9 * c and 0 < st[c]["frac_ley"] <= 1 for c in st), st
    assert all(np.isclose(s["metal"], s["t_ley"] * s["ley"] / 100, rtol=1e-12) for s in st.values()), st
    dz = p.model.label_at(np.asarray(p.blocks.cell_centers().points))  # t = Σ volumen × densidad de la unidad, a mano
    ins = np.nan_to_num(f1, nan=0) >= 0.5
    bvol = float(np.prod(p.cfg["block"]))
    assert np.isclose(s1["t"], sum(bvol * p.density(p.units[k] if k >= 0 else None) for k in dz[ins]), rtol=1e-12)
    rep_env = p.report().split("ENVOLVENTES DE LEY")[1].splitlines()
    assert rep_env[2].startswith(f"{0.5:>12.2f}{v05:>16,.0f}") and f"{s05['t']:>16,.0f}" in rep_env[2], rep_env
    # exportación: una malla por envolvente en cada formato de malla, en cota (z = −profundidad del motor);
    # sin cortes, la misma lista de archivos que antes
    import pyvista as pv

    from .export import export_all

    with tempfile.TemporaryDirectory() as tmp:
        con = export_all(p, os.path.join(tmp, "con"))
        saved = p.grade_shells, p.grade_shell_stats
        p.cfg["grade_shells"] = []
        p.envelopes()
        assert p.grade_shells == {} == p.grade_shell_stats and p.report() == rep  # sin cortes, reporte de antes
        sin = export_all(p, os.path.join(tmp, "sin"))
        p.cfg["grade_shells"] = [0.5, 1.0]
        p.grade_shells, p.grade_shell_stats = saved
        names = lambda fs: [os.path.basename(x) for x in fs]  # noqa: E731
        new = [f"envolvente_indicador_Cu_{c}.{e}" for c in ("0.5", "1") for e in ("dxf", "obj", "stl", "ply", "ts", "vtk")]
        assert not any("envolvente" in x for x in names(sin)) and sorted(names(con)) == sorted(names(sin) + new), names(con)
        assert all(os.path.getsize(os.path.join(tmp, "con", x)) > 0 for x in new)
        for c, mesh in ((0.5, m05), (1.0, m1)):
            q = pv.read(os.path.join(tmp, "con", f"envolvente_indicador_Cu_{c:g}.ply"))
            a, b = np.asarray(q.points, float), np.asarray(mesh.points, float) * [1, 1, -1]
            assert q.n_points == mesh.n_points and np.allclose(a[np.lexsort(a.T)], b[np.lexsort(b.T)], atol=1e-3)
            zb = p.blocks.bounds  # profundidades del motor -> la malla queda entre las cotas de la grilla (± medio bloque)
            assert -zb[5] - bvol ** (1 / 3) <= a[:, 2].min() < a[:, 2].max() <= -zb[4] + bvol ** (1 / 3), (a[:, 2].min(), zb)
            assert a[:, 2].max() > 0, a[:, 2].max()  # cotas positivas (el motor tiene z = profundidad, > 0 bajo cota 0)
    print("envolventes de ley: " + " · ".join(f"≥ {c:g} {s['t'] / 1e6:,.1f} Mt a {s['ley']:.3f} % "
                                               f"({s['frac_ley']:.0%} con ley), metal {s['metal']:,.0f} t" for c, s in st.items()))
    # búsqueda por octantes y máximo por sondaje (2026-12-07), en una copia: `p` y `p.cfg` quedan como estaban
    import copy
    import time

    gd = p.blocks.cell_data["grade"]
    q = copy.copy(p)
    q.cfg = {**p.cfg, "search": {**p.cfg["search"], "octant": 2, "per_hole": 3}, "simulations": 0, "grade_shells": []}
    q.log = lambda *_: None
    t0 = time.perf_counter()
    q.estimate()
    t_oct = time.perf_counter() - t0
    go = q.blocks.cell_data["grade"]
    ok = np.isfinite(gd)
    assert np.isfinite(go).sum() > 0.99 * ok.sum() and not np.allclose(go[ok], gd[ok]), np.isfinite(go).sum()
    assert q.xval is not None and q.xval[2]["RMSE"] != p.xval[2]["RMSE"]
    assert np.array_equal(p.blocks.cell_data["grade"], gd, equal_nan=True)
    assert p.cfg["search"] == DEFAULTS["search"] and "octant" not in DEFAULTS["search"]
    with tempfile.TemporaryDirectory() as tmp:  # guardar/abrir conserva las claves; sin ellas, la búsqueda de siempre
        assert Project.open(q.save(os.path.join(tmp, "octantes.geoform"))).cfg["search"] == q.cfg["search"]
    print(f"búsqueda octantes 2 + por sondaje 3: {int(np.isfinite(go).sum())} bloques estimados (por defecto "
          f"{int(ok.sum())}), ley media {np.nanmean(go):.4f} (por defecto {np.nanmean(gd):.4f}), xval RMSE "
          f"{q.xval[2]['RMSE']:.4f}, estimación {t_oct:.1f} s")
    # kriging universal (deriva lineal, 2026-12-07), también en una copia: leyes cerca del ordinario y xval calculada
    q = copy.copy(p)
    q.cfg = {**p.cfg, "method": "universal_kriging", "simulations": 0, "grade_shells": []}
    q.log = lambda *_: None
    t0 = time.perf_counter()
    q.estimate()
    t_uk = time.perf_counter() - t0
    gu = q.blocks.cell_data["grade"]
    r_uk = np.corrcoef(gu[ok], gd[ok])[0, 1]
    assert np.array_equal(np.isfinite(gu), ok) and not np.allclose(gu[ok], gd[ok]), np.nanmean(gu)
    assert abs(np.nanmean(gu) - np.nanmean(gd)) < 0.03 * np.nanmean(gd) and r_uk > 0.9, (np.nanmean(gu), r_uk)
    assert q.xval is not None and np.isfinite(q.xval[2]["RMSE"]) and q.xval[2]["RMSE"] != p.xval[2]["RMSE"]
    assert np.array_equal(p.blocks.cell_data["grade"], gd, equal_nan=True) and p.cfg["method"] == "kriging"
    print(f"kriging universal: ley media {np.nanmean(gu):.4f} (ordinario {np.nanmean(gd):.4f}), correlación "
          f"{r_uk:.4f}, xval RMSE {q.xval[2]['RMSE']:.4f} (ordinario {p.xval[2]['RMSE']:.4f}), "
          f"{int((gu[ok] == gd[ok]).sum())} bloques con ordinario (vecinos sin deriva definida), estimación {t_uk:.1f} s")
    # variograma de dos estructuras (cfg["variogram"]["structures"]); deja p y p.cfg como estaban
    saved, path0 = dict(p.cfg), p.path
    st0 = (p.blocks, p.xval, p.vario, p.pit, p.sims, p.grade_shells)
    b0, cls0 = p.blocks.cell_data["grade"], p.blocks.cell_data["class"]
    p.cfg.update(grade_shells=[], simulations=0)  # más rápido; no cambian leyes, clases ni xval
    msgs = []
    p.log = msgs.append
    # (a) "structures": 1 explícito = sin la clave (bit a bit: variograma, leyes, clases y xval)
    p.cfg["variogram"] = {**DEFAULTS["variogram"], "structures": 1}
    p.estimate()
    assert (p.vario.nugget, p.vario.sill, p.vario.range_major) == (st0[2].nugget, st0[2].sill, st0[2].range_major)
    assert np.array_equal(p.blocks.cell_data["grade"], b0, equal_nan=True) and np.array_equal(p.blocks.cell_data["class"], cls0)
    assert p.xval[2] == st0[1][2], (p.xval[2], st0[1][2])
    # (b) automático con 2: dos estructuras ajustadas que llegan al kriging y que el log y el reporte listan. El demo
    # tiene una sola escala: el ajuste da dos esféricos de ~130 m cuya suma = el de una estructura (misma meseta, leyes
    # casi iguales); que el kriging cambie con dos escalas reales se prueba en estimation.demo
    p.cfg["variogram"] = {**DEFAULTS["variogram"], "structures": 2}
    msgs.clear()
    p.estimate()
    v2s = p.vario.structures
    assert len(v2s) == 2 and "structures" in p.vario.kriging_kwargs(), v2s
    assert np.isclose(p.vario.sill, st0[2].sill, rtol=1e-3) and np.allclose([r for *_, r in v2s], 130.08, rtol=1e-3), v2s
    assert np.allclose(p.blocks.cell_data["grade"], b0, equal_nan=True, rtol=1e-3), np.nanmean(p.blocks.cell_data["grade"])
    tags = [f"sill={s:.4f}, range={r:.0f}" for _n, s, r in v2s]
    assert all(t in "\n".join(msgs) and t in p.report() for t in tags), (tags, msgs[:2])
    # (c) manual con 2 fijadas: estructuras exactas y nugget + Σ mesetas parciales = meseta
    man2 = {**DEFAULTS["variogram"], "mode": "manual", "nugget": 0.03, "sill": 0.17, "range": 40.0,
            "structures": 2, "sill2": 0.08, "range2": 160.0}
    p.cfg["variogram"] = man2
    p.estimate()
    assert p.vario.structures == [(0.03, 0.17 - 0.03 - 0.08, 40.0), (0.0, 0.08, 160.0)], p.vario.structures
    assert np.isclose(p.vario.nugget + sum(s for _n, s, _r in p.vario.structures), 0.17) and p.vario.sill == 0.17
    assert p.vario.range_major == 160.0 and p.vario.range_h == 160.0  # clasificación: alcance de la más larga
    assert "range=40" in p.report() and "range=160" in p.report()
    # (d) guardar/abrir conserva las claves; un .geoform sin ellas = una estructura
    with tempfile.TemporaryDirectory() as tmp:
        q = Project.open(p.save(os.path.join(tmp, "anidado.geoform")))
        assert q.cfg["variogram"] == man2, q.cfg["variogram"]
    p.cfg, p.path = saved, path0
    p.blocks, p.xval, p.vario, p.pit, p.sims, p.grade_shells = st0
    p.log = lambda *_: None
    print(f"variograma anidado (auto, demo): {', '.join(tags)}")
    # validación cruzada y clasificación con cfg["search"] y cfg["method"]: por defecto, los números de antes
    # (2026-12-05: sesgo, R, RMSE; Medido / Indicado / Inferido en t)
    from .estimation import classify, cross_validate
    assert list(p.xval[2]) == ["sesgo", "R", "RMSE"] and np.allclose(
        list(p.xval[2].values()), [0.006802932010766408, 0.7167581128682813, 0.2676751704918641], rtol=1e-9), p.xval[2]
    assert [t for _c, t, _g, _m in p.classification()] == [4522500.0, 34981200.0, 1344600.0], p.classification()  # 2026-12-07: con la búsqueda (24 vecinos)
    # búsqueda cambiada + kriging simple: la xval y la clase de los bloques usan esa búsqueda y ese método
    sr = {"min": 4, "max": 20, "radii": [150.0, 90.0, 45.0]}
    p.cfg["search"], p.cfg["method"], p.cfg["simulations"] = sr, "simple_kriging", 0
    p.estimate()
    xs = cross_validate(*p.comp, p.vario, search=sr, method="simple_kriging", mean=float(np.mean(p.comp[1])))
    assert p.xval[2] == xs[2] and p.xval[2]["RMSE"] != 0.2676751704918641, p.xval[2]
    b = p.blocks
    m = (b.cell_data["domain"] == 1) & np.isfinite(b.cell_data["grade"])
    cs = classify(*p.comp, hids, np.asarray(b.cell_centers().points), m, p.vario, n=3, n_holes=5, k=3, search=sr)
    assert np.array_equal(b.cell_data["class"], cs), (np.bincount(b.cell_data["class"]), np.bincount(cs))
    p.cfg["search"] = {"min": 24, "max": 24, "radii": [1.0, 1.0, 1.0]}  # nada estimable: xval None, sin error
    p.estimate()
    assert p.xval is None and "FALLAS" in p.report()
    print(f"project: OK  borde blando {nb} 30 m: ley media de bloques {np.nanmean(g):.3f} -> {soft_mean:.3f}\n"
          + rep)


if __name__ == "__main__":
    demo()
