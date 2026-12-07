"""Estimación de recursos: compósitos por dominio, variografía, kriging en
bloques restringido al dominio geológico y curva ley-tonelaje."""
import numpy as np

from .grade import composite
from .kriging import ordinary_kriging_3d, ordinary_kriging_3d_variance, simple_kriging_3d
from .model import _point_at_depth, hole_path

# JORC classification categories (1-indexed in classify output)
CLASSES = ['Medido', 'Indicado', 'Inferido']


def domain_composites(collars, surveys, intervals, assays, domain=None, length=10.0):
    """Compósitos de `length` m; con domain, solo los cuyo punto medio cae en esa litología.
    -> (xyz (N,3), values (N,), hole_ids (N,))."""
    xyz, vals, hids = [], [], []
    for hid, rows in assays.items():
        if hid not in collars:
            continue
        x, y, z, az, dip = collars[hid]
        mds, pts = hole_path(x, y, z, az, dip, surveys.get(hid, []))
        f, t, v = composite(*zip(*rows), length)
        for a, b, g in zip(f, t, v):
            mid = (a + b) / 2
            if np.isnan(g):
                continue
            if domain and not any(i0 <= mid < i1 and l == domain for i0, i1, l in intervals.get(hid, [])):
                continue
            xyz.append(_point_at_depth(mds, pts, mid))
            vals.append(g)
            hids.append(hid)
    return np.asarray(xyz, float).reshape(-1, 3), np.asarray(vals, float), np.asarray(hids)


def adjacent_units(intervals, unit):
    """{unidad: nº de contactos} de las unidades que tocan a `unit` en los sondajes (intervalos contiguos)."""
    from collections import Counter

    n = Counter()
    for ints in intervals.values():
        for (_f0, t0, l0), (f1, _t1, l1) in zip(ints, ints[1:]):
            if abs(t0 - f1) < 1e-6 and l0 != l1 and unit in (l0, l1):
                n[l1 if l0 == unit else l0] += 1
    return n


def contact_distances(intervals, assays, a, b, length=10.0):
    """Compósitos de `length` m (como domain_composites) de A o B y su distancia, a lo largo del sondaje, al
    contacto A|B más cercano al que llegan sin cruzar otra unidad (− lado A, + lado B).
    -> ([(sondaje, profundidad media, ley, distancia, unidad)], nº de contactos A|B)."""
    out, n_contacts = [], 0
    for hid, ints in intervals.items():
        cs = [j for j in range(len(ints) - 1)  # contacto entre ints[j] e ints[j + 1]
              if {ints[j][2], ints[j + 1][2]} == {a, b} and abs(ints[j][1] - ints[j + 1][0]) < 1e-6]
        n_contacts += len(cs)
        if not cs or not assays.get(hid):
            continue
        f, t, v = composite(*zip(*assays[hid]), length)
        for md, g in zip((f + t) / 2, v):
            k = next((i for i, (i0, i1, _l) in enumerate(ints) if i0 <= md < i1), None)
            if k is None or np.isnan(g) or ints[k][2] not in (a, b):
                continue
            lith, best = ints[k][2], None
            for j in cs:  # arriba: ints[k..j] de la misma unidad; abajo: ints[j+1..k]
                run = ints[k:j + 1] if k <= j else ints[j + 1:k + 1]
                if all(l == lith for *_, l in run):
                    dist = abs(md - ints[j][1])
                    best = dist if best is None else min(best, dist)
            if best is not None:
                out.append((hid, md, g, -best if lith == a else best, lith))
    return out, n_contacts


def soft_boundary_composites(collars, surveys, intervals, assays, domain, soft, length=10.0):
    """Borde blando: compósitos de cada unidad vecina de `soft` ({unidad: distancia m}) a no más de esa
    distancia del contacto con `domain` (misma medida que contact_analysis). Distancia ≤ 0, la propia
    unidad del dominio o sondajes fuera de collars no aportan. -> (xyz (N,3), valores, sondajes, {unidad: n})."""
    xyz, vals, hids, counts = [], [], [], {}
    for unit, dmax in soft.items():
        counts[unit] = 0
        if dmax <= 0 or unit == domain:
            continue
        for hid, md, g, d, lith in contact_distances(intervals, assays, domain, unit, length)[0]:
            if lith == unit and d <= dmax and hid in collars:  # por unidad: un punto medio en el contacto (d = 0) es de la vecina
                x, y, z, az, dip = collars[hid]
                xyz.append(_point_at_depth(*hole_path(x, y, z, az, dip, surveys.get(hid, [])), md))
                vals.append(g)
                hids.append(hid)
                counts[unit] += 1
    return np.asarray(xyz, float).reshape(-1, 3), np.asarray(vals, float), np.asarray(hids), counts


def contact_analysis(intervals, assays, a, b, length=10.0, bin=10.0, max_dist=100.0, topcut=None):
    """Análisis de contacto A|B (borde duro o blando): ley media contra distancia, a lo largo del sondaje,
    al contacto A|B más cercano; negativa del lado A, positiva del lado B. Cada compósito de `length` m
    (como domain_composites, con top-cut opcional) de A o B usa solo contactos a los que llega sin cruzar
    otra unidad. -> (centros de franja, ley media (NaN sin muestras), nº de muestras, nº de contactos A|B)."""
    edges = np.arange(-max_dist, max_dist + bin / 2, bin)
    rows, n_contacts = contact_distances(intervals, assays, a, b, length)
    d = np.asarray([r[3] for r in rows], float)
    val = np.asarray([r[2] if topcut is None else min(r[2], topcut) for r in rows], float)
    idx = np.digitize(d, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1) & (np.abs(d) <= max_dist)
    n = np.bincount(idx[ok], minlength=len(edges) - 1)
    s = np.bincount(idx[ok], val[ok], len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / n, np.nan)
    return (edges[:-1] + edges[1:]) / 2, mean, n, n_contacts


def experimental_variogram(xyz, vals, lag, n_lags=12, direction=None, tol=22.5):
    """Semivariograma experimental. direction=None omni | 'horizontal' | 'vertical' | vector 3D (eje, p. ej.
    una fila de Variogram.rotation_matrix): pares a menos de `tol` grados de esa dirección.
    -> (h medio, gamma, n pares) por lag (lags vacíos descartados)."""
    from scipy.spatial.distance import pdist

    d = pdist(xyz)
    g = 0.5 * pdist(vals[:, None], "sqeuclidean")
    if direction is not None and not isinstance(direction, str):
        u = np.asarray(direction, float) / np.linalg.norm(direction)
        keep = pdist((xyz @ u)[:, None]) >= np.cos(np.radians(tol)) * d  # |par·u| = d cos(ángulo)
        d, g = d[keep], g[keep]
    elif direction:
        dz = pdist(xyz[:, 2:3])
        ang = np.degrees(np.arcsin(np.clip(dz / np.maximum(d, 1e-9), 0, 1)))  # desde la horizontal
        keep = ang <= tol if direction == "horizontal" else ang >= 90 - tol
        d, g = d[keep], g[keep]
    k = np.floor(d / lag).astype(int)
    m = k < n_lags
    n = np.bincount(k[m], minlength=n_lags)
    hs = np.bincount(k[m], d[m], n_lags) / np.maximum(n, 1)
    gs = np.bincount(k[m], g[m], n_lags) / np.maximum(n, 1)
    ok = n > 0
    return hs[ok], gs[ok], n[ok]


def spherical(h, nugget, sill, range_):
    h = np.asarray(h, float)
    r = np.clip(h / range_, 0, 1)
    return np.where(h > 0, nugget + (sill - nugget) * (1.5 * r - 0.5 * r ** 3), 0.0)


def exponential(h, nugget, sill, range_):
    """Modelo exponencial: gamma(h) = nugget + sill * (1 - exp(-3h/range))"""
    h = np.asarray(h, float)
    return np.where(h > 0, nugget + (sill - nugget) * (1 - np.exp(-3 * h / range_)), 0.0)


def gaussian(h, nugget, sill, range_):
    """Modelo gaussiano: gamma(h) = nugget + sill * (1 - exp(-3(h/range)^2))"""
    h = np.asarray(h, float)
    return np.where(h > 0, nugget + (sill - nugget) * (1 - np.exp(-3 * (h / range_)**2)), 0.0)


def hole_effect(h, nugget, sill, range_):
    """Efecto hoyo (hole effect): modelo esférico con oscilación"""
    h = np.asarray(h, float)
    r = np.clip(h / range_, 0, 1)
    base = np.where(h > 0, nugget + (sill - nugget) * (1.5 * r - 0.5 * r ** 3), 0.0)
    # Agregar oscilación sinusoidal
    return base + 0.1 * sill * np.sin(2 * np.pi * h / range_) * np.exp(-h / range_)


def fit_variogram_model(h, g, n, var, model="spherical"):
    """Ajuste genérico para cualquier modelo de variograma."""
    from scipy.optimize import curve_fit
    
    models = {"spherical": spherical, "exponential": exponential, "gaussian": gaussian, "hole_effect": hole_effect}
    func = models.get(model, spherical)
    
    p0 = (0.1 * var, var, max(h.max() / 2, 1.0))
    bounds = ([0, 1e-9, 1.0], [var * 2, var * 3, h.max() * 3])
    try:
        p, _ = curve_fit(func, h, g, p0=p0, sigma=1 / np.sqrt(n), bounds=bounds, maxfev=5000)
    except (RuntimeError, ValueError):
        p = p0
    nug, sill, rng = (float(v) for v in p)
    return min(nug, sill), sill, rng


class Variogram:
    """Modelo de variograma con anisotropía 3D completa y modelos anidados.
    
    Soporta: spherical, exponential, gaussian, hole_effect
    Anisotropía 3D: matriz de rotación (bearing, plunge, dip) + alcances (major, semi-major, minor)
    Modelos anidados: suma de múltiples estructuras + nugget."""

    def __init__(self, xyz, vals, lag=None, n_structures=1, model="spherical",
                 bearing=0.0, plunge=0.0, dip=0.0, aniso_ratios=(1.0, 1.0, 1.0), manual=None):
        """manual = (nugget, meseta total, alcance mayor): manda sobre el ajuste (modo manual). Con 5 valores
        (…, meseta parcial 2.ª, alcance 2.ª) fija dos estructuras: la 1.ª toma meseta − nugget − meseta 2.ª.
        Las dos estructuras comparten modelo, orientación y razones de anisotropía."""
        self.var = float(np.var(vals))
        self.model_type = model
        ext = float(np.ptp(xyz, axis=0).max())
        self.lag = lag or ext / 15
        self.n_structures = max(1, n_structures)
        self.bearing, self.plunge, self.dip = bearing, plunge, dip
        
        # Anisotropía 3D completa: rotación + escalado
        self.rotation_matrix = self._build_rotation_matrix(bearing, plunge, dip)
        self.aniso_ratios = np.asarray(aniso_ratios, float)  # (major, semi-major, minor)
        
        # Transformar coordenadas a espacio anisotrópico
        xyz_a = self._transform_coords(xyz)
        
        self.omni = experimental_variogram(xyz_a, vals, self.lag)
        self.horiz = experimental_variogram(xyz_a, vals, self.lag, direction="horizontal")
        self.vert = experimental_variogram(xyz_a, vals, self.lag / 2, n_lags=16, direction="vertical")
        
        # Ajustar modelo anidado
        self.structures = self._fit_nested(*self.omni)
        if manual is not None:  # vacío (None) = el valor ajustado
            n0, s0, r0 = self.structures[0]
            fit = [n0, n0 + sum(s[1] for s in self.structures), r0]  # una estructura: n0 + s0, como siempre
            if len(manual) > 3:  # 2.ª estructura ajustada; si el ajuste dio una sola: la mitad de su meseta, el doble de alcance
                fit += self.structures[1][1:] if len(self.structures) > 1 else [s0 / 2, 2 * r0]
            nug, sill, rng, *st2 = (float(m if m is not None else f) for m, f in zip(manual, fit))
            s2, r2 = st2 or (0.0, None)
            if not (0 <= nug < sill and rng > 0 and (r2 is None or (0 < s2 < sill - nug and r2 > 0))):
                raise ValueError(f"Variograma manual inválido: nugget {nug:g}, meseta {sill:g}, alcance {rng:g}"
                                 + (f", 2.ª estructura meseta {s2:g} alcance {r2:g}" if r2 is not None else "")
                                 + " (se pide 0 ≤ nugget < meseta, nugget + meseta 2.ª < meseta y alcances > 0)")
            self.structures = [(nug, sill - nug - s2, rng)]  # (nugget, meseta parcial, alcance)
            if r2 is not None:
                self.structures.append((0.0, s2, r2))

        # Parámetros principales (primera estructura)
        self.nugget = self.structures[0][0] if self.structures else 0.0
        self.sill = sum(s[1] for s in self.structures) + self.nugget
        self.ranges = np.array([s[2] for s in self.structures]) if self.structures else np.array([self.lag * 3])
        self.range_major = self.ranges.max()  # anidado: alcance de la estructura más larga (una estructura: la misma)
        
        # Rangos aparentes en direcciones cardinales (para compatibilidad)
        self.range_h = self.range_major * self.aniso_ratios[0]
        self.range_v = self.range_major * self.aniso_ratios[2]
        
        # Anisotropía 3D completa
        self.aniso_3d = self.aniso_ratios / self.aniso_ratios.max()

    def _build_rotation_matrix(self, bearing, plunge, dip):
        """Matriz 3x3 cuyas filas son los ejes (mayor, semi-mayor, menor) en coords. del motor
        (z = profundidad): xyz @ R.T da las coordenadas sobre esos ejes. Misma convención que
        geomodel.aniso_matrix. bearing: azimut del eje mayor (0 = N, 90 = E); plunge: inmersión
        del eje mayor hacia abajo; dip: giro del semi-mayor alrededor del eje mayor (grados)."""
        from math import cos, sin, radians
        b, p, d = map(radians, (bearing, plunge, dip))
        u = np.array([sin(b) * cos(p), cos(b) * cos(p), sin(p)])
        v0 = np.array([cos(b), -sin(b), 0.0])  # horizontal, perpendicular al mayor
        w0 = np.cross(u, v0)
        v = cos(d) * v0 + sin(d) * w0
        return np.array([u, v, np.cross(u, v)])

    def _transform_coords(self, xyz):
        """Transforma coordenadas a espacio isótropo (rotación + escalado anisotrópico)."""
        from .kriging import _transform_aniso
        return _transform_aniso(np.asarray(xyz, float), self.rotation_matrix, self.aniso_ratios)

    def _inverse_transform_coords(self, xyz_a):
        """Transforma de espacio anisotrópico a coordenadas reales."""
        xyz_r = xyz_a * self.aniso_ratios
        return xyz_r @ self.rotation_matrix

    def _fit_nested(self, h, g, n):
        """Ajusta suma de estructuras por mínimos cuadrados ponderados."""
        from scipy.optimize import curve_fit
        
        if len(h) < 3:
            return [(0.1 * self.var, self.var * 0.9, max(h.max(), 1.0))]
        
        # Modelo: nugget + sum(sill_i * model(h, range_i))
        def nested_model(h, *params):
            nug = params[0]
            result = np.full_like(h, nug)
            n_struct = (len(params) - 1) // 2
            for i in range(n_struct):
                sill_i = params[1 + 2*i]
                range_i = params[2 + 2*i]
                result += sill_i * self._single_model(h, range_i)
            return result
        
        n_struct = self.n_structures
        p0 = [0.1 * self.var]
        for i in range(n_struct):
            p0.extend([self.var * 0.9 / n_struct, max(h.max() / (2 * (i + 1)), 1.0)])
        
        bounds_low = [0] + [1e-9, 1.0] * n_struct
        bounds_high = [self.var * 2] + [self.var * 3, h.max() * 5] * n_struct
        
        try:
            p, _ = curve_fit(nested_model, h, g, p0=p0, sigma=1 / np.sqrt(n),
                           bounds=(bounds_low, bounds_high), maxfev=10000)
            structures = []
            for i in range(n_struct):
                structures.append((float(p[0]) if i == 0 else 0.0, float(p[1 + 2*i]), float(p[2 + 2*i])))
            return structures
        except (RuntimeError, ValueError):
            return [(0.1 * self.var, self.var * 0.9, max(h.max() / 2, 1.0))]

    def _single_model(self, h, range_):
        """Evalúa un modelo individual."""
        if self.model_type == "exponential":
            return exponential(h, 0, 1, range_)
        elif self.model_type == "gaussian":
            return gaussian(h, 0, 1, range_)
        elif self.model_type == "hole_effect":
            return hole_effect(h, 0, 1, range_)
        return spherical(h, 0, 1, range_)

    def _cov_single(self, h, nugget, sill, range_):
        """Covarianza para un modelo individual."""
        return sill - self._single_model(h, range_) * sill - nugget * (h > 0)

    @property
    def aniso(self):
        r = max(self.range_h, self.range_v)
        return (self.range_h / r, self.range_h / r, self.range_v / r)

    def kriging_kwargs(self):
        """Parámetros para kriging con anisotropía 3D; con 2+ estructuras agrega `structures` (covarianza anidada)."""
        # sin aniso=: rotation_matrix + aniso_ratios ya llevan al espacio donde se ajustó el variograma
        kw = dict(range_=self.range_major, nugget=self.nugget, sill=self.sill, model_type=self.model_type,
                  rotation_matrix=self.rotation_matrix, aniso_ratios=self.aniso_ratios)
        if len(self.structures) > 1:  # una sola estructura: la ruta de siempre (bit a bit)
            kw["structures"] = [(s, r) for _n, s, r in self.structures]
        return kw

    def cov(self, h):
        """Covarianza para la suma de estructuras en espacio anisotrópico."""
        h = np.asarray(h, float)
        c = np.zeros_like(h)
        for nug, sill, rng in self.structures:
            c += sill * (1 - self._single_model(h, rng))
        c[h == 0] = self.sill
        return c

    def __str__(self):
        if len(self.structures) > 1:
            struct_str = " + ".join(f"{self.model_type}(sill={s[1]:.4f}, range={s[2]:.0f})" for s in self.structures)
            return (f"{self.model_type} anidado: nugget={self.nugget:.4f} + {struct_str} "
                    f"(major={self.range_major:.0f}, ratios={self.aniso_ratios})")
        return (f"{self.model_type}: nugget={self.nugget:.4f} sill={self.sill:.4f} "
                f"major={self.range_major:.0f} m, ratios={self.aniso_ratios}")


def search_kwargs(s, hole_ids=None):
    """cfg["search"] -> parámetros de búsqueda del kriging. Claves opcionales "octant" (máx. de muestras por octante)
    y "per_hole" (máx. por sondaje; usa hole_ids): ausentes o 0 = sin límite, la búsqueda de siempre."""
    kw = dict(n_neighbors=s["max"], min_samples=s["min"], search_radii=s["radii"])
    if s.get("octant"):
        kw["max_per_octant"] = int(s["octant"])
    if s.get("per_hole"):
        kw.update(max_per_hole=int(s["per_hole"]), hole_ids=hole_ids)
    return kw


def domain_block_model(model, domain, xyz, vals, hole_ids, block=(10.0, 10.0, 10.0), vario=None, method="kriging",
                       search=None):
    """Bloques regulares dentro del sólido `domain` del GeoModel, estimados con
    los compósitos del dominio (hole_ids: sondaje de cada compósito, para clasificar).
    search = {min, max, radii} (project.DEFAULTS["search"]): en kriging, un bloque con menos de `min`
    compósitos dentro del elipsoide `radii` (orientado como el variograma) queda NaN y sin clase.
    -> pv.ImageData con cell_data 'grade' (NaN fuera o sin estimar)."""
    import pyvista as pv

    from .kriging import idw

    k = model.units.index(domain)
    inside = model.grid.points[model.labels == k]
    lo = inside.min(axis=0) - np.asarray(block)
    hi = inside.max(axis=0) + np.asarray(block)
    dims = np.ceil((hi - lo) / block).astype(int) + 1
    vox = pv.ImageData(dimensions=dims, spacing=block, origin=lo)
    centers = np.asarray(vox.cell_centers().points)
    mask = model.label_at(centers) == k
    grade = np.full(len(centers), np.nan)
    if method in ("kriging", "simple_kriging", "universal_kriging"):  # simple: media = la de los compósitos del dominio
        kw = vario.kriging_kwargs() if vario is not None else {}
        if method == "universal_kriging":  # deriva lineal (kriging.universal_kriging_3d)
            kw["drift"] = 1
        s = search or {"min": 1, "max": 24, "radii": None}
        grade[mask] = (simple_kriging_3d if method == "simple_kriging" else ordinary_kriging_3d)(
            xyz, vals, centers[mask], **search_kwargs(s, hole_ids), **kw)
    elif method == "nearest":  # vecino más cercano (polígonos 3D): sin suavizado, referencia de sesgo
        from scipy.spatial import cKDTree
        grade[mask] = vals[cKDTree(xyz).query(centers[mask])[1]]
    else:
        grade[mask] = idw(xyz, vals, centers[mask], n_neighbors=12)
    vox.cell_data["grade"] = grade
    vox.cell_data["domain"] = mask.astype(np.uint8)
    # la clasificación usa la misma búsqueda que el kriging y la xval (decisión del usuario, 2026-12-07)
    vox.cell_data["class"] = classify(xyz, vals, hole_ids, centers, mask & np.isfinite(grade), vario, n=3, n_holes=5, k=3,
                                      search=search or {"min": 1, "max": 24, "radii": None})
    return vox


def classify(xyz, vals, hole_ids, centers, mask, vario, n=3, n_holes=None, k=3, search=None):
    """Clasificación JORC-style: combina criterios geométricos + varianza de kriging + nº de sondajes.

    vals/hole_ids: ley y sondaje de cada compósito de xyz.
    search = {min, max, radii} para la varianza de kriging (None = 16 vecinos sin radio, como siempre).
    Devuelve array uint8: 0=fuera, 1=Medido, 2=Indicado, 3=Inferido.
    
    Criterios (tipo JORC/NI 43-101 simplificados):
    - Medido: varianza <= sill/3 Y distancia n-ésimo <= range/3 Y >= k sondajes en vecindario
    - Indicado: varianza <= 2*sill/3 Y distancia n-ésimo <= 2*range/3 Y >= 2 sondajes
    - Inferido: resto dentro del dominio
    
    shortcut: para un primer reporte; para JORC definitivo usar criterios del QP."""
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
    
    r = vario.range_h if vario is not None and vario.range_h else 100.0
    sill = vario.sill if vario is not None and vario.sill else np.var(vals) if len(vals) > 0 else 1.0
    
    out = np.zeros(len(centers), np.uint8)
    if not mask.any():
        return out
    
    # Distancias a compósitos
    tree = cKDTree(xyz)
    d = tree.query(centers[mask], k=min(n, len(xyz)))[0]
    d = d[:, -1] if d.ndim > 1 else d
    
    # Varianza de kriging si hay variograma
    if vario is not None:
        kw = vario.kriging_kwargs()
        if search is not None:
            kw.update(search_kwargs(search, hole_ids))
        _, krig_var = ordinary_kriging_3d_variance(xyz, vals, centers[mask], **kw)
        # Normalizar varianza por sill
        rel_var = krig_var / max(sill, 1e-9)
    else:
        rel_var = np.ones(np.sum(mask))
    
    # Contar sondajes distintos entre los compósitos del vecindario
    if n_holes is not None:
        _, idx = tree.query(centers[mask], k=min(n_holes * 2, len(xyz)))
        hole_ids = np.asarray(hole_ids)
        n_unique = np.array([len(np.unique(hole_ids[idx[i]])) for i in range(len(idx))])
    else:
        n_unique = np.full(np.sum(mask), 3)  # default conservador
    
    # Clasificación
    meas_mask = (rel_var <= 1/3) & (d <= r / 3) & (n_unique >= k)
    ind_mask = (rel_var <= 2/3) & (d <= 2 * r / 3) & (n_unique >= 2)
    
    out[mask] = np.where(meas_mask, 1, np.where(ind_mask, 2, 3))
    return out


def indicator_kriging(xyz, vals, targets, cutoff, vario, search=None, hole_ids=None):
    """Kriging de indicadores: P(ley ≥ cutoff) en `targets`. Indicador 1[ley ≥ cutoff] de los compósitos, su propio
    variograma (ajustado con el modelo, la orientación y las razones de `vario`, el de la ley) y kriging ordinario con
    la búsqueda `search` de domain_block_model (hole_ids: sondaje de cada compósito, para "per_hole"); recortado a
    [0, 1] (los pesos negativos lo sacan del rango).
    -> (M,) probabilidades (NaN donde la búsqueda no junta el mínimo de compósitos)."""
    ind = (np.asarray(vals, float) >= cutoff).astype(float)
    if ind.min() == ind.max():  # todos sobre o todos bajo el corte: sin varianza que ajustar
        return np.full(len(targets), ind[0])
    iv = Variogram(xyz, ind, model=vario.model_type, bearing=vario.bearing, plunge=vario.plunge, dip=vario.dip,
                   aniso_ratios=vario.aniso_ratios)
    s = search or {"min": 1, "max": 24, "radii": None}
    p = ordinary_kriging_3d(xyz, ind, targets, **search_kwargs(s, hole_ids), **iv.kriging_kwargs())
    return np.clip(p, 0.0, 1.0)


def order_relations(probs):
    """Corrección de relaciones de orden (Deutsch & Journel, GSLIB: promedio de la corrección hacia arriba y hacia
    abajo) para probabilidades de EXCEDENCIA. probs (N, K) = P(ley ≥ c_k) con cortes c_1 < … < c_K por columna;
    cada fila queda en [0, 1] y no creciente. Pasada hacia arriba: mínimo acumulado desde el corte más bajo; hacia
    abajo: máximo acumulado desde el más alto; resultado = promedio. Los NaN se conservan y no cortan la pasada."""
    p = np.clip(np.asarray(probs, float), 0.0, 1.0)
    up = np.fmin.accumulate(p, axis=1)  # fmin/fmax saltan los NaN
    down = np.fmax.accumulate(p[:, ::-1], axis=1)[:, ::-1]
    return np.where(np.isnan(p), np.nan, (up + down) / 2)


def parse_cutoffs(text):
    """Texto del campo «Cortes de indicador» -> lista ordenada y sin duplicados. Separan «;», espacios y una coma
    seguida de espacio (formato antiguo «0.5, 1»); una coma sin espacio es decimal («0,5» = 0.5). ValueError si un
    trozo no es un número finito."""
    import re

    out = [float(x.replace(",", ".")) for x in re.split(r"[;\s]+|,\s+", text.strip()) if x]
    if not np.isfinite(out).all():
        raise ValueError(text)
    return sorted(set(out))


def sgs(xyz, vals, targets, vario, n_real=20, k_data=16, k_sim=8, seed=0):
    """Simulación gaussiana secuencial (kriging simple en normal scores, camino aleatorio).
    -> (M, n_real) leyes simuladas en `targets`.
    ponytail: los nodos simulados entran al vecindario por un KD-tree reconstruido cada 256 nodos;
    los últimos simulados se ignoran hasta la reconstrucción (correlación algo menor a corta distancia)."""
    from scipy.spatial import cKDTree
    from scipy.stats import norm

    n = len(vals)
    order = np.argsort(vals)
    p = (np.arange(n) + 0.5) / n
    z = np.empty(n)
    z[order] = norm.ppf(p)
    X, T = vario._transform_coords(xyz), vario._transform_coords(targets)
    cov = lambda h: vario.cov(h) / vario.sill  # normal scores: meseta 1
    tree = cKDTree(X)
    rng = np.random.default_rng(seed)
    out = np.empty((len(T), n_real))
    for r in range(n_real):
        sim, done = np.empty(len(T)), []
        stree = None
        for i, t in enumerate(rng.permutation(len(T))):
            if i % 256 == 0 and done:
                stree = cKDTree(T[done])
            _, a = tree.query(T[t], k=min(k_data, n))
            P, v = X[np.atleast_1d(a)], z[np.atleast_1d(a)]
            if stree is not None:
                _, b = stree.query(T[t], k=min(k_sim, stree.n))
                b = np.asarray(done)[np.atleast_1d(b)]
                P, v = np.vstack([P, T[b]]), np.concatenate([v, sim[b]])
            C = cov(np.linalg.norm(P[:, None] - P[None], axis=-1)) + 1e-9 * np.eye(len(P))
            c = cov(np.linalg.norm(P - T[t], axis=1))
            w = np.linalg.solve(C, c)
            sim[t] = w @ v + np.sqrt(max(1.0 - w @ c, 0.0)) * rng.standard_normal()
            done.append(t)
        out[:, r] = np.interp(norm.cdf(sim), p, vals[order])
    return out


def regularize(grade, dims, factor):
    """Re-bloqueo a SMU: promedia celdas de a `factor` (fx, fy, fz); NaN (fuera del dominio)
    cuenta como estéril ley 0 -> dilución. -> (leyes SMU, fracción de dominio por SMU)."""
    g = np.asarray(grade, float).reshape(dims[::-1])  # orden VTK: x varía más rápido
    fz, fy, fx = factor[::-1]
    nz, ny, nx = (np.array(g.shape) // [fz, fy, fx]) * [fz, fy, fx]
    g = g[:nz, :ny, :nx].reshape(nz // fz, fz, ny // fy, fy, nx // fx, fx)
    inside = np.isfinite(g).mean(axis=(1, 3, 5)).ravel()
    return np.nan_to_num(g).mean(axis=(1, 3, 5)).ravel(), inside


def grade_shell(model, xyz, vals, cutoff):
    """Envolvente de ley (modelo numérico estilo Leapfrog): RBF lineal de todos los compósitos,
    isosuperficie `cutoff`, recortada al subsuelo. -> pv.PolyData (coords. motor)."""
    import pyvista as pv
    from scipy.interpolate import RBFInterpolator

    lo, hi = np.array(model.grid.bounds).reshape(3, 2).T
    step = 2 * model.cell  # grilla gruesa: el RBF global es caro y la envolvente es suave
    g = pv.ImageData(dimensions=np.ceil((hi - lo) / step).astype(int) + 1, spacing=[step] * 3, origin=lo)
    P = np.asarray(g.points)
    f = RBFInterpolator(xyz, vals, kernel="linear", smoothing=len(vals) * 0.01, neighbors=64)
    g.point_data["g"] = f(P)
    g.point_data["topo"] = model.topo(P)
    m = g.contour([cutoff], scalars="g")
    if m.n_points:
        m = m.clip_scalar(scalars="topo", value=0.0, invert=False)
    return m.smooth_taubin(n_iter=20) if m.n_points else m


def stats(vals):
    """Estadística descriptiva de compósitos."""
    v = np.asarray(vals, float)
    return {"n": len(v), "media": v.mean(), "desv": v.std(), "CV": v.std() / v.mean() if v.mean() else 0.0,
            "mín": v.min(), "P50": np.percentile(v, 50), "P95": np.percentile(v, 95),
            "P99": np.percentile(v, 99), "máx": v.max()}


def swath(xyz, vals, blocks, axis, width):
    """Swath plot: media de compósitos vs. media de bloques por franjas de `width` m a lo largo de
    `axis` (0 X, 1 Y, 2 Z elevación). -> (centros, media compósitos, media bloques, n compósitos)."""
    c = np.asarray(blocks.cell_centers().points)
    gb = blocks.cell_data["grade"]
    ok = np.isfinite(gb)
    sgn = -1 if axis == 2 else 1  # z motor = -elev
    a, b = sgn * xyz[:, axis], sgn * c[ok, axis]
    edges = np.arange(np.floor(min(a.min(), b.min()) / width) * width, max(a.max(), b.max()) + width, width)
    ia, ib = np.digitize(a, edges), np.digitize(b, edges)
    rows = []
    for i in range(1, len(edges)):
        ma, mb = ia == i, ib == i
        if ma.any() or mb.any():
            rows.append((edges[i - 1] + width / 2, vals[ma].mean() if ma.any() else np.nan,
                         gb[ok][mb].mean() if mb.any() else np.nan, int(ma.sum())))
    return tuple(np.array(r) for r in zip(*rows))


def cross_validate(xyz, vals, vario=None, n=300, seed=0, search=None, method="kriging", mean=None, hole_ids=None):
    """Validación cruzada (dejar uno fuera) del kriging en `n` compósitos al azar, con la búsqueda `search`
    de domain_block_model (None = 24 vecinos sin radio; hole_ids para "per_hole"). method "simple_kriging": kriging simple con media
    `mean` fija (None = media de `vals`); "universal_kriging": con deriva lineal; otro método (idw, nearest) se valida con kriging ordinario.
    -> (real, estimado, {sesgo, R, RMSE}) solo de los estimados; los que la búsqueda deja sin estimar (NaN)
    se excluyen y se cuentan en la clave extra "sin estimar"."""
    idx = np.random.default_rng(seed).choice(len(vals), size=min(n, len(vals)), replace=False)
    kw = vario.kriging_kwargs() if vario is not None else {}
    if method == "simple_kriging":
        kw["mean"] = float(np.mean(vals)) if mean is None else float(mean)
    if method == "universal_kriging":
        kw["drift"] = 1
    s = search or {"min": 1, "max": 24, "radii": None}
    est = np.empty(len(idx))
    keep = np.ones(len(vals), bool)
    holes = None if hole_ids is None else np.asarray(hole_ids)
    for j, i in enumerate(idx):
        keep[i] = False
        est[j] = ordinary_kriging_3d(xyz[keep], vals[keep], xyz[i:i + 1], **search_kwargs(
            s, None if holes is None else holes[keep]), **kw)[0]
        keep[i] = True
    ok = np.isfinite(est)
    real, est = vals[idx][ok], est[ok]
    m = dict.fromkeys(("sesgo", "R", "RMSE"), np.nan) if len(real) < 2 else {  # < 2 estimados: sin estadísticas
        "sesgo": float((est - real).mean()), "R": float(np.corrcoef(real, est)[0, 1]),
        "RMSE": float(np.sqrt(((est - real) ** 2).mean()))}
    if not ok.all():
        m["sin estimar"] = int((~ok).sum())
    return real, est, m


def metal_factor(unit):
    """Factor de la unidad de ley a fracción en masa: metal (t) = toneladas × ley × factor."""
    factors = {"%": 0.01, "g/t": 1e-6, "ppm": 1e-6}
    if unit not in factors:
        raise ValueError(f"Unidad de ley desconocida: {unit!r} (admitidas: {', '.join(factors)})")
    return factors[unit]


def grade_tonnage(grades, block_volume, density, cutoffs, unit):
    """Tabla [(ley de corte, toneladas, ley media, metal t)] sobre bloques estimados (ley en `unit`)."""
    g = np.asarray(grades, float)
    g = g[np.isfinite(g)]
    k = metal_factor(unit)
    rows = []
    for c in cutoffs:
        sel = g >= c
        tonnes = sel.sum() * block_volume * density
        mean = float(g[sel].mean()) if sel.any() else 0.0
        rows.append((float(c), float(tonnes), mean, tonnes * mean * k))
    return rows


def demo():
    rng = np.random.default_rng(0)
    # variograma de un campo con alcance conocido: suma de gaussianas de ~30 m
    xyz = rng.uniform(0, 400, (900, 3))
    centers = rng.uniform(0, 400, (60, 3))
    vals = np.exp(-((xyz[:, None, :] - centers[None]) ** 2).sum(-1) / (2 * 30.0 ** 2)).sum(1)
    v = Variogram(xyz, vals)
    assert 0 <= v.nugget < 0.3 * v.sill, v
    assert 30 < v.range_h < 250, v

    # ley-tonelaje: corte 0 -> todos los bloques; sube la ley media al subir el corte
    g = np.array([0.1, 0.5, 1.0, np.nan])
    t = grade_tonnage(g, 1000.0, 2.5, [0.0, 0.4], "%")
    assert t[0][1] == 3 * 2500 and abs(t[0][2] - 0.5333) < 1e-3, t
    assert t[1][1] == 2 * 2500 and t[1][2] > t[0][2], t
    # metal: 7500 t × 0.5333 % = 40 t; 7500 t × 0.5333 g/t = 0.004 t (4 kg)
    assert abs(t[0][3] - 40.0) < 1e-9, t
    assert abs(grade_tonnage(g, 1000.0, 2.5, [0.0], "g/t")[0][3] - 0.004) < 1e-12
    try:
        metal_factor("oz/t")
        raise AssertionError("unidad desconocida debe fallar")
    except ValueError:
        pass

    # clasificación: 4 sondajes alrededor de A, 1 sondaje muy muestreado junto a C, B lejos
    from types import SimpleNamespace
    z = np.arange(0.0, 100.0, 10.0)
    hx = [(-10, -10), (-10, 10), (10, -10), (10, 10)]
    cx = np.column_stack([np.full(50, 200.0), np.zeros(50), np.arange(0.0, 100.0, 2.0)])  # sondaje único, cada 2 m
    cxyz = np.vstack([np.column_stack([np.full(10, x), np.full(10, y), z]) for x, y in hx] + [cx])
    chid = np.repeat(["H1", "H2", "H3", "H4", "H5"], [10, 10, 10, 10, 50])
    cval = np.random.default_rng(1).normal(1.0, 1.0, len(cxyz))
    vstub = SimpleNamespace(range_h=100.0, sill=1.0,
                            kriging_kwargs=lambda: dict(range_=100.0, nugget=0.1, sill=1.0))
    pts = np.array([[0.0, 0, 45], [600.0, 600, 45], [203.0, 0, 45]])  # A, B, C
    cls = classify(cxyz, cval, chid, pts, np.ones(3, bool), vstub, n=3, n_holes=5, k=3)
    assert list(cls) == [1, 3, 3], cls  # C: un solo sondaje -> ni Medido ni Indicado

    assert spherical(0, 0.1, 1, 50) == 0 and abs(spherical(80, 0.1, 1, 50) - 1) < 1e-12

    # SMU 2x2x2: una celda fuera (NaN) diluye; fracción de dominio 7/8
    g = np.ones(8)
    g[0] = np.nan
    smu, inside = regularize(g, (2, 2, 2), (2, 2, 2))
    assert abs(smu[0] - 7 / 8) < 1e-12 and abs(inside[0] - 7 / 8) < 1e-12, (smu, inside)

    # SGS: reproduce el histograma y honra los datos (nodo sobre un dato ~ su valor)
    sims = sgs(xyz[:300], vals[:300], np.vstack([xyz[:1], rng.uniform(0, 400, (200, 3))]), v, n_real=10)
    assert abs(np.median(sims[1:]) - np.median(vals[:300])) < 0.5 * vals.std(), np.median(sims)
    assert abs(sims[0].mean() - vals[0]) < 0.5 * vals.std(), (sims[0].mean(), vals[0])

    # anisotropía (rotation_matrix + aniso_ratios): campo continuo a lo largo del azimut 30° y corto
    # en perpendicular; bien orientado mejora la validación cruzada y girado 90° la empeora
    r2 = np.random.default_rng(5)
    b = np.radians(30)
    u, w = np.array([np.sin(b), np.cos(b), 0]), np.array([np.cos(b), -np.sin(b), 0])
    ax = np.column_stack([r2.uniform(0, 400, 500), r2.uniform(0, 400, 500), r2.uniform(0, 40, 500)])
    cc = np.column_stack([r2.uniform(-100, 500, (80, 2)), r2.uniform(0, 40, 80)])
    d = ax[:, None] - cc[None]
    av = (r2.normal(0, 1, 80) * np.exp(-((d @ u) ** 2 / (2 * 90.0 ** 2) + (d @ w) ** 2 / (2 * 12.0 ** 2)
                                         + d[..., 2] ** 2 / (2 * 30.0 ** 2)))).sum(1)
    rmse = {k: cross_validate(ax, av, Variogram(ax, av, **kw), n=200)[2]["RMSE"]
            for k, kw in [("iso", {}), ("bien", dict(bearing=30, aniso_ratios=(1, 0.15, 0.4))),
                          ("girado", dict(bearing=120, aniso_ratios=(1, 0.15, 0.4)))]}
    assert rmse["bien"] < 0.7 * rmse["iso"] and rmse["girado"] > 1.5 * rmse["bien"], rmse
    ga = Variogram(ax, av, bearing=30, aniso_ratios=(1, 0.15, 0.4))
    assert np.allclose(ga.rotation_matrix[0], u) and np.allclose(ga.rotation_matrix @ ga.rotation_matrix.T, np.eye(3))

    # búsqueda: mínimo alto + radio chico deja bloques sin estimar (NaN); radio enorme no
    tg = np.column_stack([r2.uniform(0, 400, 300), r2.uniform(0, 400, 300), r2.uniform(0, 40, 300)])
    kw = ga.kriging_kwargs()
    small = ordinary_kriging_3d(ax, av, tg, n_neighbors=24, min_samples=8, search_radii=(60, 25, 20), **kw)
    big = ordinary_kriging_3d(ax, av, tg, n_neighbors=24, min_samples=8, search_radii=(1e6, 1.5e5, 4e5), **kw)
    _, var = ordinary_kriging_3d_variance(ax, av, tg, n_neighbors=24, min_samples=8, search_radii=(60, 25, 20), **kw)
    assert 0 < np.isnan(small).sum() < len(tg) and np.isfinite(big).all(), (np.isnan(small).sum(), np.isnan(big).sum())
    assert np.array_equal(np.isnan(var), np.isnan(small))
    assert np.allclose(big, ordinary_kriging_3d(ax, av, tg, n_neighbors=24, **kw))  # elipsoide enorme con las razones del variograma = vecinos de siempre

    # modo manual: nugget, meseta y alcance del usuario llegan intactos al kriging
    mv = Variogram(ax, av, model="exponential", bearing=30, plunge=10, dip=5, aniso_ratios=(1, 0.5, 0.25),
                   manual=(0.05, 0.9, 77.0))
    k = mv.kriging_kwargs()
    assert (k["nugget"], k["sill"], k["range_"], k["model_type"]) == (0.05, 0.9, 77.0, "exponential"), k
    assert np.array_equal(k["aniso_ratios"], [1, 0.5, 0.25]) and np.array_equal(
        k["rotation_matrix"], mv._build_rotation_matrix(30, 10, 5)), k
    try:
        Variogram(ax, av, manual=(1.0, 0.5, 50.0))
        raise AssertionError("nugget > meseta debe fallar")
    except ValueError:
        pass

    # análisis de contacto. (a) A 0-50 m ley 1, B 50-100 m ley 3; compósitos de 5 m, franjas de 10 m
    one = {"H": [(float(i), i + 1.0, 1.0 if i < 50 else 3.0) for i in range(100)]}
    c, m, n, nc = contact_analysis({"H": [(0.0, 50.0, "A"), (50.0, 100.0, "B")]}, one, "A", "B", 5.0, 10.0, 50.0)
    assert nc == 1 and np.allclose(c, np.arange(-45, 50, 10)) and n.tolist() == [2] * 10, (c, n)
    assert np.allclose(m[c < 0], 1.0) and np.allclose(m[c > 0], 3.0), m
    assert adjacent_units({"H": [(0.0, 50.0, "A"), (50.0, 100.0, "B")]}, "A") == {"B": 1}
    # (b) C entre A y B: no hay contacto A|B, resultado vacío
    _, m, n, nc = contact_analysis({"H": [(0.0, 40.0, "A"), (40.0, 60.0, "C"), (60.0, 100.0, "B")]}, one, "A", "B",
                                   5.0, 10.0, 50.0)
    assert nc == 0 and n.sum() == 0 and np.isnan(m).all(), (nc, n)
    # (c) A-B-A con contactos a 40 y 60 m: cada muestra usa el más cercano (B 40-60 queda a ≤ 10 m de alguno)
    aba = {"H": [(0.0, 40.0, "A"), (40.0, 60.0, "B"), (60.0, 100.0, "A")]}
    val = {"H": [(float(i), i + 1.0, 3.0 if 40 <= i < 60 else 1.0) for i in range(100)]}
    c, m, n, nc = contact_analysis(aba, val, "A", "B", 5.0, 10.0, 50.0)
    assert nc == 2 and n[c > 0].tolist() == [4, 0, 0, 0, 0] and np.allclose(m[c > 0][0], 3.0), (c, n)  # B: 2,5 y 7,5 m
    assert n[c < 0].tolist() == [0, 4, 4, 4, 4] and np.allclose(m[c < 0][1:], 1.0), n  # A: 8 + 8 muestras a < 40 m

    # borde blando: A 0-50 m, B 50-100 m; 20 m -> los compósitos de 5 m de B con punto medio entre 50 y 70 m
    col, sur = {"H": (0.0, 0.0, 0.0, 0.0, -90.0)}, {"H": [(100.0, 0.0, -90.0)]}
    ab = {"H": [(0.0, 50.0, "A"), (50.0, 100.0, "B")]}
    sx, sv, sh, cnt = soft_boundary_composites(col, sur, ab, one, "A", {"B": 20.0}, 5.0)
    assert np.allclose(sorted(sx[:, 2]), [52.5, 57.5, 62.5, 67.5]) and np.allclose(sv, 3.0) and cnt == {"B": 4}, sx
    sx = soft_boundary_composites(col, sur, ab, one, "A", {"B": 20.0}, 20.0)[0]  # punto medio justo en el contacto
    assert np.allclose(sorted(sx[:, 2]), [50.0, 70.0]), sx
    acb = {"H": [(0.0, 40.0, "A"), (40.0, 60.0, "C"), (60.0, 100.0, "B")]}
    for ints, soft in ((acb, {"B": 20.0}), (ab, {"B": 0.0}), (ab, {"C": 20.0}), (ab, {"A": 20.0})):
        assert len(soft_boundary_composites(col, sur, ints, one, "A", soft, 5.0)[1]) == 0, (ints, soft)
    # kriging de indicadores: mitad oeste (x < 200) sobre el corte 1, mitad este bajo el corte; grilla simétrica
    # respecto de x = 200 -> P ≈ 1 lejos al oeste, ≈ 0 lejos al este, ≈ 0,5 en la frontera, siempre en [0, 1]
    gx, gy, gz = np.meshgrid(np.arange(10.0, 400, 20), np.arange(20.0, 400, 40), np.arange(10.0, 100, 20), indexing="ij")
    ix = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    iv = np.where(ix[:, 0] < 200, 1.5, 0.3) + r2.normal(0, 0.1, len(ix))
    gv = Variogram(ix, iv)  # el de la ley: el del indicador toma su modelo y orientación
    pw, pe, pb = indicator_kriging(ix, iv, np.array([[30.0, 200, 50], [370.0, 200, 50], [200.0, 200, 50]]), 1.0, gv)
    assert pw > 0.9 and pe < 0.1 and abs(pb - 0.5) < 0.1, (pw, pe, pb)
    pr = indicator_kriging(ix, iv, np.column_stack([r2.uniform(-200, 600, (500, 2)), r2.uniform(-50, 150, 500)]), 1.0, gv)
    assert np.isfinite(pr).all() and 0 <= pr.min() and pr.max() <= 1 and pr.min() < 0.1 and pr.max() > 0.9, pr
    assert (indicator_kriging(ix, iv, ix[:3], 5.0, gv) == 0).all()  # corte sobre todas las leyes: P = 0 sin ajustar

    # relaciones de orden: [0.6, 0.7, 0.2] -> arriba (mín. acumulado) [0.6, 0.6, 0.2], abajo (máx. acumulado desde
    # el final) [0.7, 0.7, 0.2], promedio [0.65, 0.65, 0.2]; una fila ordenada no cambia; NaN se conservan
    oc = order_relations([[0.6, 0.7, 0.2], [0.9, 0.5, 0.1], [np.nan, np.nan, np.nan], [0.3, np.nan, 0.4], [1.2, 0.5, -0.1]])
    assert np.allclose(oc[:2], [[0.65, 0.65, 0.2], [0.9, 0.5, 0.1]]), oc
    assert np.isnan(oc[2]).all() and np.isnan(oc[3, 1]) and np.allclose(oc[3, [0, 2]], [0.35, 0.35]), oc
    assert np.allclose(oc[4], [1.0, 0.5, 0.0]), oc  # primero recorta a [0, 1]
    # campo «Cortes de indicador»: «;» o espacios separan, coma sin espacio = decimal, «, » = separador antiguo
    for t, want in (("0,5", [0.5]), ("0.5; 1", [0.5, 1.0]), ("0,5; 1", [0.5, 1.0]), ("0.5 1", [0.5, 1.0]), ("", []),
                    ("  ", []), ("0.5, 1", [0.5, 1.0]), ("1; 0,5; 1", [0.5, 1.0]), ("0,5, 1,5", [0.5, 1.5])):
        assert parse_cutoffs(t) == want, (t, parse_cutoffs(t))
    for t in ("abc", "0.5; x", "0.5,1", "nan"):
        try:
            parse_cutoffs(t)
            raise AssertionError(t)
        except ValueError:
            pass
    # variograma anidado: una estructura no agrega `structures` (ruta de siempre); dos llegan al kriging y su
    # resultado = solve directo con Variogram.cov (pepita + Σ estructuras), y difiere de usar solo la primera
    from scipy.spatial.distance import cdist
    assert "structures" not in v.kriging_kwargs() and "structures" not in ga.kriging_kwargs()
    r7 = np.random.default_rng(7)  # campo con dos escalas (8 m y 60 m) -> dos alcances ajustados distintos
    x2 = r7.uniform(0, 400, (900, 3))
    bumps = lambda c, s: np.exp(-((x2[:, None] - c[None]) ** 2).sum(-1) / (2 * s ** 2)).sum(1)  # noqa: E731
    y2 = bumps(r7.uniform(0, 400, (400, 3)), 8.0) + bumps(r7.uniform(0, 400, (30, 3)), 60.0)
    v2 = Variogram(x2, y2, n_structures=2)
    k2 = v2.kriging_kwargs()
    assert k2["structures"] == [(s, r) for _n, s, r in v2.structures] and abs(np.ptp(v2.ranges)) > 20, v2.structures
    d8, t8 = x2[:8], x2[:5] + 20.0
    K = np.ones((9, 9))
    K[:8, :8], K[8, 8] = v2.cov(cdist(d8, d8)), 0.0
    c8 = v2.cov(cdist(t8, d8))
    ref = np.array([np.linalg.solve(K, np.append(c, 1.0))[:8] @ y2[:8] for c in c8])
    assert np.allclose(ordinary_kriging_3d(d8, y2[:8], t8, n_neighbors=8, **k2), ref, atol=1e-10)
    k1 = {k: x for k, x in k2.items() if k != "structures"}
    assert not np.allclose(ordinary_kriging_3d(d8, y2[:8], t8, n_neighbors=8, **k1), ref, atol=1e-3)
    _ = classify(d8, y2[:8], np.arange(8), t8, np.ones(5, bool), v2)  # la varianza acepta el anidado

    # validación cruzada con búsqueda y método. (a) búsqueda por defecto = la de siempre (24 vecinos, bit a bit)
    dflt = {"min": 1, "max": 24, "radii": None}
    xa = cross_validate(ax, av, ga, n=200)
    xb = cross_validate(ax, av, ga, n=200, search=dflt)
    assert np.array_equal(xa[1], xb[1]) and xa[2] == xb[2] and xa[2]["RMSE"] == rmse["bien"], (xa[2], xb[2])
    # (b) radios chicos y mínimo 8: los compósitos con < 8 vecinos (sin contarse) en el elipsoide quedan fuera
    from scipy.spatial import cKDTree
    sr = {"min": 8, "max": 24, "radii": (60.0, 25.0, 20.0)}
    xs = cross_validate(ax, av, ga, n=200, search=sr)
    e = ax @ ga.rotation_matrix.T / np.array(sr["radii"])
    nb = np.array([len(x) - 1 for x in cKDTree(e).query_ball_point(e, 1.0 + 1e-9)])
    pick = np.random.default_rng(0).choice(len(av), 200, replace=False)
    n_out = int((nb[pick] < 8).sum())
    assert 0 < n_out == xs[2]["sin estimar"] and len(xs[0]) == 200 - n_out, (n_out, xs[2])
    assert np.array_equal(xs[0], av[pick][nb[pick] >= 8]) and xs[2]["RMSE"] != xa[2]["RMSE"], xs[2]
    # (c) kriging simple: media fija = la de todos los compósitos, igual a simple_kriging_3d dejando uno fuera
    xk = cross_validate(ax, av, ga, n=20, method="simple_kriging")
    p20, keep = np.random.default_rng(0).choice(len(av), 20, replace=False), np.ones(len(av), bool)
    direct = []
    for i in p20:
        keep[i] = False
        direct.append(simple_kriging_3d(ax[keep], av[keep], ax[i:i + 1], mean=av.mean(), n_neighbors=24,
                                        **ga.kriging_kwargs())[0])
        keep[i] = True
    assert np.allclose(xk[1], direct, atol=1e-12), (xk[1][:3], direct[:3])
    assert not np.allclose(xk[1], cross_validate(ax, av, ga, n=20)[1])  # distinto del ordinario
    # clasificación con búsqueda: radio de 5 m sin compósitos -> varianza NaN -> A pasa de Medido a Inferido;
    # 16 vecinos sin radio = lo de siempre
    assert list(classify(cxyz, cval, chid, pts, np.ones(3, bool), vstub, n=3, n_holes=5, k=3,
                         search={"min": 1, "max": 24, "radii": [5.0, 5.0, 5.0]})) == [3, 3, 3]
    assert list(classify(cxyz, cval, chid, pts, np.ones(3, bool), vstub, n=3, n_holes=5, k=3,
                         search={"min": 1, "max": 16, "radii": None})) == list(cls)

    # búsqueda por octantes y por sondaje (2026-12-07): claves en 0 = la de siempre (bit a bit); activas, la xval
    # dejando uno fuera es el kriging restringido directo (sondaje del compósito i en hids[keep])
    assert search_kwargs(dflt) == dict(n_neighbors=24, min_samples=1, search_radii=None)
    x0 = cross_validate(ax, av, ga, n=200, search={**dflt, "octant": 0, "per_hole": 0})
    assert np.array_equal(x0[1], xa[1]) and x0[2] == xa[2]
    hids, so = np.arange(len(av)) // 8, {**dflt, "octant": 2, "per_hole": 3}
    xo = cross_validate(ax, av, ga, n=10, search=so, hole_ids=hids)
    direct = []
    for i in np.random.default_rng(0).choice(len(av), 10, replace=False):
        keep[:] = True
        keep[i] = False
        direct.append(ordinary_kriging_3d(ax[keep], av[keep], ax[i:i + 1], n_neighbors=24, max_per_octant=2,
                                          max_per_hole=3, hole_ids=hids[keep], **ga.kriging_kwargs())[0])
    keep[:] = True
    assert np.allclose(xo[1], direct, atol=1e-12) and not np.allclose(xo[1], cross_validate(ax, av, ga, n=10)[1])
    # kriging universal en la xval: = universal_kriging_3d dejando uno fuera, distinto del ordinario
    from .kriging import universal_kriging_3d
    xu = cross_validate(ax, av, ga, n=10, method="universal_kriging")
    direct = []
    for i in np.random.default_rng(0).choice(len(av), 10, replace=False):
        keep[i] = False
        direct.append(universal_kriging_3d(ax[keep], av[keep], ax[i:i + 1], n_neighbors=24, **ga.kriging_kwargs())[0])
        keep[i] = True
    assert np.allclose(xu[1], direct, atol=1e-12) and not np.allclose(xu[1], cross_validate(ax, av, ga, n=10)[1])
    # dos escalas: el kriging con las 2 estructuras ajustadas difiere del de una estructura ajustada
    tq = r7.uniform(0, 400, (40, 3))
    v1 = Variogram(x2, y2)
    assert len(v2.structures) == 2 and not np.allclose(ordinary_kriging_3d(x2, y2, tq, n_neighbors=24, **k2),
                                                      ordinary_kriging_3d(x2, y2, tq, n_neighbors=24, **v1.kriging_kwargs()),
                                                      atol=1e-3)
    # 2 estructuras fijadas a mano (5 valores): exactas; la 1.ª toma meseta − nugget − meseta 2.ª; alcance mayor =
    # el de la más larga; un valor None toma el de la 2.ª ajustada; meseta 2.ª ≥ meseta − nugget es inválida
    m2 = Variogram(x2, y2, n_structures=2, manual=(0.05, 0.6, 20.0, 0.3, 150.0))
    assert m2.structures == [(0.05, 0.6 - 0.05 - 0.3, 20.0), (0.0, 0.3, 150.0)], m2.structures
    assert np.isclose(m2.nugget + sum(s for _n, s, _r in m2.structures), m2.sill) and m2.sill == 0.6
    assert m2.range_major == 150.0 and m2.kriging_kwargs()["structures"] == [(0.6 - 0.05 - 0.3, 20.0), (0.3, 150.0)]
    assert Variogram(x2, y2, n_structures=2, manual=(0.05, 0.6, 20.0, None, None)).structures[1] == v2.structures[1]
    try:
        Variogram(x2, y2, n_structures=2, manual=(0.05, 0.6, 20.0, 0.55, 150.0))
        raise AssertionError("nugget + meseta 2.ª ≥ meseta debe fallar")
    except ValueError:
        pass
    # curva del modelo de la pestaña (meseta − cov): con una estructura = nugget + (meseta − nugget)·modelo, γ(0) = 0
    hh = np.linspace(0, 400, 50)
    assert np.allclose(v.sill - v.cov(hh), (v.nugget + (v.sill - v.nugget) * v._single_model(hh, v.range_major)) * (hh > 0))
    assert np.allclose(m2.sill - m2.cov(hh), (0.05 + 0.25 * spherical(hh, 0, 1, 20.0) + 0.3 * spherical(hh, 0, 1, 150.0))
                       * (hh > 0))

    print(f"estimation: OK  {v}\n  validación cruzada RMSE: isótropo {rmse['iso']:.3f}, bien orientado "
          f"{rmse['bien']:.3f}, girado 90° {rmse['girado']:.3f}; búsqueda chica: {np.isnan(small).sum()} sin estimar")


if __name__ == "__main__":
    demo()
