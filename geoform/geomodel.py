"""Modelo geológico implícito (estilo Leapfrog): estratigrafía + fallas + intrusivos.

Cada contacto es un campo de distancia firmada:
  - estratigrafía: superficies 2.5D z=f(x,y) (TPS) desde los puntos de contacto;
    el primer contacto bajo el terreno se interpola como espesor bajo la topografía;
  - fallas: el dominio se parte en bloques y cada bloque interpola sus contactos
    solo con los datos de su lado (el desplazamiento sale de los datos); una falla con
    "affects" solo separa los contactos entre dos unidades de esa lista (fault_throw mide el salto);
  - intrusivos: cuerpo cerrado por RBF 3D desde muestras firmadas a lo largo de
    los pozos; corta (resta) a la estratigrafía.
Cada unidad es un sólido = intersección (min) de campos; su isosuperficie 0 es el
volumen cerrado (marching cubes).

Coordenadas del motor: z = profundidad = -elevación.

"""
import itertools

import numpy as np
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator


from .model import _point_at_depth, hole_path

CAP = 30.0  # distancia máx. (m) de las muestras al contacto; acota el campo lejos de los datos


def hole_samples(collars, surveys, intervals, inside, use, step=10.0):
    """Muestras (pts (N,3), vals (N,)) de distancia firmada a lo largo de los pozos.

    inside(lith) -> True si el intervalo está del lado positivo del contacto;
    use(lith) -> False para ignorar el intervalo (p. ej. un intrusivo que corta).
    Contacto = frontera entre intervalos usados contiguos de distinto lado."""
    pts, vals = [], []
    for hid, ints in intervals.items():
        x, y, z, az, dip = collars[hid]
        mds, path = hole_path(x, y, z, az, dip, surveys.get(hid, []))
        segs = [(f, t, inside(l)) for f, t, l in ints if use(l)]
        contacts = [a[1] for a, b in zip(segs, segs[1:]) if a[2] != b[2] and abs(a[1] - b[0]) < 1e-6]
        for c in contacts:
            pts.append(_point_at_depth(mds, path, c))
            vals.append(0.0)
        for f, t, side in segs:
            for d in np.arange(f + step / 2, t, step):
                dist = min((abs(d - c) for c in contacts), default=CAP)
                pts.append(_point_at_depth(mds, path, d))
                vals.append(min(dist, CAP) if side else -min(dist, CAP))
    return np.asarray(pts, float).reshape(-1, 3), np.asarray(vals, float)


DRIFT = {"linear": 1, "quadratic": 2}  # grado del polinomio de tendencia del RBF (TPS exige >= 1)


def aniso_matrix(bearing=0.0, plunge=0.0, ratios=(1.0, 1.0, 1.0)):
    """Elipsoide de anisotropía -> A (3x3) en coords. motor: P @ A.T lleva al espacio isótropo.
    Eje mayor con rumbo `bearing` (desde el norte) e inmersión `plunge` (hacia abajo); `ratios` =
    alcances relativos (mayor, intermedio, menor): más alcance = más continuidad en ese eje."""
    b, p = np.radians(bearing), np.radians(plunge)
    u = np.array([np.sin(b) * np.cos(p), np.cos(b) * np.cos(p), np.sin(p)])  # z motor = profundidad
    v = np.array([np.cos(b), -np.sin(b), 0.0])
    return np.array([u, v, np.cross(u, v)]) / np.asarray(ratios, float)[:, None]


class Spheroidal:
    """Interpolante de alcance finito: kriging dual con covarianza esférica
    C(h) = meseta·(1 − 1,5·h/a + 0,5·(h/a)³) si h < a, 0 si h ≥ a (definida positiva en 1D-3D),
    + deriva polinomial de grado `degree` (0, 1 o 2). meseta = varianza de los datos; `smoothing` = pepita
    en las mismas unidades² (se suma a la diagonal, como el smoothing de RBFInterpolator).
    range_ = a en m; 0 = automático: la mitad de la diagonal de la caja de los datos.
    f = Spheroidal(...); f(P) -> valores. Lejos (> a) de todos los datos el valor es la deriva."""

    CHUNK = 4000  # filas por trozo al evaluar (memoria CHUNK × N)

    def __init__(self, pts, vals, range_=0.0, smoothing=0.0, degree=1):
        from scipy.spatial.distance import cdist

        self.pts, vals = np.asarray(pts, float), np.asarray(vals, float)
        self.a = range_ or 0.5 * float(np.linalg.norm(np.ptp(self.pts, axis=0))) or 1.0
        self.sill = float(vals.var()) or 1.0
        self.c0, self.degree = self.pts.mean(axis=0), degree
        K = self._cov(cdist(self.pts, self.pts)) + smoothing * np.eye(len(vals))
        Pm = self._poly(self.pts)
        m = Pm.shape[1]
        # shortcut: sistema denso O(N³); con >~10 mil puntos por campo hace falta vecindad local
        M = np.block([[K, Pm], [Pm.T, np.zeros((m, m))]])
        sol = np.linalg.solve(M, np.concatenate([vals, np.zeros(m)]))
        self.w, self.b = sol[:len(vals)], sol[len(vals):]

    def _cov(self, h):
        r = np.minimum(h / self.a, 1.0)
        return self.sill * (1 - 1.5 * r + 0.5 * r ** 3)

    def _poly(self, X):
        """Monomios de grado ≤ degree en coordenadas centradas y escaladas por el alcance (condicionamiento)."""
        U = (np.asarray(X, float) - self.c0) / self.a
        cols = [np.ones(len(U))]
        for d in range(1, self.degree + 1):
            cols += [np.prod(U[:, list(c)], axis=1) for c in itertools.combinations_with_replacement(range(U.shape[1]), d)]
        return np.column_stack(cols)

    def __call__(self, P):
        from scipy.spatial.distance import cdist

        P = np.asarray(P, float).reshape(-1, self.pts.shape[1])
        out = np.empty(len(P))
        for i in range(0, len(P), self.CHUNK):
            Q = P[i:i + self.CHUNK]
            out[i:i + self.CHUNK] = self._cov(cdist(Q, self.pts)) @ self.w + self._poly(Q) @ self.b
        return out


def fit_field(pts, vals, degree=1, A=None, interpolant="thin_plate", interpolant_range=0.0):
    """RBF thin-plate suavizado: campo C1 (sin conos en los pozos como el kernel lineal).
    degree = drift (1 lineal, 2 cuadrático); A = matriz de anisotropía (aniso_matrix).
    interpolant="spheroidal": Spheroidal (alcance interpolant_range m en el espacio isótropo; 0 = automático)."""
    pts, idx = np.unique(np.round(pts, 3), axis=0, return_index=True)
    if interpolant == "spheroidal":
        A_ = np.eye(pts.shape[1]) if A is None else A
        f = Spheroidal(pts @ A_.T, vals[idx], interpolant_range, 2.0, degree)
        return lambda P: f(np.asarray(P) @ A_.T)
    if A is None:
        return RBFInterpolator(pts, vals[idx], kernel="thin_plate_spline", smoothing=2.0, degree=degree)
    f = RBFInterpolator(pts @ A.T, vals[idx], kernel="thin_plate_spline", smoothing=2.0, degree=degree)
    return lambda P: f(np.asarray(P) @ A.T)


def plane_field(fault):
    """Campo de un plano de falla {point (x,y,elev), dip_direction, dip}: >0 bloque colgante."""
    dd, dip = np.radians(fault["dip_direction"]), np.radians(fault["dip"])
    n = np.array([np.sin(dd) * np.sin(dip), np.cos(dd) * np.sin(dip), -np.cos(dip)])  # z motor = -elev
    p0 = np.array([fault["point"][0], fault["point"][1], -fault["point"][2]])
    return lambda p: (np.asarray(p, float) - p0) @ n


def fault_field(fault):
    """Campo de una falla (>0 bloque colgante). Sin "points" (o con < 3, o alineados): el plano de siempre
    (plane_field). Con points [[x, y, elev], ...]: plano de mejor ajuste (normal orientada como la del
    dip_direction/dip dados) menos el desvío de los puntos a lo largo de esa normal, interpolado en las dos
    coordenadas del plano con fit_field (TPS suavizado): vale ~0 en los puntos."""
    q = np.asarray(fault.get("points") or [], float).reshape(-1, 3) * [1, 1, -1]  # coords. del motor
    if len(q) < 3:
        return plane_field(fault)
    c = q.mean(axis=0)
    _, s, vt = np.linalg.svd(q - c)
    if s[1] < 1e-6 * s[0]:  # puntos alineados: no definen superficie
        return plane_field(fault)
    n = vt[2] * (np.sign(vt[2] @ _plane_normal(fault)) or 1.0)  # el bloque colgante sigue del lado > 0
    E = vt[:2]  # coordenadas en el plano
    dev = fit_field((q - c) @ E.T, (q - c) @ n)
    return lambda p: (np.asarray(p, float) - c) @ n - dev((np.asarray(p, float) - c) @ E.T)


def _plane_normal(fault):
    """Normal del plano de falla dado por dip_direction/dip (apunta al bloque colgante, coords. del motor)."""
    dd, dip = np.radians(fault["dip_direction"]), np.radians(fault["dip"])
    return np.array([np.sin(dd) * np.sin(dip), np.cos(dd) * np.sin(dip), -np.cos(dip)])


def topo_field(dem=None, collars=None):
    """T(p) = profundidad bajo el terreno (>0 subsuelo). dem = (xs, ys, Z elev) o collars."""
    if dem is not None:
        xs, ys, Z = dem
        f = RegularGridInterpolator((xs, ys), Z, bounds_error=False, fill_value=None)
        return lambda p: p[:, 2] + f(p[:, :2])
    c = np.array([v[:3] for v in collars.values()], float)
    g = RBFInterpolator(c[:, :2], -c[:, 2], kernel="linear", smoothing=1.0)
    return lambda p: p[:, 2] + g(p[:, :2])


def check_affects(aff, strat, others=()):
    """«Afecta a» de una falla contra las unidades del modelo (strat de joven a antigua; others =
    intrusivos y vetas) → (nombres que no son unidades, ¿desplaza algo?). Vacía = todas = desplaza.
    Un contacto se desplaza si sus dos unidades están en la lista (GeoModel._affects); intrusivo o veta, si está él."""
    bad = [u for u in aff if u not in strat and u not in others]
    moves = not aff or any(u in aff for u in others) or any(x in aff and y in aff for x, y in zip(strat, strat[1:]))
    return bad, moves


class GeoModel:
    """strat: unidades de techo a base (joven -> viejo). intrusions: cuerpos que cortan.
    faults: planos o superficies por puntos (ver fault_field). dem: (xs, ys, Z) en elevación o None."""

    def __init__(self, collars, surveys, intervals, strat, intrusions=(), faults=(), dem=None, cell=10.0,
                 picks=None, volumes=(), veins=(), mesh_refinement=1,
                 drift="linear", anisotropy=None, contacts=None, fault_filter=0.0,
                 interpolant="thin_plate", interpolant_range=0.0):
        """picks: {unidad: [[x, y, elev], ...]} contactos trazados a mano para el techo de la unidad.
        faults[i]["affects"]: unidades que la falla desplaza (falta o vacía = todas); las demás quedan
        continuas a través de ella (p. ej. una cobertura posterior). Intrusivos y vetas nunca se desplazan.
        fault_filter: m; se descartan los contactos de sondaje a menos de esa distancia de una falla que
        los desplaza (donde el sondaje cruza la falla cambia la unidad sin que haya contacto). 0 = no.
        volumes: [{name, top, bottom}] volúmenes entre dos superficies (nombres de self.surfaces).
        mesh_refinement: 1 = sin subdividir (rápido), 2 = Loop, 3 = Butterfly (suaviza contactos voxel).
        drift: "linear" | "quadratic" (tendencia de los RBF de contactos, intrusivos y vetas).
        anisotropy: {bearing, plunge, ratios} para intrusivos (3D) y contactos (rumbo y razón en planta).
        contacts: {unidad de strat: "deposit" | "erosion"} tipo de la BASE de la unidad (falta = deposit).
        Depósito: se acomoda sobre lo existente (el contacto no corta a las unidades más antiguas).
        Erosión (discordancia): las unidades más antiguas quedan truncadas bajo esa base.
        interpolant: "thin_plate" (TPS, alcance infinito) | "spheroidal" (Spheroidal, alcance finito) en los
        contactos, intrusivos y vetas; interpolant_range: alcance en m (0 = automático, ver Spheroidal).
        """
        self.interpolant, self.interpolant_range = interpolant, interpolant_range
        self.contacts = contacts or {}
        self.fault_filter = fault_filter
        self.collars, self.surveys, self.intervals = collars, surveys, intervals
        self.picks, self.custom_volumes = picks or {}, list(volumes)
        self.veins = [v for v in veins if v not in strat and v not in intrusions]
        self.strat, self.intrusions, self.faults = list(strat), list(intrusions), list(faults)
        self.units = self.strat + self.intrusions + self.veins
        self.dem, self.cell = dem, cell
        self.mesh_refinement = mesh_refinement
        self.degree = DRIFT[drift]
        an = {"bearing": 0.0, "plunge": 0.0, "ratios": [1.0, 1.0, 1.0], **(anisotropy or {})}
        iso = an["ratios"][0] == an["ratios"][1] == an["ratios"][2]
        self.A = None if iso else aniso_matrix(an["bearing"], an["plunge"], an["ratios"])
        b = np.radians(an["bearing"])  # contactos 2.5D: solo rumbo y razón mayor/intermedio en planta
        r = an["ratios"]
        self.A2 = None if r[0] == r[1] else np.array([[np.sin(b), np.cos(b)], [np.cos(b), -np.sin(b)]]) / np.array(r[:2])[:, None]

    # -- campos ---------------------------------------------------------------------
    def _blocks(self):
        """[(signos, side_field)] un bloque por combinación de lados de falla."""
        ff = [fault_field(f) for f in self.faults]
        out = []
        for signs in itertools.product((1, -1), repeat=len(ff)):
            def side(p, signs=signs):
                return np.min([s * f(p) for s, f in zip(signs, ff)], axis=0) if ff else np.full(len(p), CAP)
            out.append((signs, side))
        return out

    @staticmethod
    def _affects(fault, *units):
        """¿La falla desplaza a estas unidades? Sin "affects" (o vacía) a todas; un contacto solo se
        desplaza si las dos unidades que separa están en la lista."""
        aff = fault.get("affects")
        return not aff or all(u in aff for u in units)

    def _contact_field(self, k, blocks, T):
        """Techo de strat[k] (>0 debajo), una superficie 2.5D por bloque de falla. Solo separan los datos
        las fallas que desplazan este contacto; los bloques que difieren en las demás comparten superficie."""
        below = set(self.strat[k:])
        pts, vals = hole_samples(self.collars, self.surveys, self.intervals,
                                 lambda l: l in below, lambda l: l in self.strat)
        pts = pts[vals == 0]
        act = [self._affects(f, self.strat[k - 1], self.strat[k]) for f in self.faults]
        ff = [fault_field(f) for f, a in zip(self.faults, act) if a]
        if self.fault_filter and ff:  # cambio de unidad donde el sondaje cruza la falla: no es contacto
            pts = pts[np.min([np.abs(f(pts)) for f in ff], axis=0) >= self.fault_filter]
        extra = np.asarray(self.picks.get(self.strat[k], []), float).reshape(-1, 3) * [1, 1, -1]
        pts = np.vstack([pts, extra])
        if len(pts) < 3:
            raise ValueError(f"muy pocos contactos para el techo de {self.strat[k]} ({len(pts)})")
        rel = k == 1
        zc = T(pts) if rel else pts[:, 2]  # espesor bajo topo, o profundidad
        fv = [f(pts) for f in ff]
        fields, fits = [], {}
        for signs, _side in blocks:
            key = tuple(s for s, a in zip(signs, act) if a)
            if key not in fits:
                m = np.min([s * v for s, v in zip(key, fv)], axis=0) > 0 if fv else np.ones(len(pts), bool)
                sel = m if m.sum() >= 6 else np.ones(len(pts), bool)
                xy, idx = np.unique(np.round(pts[sel, :2], 2), axis=0, return_index=True)
                if self.interpolant == "spheroidal":
                    A2 = np.eye(2) if self.A2 is None else self.A2
                    g0 = Spheroidal(xy @ A2.T, zc[sel][idx], self.interpolant_range, 1.0, self.degree)
                    g = lambda q, g0=g0, A2=A2: g0(q @ A2.T)
                elif self.A2 is None:
                    g = RBFInterpolator(xy, zc[sel][idx], kernel="thin_plate_spline", smoothing=1.0, degree=self.degree)
                else:
                    g0 = RBFInterpolator(xy @ self.A2.T, zc[sel][idx], kernel="thin_plate_spline", smoothing=1.0, degree=self.degree)
                    g = lambda q, g0=g0: g0(q @ self.A2.T)
                fits[key] = (lambda P, g=g: T(P) - self._xy_eval(g, P)) if rel else (lambda P, g=g: P[:, 2] - self._xy_eval(g, P))
            fields.append(fits[key])
        return fields

    def _xy_eval(self, g, P):
        """g(x, y) en P; en la grilla del modelo evalúa una vez por columna (nx*ny) y repite en z."""
        P0 = getattr(self, "_P", None)
        if P0 is not None and P is P0:
            nx, ny, nz = self._dims
            return np.tile(g(P[:nx * ny, :2]), nz)
        return g(P[:, :2])

    def _body_field(self, unit, P):
        """Cuerpo cerrado (>0 dentro) por RBF 3D, evaluado solo cerca de sus datos."""
        pts, vals = hole_samples(self.collars, self.surveys, self.intervals,
                                 lambda l: l == unit, lambda l: True)
        inside = pts[vals >= 0]
        if len(inside) == 0:
            return np.full(len(P), -CAP)
        lo, hi = inside.min(axis=0) - 3 * CAP, inside.max(axis=0) + 3 * CAP
        keep = np.all((pts > lo - CAP) & (pts < hi + CAP), axis=1)
        near = np.all((P > lo) & (P < hi), axis=1)
        out = np.full(len(P), -CAP)
        # el RBF 3D es caro: se evalúa en una grilla gruesa (2 celdas) y se interpola trilineal
        step = 2 * self.cell
        axes = [np.arange(lo[i], hi[i] + step, step) for i in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        coarse = fit_field(pts[keep], vals[keep], self.degree, self.A, self.interpolant, self.interpolant_range)(G).reshape([len(a) for a in axes])
        out[near] = RegularGridInterpolator(axes, coarse)(P[near])
        return out

    def _vein(self, unit):
        """Veta estilo Leapfrog: techo (HW) y piso (FW) de cada intersección -> plano medio por PCA;
        HW y FW se interpolan como w(u, v) sobre ese plano (TPS). Límite lateral = distancia a la
        envolvente convexa de las intersecciones + medio espaciado. -> dict con lo necesario para campo y malla."""
        from scipy.spatial import cKDTree

        hw, fw = [], []
        for hid, ints in self.intervals.items():
            x, y, z, az, dip = self.collars[hid]
            mds, path = hole_path(x, y, z, az, dip, self.surveys.get(hid, []))
            for f, t, lith in ints:
                if lith == unit:
                    hw.append(_point_at_depth(mds, path, f))
                    fw.append(_point_at_depth(mds, path, t))
        if len(hw) < 4:
            return None
        hw, fw = np.array(hw), np.array(fw)
        mid = (hw + fw) / 2
        c = mid.mean(axis=0)
        _, _, vt = np.linalg.svd(mid - c)
        e1, e2, n = vt  # n = normal del plano medio (menor varianza)
        uv = np.column_stack([(mid - c) @ e1, (mid - c) @ e2])
        a, b = (hw - c) @ n, (fw - c) @ n
        top, bot = np.maximum(a, b), np.minimum(a, b)  # lado + / lado - del plano medio
        kw = dict(kernel="thin_plate_spline", smoothing=1.0, degree=self.degree)
        if self.interpolant == "spheroidal":
            def fit(x, v):
                return Spheroidal(x, v, self.interpolant_range, 1.0, self.degree)
        else:
            def fit(x, v):
                return RBFInterpolator(x, v, **kw)
        tree = cKDTree(uv)
        spacing = np.median(tree.query(uv, k=2)[0][:, 1])
        from scipy.spatial import Delaunay
        return {"c": c, "e1": e1, "e2": e2, "n": n, "uv": uv, "tree": tree, "R": 0.5 * spacing, "hull": Delaunay(uv),
                "top": fit(uv, top), "bot": fit(uv, bot)}

    def _vein_field(self, V, P):
        """>0 dentro de la veta (metros), acotado lateralmente."""
        d = P - V["c"]
        uv = np.column_stack([d @ V["e1"], d @ V["e2"]])
        w = d @ V["n"]
        out = np.full(len(P), -CAP)
        lat = self._vein_lateral(V, uv)
        near = lat > -2 * CAP
        out[near] = np.minimum(np.minimum(w[near] - V["bot"](uv[near]), V["top"](uv[near]) - w[near]), lat[near])
        return out

    @staticmethod
    def _vein_lateral(V, uv):
        """>0 dentro del contorno de la veta: envolvente convexa de las intersecciones + margen R."""
        lat = V["R"] - V["tree"].query(uv)[0]
        return np.where(V["hull"].find_simplex(uv) >= 0, np.maximum(lat, CAP), lat)

    def vein_mesh(self, unit, step=None):
        """Sólido cerrado de la veta: lámina HW/FW muestreada sobre el plano medio (no depende de
        la resolución de la grilla, así una veta de 5 m no se pierde entre celdas de 10 m)."""
        import pyvista as pv

        V = self.vein_info[unit]
        step = step or self.cell / 2
        lo, hi = V["uv"].min(axis=0) - V["R"], V["uv"].max(axis=0) + V["R"]
        us, vs = np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step)
        U, W = np.meshgrid(us, vs, indexing="ij")
        uv = np.column_stack([U.ravel(), W.ravel()])
        t, b = V["top"](uv), V["bot"](uv)
        b = np.minimum(b, t - 0.5)  # espesor mínimo 0.5 m
        layers = [V["c"] + uv[:, :1] * V["e1"] + uv[:, 1:] * V["e2"] + w[:, None] * V["n"] for w in (b, t)]
        X = np.stack([L.reshape(len(us), len(vs), 3) for L in layers], axis=2)
        g = pv.StructuredGrid(X[..., 0], X[..., 1], X[..., 2])
        inside = self._vein_lateral(V, uv) > 0
        cm = (inside.reshape(len(us), len(vs))[:-1, :-1] & inside.reshape(len(us), len(vs))[1:, 1:])
        g.cell_data["in"] = cm.ravel(order="F").astype(float)
        T = self.topo(g.cell_centers().points)
        g.cell_data["in"] *= (T > 0)  # bajo el terreno
        s = g.threshold(0.5, scalars="in").extract_surface(algorithm="dataset_surface")
        return s.smooth_taubin(n_iter=10) if s.n_points else s

    def build(self):
        import pyvista as pv

        xyz = np.array([c[:3] for c in self.collars.values()], float)
        depth = max((s[-1][0] for s in self.surveys.values() if s), default=200.0)
        T = topo_field(self.dem, self.collars)
        c = self.cell
        sp = np.array([c, c, c / 2])  # z más fino: capas delgadas (cobertura) sin aliasing
        self.spacing = sp
        lo = np.array([xyz[:, 0].min(), xyz[:, 1].min(), xyz[:, 2].min() - 2 * c])
        hi = np.array([xyz[:, 0].max(), xyz[:, 1].max(), xyz[:, 2].max() + 0.9 * depth])
        dims = np.ceil((hi - lo) / sp).astype(int) + 1
        grid = pv.ImageData(dimensions=dims, spacing=sp, origin=lo)
        P = np.asarray(grid.points)
        self._P, self._dims = P, tuple(dims)

        t = T(P)
        blocks = self._blocks()
        sides = [side(P) for _s, side in blocks]
        fv = [fault_field(f)(P) for f in self.faults]
        tops = [None] + [[f(P) for f in self._contact_field(k, blocks, T)] for k in range(1, len(self.strat))]

        solids, raw = {}, {}  # raw: campo por bloque sin la falla (la malla se corta exacto en el plano)
        # base de una unidad erosiva = techo de la siguiente (tops[i + 1], >0 debajo)
        erosive = [i for i, u in enumerate(self.strat[:-1]) if self.contacts.get(u) == "erosion"]
        for k, u in enumerate(self.strat):
            per_block = []
            for b, side in enumerate(sides):
                s = t
                if tops[k] is not None:
                    s = np.minimum(s, tops[k][b])
                if k + 1 < len(self.strat):
                    s = np.minimum(s, -tops[k + 1][b])
                for i in erosive:
                    if i + 1 < k:  # más antigua que la que sigue a la erosiva: truncada bajo la discordancia
                        s = np.minimum(s, tops[i + 1][b])
                per_block.append(s)
            raw[u] = per_block
            act = [self._affects(f, u) for f in self.faults]
            us = sides if all(act) else [  # sin las fallas que no la desplazan: continua, sin costura en el plano
                np.min([s * v for s, v, a in zip(signs, fv, act) if a], axis=0) if any(act) else np.full(len(P), CAP)
                for signs, _ in blocks]
            solids[u] = np.max([np.minimum(s, side) for s, side in zip(per_block, us)], axis=0)
        for j, u in enumerate(self.intrusions):
            body = self._body_field(u, P)
            for v in self.strat + self.intrusions[:j]:
                solids[v] = np.minimum(solids[v], -body)
                if v in raw:
                    raw[v] = [np.minimum(s, -body) for s in raw[v]]
            solids[u] = np.minimum(body, t)

        # superficies de contacto (una por techo, combinando bloques de falla) y volúmenes del usuario
        blk = np.argmax(np.stack(sides), axis=0)
        self.surfaces = {"Topografía": t}
        for k in range(1, len(self.strat)):
            self.surfaces[f"Techo {self.strat[k]}"] = np.choose(blk, tops[k])
        self.custom = {}
        for v in self.custom_volumes:
            top, bot = self.surfaces[v["top"]], self.surfaces[v["bottom"]]
            self.custom[v["name"]] = np.minimum(np.minimum(t, top), -bot)

        self.vein_info = {}
        for u in self.veins:  # las vetas cortan todo (son las más jóvenes)
            V = self._vein(u)
            body = self._vein_field(V, P) if V is not None else np.full(len(P), -CAP)
            if V is not None:
                self.vein_info[u] = V
            for v in self.strat + self.intrusions:
                solids[v] = np.minimum(solids[v], -body)
                if v in raw:
                    raw[v] = [np.minimum(s, -body) for s in raw[v]]
            solids[u] = np.minimum(body, t)

        self.grid, self.topo, self.solids, self.raw = grid, T, solids, raw
        self.block_signs = [s for s, _ in blocks]
        # profundidad de cada techo por bloque en cada columna (x, y): el campo es z - g(x, y), pendiente 1 en z
        n2 = int(dims[0] * dims[1])
        self.contact_depth = {f"Techo {self.strat[k]}": np.array([P[:n2, 2] - f[:n2] for f in tops[k]])
                              for k in range(1, len(self.strat))}
        self.fault_values = fv
        stack = np.stack([solids[u] for u in self.units])
        self.labels = np.where(t > 0, np.argmax(stack, axis=0), -1)  # -1 = aire
        grid.point_data["litho"] = self.labels
        grid.point_data["topo"] = t
        return self

    # -- productos ------------------------------------------------------------------
    def volumes(self):
        """{unidad: m3} por conteo de nodos (cada nodo representa un vóxel)."""
        v = float(np.prod(self.spacing))
        out = {u: float((self.labels == k).sum()) * v for k, u in enumerate(self.units)}
        for u in self.vein_info:  # una veta delgada se mide mejor en su propia malla cerrada
            out[u] = float(self.vein_mesh(u).volume)
        return out

    def custom_volume(self, name):
        return float((self.custom[name] > 0).sum()) * float(np.prod(self.spacing))

    def surface_mesh(self, name):
        """Malla de una superficie de contacto (isosuperficie 0), recortada al subsuelo."""
        g = self.grid.copy()
        g.point_data["f"] = self.surfaces[name]
        m = g.contour([0.0], scalars="f")
        if name != "Topografía" and m.n_points:
            m = m.clip_scalar(scalars="topo", value=0.0, invert=False)
        return m.smooth_taubin(n_iter=20) if m.n_points else m

    def solid_mesh(self, unit):
        if unit in getattr(self, "vein_info", {}):
            return self.vein_mesh(unit)
        return self._solid_mesh(unit)

    def _solid_mesh(self, unit):
        """Sólido cerrado. Con fallas, cada bloque se mallea por separado y se corta exacto en el
        plano de falla (escalón nítido, como Leapfrog) en vez de depender de la grilla."""
        if not self.faults or unit not in self.raw:
            return self._iso_mesh(self.solids[unit] if unit in self.solids else self.custom[unit])
        import pyvista as pv

        parts, seen = [], set()
        act = [self._affects(f, unit) for f in self.faults]
        for signs, field in zip(self.block_signs, self.raw[unit]):
            key = tuple(s for s, a in zip(signs, act) if a)
            if key in seen:  # solo difiere en fallas que no desplazan a la unidad: mismo campo, sin corte
                continue
            seen.add(key)
            m = self._iso_mesh(field)
            for s, f, a in zip(signs, self.faults, act):
                if not m.n_points:
                    break
                if not a:
                    continue
                dd, dip = np.radians(f["dip_direction"]), np.radians(f["dip"])
                n = s * np.array([np.sin(dd) * np.sin(dip), np.cos(dd) * np.sin(dip), -np.cos(dip)])
                try:  # conserva el lado del bloque y tapa la cara sobre el plano
                    m = m.clip_closed_surface(normal=n, origin=(f["point"][0], f["point"][1], -f["point"][2]))
                except (RuntimeError, ValueError):  # malla no cerrada: corte abierto
                    m = m.clip(normal=-n, origin=(f["point"][0], f["point"][1], -f["point"][2]))
            if m.n_points:
                parts.append(m.extract_surface(algorithm="dataset_surface"))
        return pv.merge(parts) if parts else pv.PolyData()

    def _iso_mesh(self, field):
        g = self.grid.copy()
        s = np.asarray(field).reshape(g.dimensions, order="F").copy()
        s[[0, -1], :, :] = s[:, [0, -1], :] = -1e-3  # tapa casi en el borde: caras laterales planas, sin huecos
        s[:, :, [0, -1]] = -1e-3
        g.point_data["s"] = s.ravel(order="F")
        m = g.contour([0.0], scalars="s")
        if not m.n_points:
            return m
        # Refinamiento de malla (subdivisión) para contactos más suaves tipo Leapfrog
        # mesh_refinement: 1 = sin subdividir (rápido), 2 = Loop, 3 = Butterfly
        refinement = getattr(self, "mesh_refinement", 1)
        if refinement >= 2:
            m = m.subdivide(refinement - 1, subfilter="loop" if refinement == 2 else "butterfly")
        return m.smooth_taubin(n_iter=20, feature_smoothing=False, boundary_smoothing=False, feature_angle=50)

    def fault_mesh(self, i):
        """Superficie de falla recortada al subsuelo y al dominio."""
        g = self.grid.copy()
        g.point_data["f"] = self.fault_values[i]
        m = g.contour([0.0], scalars="f")
        return m.clip_scalar(scalars="topo", value=0.0, invert=False) if m.n_points else m

    def block_grid(self):
        """ImageData de vóxeles con cell_data 'litho' (para bloques / cortes)."""
        import pyvista as pv

        g, sp = self.grid, self.spacing
        vox = pv.ImageData(dimensions=np.array(g.dimensions) + 1, spacing=sp,
                           origin=np.array(g.origin) - sp / 2)
        vox.cell_data["litho"] = self.labels
        return vox

    def field_at(self, values, pts):
        """Interpolación trilineal de un campo de la grilla en puntos arbitrarios (perfiles suaves)."""
        g = self.grid
        axes = [g.origin[i] + self.spacing[i] * np.arange(g.dimensions[i]) for i in range(3)]
        f = RegularGridInterpolator(axes, np.asarray(values).reshape(g.dimensions, order="F"),
                                    bounds_error=False, fill_value=None)
        return f(np.asarray(pts, float))

    def label_at(self, pts, values=None):
        """Unidad (índice, -1 aire), o `values` de la grilla, en puntos arbitrarios: vecino más cercano."""
        g = self.grid
        ijk = np.rint((np.asarray(pts, float) - g.origin) / self.spacing).astype(int)
        ijk = np.clip(ijk, 0, np.array(g.dimensions) - 1)
        nx, ny, _ = g.dimensions
        out = (self.labels if values is None else values)[ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2])]
        if values is None:  # vetas: campo exacto, una veta de 5 m no cabe en la grilla
            for u, V in getattr(self, "vein_info", {}).items():
                inside = (self._vein_field(V, np.asarray(pts, float)) > 0) & (out >= 0)
                out = np.where(inside, self.units.index(u), out)
        return out


def fault_throw(model, i, band=None):
    """Salto vertical aparente de la falla i en cada techo de la estratigrafía de un modelo construido.

    En cada columna (x, y) de la grilla se compara la cota del techo en el bloque yacente y en el colgante
    (bloques que solo difieren en el lado de la falla i): salto = cota yacente − cota colgante, > 0 si el
    colgante bajó (falla normal), < 0 inversa. Solo cuentan las columnas de la franja de la traza: la falla
    pasa a ≤ band m (por defecto una celda) de la profundidad media de los dos techos, y ese punto está bajo
    el terreno, dentro de la grilla y en la estratigrafía (no dentro de un intrusivo o veta).
    -> {"Techo X": (mediana, rango intercuartil, nº de columnas) en m, o None si la falla no desplaza ese
    contacto ("affects")}; sin columnas: (nan, nan, 0)."""
    band = model.cell if band is None else band
    nx, ny, _ = model.grid.dimensions
    xy = np.asarray(model.grid.points)[:nx * ny, :2]
    z0, z1 = model.grid.bounds[4:6]
    ff = [fault_field(f) for f in model.faults]
    idx = {s: b for b, s in enumerate(model.block_signs)}
    out = {}
    for k in range(1, len(model.strat)):
        name = f"Techo {model.strat[k]}"
        if not model._affects(model.faults[i], model.strat[k - 1], model.strat[k]):
            out[name] = None
            continue
        depth, d = model.contact_depth[name], []
        for s, a in idx.items():
            if s[i] != 1:
                continue
            zh, zf = depth[a], depth[idx[s[:i] + (-1,) + s[i + 1:]]]
            Q = np.column_stack([xy, (zh + zf) / 2])
            ok = (np.abs(ff[i](Q)) <= band) & (Q[:, 2] >= z0) & (Q[:, 2] <= z1)
            for j, f in enumerate(ff):  # la columna debe estar en estos bloques respecto de las otras fallas
                if j != i:
                    ok &= s[j] * f(Q) > 0
            lab = model.label_at(Q)
            ok &= (lab >= 0) & (lab < len(model.strat))
            d.append((zh - zf)[ok])  # profundidad colgante − yacente = cota yacente − colgante
        d = np.concatenate(d)
        q1, med, q3 = np.percentile(d, [25, 50, 75]) if len(d) else (np.nan,) * 3
        out[name] = (float(med), float(q3 - q1), len(d))
    return out


def demo():
    """Datos sintéticos con verdad conocida -> el modelo debe reproducir la litología."""
    import os
    import tempfile

    from . import synth
    from .app import load_project
    from .topography import load_dem

    with tempfile.TemporaryDirectory() as tmp:
        synth.generate(tmp)
        collars, surveys, intervals, _ = load_project(*(os.path.join(tmp, f) for f in ("collars.csv", "surveys.csv", "intervals.csv")))
        dem = load_dem(os.path.join(tmp, "terrain.asc"))
    m = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [synth.FAULT],
                 dem=dem, cell=12.0, veins=[synth.VEIN]).build()

    rng = np.random.default_rng(3)
    p = np.column_stack([rng.uniform(1050, 1550, 4000), rng.uniform(2050, 2550, 4000), rng.uniform(100, 520, 4000)])
    truth = np.array([synth.lithology(*q) if q[2] < synth.topo_elev(q[0], q[1]) else None for q in p])
    ok = truth != None  # noqa: E711
    p_m = p[ok] * [1, 1, -1]
    pred = np.array(m.units)[m.label_at(p_m)]
    acc = float((pred == truth[ok]).mean())
    assert acc > 0.85, acc
    vols = m.volumes()
    assert all(v > 0 for v in vols.values()), vols
    # veta: puntos reales dentro de la veta y dentro de la zona perforada -> el modelo debe decir Veta
    c = np.array(synth.VEIN_PLANE["center"])
    q = c + rng.uniform(-90, 90, (20000, 3))
    inv = np.array([synth.lithology(*r) == synth.VEIN for r in q])
    pv_ = np.array(m.units)[m.label_at(q[inv] * [1, 1, -1])]
    vein_hit = float((pv_ == synth.VEIN).mean())
    assert vein_hit > 0.6, vein_hit
    # superficies, volumen entre dos superficies elegidas y contacto trazado a mano
    names = list(m.surfaces)
    assert all(m.surface_mesh(n).n_points for n in names), names
    m2 = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [synth.FAULT], dem=dem, cell=12.0,
                  picks={synth.STRAT[2]: [[1300, 2300, 300.0]]},
                  volumes=[{"name": "Paquete", "top": names[1], "bottom": names[-1]}]).build()
    assert m2.custom_volume("Paquete") > 0 and m2.solid_mesh("Paquete").n_points
    # anisotropía: el eje mayor (rumbo 45°, inmersión 30°) de largo 3 cae a largo 1 en el espacio isótropo
    A = aniso_matrix(45, 30, (3, 2, 1))
    u = np.array([np.sin(np.pi / 4) * np.cos(np.pi / 6), np.cos(np.pi / 4) * np.cos(np.pi / 6), 0.5])
    assert np.allclose(A @ (3 * u), [1, 0, 0]), A @ (3 * u)
    # drift cuadrático + anisotropía siguen reproduciendo la litología
    m3 = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [synth.FAULT], dem=dem, cell=12.0,
                  drift="quadratic", anisotropy={"bearing": 30, "plunge": 0, "ratios": [1.5, 1, 1]}).build()
    acc3 = float((np.array(m3.units)[m3.label_at(p_m)] == truth[ok]).mean())
    assert acc3 > 0.8, acc3
    # falla por puntos: superficie = plano de la falla demo + ondulación de `amp` m a lo largo de su normal
    n = _plane_normal(synth.FAULT)
    p0 = np.array(synth.FAULT["point"]) * [1, 1, -1]
    e1 = np.cross(n, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def surf(s, t, amp):
        return p0 + np.outer(s, e1) + np.outer(t, e2) + np.outer(amp * np.sin(2 * np.pi * s / 300), n)

    S, T = (a.ravel() for a in np.meshgrid(np.arange(-300, 301, 50.0), np.arange(-200, 201, 50.0)))
    P = np.asarray(m.grid.points)
    # (b) puntos coplanares = el mismo plano: mismo campo y mismos volúmenes
    cop = {**synth.FAULT, "points": (surf(S, T, 0) * [1, 1, -1]).tolist()}
    assert np.allclose(fault_field(cop)(P), plane_field(synth.FAULT)(P), atol=1e-6)
    mc = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [cop], dem=dem, cell=12.0,
                  veins=[synth.VEIN]).build()
    assert all(abs(mc.volumes()[u] - v) <= 1e-3 * v for u, v in vols.items()), (mc.volumes(), vols)
    # (c) ondulación de 30 m: ~0 en los puntos y entre ellos, signo opuesto a cada lado, distinto del plano
    cur = {**synth.FAULT, "points": (surf(S, T, 30) * [1, 1, -1]).tolist()}
    f = fault_field(cur)
    sc, tc = S[:-1] + 25, T[:-1] + 25
    ctl = surf(sc, tc, 30)[(np.abs(sc) < 300) & (np.abs(tc) < 200)]
    assert np.abs(f(surf(S, T, 30))).max() < 0.5 and np.abs(f(ctl)).max() < 3, np.abs(f(ctl)).max()
    assert (f(ctl + 20 * n) > 0).all() and (f(ctl - 20 * n) < 0).all()
    assert np.abs(f(ctl) - plane_field(synth.FAULT)(ctl)).max() > 20
    # (d) el modelo construye y la malla de la falla curva no es plana
    mf = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [cur], dem=dem, cell=12.0).build()
    v = np.asarray(mf.fault_mesh(0).points)
    w = (v - v.mean(axis=0)) @ np.linalg.svd(v - v.mean(axis=0), full_matrices=False)[2][2]
    assert np.ptp(w) > 20 and all(x > 0 for x in mf.volumes().values()), np.ptp(w)
    # discordancia: B con base horizontal a 60 m sobre C/D inclinadas (contacto C/D: z = -40 + 0.5 x).
    # Al oeste (x < 200) los sondajes son cortos (solo B) y el contacto C/D se extrapola por encima de 60 m.
    col, sur, itv = {}, {}, {}
    for x in np.arange(0.0, 401.0, 50.0):
        for y in np.arange(0.0, 401.0, 50.0):
            h, zcd = f"U{x:.0f}_{y:.0f}", -40 + 0.5 * x
            col[h] = (x, y, 0.0, 0.0, -90.0)
            if zcd <= 60:
                sur[h], itv[h] = [(55.0, 0.0, -90.0)], [(0.0, 55.0, "B")]
            else:
                sur[h], itv[h] = [(250.0, 0.0, -90.0)], [(0.0, 60.0, "B"), (60.0, zcd, "C"), (zcd, 250.0, "D")]
    out = {}
    for kind in ("erosion", "deposit"):
        mu = GeoModel(col, sur, itv, ["B", "C", "D"], cell=10.0, contacts={"B": kind}).build()
        P = np.asarray(mu.grid.points)
        sub = mu.labels >= 0
        above = sub & (mu.surfaces["Techo C"] < -mu.cell / 2) & (P[:, 0] < 300)  # sobre la base de B
        out[kind] = (above, np.isin(mu.labels, [1, 2]) & above)
    above, old = out["erosion"]
    assert above.sum() > 100 and not old.any(), old.sum()  # erosión: nada antiguo sobre la discordancia
    assert out["deposit"][1].sum() > 50, out["deposit"][1].sum()  # depósito: C/D invaden esa zona (conflicto)
    # salto de falla, caso con respuesta conocida: techos horizontales a 40, 100 y 180 m de profundidad hundidos
    # 40 m al este de una falla vertical en x = 205 (entre columnas de sondajes; colgante = este)
    V = {"name": "V", "point": [205.0, 200.0, 0.0], "dip_direction": 90.0, "dip": 90.0}

    def stepped(faults, cover_step=True):
        col, sur, itv = {}, {}, {}
        for x in np.arange(20.0, 400.0, 40.0):
            for y in np.arange(20.0, 400.0, 40.0):
                h, dz = f"F{x:.0f}_{y:.0f}", 40.0 if x > 205 else 0.0
                a = 40 + dz * cover_step
                col[h], sur[h] = (x, y, 0.0, 0.0, -90.0), [(260.0, 0.0, -90.0)]
                itv[h] = [(0.0, a, "A"), (a, 100 + dz, "B"), (100 + dz, 180 + dz, "C"), (180 + dz, 260.0, "D")]
        return GeoModel(col, sur, itv, ["A", "B", "C", "D"], faults=faults, cell=10.0).build()

    def base_step(ms, u):  # máx. |diferencia| de la base de u (por las etiquetas) en las columnas a ±5 m de la falla
        nx, ny, nz = ms.grid.dimensions
        L = ms.labels.reshape(nz, ny, nx)
        w = int(np.searchsorted(ms.grid.origin[0] + ms.spacing[0] * np.arange(nx), 200.0))
        zs = ms.grid.origin[2] + ms.spacing[2] * np.arange(nz)
        k = ms.units.index(u)
        return max(abs(zs[L[:, j, w + 1] == k].max() - zs[L[:, j, w] == k].max()) for j in range(ny))

    # (b) +40 en los tres techos (colgante hundido); con el manteo hacia el oeste el colgante es el bloque alto: −40
    m0 = stepped([V])
    t0, tr = fault_throw(m0, 0), fault_throw(stepped([{**V, "dip_direction": 270.0}]), 0)
    assert all(abs(v[0] - 40) < m0.cell and v[2] > 20 for v in t0.values()), t0
    assert all(abs(v[0] + 40) < m0.cell for v in tr.values()), tr
    # "affects" con todas las unidades, o vacía, = sin la clave (mismos campos)
    for aff in (["A", "B", "C", "D"], []):
        mt = stepped([{**V, "affects": aff}])
        assert np.array_equal(mt.labels, m0.labels) and all(
            np.array_equal(mt.contact_depth[k], d) for k, d in m0.contact_depth.items()), aff
    # (d) A fuera de la lista: su base es una sola superficie a ambos lados (los datos con escalón se reparten en una
    # rampa continua) y los techos de C y D conservan el escalón; sin "affects" la base de A salta 40 m
    ma = stepped([{**V, "affects": ["B", "C", "D"]}])
    ta = fault_throw(ma, 0)
    assert ta["Techo B"] is None and np.array_equal(*ma.contact_depth["Techo B"]) and abs(ta["Techo C"][0] - 40) < 1, ta
    assert base_step(m0, "A") > 35 and base_step(ma, "A") < 20 and min(base_step(ma, "B"), base_step(ma, "C")) > 35
    # cobertura de verdad posterior (base plana en los datos): misma cota a ambos lados, dentro de una celda
    mpl = stepped([{**V, "affects": ["B", "C", "D"]}], cover_step=False)
    assert base_step(mpl, "A") <= mpl.cell and base_step(mpl, "B") > 35, (base_step(mpl, "A"), base_step(mpl, "B"))
    # la malla de A no se corta en el plano (x = 205); la de B sí
    on = [int((np.abs(ma.solid_mesh(u).points[:, 0] - 205) < 1e-3).sum()) for u in "AB"]
    assert on[0] == 0 and on[1] > 20, on
    # segunda falla que no desplaza nada ("affects" sin unidades del modelo): mismo modelo, mismas mallas y salto
    m2 = stepped([V, {"name": "W", "point": [200.0, 305.0, 0.0], "dip_direction": 0.0, "dip": 90.0, "affects": ["Z"]}])
    assert np.array_equal(m2.labels, m0.labels) and fault_throw(m2, 0) == t0, fault_throw(m2, 0)
    assert all(v is None for v in fault_throw(m2, 1).values())
    assert all(m2.solid_mesh(u).n_points == m0.solid_mesh(u).n_points for u in "ABCD")
    # (c) demo: salto real 0 en el techo de Volcanico (synth no desplaza la Cobertura) y 50 m en los otros dos.
    # Los sondajes que cruzan la falla cambian de unidad sobre el plano y ese cambio entra como contacto: con el
    # filtro de 3 m (fault_filter) la mediana queda a menos de una celda de la verdad; por defecto (sin filtro)
    # esos falsos contactos arrastran el yacente hacia el colgante y el salto sale menor.
    thd = fault_throw(m, 0)
    mf = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [synth.FAULT], dem=dem, cell=12.0,
                  fault_filter=3.0).build()
    thf = fault_throw(mf, 0)
    for (name, (med, iqr, n)), true in zip(thf.items(), (0.0, synth.THROW, synth.THROW)):
        assert n > 30 and abs(med - true) < mf.cell, (name, med, iqr, n)
    # interpolante esferoidal (kriging dual, covarianza esférica). (a) exacto en los datos con pepita 0
    rs = np.random.default_rng(7)
    X = np.round(rs.uniform(0, 100, (40, 3)), 3)  # fit_field redondea al mm
    y = np.sin(X[:, 0] / 15) + X[:, 1] / 50 - (X[:, 2] / 40) ** 2
    sp = Spheroidal(X, y, 60.0, 0.0, 1)
    assert np.abs(sp(X) - y).max() < 1e-6, np.abs(sp(X) - y).max()
    assert np.allclose(sp._cov(np.array([0.0, 30.0, 60.0, 90.0])), [y.var(), y.var() * 0.3125, 0.0, 0.0], rtol=1e-12, atol=0)
    # (b) alcance finito, deriva constante: a más de `a` de todos los datos vale la media de mínimos cuadrados
    # generalizados 1ᵀK⁻¹y / 1ᵀK⁻¹1 (la deriva), igual en dos puntos lejanos distintos
    Xb = np.array([[0.0, 0, 0], [10, 0, 0], [0, 25, 0], [40, 40, 5]])
    yb = np.array([1.0, 3.0, -2.0, 7.0])
    sb = Spheroidal(Xb, yb, 50.0, 0.0, 0)
    from scipy.spatial.distance import cdist
    Ki = np.linalg.inv(sb._cov(cdist(Xb, Xb)))
    gls = Ki.sum(axis=0) @ yb / Ki.sum()
    far = sb(np.array([[500.0, 0, 0], [-300, 800, 50]]))
    assert np.allclose(far, gls, atol=1e-9) and abs(far[0] - far[1]) < 1e-12 and abs(gls - yb.mean()) > 0.1, (far, gls)
    # dos datos a más de `a` entre sí: K diagonal -> la deriva es la media aritmética exacta
    assert abs(Spheroidal(Xb[[0, 3]], yb[[0, 3]], 50.0, 0.0, 0)([[900.0, 900, 900]])[0] - 4.0) < 1e-12
    # (c) deriva lineal: una función lineal se reproduce exacta en todas partes (también con pepita y anisotropía)
    lin = lambda P: 3.0 + 0.2 * P[:, 0] - 0.5 * P[:, 1] + 0.1 * P[:, 2]  # noqa: E731
    Q = rs.uniform(-500, 600, (50, 3))
    assert np.abs(Spheroidal(X, lin(X), 60.0, 1.0, 1)(Q) - lin(Q)).max() < 1e-6
    fa = fit_field(X, lin(X), 1, aniso_matrix(30, 10, (3, 2, 1)), "spheroidal", 60.0)
    assert np.abs(fa(Q) - lin(Q)).max() < 1e-6 and len(fa(np.empty((0, 3)))) == 0
    # (d) el modelo sintético completo con el esferoidal (alcance automático) reproduce la litología como el TPS
    ms = GeoModel(collars, surveys, intervals, synth.STRAT, [synth.INTRUSION], [synth.FAULT],
                  dem=dem, cell=12.0, veins=[synth.VEIN], interpolant="spheroidal").build()
    acc_s = float((np.array(ms.units)[ms.label_at(p_m)] == truth[ok]).mean())
    assert acc_s > 0.85, acc_s
    print(f"geomodel: esferoidal acierto {acc_s:.1%} (thin-plate {acc:.1%})")
    # check_affects (validación de «Afecta a»): strat A/B/C de joven a antigua, intrusivo I
    S, O = ["A", "B", "C"], ["I"]
    assert check_affects(["A", "Bx"], S, O) == (["Bx"], False)  # nombre mal escrito + una sola capa
    assert check_affects(["B"], S, O) == ([], False)  # una sola capa: ningún contacto con sus dos unidades
    assert check_affects(["A", "C"], S, O) == ([], False)  # no contiguas: tampoco
    assert check_affects(["B", "C"], S, O) == ([], True)  # dos contiguas: el contacto B|C
    assert check_affects(["I"], S, O) == ([], True)  # intrusivo solo
    assert check_affects([], S, O) == ([], True)  # vacía = todas
    print(f"geomodel: OK  acierto litologico {acc:.1%} en {ok.sum()} puntos; veta {vein_hit:.0%}; "
          + ", ".join(f"{u} {v / 1e6:.1f} Mm3" for u, v in vols.items())
          + f"\n  discordancia: {above.sum()} nodos sobre la base erosiva; unidades antiguas ahí: erosión 0, "
            f"depósito {out['deposit'][1].sum()}"
          + "\n  salto sintético 40 m: " + ", ".join(f"{k} {v[0]:+.1f}" for k, v in t0.items())
          + "\n  salto demo (real 0/50/50 m), mediana · RIQ · columnas: "
          + "; ".join(f"{k} {a[0]:.1f} · {a[1]:.1f} · {a[2]} (filtro 3 m: {b[0]:.1f} · {b[1]:.1f} · {b[2]})"
                      for (k, a), b in zip(thd.items(), thf.values())))
    return m


if __name__ == "__main__":
    demo()
