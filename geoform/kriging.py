"""Estimación de leyes: IDW + kriging ordinario 3D (vecindad móvil, sin pykrige).

# shortcut: kriging local O(M·k³) con k~16-24 vecinos; suficiente para un block
# model interactivo. Para millones de bloques, vectorizar por lotes o paralelizar.
Soporta anisotropía 3D completa: rotation_matrix + aniso_ratios (major, semi-major, minor)."""
import numpy as np


def idw(xyz, values, targets, power=2, n_neighbors=8):
    """IDW 3D. xyz:(N,3) muestras, values:(N,), targets:(M,3) -> (M,) estimados."""
    xyz = np.asarray(xyz, float)
    values = np.asarray(values, float)
    targets = np.asarray(targets, float)
    out = np.empty(len(targets))
    for i, p in enumerate(targets):
        d = np.linalg.norm(xyz - p, axis=1)
        idx = np.argpartition(d, min(n_neighbors, len(d) - 1))[:n_neighbors]
        dd = d[idx]
        dd = np.where(dd < 1e-12, 1e-12, dd)
        w = 1.0 / dd ** power
        out[i] = (w * values[idx]).sum() / w.sum()
    return out


def _transform_aniso(xyz, rotation_matrix=None, aniso_ratios=None):
    """Transforma coordenadas a espacio isótropo usando anisotropía 3D completa. Con razones iguales la
    rotación no cambia distancias: se omite para no alterar el desempate de vecinos equidistantes."""
    if rotation_matrix is not None and (aniso_ratios is None or np.ptp(aniso_ratios) > 0):
        xyz = xyz @ rotation_matrix.T
    if aniso_ratios is not None:
        xyz = xyz / np.asarray(aniso_ratios, float)
    return xyz


def _search(xyz_k, targets_k, raw_xyz, raw_targets, rotation_matrix, search_radii):
    """(árbol, targets, radio) de la vecindad. Sin radios: k vecinos más cercanos en el espacio del
    variograma, sin límite (como siempre). Con radios (mayor, semi-mayor, menor): elipsoide con la
    orientación del variograma, normalizado a la esfera de radio 1."""
    from scipy.spatial import cKDTree

    if search_radii is None:
        return cKDTree(xyz_k), targets_k, np.inf
    R = np.eye(3) if rotation_matrix is None else rotation_matrix
    r = np.asarray(search_radii, float)
    return cKDTree(np.asarray(raw_xyz, float) @ R.T / r), np.asarray(raw_targets, float) @ R.T / r, 1.0 + 1e-9


def _neighbors(tree, q, k, bound, xyz_k, p, search_radii):
    """Índices y distancias (espacio del variograma) de los vecinos de q dentro de la búsqueda."""
    dist, idx = tree.query(q, k=k, distance_upper_bound=bound)
    dist, idx = np.atleast_1d(dist), np.atleast_1d(idx)
    ok = np.isfinite(dist)
    idx = idx[ok]
    return idx, dist[ok] if search_radii is None else np.linalg.norm(xyz_k[idx] - p, axis=1)


def select_neighbors(rel, holes=None, max_total=24, max_per_octant=0, max_per_hole=0):
    """Búsqueda restringida (Deutsch & Journel, GSLIB: búsqueda por octantes y máximo de muestras por sondaje).
    rel: (m, 3) posición de cada candidato respecto del target en el sistema rotado de la búsqueda, ordenados del más
    cercano al más lejano; holes: sondaje de cada candidato. Recorre en ese orden y acepta un candidato si su octante
    lleva menos de max_per_octant aceptados y su sondaje menos de max_per_hole (0 = sin límite), hasta max_total.
    Octante = signo de cada coordenada (0 cuenta como positivo). -> posiciones aceptadas, en orden de cercanía."""
    rel = np.asarray(rel, float).reshape(-1, 3)
    octs = ((rel[:, 0] >= 0) + 2 * (rel[:, 1] >= 0) + 4 * (rel[:, 2] >= 0)).tolist()
    hl = holes.tolist() if max_per_hole else None
    n_oct, n_hole, keep = [0] * 8, {}, []
    for j, o in enumerate(octs):  # listas de Python: el bucle por candidato es lo caro de la ruta restringida
        if len(keep) >= max_total:
            break
        if max_per_octant and n_oct[o] >= max_per_octant:
            continue
        if max_per_hole and n_hole.get(hl[j], 0) >= max_per_hole:
            continue
        n_oct[o] += 1
        if max_per_hole:
            n_hole[hl[j]] = n_hole.get(hl[j], 0) + 1
        keep.append(j)
    return np.array(keep, int)


def _finder(xyz_k, targets_k, raw_xyz, raw_t, rotation_matrix, search_radii, k, max_per_octant=0, max_per_hole=0,
            hole_ids=None):
    """-> find(i) = (índices, distancias en el espacio del variograma) de los vecinos del target i. Sin restricciones:
    los k más cercanos dentro de la búsqueda (lo de siempre). Con max_per_octant / max_per_hole: todos los candidatos
    dentro del elipsoide (o todos los datos sin radios), filtrados por select_neighbors hasta k."""
    tree, ts, bound = _search(xyz_k, targets_k, raw_xyz, raw_t, rotation_matrix, search_radii)
    if not (max_per_octant or max_per_hole):
        return lambda i: _neighbors(tree, ts[i], k, bound, xyz_k, targets_k[i], search_radii)
    if max_per_hole and hole_ids is None:
        raise ValueError("max_per_hole requiere hole_ids (sondaje de cada muestra)")
    holes = None if hole_ids is None else np.asarray(hole_ids)
    R = np.eye(3) if rotation_matrix is None else np.asarray(rotation_matrix, float)
    rx, rt = np.asarray(raw_xyz, float) @ R.T, np.asarray(raw_t, float) @ R.T  # octantes en el sistema rotado

    def find(i):
        idx, dist = _neighbors(tree, ts[i], len(xyz_k), bound, xyz_k, targets_k[i], search_radii)
        j = select_neighbors(rx[idx] - rt[i], None if holes is None else holes[idx], k, max_per_octant, max_per_hole)
        return idx[j], dist[j]
    return find


def _cov_model(h, model_type, nugget, sill, range_):
    """Covarianza C(h) = sill - gamma(h), con gamma los modelos de estimation.py
    (spherical, exponential, gaussian, hole_effect); C(0) = sill, C -> 0 lejos.
    Fórmulas repetidas aquí: estimation importa kriging (import circular)."""
    h = np.asarray(h, float)
    r = h / range_
    if model_type == "exponential":
        f = 1 - np.exp(-3 * r)
    elif model_type == "gaussian":
        f = 1 - np.exp(-3 * r ** 2)
    else:  # spherical y la parte esférica del efecto hoyo
        rc = np.clip(r, 0, 1)
        f = 1.5 * rc - 0.5 * rc ** 3
    c = (sill - nugget) * (1 - f)
    if model_type == "hole_effect":
        c = c - 0.1 * sill * np.sin(2 * np.pi * r) * np.exp(-r)
    c[h == 0] = sill
    return c


def _nested_cov(h, model_type, sill, structures):
    """Covarianza anidada: suma de C_i de cada estructura (meseta parcial s_i, alcance r_i, mismo modelo y
    anisotropía) sin pepita; C(0) = sill (pepita + Σ s_i). Misma suma que estimation.Variogram.cov."""
    c = sum(_cov_model(h, model_type, 0.0, s, r) for s, r in structures)
    c[np.asarray(h) == 0] = sill
    return c


def _drift(P, p):
    """Deriva lineal del kriging universal: F (m, 4) = [1, x', y', z'] de los vecinos P y f (4,) del target p, con
    coordenadas centradas en la media de los vecinos y divididas por su mayor desvío (condicionamiento). None si los
    vecinos no la definen: menos de 5 (4 términos + 1 grado de libertad) o coplanares / colineales (p. ej. un solo
    sondaje recto, o dos); ese bloque se estima con kriging ordinario.
    shortcut: «casi coplanar» = menor valor singular de las coordenadas centradas < 5 % del mayor; con vecinos de 2-3
    sondajes la deriva queda mal definida en la normal y extrapola sin control (demo: leyes de -2,8 a 23 con 1e-6, de
    0,3 a 2,1 con 5 %). Afinar si hace falta deriva con datos en capas delgadas."""
    if len(P) < 5:
        return None
    c = P.mean(axis=0)
    s = np.abs(P - c).max()
    if s == 0:
        return None
    Q = (P - c) / s
    sv = np.linalg.svd(Q, compute_uv=False)
    if sv[-1] < 0.05 * sv[0]:
        return None
    return np.column_stack([np.ones(len(P)), Q]), np.concatenate([[1.0], (p - c) / s])


def _weights(C, c, simple=False, drift=None):
    """Pesos del kriging local: C covarianzas entre los m vecinos, c covarianzas vecino-target.
    Ordinario: pesos que suman 1 (multiplicador de Lagrange mu). Simple: C w = c sin restricción, mu = 0.
    drift = (F, f) de _drift: kriging universal (Chilès & Delfiner), Σ w F_l = f_l por cada función de deriva y
    mu = Σ mu_l f_l; si el sistema es singular cae al ordinario.
    -> (w, mu); varianza de kriging = C(0) - w·c - mu."""
    from scipy.linalg import LinAlgError, solve

    if simple:
        return solve(C, c), 0.0
    if drift is not None:
        F, f = drift
        m, q = len(c), len(f)
        K = np.zeros((m + q, m + q))
        K[:m, :m], K[:m, m:], K[m:, :m] = C, F, F.T
        try:
            w = solve(K, np.concatenate([c, f]))
            return w[:m], float(w[m:] @ f)
        except LinAlgError:
            pass
    m = len(c)
    K = np.empty((m + 1, m + 1))
    K[:m, :m] = C
    K[:m, m] = 1.0
    K[m, :m] = 1.0
    K[m, m] = 0.0
    b = np.empty(m + 1)
    b[:m] = c
    b[m] = 1.0
    w = solve(K, b)
    return w[:m], w[m]


def ordinary_kriging_3d(xyz, values, targets, range_=None, n_neighbors=16, nugget=None, sill=None, 
                        aniso=(1.0, 1.0, 1.0), model_type="spherical", 
                        rotation_matrix=None, aniso_ratios=None, min_samples=1, search_radii=None, mean=None,
                        structures=None, max_per_octant=0, max_per_hole=0, hole_ids=None,
                        drift=0):
    """Kriging ordinario 3D local (vecindad móvil) con variograma configurable.
    
    Para cada target resuelve el sistema OK con sus k vecinos más cercanos.
    range_ = alcance mayor del variograma; None -> 0.4 * extensión de los datos.
    nugget/sill: modelo ajustado (None -> 5% / varianza). 
    aniso = alcances relativos (x, y, z) respecto de range_ (compatibilidad legacy).
    model_type: "spherical", "exponential", "gaussian", "hole_effect"
    rotation_matrix: matriz 3x3 de rotación (anisotropía 3D completa)
    aniso_ratios: (major, semi-major, minor) ratios de anisotropía
    search_radii: radios (mayor, semi-mayor, menor) del elipsoide de búsqueda, orientado con rotation_matrix
    (None = sin límite); con menos de min_samples muestras dentro, el target queda NaN.
    mean: media conocida -> kriging simple (ver simple_kriging_3d); None = ordinario.
    structures: variograma anidado [(meseta parcial, alcance), ...] (Variogram.kriging_kwargs con 2+ estructuras):
    C = Σ estructuras + pepita en h = 0; range_ no se usa. None = una estructura (range_, nugget, sill).
    max_per_octant / max_per_hole (0 = sin límite): búsqueda restringida (select_neighbors) con hole_ids = sondaje de
    cada muestra; el mínimo min_samples se cuenta después de las restricciones.
    drift=1: kriging universal con deriva lineal en x, y, z (_drift); un bloque cuyos vecinos no definen la deriva
    (menos de 5, coplanares o colineales) o con sistema singular se estima con kriging ordinario. Limitación conocida:
    usa el variograma de la ley tal cual; en rigor debería ser el de los residuos de la deriva."""
    from scipy.spatial.distance import cdist

    # Transformar a espacio anisotrópico
    a, raw_xyz, raw_t = np.asarray(aniso, float), xyz, targets
    xyz = _transform_aniso(np.asarray(xyz, float), rotation_matrix, aniso_ratios) / a
    values = np.asarray(values, float)
    targets = _transform_aniso(np.asarray(targets, float), rotation_matrix, aniso_ratios) / a
    n = len(xyz)
    simple = mean is not None  # el simple no necesita 4 datos ni varianza: la media y la meseta son conocidas
    if n < 4 and not simple:
        return idw(xyz, values, targets)
    S = float(np.var(values)) if sill is None else float(sill)
    if simple and S < 1e-12:  # meseta nula: covarianzas 0, pesos 0, estimado = media conocida
        return np.full(len(targets), float(mean))
    if not simple and np.var(values) < 1e-12:  # campo constante: kriging degenera, devolver la media
        return np.full(len(targets), values.mean())
    r = range_ if range_ is not None else 0.4 * float(np.ptp(xyz, axis=0).max())
    if r <= 0:
        return idw(xyz, values, targets)
    nug = 0.05 * S if nugget is None else float(nugget)

    def cov(h):
        return _cov_model(h, model_type, nug, S, r) if structures is None else _nested_cov(h, model_type, S, structures)

    out = np.empty(len(targets))
    k = min(n_neighbors, n)
    find = _finder(xyz, targets, raw_xyz, raw_t, rotation_matrix, search_radii, k, max_per_octant, max_per_hole,
                   hole_ids)
    for i, p in enumerate(targets):
        idx, dist = find(i)
        m = len(idx)
        if m < max(min_samples, 1):
            out[i] = np.nan
            continue
        w, _ = _weights(cov(cdist(xyz[idx], xyz[idx])), cov(dist), simple,
                        _drift(xyz[idx], p) if drift and not simple else None)
        out[i] = float(w @ values[idx]) if not simple else mean + float(w @ (values[idx] - mean))
    return out


def simple_kriging_3d(xyz, values, targets, mean=None, **kw):
    """Kriging simple 3D local (media estacionaria conocida): z* = m + Σ w (z - m), sin restricción en los pesos.
    mean None = media de los datos. Mismos parámetros, búsqueda, anisotropía y mínimos que ordinary_kriging_3d;
    lejos de los datos (covarianza 0) tiende a la media, el ordinario a la media de los vecinos."""
    return ordinary_kriging_3d(xyz, values, targets, mean=float(np.mean(values) if mean is None else mean), **kw)


def universal_kriging_3d(xyz, values, targets, **kw):
    """Kriging universal 3D local con deriva lineal en x, y, z (ver drift en ordinary_kriging_3d); misma búsqueda,
    anisotropía, variograma anidado y restricciones. La varianza: ordinary_kriging_3d_variance(..., drift=1)."""
    return ordinary_kriging_3d(xyz, values, targets, drift=1, **kw)


def ordinary_kriging_3d_variance(xyz, values, targets, range_=None, n_neighbors=16, nugget=None, sill=None, 
                                 aniso=(1.0, 1.0, 1.0), model_type="spherical",
                                 rotation_matrix=None, aniso_ratios=None, min_samples=1, search_radii=None,
                                 structures=None, max_per_octant=0, max_per_hole=0, hole_ids=None,
                                 drift=0):
    """Kriging ordinario 3D con varianza de estimación (varianza de kriging).
    
    Returns: (estimates, variances) - ambos arrays de forma (M,).
    La varianza de kriging = varianza del error de estimación = C(0) - w^T * C - lagrange.
    Para kriging ordinario: sigma2_K = S - w^T * c - mu, donde mu es el multiplicador de Lagrange.
    Soporta anisotropía 3D completa, modelos de variograma configurables y anidados (structures)."""
    from scipy.spatial.distance import cdist

    # Transformar a espacio anisotrópico
    a, raw_xyz, raw_t = np.asarray(aniso, float), xyz, targets
    xyz = _transform_aniso(np.asarray(xyz, float), rotation_matrix, aniso_ratios) / a
    values = np.asarray(values, float)
    targets = _transform_aniso(np.asarray(targets, float), rotation_matrix, aniso_ratios) / a
    n = len(xyz)
    if n < 4:
        est = idw(xyz, values, targets)
        return est, np.full(len(targets), np.var(values))
    S = float(np.var(values)) if sill is None else float(sill)
    if S < 1e-12:  # la varianza de kriging depende de la meseta, no de los valores
        return np.full(len(targets), values.mean()), np.zeros(len(targets))
    r = range_ if range_ is not None else 0.4 * float(np.ptp(xyz, axis=0).max())
    if r <= 0:
        est = idw(xyz, values, targets)
        return est, np.full(len(targets), S)
    nug = 0.05 * S if nugget is None else float(nugget)

    def cov(h):
        return _cov_model(h, model_type, nug, S, r) if structures is None else _nested_cov(h, model_type, S, structures)

    out = np.empty(len(targets))
    var_out = np.empty(len(targets))
    k = min(n_neighbors, n)
    find = _finder(xyz, targets, raw_xyz, raw_t, rotation_matrix, search_radii, k, max_per_octant, max_per_hole,
                   hole_ids)
    for i, p in enumerate(targets):
        idx, dist = find(i)
        m = len(idx)
        if m < max(min_samples, 1):  # sin muestras suficientes en el elipsoide: sin estimar
            out[i] = var_out[i] = np.nan
            continue
        c = cov(dist)
        w, mu = _weights(cov(cdist(xyz[idx], xyz[idx])), c, drift=_drift(xyz[idx], p) if drift else None)
        out[i] = float(w @ values[idx])
        # varianza de kriging sigma2_K = C(0) - w·c - mu (mu: multiplicador de Lagrange); >= 0 por redondeo
        var_out[i] = max(S - float(w @ c) - mu, 0.0)
    return out, var_out


def demo():
    rng = np.random.default_rng(1)

    # IDW campo constante -> devuelve la constante
    xyz = rng.uniform(0, 100, (200, 3))
    t = rng.uniform(0, 100, (10, 3))
    out = idw(xyz, np.full(200, 5.0), t)
    assert np.allclose(out, 5.0, atol=1e-9), out

    # IDW lineal: valor = 2x + 3y, estimado en una muestra debe ser exacto
    gx, gy = np.meshgrid(np.linspace(0, 10, 8), np.linspace(0, 10, 8), indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    vals = 2 * pts[:, 0] + 3 * pts[:, 1]
    est = idw(pts, vals, np.array([[5.0, 5.0, 0.0]]), n_neighbors=4)
    assert abs(est[0] - 25.0) < 0.5, est

    # kriging 3D: interpolador exacto en las muestras (campo no constante)
    pts3 = rng.uniform(0, 50, (60, 3))
    vals3 = 2 * pts3[:, 0] + 3 * pts3[:, 1] + pts3[:, 2]
    est3 = ordinary_kriging_3d(pts3, vals3, pts3[:5].copy(), n_neighbors=12)
    assert np.allclose(est3, vals3[:5], atol=0.5), (est3, vals3[:5])
    assert np.isfinite(est3).all()

    # covarianza = meseta - variograma de estimation.py, en h = 0, a/2, a, 1.5a; ~0 lejos
    from geoform import estimation
    nug, sill, a = 0.1, 1.0, 200.0
    hs = np.array([0.0, 50.0, a / 2, 150.0, a, 1.5 * a])
    for name in ("spherical", "exponential", "gaussian", "hole_effect"):
        gamma = getattr(estimation, name)(hs, nug, sill, a)
        assert np.allclose(_cov_model(hs, name, nug, sill, a), sill - gamma, atol=1e-12), name
        assert abs(_cov_model(np.array([20 * a]), name, nug, sill, a)[0]) < 1e-6, name
    # varianza de kriging con valores constantes y meseta dada: > 0 lejos de las muestras
    _, v = ordinary_kriging_3d_variance(pts3, np.zeros(len(pts3)), np.array([[500.0, 500, 500]]), sill=1.0)
    assert v[0] > 0.5, v

    # kriging simple contra la fórmula a mano: esférico sin nugget, meseta S, alcance a, media conocida m
    S, a, m = 2.0, 100.0, 0.5
    C = lambda h: S * (1 - 1.5 * h / a + 0.5 * (h / a) ** 3) if h < a else 0.0  # noqa: E731
    kw = dict(sill=S, nugget=0.0, range_=a)
    # 1 dato z = 3: a 50 m w = C(50)/S = 0,3125 -> m + w (z - m); a 500 m (más allá del alcance) la media exacta
    sk = simple_kriging_3d([[0.0, 0, 0]], [3.0], np.array([[50.0, 0, 0], [500.0, 0, 0]]), mean=m, **kw)
    assert np.allclose(sk, [m + C(50) / S * (3 - m), m], atol=1e-12), sk
    # 2 datos (x = 0 y 30, z = 3 y 1) vecinos de x = -20; los otros 2 quedan fuera de la vecindad (n_neighbors=2)
    p4, z4 = np.array([[0.0, 0, 0], [30.0, 0, 0], [5000.0, 0, 0], [5000.0, 5000, 0]]), np.array([3.0, 1.0, 0.0, 2.0])
    c1, c2, c12 = C(20), C(50), C(30)
    w1, w2 = (S * c1 - c12 * c2) / (S ** 2 - c12 ** 2), (S * c2 - c12 * c1) / (S ** 2 - c12 ** 2)  # [S c12; c12 S] w = c
    o1 = (1 + (c1 - c2) / (S - c12)) / 2  # ordinario: pesos que suman 1
    t2 = np.array([[-20.0, 0, 0], [-500.0, 0, 0]])
    sk = simple_kriging_3d(p4, z4, t2, mean=m, n_neighbors=2, **kw)
    ok = ordinary_kriging_3d(p4, z4, t2, n_neighbors=2, **kw)
    assert np.allclose(sk, [m + w1 * (3 - m) + w2 * (1 - m), m], atol=1e-12), sk
    assert np.allclose(ok, [3 * o1 + (1 - o1), 2.0], atol=1e-12), ok  # lejos: el ordinario da la media local (3+1)/2
    assert np.isclose(simple_kriging_3d(p4, z4, t2[1:], n_neighbors=2, **kw)[0], z4.mean())  # mean None = media de los datos
    assert np.isclose(ordinary_kriging_3d(p4, z4, t2[1:], n_neighbors=1, **kw)[0], 3.0)  # 1 vecino: el ordinario copia el dato
    # muchos datos cercanos (dentro del alcance): la media casi no pesa y simple ≈ ordinario
    dense = rng.uniform(0, 60, (500, 3))
    dv = np.sin(dense[:, 0] / 12) + dense[:, 1] / 40 + 0.5 * np.cos(dense[:, 2] / 9)
    tg = rng.uniform(10, 50, (60, 3))
    kw = dict(range_=150.0, nugget=0.0, sill=float(np.var(dv)), n_neighbors=24)
    sk, ok = simple_kriging_3d(dense, dv, tg, **kw), ordinary_kriging_3d(dense, dv, tg, **kw)
    assert np.abs(sk - ok).max() < 0.03 * dv.std(), np.abs(sk - ok).max() / dv.std()  # 0,016 en este caso
    # exacto en los datos con nugget 0 (C(0) = meseta en la diagonal y en el vector del target)
    assert np.allclose(simple_kriging_3d(pts3, vals3, pts3[:5], n_neighbors=12, nugget=0.0), vals3[:5], atol=1e-6)

    # variograma anidado: pepita 0,1 + esférico (0,5; 20 m) + esférico (1,0; 120 m), 5 datos en línea; solve a mano
    nug, st = 0.1, [(0.5, 20.0), (1.0, 120.0)]
    S = nug + 0.5 + 1.0
    sph = lambda h, a: np.where(h < a, 1 - 1.5 * h / a + 0.5 * (h / a) ** 3, 0.0)  # noqa: E731
    Cn = lambda h: np.where(h == 0, S, 0.5 * sph(h, 20.0) + 1.0 * sph(h, 120.0))  # noqa: E731
    px = np.array([0.0, 15.0, 40.0, 90.0, 100.0])
    p5, z5 = np.column_stack([px, np.zeros(5), np.zeros(5)]), np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    tx = np.array([[25.0, 0, 0], [60.0, 0, 0], [-30.0, 0, 0]])
    K = np.ones((6, 6))
    K[:5, :5], K[5, 5] = Cn(np.abs(px[:, None] - px[None])), 0.0
    ref_e, ref_v, ref_s = [], [], []
    for t in tx[:, 0]:
        c = Cn(np.abs(px - t))
        w = np.linalg.solve(K, np.append(c, 1.0))
        ref_e.append(w[:5] @ z5)
        ref_v.append(S - w[:5] @ c - w[5])
        ws = np.linalg.solve(K[:5, :5], c)  # simple: sin restricción, media 2
        ref_s.append(2.0 + ws @ (z5 - 2.0))
    kw = dict(nugget=nug, sill=S, range_=20.0, structures=st)
    ok_n = ordinary_kriging_3d(p5, z5, tx, **kw)
    e_n, v_n = ordinary_kriging_3d_variance(p5, z5, tx, **kw)
    assert np.allclose(ok_n, ref_e, atol=1e-12) and np.allclose(e_n, ref_e, atol=1e-12), (ok_n, ref_e)
    assert np.allclose(v_n, ref_v, atol=1e-12), (v_n, ref_v)
    assert np.allclose(simple_kriging_3d(p5, z5, tx, mean=2.0, **kw), ref_s, atol=1e-12)
    # solo la 1.ª estructura (lo de antes: alcance 20 m con toda la meseta) da otro resultado
    first = ordinary_kriging_3d(p5, z5, tx, nugget=nug, sill=S, range_=20.0)
    assert np.abs(first - ok_n).max() > 0.1, (first, ok_n)
    # una sola estructura en la lista = covarianza de una estructura (misma fórmula)
    assert np.allclose(ordinary_kriging_3d(p5, z5, tx, nugget=nug, sill=S, range_=1.0, structures=[(S - nug, 120.0)]),
                       ordinary_kriging_3d(p5, z5, tx, nugget=nug, sill=S, range_=120.0), atol=1e-12)

    # búsqueda por octantes y máximo por sondaje (2026-12-07): vecindario exacto y estimado = solve de numpy
    S, a = 1.0, 100.0
    Cs = lambda h: np.where(h < a, S * (1 - 1.5 * h / a + 0.5 * (h / a) ** 3), 0.0)  # noqa: E731

    def ok_solve(P, z, t):  # kriging ordinario a mano (esférico sin pepita) con todos los datos P
        K = np.ones((len(P) + 1, len(P) + 1))
        K[:-1, :-1], K[-1, -1] = Cs(np.linalg.norm(P[:, None] - P[None], axis=-1)), 0.0
        w = np.linalg.solve(K, np.append(Cs(np.linalg.norm(P - t, axis=1)), 1.0))
        return w[:-1] @ z
    kw = dict(sill=S, nugget=0.0, range_=a, n_neighbors=24)
    t0 = np.zeros((1, 3))
    # (b) 20 datos amontonados en el octante +++ y 1 en cada uno de los otros 7 (más lejos)
    sg = np.array([[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])[1:]
    po = np.vstack([rng.uniform(1, 5, (20, 3)), sg * [10.0, 12.0, 14.0]])
    zo = rng.normal(1, 0.5, len(po))
    order = np.argsort(np.linalg.norm(po, axis=1))
    exp_o = sorted([int(np.argmin(np.linalg.norm(po[:20], axis=1)))] + list(range(20, 27)))
    assert sorted(order[select_neighbors(po[order], max_total=24, max_per_octant=1)]) == exp_o
    assert sorted(order[select_neighbors(po[order], max_total=24)]) == list(range(24))  # sin límite: los 24 más cercanos
    assert np.isclose(ordinary_kriging_3d(po, zo, t0, max_per_octant=1, **kw)[0], ok_solve(po[exp_o], zo[exp_o], t0[0]),
                      atol=1e-10)
    # octantes en el sistema rotado de la búsqueda: los mismos datos girados con R dan el mismo vecindario
    th = np.radians(30)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    assert np.isclose(ordinary_kriging_3d(po @ Rz, zo, t0, max_per_octant=1, rotation_matrix=Rz, **kw)[0],
                      ok_solve(po[exp_o], zo[exp_o], t0[0]), atol=1e-10)
    # (c) sondaje A: 10 muestras muy cerca; B: 3 más lejos. Por sondaje 2 -> las 2 más cercanas de cada uno
    ph = np.vstack([np.column_stack([np.full(10, 2.0), np.zeros(10), np.arange(1.0, 11)]),
                    np.column_stack([np.full(3, -20.0), np.zeros(3), np.arange(1.0, 4)])])
    hz, hh = rng.normal(1, 0.5, 13), np.array(["A"] * 10 + ["B"] * 3)
    order = np.argsort(np.linalg.norm(ph, axis=1))
    assert sorted(order[select_neighbors(ph[order], hh[order], 24, max_per_hole=2)]) == [0, 1, 10, 11]
    assert np.isclose(ordinary_kriging_3d(ph, hz, t0, max_per_hole=2, hole_ids=hh, **kw)[0],
                      ok_solve(ph[[0, 1, 10, 11]], hz[[0, 1, 10, 11]], t0[0]), atol=1e-10)
    e2, v2 = ordinary_kriging_3d_variance(ph, hz, t0, max_per_hole=2, hole_ids=hh, **kw)
    assert np.isclose(e2[0], ok_solve(ph[[0, 1, 10, 11]], hz[[0, 1, 10, 11]], t0[0]), atol=1e-10) and v2[0] > 0
    # (d) octante 1 + por sondaje 2 + mínimo 3: A y B caen en un octante cada uno -> 2 muestras < 3 -> NaN
    both = ordinary_kriging_3d(ph, hz, t0, max_per_octant=1, max_per_hole=2, hole_ids=hh, min_samples=3, **kw)
    assert np.isnan(both[0]) and np.isfinite(ordinary_kriging_3d(ph, hz, t0, max_per_hole=2, hole_ids=hh,
                                                                    min_samples=3, **kw)[0])
    assert np.isnan(ordinary_kriging_3d_variance(ph, hz, t0, max_per_octant=1, min_samples=3, **kw)[1][0])
    # límites holgados (≥ máximo) = la búsqueda de siempre; sin hole_ids el límite por sondaje es un error
    assert np.allclose(ordinary_kriging_3d(dense, dv, tg, max_per_octant=24, **kw), ordinary_kriging_3d(dense, dv, tg, **kw),
                       atol=1e-12)
    try:
        ordinary_kriging_3d(ph, hz, t0, max_per_hole=2, **kw)
        raise AssertionError("max_per_hole sin hole_ids")
    except ValueError:
        pass

    # kriging universal (deriva lineal). (a) datos exactamente lineales: reproduce el valor fuera del casco de los datos
    lin = lambda P: 1.5 + 2 * P[:, 0] - 3 * P[:, 1] + 0.5 * P[:, 2]  # noqa: E731
    out_t = np.array([[80.0, 80, 80], [-30.0, 20, 10], [25.0, 25, 120], [150.0, -40, 60]])
    kw = dict(range_=30.0, nugget=0.0, sill=1.0, n_neighbors=24)
    uk, okl = universal_kriging_3d(pts3, lin(pts3), out_t, **kw), ordinary_kriging_3d(pts3, lin(pts3), out_t, **kw)
    assert np.abs(uk - lin(out_t)).max() < 1e-6 and np.abs(okl - lin(out_t)).min() > 1.0, (uk - lin(out_t), okl)
    # (b) 7 datos: estimado y varianza = solve directo del sistema universal [[C, F], [Fᵀ, 0]] con F = [1, x, y, z]
    p7 = rng.uniform(0, 40, (7, 3))
    z7 = rng.normal(2, 1, 7)
    t7 = np.array([[20.0, 20, 20], [55.0, 10, 30]])
    C7 = Cs(np.linalg.norm(p7[:, None] - p7[None], axis=-1))
    K = np.zeros((11, 11))
    K[:7, :7], K[:7, 7:] = C7, np.column_stack([np.ones(7), p7])
    K[7:, :7] = K[:7, 7:].T
    ref_e, ref_v = [], []
    for t in t7:
        c, f = Cs(np.linalg.norm(p7 - t, axis=1)), np.append(1.0, t)
        sol = np.linalg.solve(K, np.append(c, f))
        ref_e.append(sol[:7] @ z7)
        ref_v.append(S - sol[:7] @ c - sol[7:] @ f)
    kw = dict(sill=S, nugget=0.0, range_=a, n_neighbors=24)
    ue, uv = ordinary_kriging_3d_variance(p7, z7, t7, drift=1, **kw)
    assert np.allclose(universal_kriging_3d(p7, z7, t7, **kw), ref_e, atol=1e-10) and np.allclose(ue, ref_e, atol=1e-10)
    assert np.allclose(uv, ref_v, atol=1e-10) and not np.allclose(ue, ordinary_kriging_3d(p7, z7, t7, **kw)), (uv, ref_v)
    # (c) un solo sondaje vertical (colineal) o menos de 5 vecinos: no define la deriva -> igual al ordinario
    pv1 = np.column_stack([np.full(10, 10.0), np.full(10, 10.0), np.arange(0.0, 100, 10)])
    zv1, tv1 = rng.normal(1, 0.3, 10), np.array([[30.0, 10, 45], [10.0, 60, 5]])
    assert np.array_equal(universal_kriging_3d(pv1, zv1, tv1, **kw), ordinary_kriging_3d(pv1, zv1, tv1, **kw))
    assert np.array_equal(ordinary_kriging_3d_variance(pv1, zv1, tv1, drift=1, **kw)[1],
                          ordinary_kriging_3d_variance(pv1, zv1, tv1, **kw)[1])
    assert np.array_equal(universal_kriging_3d(p7, z7, t7, **{**kw, "n_neighbors": 4}),
                          ordinary_kriging_3d(p7, z7, t7, **{**kw, "n_neighbors": 4}))

    print("kriging: OK (IDW constante + lineal + kriging ordinario 3D local + covarianzas + kriging simple + octantes/sondaje + "
          f"universal: extrapolación lineal error {np.abs(uk - lin(out_t)).max():.1e}, ordinario {np.abs(okl - lin(out_t)).max():.1f})")


if __name__ == "__main__":
    demo()