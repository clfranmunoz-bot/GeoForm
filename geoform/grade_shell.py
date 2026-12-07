"""Envolventes de ley por RBF de indicador (sin Qt).

Indicador 1 si ley ≥ corte, 0 si no; se interpola con una función de base radial lineal (φ(r) = r, término
constante) y la envolvente es la isosuperficie 0,5 del campo (interpolación de indicadores con RBF, como en
el modelamiento implícito de Cowan et al. 2003). Se evalúa en los centros de una grilla de bloques.
"""

import numpy as np

GLOBAL_MAX = 2000  # hasta aquí RBF global; con más compósitos, local con `neighbors` (~6 s con 5.900 en el demo)


def indicator_shell(xyz, vals, cutoff, grid, mask=None, iso=0.5, A=None):
    """Envolvente de `cutoff` en la grilla de bloques `grid` (pv.ImageData, coords. del motor).
    mask = celdas que cuentan (None = todas); A = matriz de anisotropía (geomodel.aniso_matrix), None = isótropo.
    -> (campo por celda, NaN fuera de la máscara; volumen m³ de las celdas con campo ≥ iso; malla cerrada iso)."""
    import pyvista as pv
    from scipy.interpolate import RBFInterpolator

    T = np.eye(3) if A is None else np.asarray(A, float)
    pts, idx = np.unique(np.round(np.asarray(xyz, float), 3), axis=0, return_index=True)  # sin puntos repetidos
    ind = (np.asarray(vals, float)[idx] >= cutoff).astype(float)
    f = RBFInterpolator(pts @ T.T, ind, kernel="linear", neighbors=None if len(pts) <= GLOBAL_MAX else 64)
    c = np.asarray(grid.cell_centers().points)
    m = np.ones(len(c), bool) if mask is None else np.asarray(mask, bool)
    field = np.full(len(c), np.nan)
    if m.any():
        field[m] = f(c[m] @ T.T)
    vol = float((field[m] >= iso).sum() * np.prod(grid.spacing))
    # centros como puntos de una grilla con un borde extra bajo el umbral: la isosuperficie se cierra en el borde
    n = np.array(grid.dimensions) - 1
    a = np.pad(np.where(m, field, iso - 1.0).reshape(n[::-1]), 1, constant_values=iso - 1.0)
    g = pv.ImageData(dimensions=n + 2, spacing=grid.spacing, origin=np.array(grid.origin) - np.array(grid.spacing) / 2)
    g.point_data["f"] = a.ravel()
    return field, vol, g.contour([iso], scalars="f")


def shell_stats(field, cell_volume, density, grade, unit, iso=0.5):
    """Tonelaje y ley dentro de la envolvente (bloques con campo ≥ iso; NaN = fuera). density y grade por bloque
    (grade NaN = sin ley estimada). Ley media ponderada por toneladas (con una sola densidad = media simple, como
    grade_tonnage) y metal = t con ley × ley × metal_factor(unit). -> {volumen, t, t_ley, ley, metal, frac_ley}
    (frac_ley = fracción del volumen de la envolvente con ley estimada)."""
    from .estimation import metal_factor

    inside = np.nan_to_num(np.asarray(field, float), nan=iso - 1.0) >= iso
    t = cell_volume * np.asarray(density, float)[inside]
    ok = np.isfinite(np.asarray(grade, float)[inside])
    g = np.asarray(grade, float)[inside][ok]
    t_ley = float(t[ok].sum())
    ley = float((t[ok] * g).sum() / t_ley) if t_ley > 0 else 0.0
    return {"volumen": float(inside.sum() * cell_volume), "t": float(t.sum()), "t_ley": t_ley, "ley": ley,
            "metal": t_ley * ley * metal_factor(unit), "frac_ley": float(ok.mean()) if inside.any() else 0.0}


def demo():
    import pyvista as pv
    # (a) esfera de radio R: ley 2 dentro y 0,1 fuera en sondajes verticales cada 10 m -> volumen ±15 % y centro
    R, c0 = 40.0, np.array([103.0, 97.0, 105.0])
    X, Y, Z = np.meshgrid(np.arange(0, 201, 10.0), np.arange(0, 201, 10.0), np.arange(5, 200, 10.0), indexing="ij")
    xyz = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    xyz = xyz[np.hypot(xyz[:, 0] - 100, xyz[:, 1] - 100) < 90]  # sondajes cerca de la esfera (> GLOBAL_MAX: RBF local)
    vals = np.where(np.linalg.norm(xyz - c0, axis=1) <= R, 2.0, 0.1)
    grid = pv.ImageData(dimensions=(41, 41, 41), spacing=(5.0, 5.0, 5.0), origin=(0, 0, 0))
    field, vol, mesh = indicator_shell(xyz, vals, 1.0, grid)
    v0 = 4 / 3 * np.pi * R ** 3
    assert abs(vol / v0 - 1) < 0.15, (vol, v0)
    cc = np.asarray(grid.cell_centers().points)[field >= 0.5].mean(axis=0)
    assert np.linalg.norm(cc - c0) < 5.0 and mesh.n_points and mesh.n_open_edges == 0, (cc, mesh.n_open_edges)
    assert abs(mesh.volume / v0 - 1) < 0.15, mesh.volume
    # anisotropía isótropa girada = mismo campo (salvo empates de vecinos en la grilla regular de datos);
    # máscara: fuera NaN y el volumen solo cuenta dentro
    from .geomodel import aniso_matrix

    f2 = indicator_shell(xyz, vals, 1.0, grid, A=aniso_matrix(35.0, 20.0, (1, 1, 1)))[0]
    assert np.mean(np.abs(f2 - field)) < 0.01 and ((f2 >= 0.5) != (field >= 0.5)).mean() < 0.005
    half = np.asarray(grid.cell_centers().points)[:, 0] < c0[0]
    f3, v3, m3 = indicator_shell(xyz, vals, 1.0, grid, mask=half)
    assert np.isnan(f3[~half]).all() and abs(v3 / vol - 0.5) < 0.1 and m3.n_open_edges == 0, v3 / vol
    # corte sobre todas las leyes: indicador 0 en todo, sin envolvente
    assert indicator_shell(xyz, vals, 5.0, grid)[1] == 0.0
    # tonelaje y ley: una sola unidad de densidad 2,7 -> t = volumen × 2,7; ley solo en la mitad oeste (ley 2 y 1
    # alternadas -> media = la de esos bloques, entre 1 y 2); metal = t con ley × ley / 100 (unidad %)
    cv = float(np.prod(grid.spacing))
    gr = np.where(half, np.where(np.arange(len(field)) % 2, 2.0, 1.0), np.nan)
    s = shell_stats(field, cv, np.full(len(field), 2.7), gr, "%")
    ins = field >= 0.5
    assert s["volumen"] == vol and np.isclose(s["t"], vol * 2.7, rtol=1e-12), s
    assert np.isclose(s["t_ley"], (ins & half).sum() * cv * 2.7) and np.isclose(s["frac_ley"], (ins & half).sum() / ins.sum())
    assert np.isclose(s["ley"], np.nanmean(gr[ins]), rtol=1e-12) and 1 < s["ley"] < 2, s
    assert np.isclose(s["metal"], s["t_ley"] * s["ley"] / 100, rtol=1e-12), s
    # a mano: 2 bloques de 10 m³, densidades 2 y 3, leyes 1 y 2 -> 50 t, ley (20·1 + 30·2)/50 = 1,6 %, metal 0,8 t;
    # el tercero está fuera (campo 0,4) y el cuarto dentro sin ley (NaN)
    s = shell_stats([0.9, 0.6, 0.4, 0.7], 10.0, [2.0, 3.0, 5.0, 4.0], [1.0, 2.0, 9.0, np.nan], "%")
    assert (s["volumen"], s["t"], s["t_ley"]) == (30.0, 90.0, 50.0) and np.isclose(s["ley"], 1.6), s
    assert np.isclose(s["metal"], 0.8) and np.isclose(s["frac_ley"], 2 / 3), s
    assert shell_stats([0.1, np.nan], 10.0, [2.0, 2.0], [1.0, 1.0], "g/t")["t"] == 0.0  # envolvente vacía
    print(f"grade_shell: OK  esfera R {R:g}: volumen {vol:,.0f} m³ / {v0:,.0f} ({vol / v0 - 1:+.1%}), "
          f"centro a {np.linalg.norm(cc - c0):.2f} m")


if __name__ == "__main__":
    demo()
