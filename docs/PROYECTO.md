---
tipo: proyecto
categoria: Modelamiento y estudio
estado: activo
tecnologia: Python, PySide6, PyVista, SciPy
carpeta: "/Users/claudiofranciscomunozrubilar/Desktop/Proyectos/GeoForm"
repositorio: "https://github.com/clfranmunoz-bot/GeoForm"
---
# GeoForm
#python #geologia #3d #leapfrog

**Temas:** [[Python]] · [[Geología]] · [[Sondajes]]

Modelador geológico 3D de escritorio, pensado como alternativa a **Leapfrog Geo**: modelo implícito desde sondajes, fallas, intrusivos y vetas, estimación de recursos (kriging, simulación), pit óptimo y exportación. Es distinto de [[GEO-MODELER]] (otro proyecto, carpeta `Modelador`).

**Código:** [Abrir carpeta](file:///Users/claudiofranciscomunozrubilar/Desktop/Proyectos/GeoForm) · **GitHub:** clfranmunoz-bot/GeoForm (rama `main`)
**App:** acceso directo «GeoForm» en el escritorio → `GeoForm/dist/GeoForm.app`

## Cómo trabajar con el proyecto
- Entorno: `.venv/` (Python 3.11, creado el 2026-10-26, ignorado por git). Si falta: `python3.11 -m venv .venv && .venv/bin/pip install -e . pytest pyinstaller`.
- Abrir la app desde código: `.venv/bin/python -m geoform` (abre el demo, un pórfido Cu sintético).
- Reporte en consola: `.venv/bin/python -m geoform --report`.
- Pruebas: cada módulo tiene un `demo()` con asserts → `.venv/bin/python -m geoform.<módulo>` (geomodel, estimation, project, export, kriging, pit, grade, implicit, model, section2d). No hay tests pytest; `tests/test_scenarios.py` es un script (`python -m tests.test_scenarios`).
- GUI sin ventana (test): `--smoke-gui`. Captura 3D: `--screenshot out.png --section`.
- **Reconstruir la app** (el acceso directo NO se actualiza solo): `.venv/bin/pyinstaller --noconfirm --clean geoform.spec` → reemplaza `dist/GeoForm.app`; el alias del escritorio sigue apuntando ahí.
- Datos demo con verdad conocida: `geoform/synth.py` genera `geoform/data/`.

## Arquitectura (archivos clave)
| Archivo | Qué hace |
|---|---|
| `project.py` | `Project`: config `.geoform` (JSON) con `DEFAULTS`, pipeline `load → build → estimate → simulate`, reportes |
| `geomodel.py` | `GeoModel`: estratigrafía 2.5D (TPS), fallas planas por bloques, intrusivos RBF 3D, vetas (techo/piso sobre plano medio), sólidos por marching cubes; `aniso_matrix`, `fit_field` |
| `estimation.py` | compósitos por dominio, variograma (anidado, anisotropía 3D), kriging de bloques (kriging / idw / nearest), clasificación, `sgs` (simulación), `regularize` (SMU), envolventes de ley, swath, validación cruzada |
| `kriging.py` | kriging ordinario 3D local, con varianza, e IDW |
| `pit.py` | pit óptimo exacto (clausura máxima por flujo máximo, equivalente a Lerchs-Grossmann) |
| `scene.py` | capas 3D, slicer, `section_plane` (plano vertical por punto + azimut), `section_faces` (caras de corte) |
| `section2d.py` | pestaña Perfil 2D en cualquier azimut (trazado de contactos, volúmenes entre superficies) |
| `gui.py` | ventana principal, diálogo Parámetros, pestañas Variograma / Estadística / Recursos |
| `export.py` | DXF, OBJ, STL, PLY, TSurf, VTK; bloques CSV / Parquet (opcional) / VTK; reporte TXT |
| `geoform.spec`, `entry_point.py`, `vtk_constants_hook.py` | empaquetado PyInstaller para macOS |

Convenciones: coordenadas del motor con **z = profundidad = −elevación**; en los CSV la `z` del collar es elevación y el `dip` es negativo hacia abajo.

## Parámetros nuevos del proyecto (diálogo Parámetros)
- `method`: `kriging` | `idw` | `nearest` (vecino más cercano).
- `drift`: `linear` | `quadratic` (tendencia de los RBF del modelo geológico).
- `anisotropy`: `{bearing, plunge, ratios[3]}`; en intrusivos 3D, en contactos solo rumbo y razón en planta. `1,1,1` = isótropo.
- `simulations`: realizaciones SGS (0 = apagado, ~3 s cada una en el demo) → capa «Probabilidad SGS», tarjeta P10/P50/P90.
- `smu`: re-bloqueo `[n,n,n]` para la curva ley-tonelaje con dilución.
- `mesh_refinement`: 1 sin subdividir, 2 Loop, 3 Butterfly.
- `variogram` (pestaña Variograma, no en el diálogo): `{mode, model, nugget, sill, range, ratios[2], bearing, plunge, dip}`. `auto` ajusta como siempre pero con el modelo y las direcciones elegidas; `manual` usa nugget, meseta total y alcance mayor del usuario (`None` = el ajustado). `ratios` = semi-mayor/mayor y menor/mayor. Por defecto: esférico isótropo automático (= resultado anterior).
- `search` (pestaña Variograma): `{min, max, radii}`; vecinos del kriging de bloques y radios (mayor, semi-mayor, menor) del elipsoide de búsqueda; `radii: null` = sin límite. Por defecto `{1, 24, null}` = los 24 vecinos de siempre.
- `contacts` y `lith_groups` (diálogo Parámetros, tablas «Cronología» y «Agrupar litologías»): `contacts` = `{unidad: "deposit" | "erosion"}`, tipo de la BASE de cada unidad de la estratigrafía (falta = depósito). `lith_groups` = `{código del CSV: grupo}`; se aplica al cargar (el CSV no cambia), funde intervalos contiguos de la misma unidad y la estratigrafía, intrusiones, vetas, dominio y contactos pasan a nombrar los grupos. Ambos vacíos por defecto = resultado anterior.
- `faults[i]["points"]` (opcional, botón «Puntos…» de la tabla de fallas): `[[x, y, elev], ...]`; con 3 o más puntos la falla es una superficie curva por ellos (`geomodel.fault_field`: plano de mejor ajuste orientado como el dip_direction/dip de la fila + desvío TPS de `fit_field` en las coordenadas del plano). Sin la clave = el plano de siempre.
- `soft_boundary` (pestaña Estadística, fila del análisis de contacto): `{unidad vecina: m}`; los compósitos de esa vecina a no más de esa distancia del contacto con el dominio (a lo largo del sondaje, sin cruzar otra unidad) se suman a los datos que estiman los bloques del dominio. Vacío por defecto = borde duro = resultado anterior.
- `section` (pestaña Perfil 2D, no en el diálogo): `{x, y, azimuth, width}`; punto por donde pasa el perfil (`None` = centro del modelo), rumbo de la línea en grados (90 = E-O mirando al norte, 180 = N-S mirando al este) y ancho de proyección de sondajes en m. Por defecto `{None, None, 90, 25}` = el perfil E-O central de siempre. El slicer 3D lo usa con «Sección del Perfil 2D».

## Bitácora
- 2026-10-26: revisión completa del proyecto. Borrado código muerto (`sqlite_backend.py`, `validation.py`, FastRBF falso porque el paquete `fast-rbf` no existe, `lerchs_grossmann` duplicado, `grade_shells`, `probability_shell`, `cross_validate_detailed`, `swath_detailed`, `reblock_model`, `top_cut`, `decluster`, `infer/apply_fault_displacement`, ~700 líneas). Commit 91b78c7.
- 2026-10-26: conectada la simulación SGS (reescrita: la anterior no era secuencial ni normalizaba la meseta) y el re-bloqueo SMU a Project, GUI y escena.
- 2026-10-26: la ventana no cabía en pantalla (mínimo 1925 px por la barra del Perfil 2D y tarjetas KPI) → barra en dos filas y textos con salto de línea; mínimo 1273 px. Secciones 3D y 2D se veían escalonadas (capa por vóxel bajo las caras) → corte exacto por polígonos: cada unidad se recorta contra las demás por la diferencia de campos. Commit ac74cdb.
- 2026-10-26: exportación STL y PLY, método vecino más cercano, drift (lineal/cuadrático) y anisotropía en los RBF del modelo geológico; Exportar ya no falla sin pyarrow. App reconstruida y alias «GeoForm» creado en el escritorio. Commit dd38219 (subido a GitHub).
- 2026-12-04: plan de mejoras para un instalable Windows en `docs/PLAN_MEJORAS_WINDOWS.md` (el `.spec` quedó solo para macOS desde 91b78c7; faltan log de errores y separar datos de usuario). Comprobado que un clon limpio de GitHub instala y pasa todas las pruebas.
- 2026-12-04: secciones en cualquier dirección: el Perfil 2D se define por punto (X, Y), azimut y ancho (E-O y N-S quedan como azimut 90 y 180) y se guarda en `cfg["section"]`; el slicer 3D suma la orientación «Sección del Perfil 2D». Reutiliza `section_faces`; nuevo `section2d.demo()` comprueba que azimut 90/180 dan las mismas caras que el corte E-O/N-S anterior y que 45° corta bien.
- 2026-12-04: corregidos errores de cálculo (Q1, Q2 del plan y metal por unidad). Covarianza del kriging = meseta − variograma en los 4 modelos (el esférico usaba h² en vez de h³); `kriging_kwargs` pasa `model_type` y ya no aplica la anisotropía dos veces. Clasificación: varianza de kriging real (antes 0 en todo), cuenta sondajes distintos (pasa `hole_ids`) y meseta de respaldo = varianza de leyes. Metal contenido con un solo factor por unidad (`metal_factor`: %, g/t, ppm; otra unidad da error) en ley-tonelaje, clasificación y pit. Demo: ley-tonelaje casi igual (corte 0: 47,93 Mt a 1,051 %, metal 503.841 → 503.559 t); clasificación de 39,6 Mt Medido / 1,2 Mt Indicado / 0 Inferido a 4,3 / 35,0 / 1,6 Mt; pit 40,8 Mt a 1,24 %, valor US$ 2.624 → 2.622 M.
- 2026-12-05: importador CSV tolerante para datos reales: detecta codificación (utf-8 / cp1252 / latin-1), separador (`,` `;` tabulador) y coma decimal, acepta alias de columnas (BHID, FROM, TO, LITO, ESTE, COTA…) y un mapeo explícito por tabla en `cfg["mappings"]` que manda sobre los alias; asistente de mapeo por tabla en NewProjectDialog. Nuevo `validate()` (collars duplicados, huérfanos, sin survey, intervalos invertidos, solapados o con huecos, profundidades sobre max_depth) y diálogo «Validación de sondajes». Un sondaje sin survey se traza recto con el azimut y dip del collar (antes colapsaba al collar); huérfanos e intervalos invertidos se omiten y se reportan en vez de romper la carga; litología vacía sigue rechazándose con archivo y fila.
- 2026-12-05: variograma editable con anisotropía y elipsoide de búsqueda. `cfg["variogram"]` (modo auto/manual, modelo, nugget, meseta, alcance mayor, razones semi-mayor/menor, bearing, plunge, dip) y `cfg["search"]` (mín./máx. de muestras y radios del elipsoide, orientado como el variograma) llegan a `Variogram` y al kriging de bloques; un bloque con menos del mínimo dentro del elipsoide queda NaN y sin clase (fuera de ley-tonelaje y clasificación). Corregida la rotación de `Variogram`: con bearing 0 el eje mayor apuntaba al este; ahora bearing = azimut del eje mayor desde el norte (misma convención que `geomodel.aniso_matrix`). Pestaña Variograma: panel editable con «Aplicar y re-estimar» (solo re-estima, no rehace el modelo geológico) y gráfico con experimental omnidireccional, experimentales y modelo en los tres ejes del elipsoide (`experimental_variogram` acepta un vector de dirección). Con los valores por defecto el demo da exactamente los mismos números (nugget 0,0311, meseta 0,1652, alcance 130 m, mismas leyes de bloques y validación cruzada). Primera prueba real de la anisotropía en `estimation.demo()`: campo continuo al azimut 30°, RMSE de validación cruzada isótropo 0,252 → bien orientado 0,075 → girado 90° 0,421.
- 2026-12-05: tipo de contacto por unidad y agrupación de litologías. `cfg["contacts"]`: una base de EROSIÓN trunca a las unidades más antiguas (discordancia) con un `min` extra sobre los campos de techo que ya calcula `GeoModel.build`; DEPÓSITO = lo de siempre. `cfg["lith_groups"]`: `app.group_intervals` agrupa y funde intervalos al cargar (`Project.load`), `app.unit_order` reordena las unidades. Diálogo Parámetros: la lista de unidades pasó a tabla «Cronología» (Depósito / Erosión / Intrusión / Veta, Subir/Bajar; reemplaza el campo «Vetas») y tabla «Agrupar litologías» (código, intervalos, grupo); el diálogo ahora se desplaza. Pruebas: volúmenes del demo idénticos con los valores por defecto; agrupar Volcanico + Sedimentario da «Secuencia» ≈ suma; discordancia sintética: con erosión 0 nodos antiguos sobre la base erosiva, con depósito 2.747; un `.geoform` sin las claves nuevas carga igual.
- 2026-12-05: análisis de contacto (borde duro o blando del dominio). `estimation.contact_analysis` (pura): ley media y nº de compósitos por franja de distancia, a lo largo del sondaje, al contacto A|B más cercano (− lado A, + lado B), sin cruzar otra unidad; `adjacent_units` cuenta contactos por vecino. `Project.contact_analysis(a, b=None)` usa los intervalos agrupados, el largo de compósito (franja = 1 compósito, hasta 10) y el top-cut; sin claves nuevas en la configuración. Pestaña Estadística: fila nueva con desplegables A (dominio) y B (vecino con más contactos), barras de muestras, ley media por lado, línea en el contacto y medias en el título. Demo: Porfido | Volcanico, 37 contactos, 1,257 % contra 0,154 % → borde duro. Resultados existentes sin cambios.
- 2026-12-05: fallas curvas por puntos. `fault_field` reemplaza a `plane_field` en `_blocks` y `fault_values` (sin puntos, con menos de 3 o alineados devuelve el plano exacto: mismos números); con puntos, distancia con signo al plano de mejor ajuste menos el desvío interpolado (vale ~0 en los puntos; el bloque colgante sigue del lado del manteo dado). Diálogo Parámetros: botón «Puntos…» con tabla X/Y/Elev, agregar/quitar fila, pegar (tabulador, «;» o «,») y carga desde CSV con `read_csv` y los alias de columnas. Pruebas: puntos coplanares = plano (campo a 1e-13, mismos volúmenes); ondulación de 30 m: ~0,003 m en los puntos y < 1 m entre ellos, signos opuestos a cada lado; la malla de la falla curva no es plana; guardar/abrir conserva los puntos.
- 2026-12-05: borde blando en la estimación. La medida de `contact_analysis` pasó a `estimation.contact_distances` (misma salida) y la usa `soft_boundary_composites` (pura): compósitos de cada vecina listada a ≤ su distancia del contacto con el dominio. `Project.estimate` los suma (con top-cut) solo a los datos del kriging/idw/nearest y de la clasificación de los bloques del dominio; el variograma, el histograma, los swaths y la SGS siguen solo con el dominio. Validación cruzada: solo compósitos del dominio, porque valida el variograma, que se ajusta con ellos. Log por unidad (`soft_comp`, `n_est`). Pestaña Estadística: «Borde blando (m)» + «Aplicar» (re-estima sin rehacer el modelo; deshabilitado si A no es el dominio) y franja sombreada 0..distancia del lado B. Demo: Porfido con 30 m de Volcanico → +110 compósitos, mismo variograma, ley media de bloques 1,233 → 1,216 %; con la clave vacía, variograma, leyes de bloques y ley-tonelaje idénticos.
- 2026-12-05: tema visual claro en lugar del oscuro, todo desde `theme.py`: cromo claro (fondo #eef1f4, paneles blancos, selección teal pálido), acento teal #0f766e con texto blanco, banda superior oscura de marca (tokens `HEADER_*`), series de gráficos y `scene.PALETTE` en tonos medios para fondo blanco. Escena 3D casi blanca por defecto (`SCENE_LIGHT`); «Fondo» sigue alternando al azul noche. El Perfil 2D toma fondo, texto y líneas de la escena (también alterna); aristas de bloques y curvas de nivel en gris pizarra (`SCENE_EDGE`); rótulos de los ejes 3D en el color de texto de la escena. Selección pálida también en tablas y árbol, y el botón «»» de la banda (aparece si no cabe todo, p. ej. a 1600 px queda oculto «Recalcular») ahora se ve. Los botones `QPushButton#Primary` (Aplicar…, Volumen entre superficies…) ahora sí se pintan con el acento y los QSpinBox ya no muestran flechas sueltas. Estadística: títulos del histograma y la validación cruzada en dos líneas (se pisaban) y leyendas del estereograma y del histograma movidas para no tapar rótulos ni percentiles. Sin cambios de cálculo.
- 2026-12-05: nueva distribución de la ventana principal (no solo colores). Árbol del proyecto a alto completo a la izquierda con encabezado oscuro propio y filtro «Filtrar…»; se quitó el dock derecho «Inspector»; banda inferior de 240 px con la lista de capas en columnas fijas (encabezado Capa/Color/Estilo/Sombreado/Opacidad, filas de 28 px) y, a la derecha, el panel «Propiedades» de la capa elegida (seleccionar una fila de la lista también lo rellena); la Consola pasó a un botón del encabezado de Capas. Franja de herramientas sobre el visor 3D (`scene_tab`): vistas, Z ×, Fondo, Captura y el corte en línea (Corte, orientación con textos cortos, posición, Invertir). Banda superior solo con archivo, Parámetros/Validación/Exportar y Recalcular: cabe a 1280 px. QSS: radios de 4 px, filas más densas, pestañas tipo documento, tarjetas KPI planas. Variograma y Estadística van dentro de un QScrollArea (sus mínimos de ~720 px de alto y ~1090 px de ancho aplastaban la banda de capas e impedían 1280 px). Leyenda de color 3D más abajo (tope en 0,64) para no chocar con los ejes de orientación en visores bajos. Sin cambios de cálculo.
- 2026-12-05: grilla de coordenadas de la escena 3D rehecha (`scene.decorate`): caja en límites redondos (`_nice`: paso 1, 2 o 5 × 10^k), grilla fina solo en las caras de atrás, marcas hacia afuera y rótulos 2D horizontales con la unidad en cada uno («1200 E», «2400 N», «300 m») en vez de títulos de eje y texto 3D girado.
- 2026-12-05: reasignación de tramos de sondaje sin tocar el CSV. `cfg["interval_edits"]` = `[{hole, from, to, lithology}]`; `app.edit_intervals` (pura) las aplica en orden en `Project.load` antes de agrupar litologías: el tramo [from, to) toma la litología partiendo los intervalos que cruza, se funden los contiguos iguales, no inventa intervalos en huecos ni bajo el fondo, y una edición de un sondaje inexistente, con hasta ≤ desde o sin litología se omite y va a la Validación. Una litología nueva entra a la estratigrafía (en memoria, aparece en Cronología) según la profundidad media de su techo. Pestaña Correlación: botón «Reasignar tramo…» (sondaje, desde, hasta, litología editable, tabla de ediciones con «Quitar seleccionada») que guarda y recalcula todo; las columnas muestran los intervalos corregidos y la selección de sondajes se conserva al recalcular. Pruebas: sin ediciones mismos volúmenes; casos a mano de la función (partir, cubrir varios, restituir, solapadas, fuera de rango, huecos, sondaje inexistente); en el demo 300 m de pórfido de DDH-120 a Volcanico = 30 compósitos menos en el dominio; «Andesita» nueva queda entre Volcanico y Sedimentario con volumen > 0; guardar/abrir conserva las ediciones.
- 2026-12-05: planificación de sondajes. `cfg["planned_holes"]` (`[{name, x, y, elev, azimuth, dip, length}]`, elev None = cota del terreno del modelo) y módulo `planning.py`: `prognosis` traza el sondaje recto con `hole_path`, muestrea `label_at` cada 1 m y devuelve tramos (desde, hasta, unidad, ley media de los bloques atravesados en el dominio), metros por unidad, metros en el dominio, y aparte el aire (sobre el terreno) y lo que queda fuera de la grilla del modelo; `planned_csv` exporta el pronóstico y un CSV de collars con las columnas del importador. Escena: grupo «Sondajes planificados», tubo en trazos coloreado por unidad pronosticada y esfera en el collar. Botón «Planificar» → diálogo (`planning_view.py`) con tabla editable, pronóstico, strip-log y «Exportar CSV…»; Aceptar refresca la escena sin recalcular. Pruebas en `planning.demo()`: modelo sintético con contacto a 50 m (vertical exacto, −60° a 57,7 m), metros por unidad, collar sobre el terreno, CSV, guardar/abrir; en el demo un vertical sobre DDH-120 coincide en 99,5 % de los metros con lo registrado. Sin planificados, mismos resultados y 24 capas.

## Comparación con Leapfrog Geo (estado al 2026-10-26)
Fuente: informe operativo de Leapfrog (FastRBF, interpolantes, flujo, DSL de cálculos, salidas, Central/Evo).

**Ya cubierto:** flujo completo sondajes → compósitos/top-cut → modelo implícito → isosuperficies → bloques → salidas; fallas integradas (solo planas); envolventes de ley (RBF lineal); anisotropía en variograma, kriging y RBF geológicos; drift lineal y cuadrático; kriging, IDW y vecino más cercano; SGS; pit óptimo (Leapfrog no lo trae); mallas DXF/OBJ/STL/PLY/TSurf/VTK; bloques CSV/Parquet/VTK; swath, ley-tonelaje, reporte TXT.

**Ojo:** `COMPARATIVE_REPORT.md` (en el repo) exagera el avance: da por hechos FastRBF y kriging simple/universal, que **no existen**. Hay que corregirlo.

## Pendientes
### Esfuerzo bajo (siguiente sesión)
- [ ] Interpolante **esferoidal** (RBF de alcance finito: kernel propio con el modelo esférico).
- [ ] **Indicator RBF** para envolventes de ley (interpolar 0/1 sobre la ley de corte).
- [ ] **RBF local** (`neighbors=` en `fit_field`) para escalar a cientos de miles de puntos (sustituto práctico de FastRBF).
- [ ] Exportar grillas a **ESRI ASCII** (stdlib) y quizá GeoTIFF (requiere rasterio).
- [ ] Reporte **HTML/PDF** (matplotlib + reporte TXT ya existen).
- [ ] Drift constante (requiere kernel lineal; TPS exige grado ≥ 1).
- [ ] Corregir `COMPARATIVE_REPORT.md` al estado real.
- [ ] Secciones: varias guardadas con nombre, en serie (paralelas cada N m), quebradas (fence) e inclinadas (hoy una sola, vertical).
### Esfuerzo medio
- [ ] Bloques en formato Surpac/Micromine (CSV con encabezado propio); Datamine y Vulcan son binarios cerrados.
- [x] Fallas curvas por puntos (2026-12-05). Falta: importar la superficie desde una malla (DXF/OBJ), salto (desplazamiento) de la falla en el modelo, y amortiguar el desvío TPS lejos de los puntos (hoy se extrapola).
- [ ] Pliegues volcados (hoy los contactos son 2.5D, sin z doble).
- [ ] Actualización incremental (caché de campos por unidad; hoy se recalcula todo).
- [ ] Bordes exteriores del bloque modelado se ven redondeados (suavizado Taubin de la malla).
- [ ] Kriging simple y universal.
- [ ] Variograma: editar una 2.ª estructura y ver el elipsoide en 3D; búsqueda por octantes y límite de muestras por sondaje; la validación cruzada y la clasificación aún no usan `cfg["search"]` (solo el kriging de bloques).
- [ ] Contactos: los puntos de contacto de una unidad antigua bajo una erosión aún incluyen los de la propia superficie erosiva (Leapfrog los filtra); tipos «intrusión» y «veta» siguen fijos como los más jóvenes (no se intercalan en la cronología); los trazos a mano de unidades agrupadas se ignoran.
- [x] Análisis de contacto: aplicar la decisión como borde blando en la estimación (2026-12-05, `cfg["soft_boundary"]`).
- [ ] Análisis de contacto: guardar la pareja A/B elegida y franjas configurables. Borde blando: la simulación SGS y la validación cruzada usan solo los compósitos del dominio; los bloques de la vecina no se estiman con datos del dominio (borde blando de un solo lado). Si se cambia el dominio en Parámetros, las entradas de `soft_boundary` siguen aplicando al nuevo dominio (el log las muestra): limpiarlas o ligarlas al dominio.
- [ ] Kriging con variograma anidado: `kriging_kwargs` usa solo la primera estructura (pasar `vario.cov`, ver R2/Q1 del plan).
- [ ] Reasignación de tramos: una litología nueva más profunda que todas y en menos de 3 sondajes falla («muy pocos contactos para el techo»; marcarla como Intrusión en Cronología); al quitar la edición, si la unidad ya se guardó en la cronología queda con volumen 0; falta elegir el tramo con el mouse en la columna, marcar los tramos editados y editar una fila de la tabla en su lugar.
- [ ] Sondajes planificados: solo rectos (sin desviación esperada), contactos con precisión de 1 paso, ley NaN donde el centro del bloque cae fuera del dominio (bordes) y el diálogo no se abre sin modelo calculado.
### Esfuerzo alto (solo si hace falta)
- [ ] FastRBF real (descomposición de dominio + FGMRES, >1 M puntos).
- [ ] Lenguaje de cálculos tipo Leapfrog (`if`, `[x]`, `inside()`, `distance_to()`).
- [ ] Equivalente a Central/Evo/nube (versionado, API, colaboración); hoy: git + `.geoform` + Python.
- [ ] `.dmg` para macOS y tipografía Inter incluida en el paquete (de `PLAN.md`).
- [x] La banda superior no cabía en ~1600 px (2026-12-05: vistas, Z, Fondo y Captura pasaron a la franja de la escena; cabe en 1280 px).

## Bitácora automática
Cada push a `main` agrega aquí una línea (GitHub Action `.github/workflows/nota.yml`), lo haga quien lo haga. Los pendientes y la bitácora de arriba los actualiza a mano quien cambie el proyecto (ver `AGENTS.md`).
<!-- commits -->
- 2026-12-05 · clfranmunoz-bot · `90ba638` Merge pull request #2 from clfranmunoz-bot/craft/flujo-leapfrog
- 2026-12-05 · clmun · `25224e5` Fallas curvas definidas por puntos
- 2026-12-05 · clmun · `e787f1b` Análisis de contacto: ley contra distancia al contacto entre dos unidades
- 2026-12-05 · clmun · `167876c` Tipo de contacto por superficie y agrupación de litologías
- 2026-12-05 · clmun · `6642ecc` Variograma editable con anisotropía y elipsoide de búsqueda
- 2026-12-05 · clmun · `a618384` Importador CSV tolerante con asistente de mapeo y validación de sondajes
- 2026-12-04 · clmun · `9d07d7c` Merge branch 'fix/errores-calculo' into craft/flujo-leapfrog
- 2026-12-04 · clmun · `14e54d8` Secciones en cualquier dirección en el Perfil 2D y el corte 3D
- 2026-12-04 · clmun · `dde1f6a` Corrige errores de cálculo en kriging, clasificación y metal
- 2026-12-04 · Claudio Francisco Muñoz Rubilar · `fdb5577` Plan de mejoras para el instalable Windows
- 2026-10-26 · Claudio Francisco Muñoz Rubilar · `58a7a89` Nota del proyecto en docs/PROYECTO.md con bitácora automática por GitHub Action
