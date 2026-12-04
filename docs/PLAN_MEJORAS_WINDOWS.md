# GeoForm — Plan de mejoras para un instalable Windows

Fecha: 2026-12-04 · Versión analizada: 0.2.0 (commit `c3b9dee`) · Decisión vigente: se mantiene Python.

Todo lo que sigue sale del código real (se cita `archivo:línea`) y de mediciones hechas en este
equipo (MacBook, Apple M5, 10 núcleos, `.venv` con Python 3.11.16, numpy 2.4.6, scipy 1.17.1,
vtk 9.7.1, PySide6 6.12.0, PyInstaller 6.22.3). **No se pudo compilar ni probar en Windows**: todo
lo referido al `.exe` y al instalador es lectura de código y queda por verificar en una máquina Windows.

## 1. Resumen ejecutivo

- El motor funciona y es rápido en el demo: `python -m geoform --report` tarda **2,0 s** y los 14
  `demo()` pasan. El problema no es el lenguaje: es que **hoy no existe un empaquetado Windows**.
  El commit `91b78c7` reemplazó el `.spec` de Windows por uno de macOS (se perdió el icono `.ico`,
  `collect_all('vtkmodules')` y quedó un `BUNDLE` `.app`); el README y el workflow de CI describen
  un build que ya no corresponde.
- En un `.exe` sin consola, cualquier error fuera del hilo de cálculo **desaparece en silencio**
  (no hay `sys.excepthook`, ni log en archivo). Es el primer bloqueo para entregarlo a un tercero.
- La app escribe dentro de su propia carpeta (demo y «Guardar»): hay que separar instalación de
  datos de usuario antes de hacer un instalador.
- Hay **tres errores de cálculo** que afectan resultados reportados: covarianza esférica mal
  escrita, clasificación Medido/Indicado que en la práctica solo usa distancia, y sondajes sin
  survey (o más profundos que su último survey) que colapsan a un punto sin avisar.
- El límite real de escala es el **RBF global denso del intrusivo**: con 565 sondajes (243 km) el
  modelo pasa de 1,6 s a 13 s y a celda 5 m llega a **3,8 GB de RAM**. Se resuelve con `neighbors=`
  de SciPy (una línea), sin numba ni C++.
- Los CSV reales chilenos (separador `;`, decimal `,`, Latin-1, columnas `BHID/FROM/TO`) hoy no entran.
- Fase 1 (instalable mínimo, sin firma): 6 tareas pequeñas. No requiere dependencias nuevas.

## 2. Tabla de mejoras priorizadas

Prioridad: P1 bloquea la entrega · P2 necesario para uso real · P3 pulido. Esfuerzo: S ≤ ½ día · M 1–3 días · L > 3 días.

| ID | Mejora | Prio | Esf. | Archivos |
|---|---|---|---|---|
| E1 | `.spec` válido para Windows (icono, versión, sin UPX, sin restos) | P1 | S | `geoform.spec`, `entry_point.py` |
| E2 | Errores fatales con diálogo + log en archivo | P1 | S | `entry_point.py`, `geoform/gui.py` |
| E3 | Demo y datos de usuario fuera de la carpeta de instalación | P1 | S | `geoform/project.py`, `geoform/gui.py` |
| E4 | Instalador Inno Setup (menú Inicio, desinstalador, `.geoform`, icono) | P1 | S | `installer/geoform.iss` (nuevo) |
| E5 | CI: build Windows + instalador como artefacto de release | P1 | S | `.github/workflows/build.yml` |
| Q1 | Corregir covarianza esférica del kriging | P1 | S | `geoform/kriging.py` |
| Q2 | Clasificación de recursos: varianza y nº de sondajes reales | P1 | S | `geoform/estimation.py`, `geoform/kriging.py` |
| Q3 | Sondajes sin survey / más allá del último survey / sin collar | P1 | S | `geoform/model.py`, `geoform/app.py` |
| Q4 | Importador CSV tolerante: `;`, decimal coma, Latin-1, alias de columnas | P1 | M | `geoform/importers/csv_importer.py`, `geoform/topography.py` |
| R1 | RBF local (`neighbors`) sobre un umbral de puntos | P1 | S | `geoform/geomodel.py` |
| Q5 | Acciones de la GUI protegidas (abrir, exportar, parámetros, render) | P2 | S | `geoform/gui.py` |
| Q6 | Todos los `demo()` en CI + `--smoke-gui` del `.exe` | P2 | S | `.github/workflows/build.yml` |
| R2 | Kriging por lotes y una sola función (con varianza) | P2 | S | `geoform/kriging.py` |
| R3 | IDW con cKDTree vectorizado | P2 | S | `geoform/kriging.py` |
| R4 | No recalcular el modelo geológico si solo cambió la estimación | P2 | S | `geoform/project.py` |
| F1 | Anisotropía y edición manual del variograma en la estimación | P2 | M | `geoform/estimation.py`, `geoform/project.py`, `geoform/gui.py` |
| F2 | Tabla de leyes «ancha» (una columna por elemento) | P2 | S | `geoform/importers/csv_importer.py` |
| E6 | Aviso de cambios sin guardar, recientes y última carpeta (QSettings) | P2 | S | `geoform/gui.py` |
| E7 | Firma de código | P2 | M | CI + compra |
| E8 | Aviso de versión nueva (sin auto-actualizador) | P3 | S | `geoform/gui.py` |
| E9 | Reducir tamaño (excluir Qt y VTK no usados) | P3 | M | `geoform.spec` |
| E10 | Respaldo OpenGL por software para escritorio remoto | P3 | M | `geoform.spec`, `entry_point.py` |
| R5 | SGS: consulta de vecinos por lote; numba solo si se usa de verdad | P3 | M | `geoform/estimation.py` |
| R6 | Campos de la grilla en `float32` | P3 | S | `geoform/geomodel.py` |
| Q7 | Exportación: codificación y nombres de archivo válidos en Windows | P3 | S | `geoform/export.py` |
| Q8 | Corregir README y `COMPARATIVE_REPORT.md` | P3 | S | `README.md`, `COMPARATIVE_REPORT.md` |
| F3 | Rutas relativas al guardar un proyecto nuevo | P3 | S | `geoform/project.py` |
| F4 | Fallas curvas, pliegues volcados, bloques Surpac/Datamine | P3 | L | ya en Pendientes de `PROYECTO.md` |

## 3. Detalle por área

### 3.1 Empaquetado y distribución

**Estado actual (evidencia)**

- `geoform.spec:59-84` usa `exclude_binaries=True` + `COLLECT`: es **onedir**. Es lo correcto para
  un instalador (arranque rápido, sin descompresión a `%TEMP%`, menos falsos positivos de
  antivirus que onefile). Mantener.
- `geoform.spec:85-90`: `BUNDLE(... icon='geoform/assets/geoform.icns', bundle_identifier='com.nousresearch.geoform')`
  es solo macOS. El `EXE` (`:59-75`) **no tiene `icon=`**: en Windows saldría con el icono genérico
  aunque existe `geoform/assets/geoform.ico`. Tampoco hay recurso de versión.
- `geoform.spec:68` y `:81`: `upx=True`. UPX sobre DLL de Qt/VTK es causa conocida de arranques
  rotos y de detecciones de antivirus.
- `geoform.spec:47-48`: `hiddenimports` incluye `'pyarrow'` (no está instalado en el `.venv`) y
  `'pillow'` (no es un módulo; el paquete se importa como `PIL`). `:35-46` lista módulos propios
  que PyInstaller ya encuentra solo. `:53` `excludes=[]` (el spec anterior excluía `tkinter`).
- Hook de VTK: `entry_point.py:7` importa `geoform/vtk_constants_hook.py`, que inyecta constantes a
  mano. En el `.venv` actual `vtkmodules.util.vtkConstants` **existe** (vtk 9.7.1) y
  `pyinstaller-hooks-contrib 2026.9` trae `hook-pyvista.py` y un hook por cada `vtkmodules.*`.
  Es probable que el parche ya no haga falta; no se pudo confirmar sin compilar.
- Archivos huérfanos: `geoform_launcher.py` (nadie lo usa desde `91b78c7`) y `geoform/vtkConstants.py`
  (no lo importa nadie y sus valores contradicen al hook: `VTK_LONG_LONG = 13` contra `16`).
- Tamaño medido del build macOS existente: `dist/GeoForm` = **700 MB**, de los cuales
  `vtkmodules` 504 MB, `PySide6` 90 MB, `scipy` 32 MB. Entran módulos Qt que la app no usa
  (QtQuick, QtQml, QtPdf, QtVirtualKeyboard, QtDataVisualization, QtNetwork). En Windows las
  ruedas de VTK son más chicas; el número real hay que medirlo allá.
- CI: `.github/workflows/build.yml:11` ya tiene `windows-latest`, pero sube `dist/geoform` (`:28`),
  solo corre 3 pruebas (`:21-23`) y no genera instalador. No hay evidencia de que haya corrido
  con el spec actual.
- `README.md:75-81` describe el spec viejo (DLL de conda en `C:/ProgramData/spyder-6`, salida
  `dist/geoform/geoform.exe`): ya no es cierto.
- Asociación de archivos: `__main__.py:26-27` ya abre un `.geoform` pasado como único argumento,
  así que el doble clic funcionará en cuanto el instalador registre la extensión.
- HiDPI: `gui.py:995` fija `PassThrough` y la ventana se dimensiona al 90 % de la pantalla
  (`gui.py:95-98`). Qt 6 ya es per-monitor-DPI. Sin cambios; solo probar al 125 % y 150 %.

**E1 — `.spec` válido para Windows (P1, S)**
- Qué hacer: en `EXE` agregar `icon='geoform/assets/geoform.ico'` y `version=` (archivo de versión
  generado desde `geoform.__version__`); `upx=False` en `EXE` y `COLLECT`; envolver `BUNDLE` en
  `if sys.platform == 'darwin':`; borrar de `hiddenimports` `'pillow'`, `'pyarrow'` y los
  `geoform.*`; `excludes=['tkinter']`. Probar el build **sin** `vtk_constants_hook`: si arranca,
  borrar `geoform/vtk_constants_hook.py`, `geoform/vtkConstants.py`, `geoform_launcher.py` y la
  línea `sys.path.insert` de `entry_point.py:10`; si no arranca, dejar el hook y borrar solo los
  dos huérfanos.
- Terminado cuando: en Windows 10 y 11 limpios (sin Python), `dist\GeoForm\GeoForm.exe` abre el
  demo con su icono, y `GeoForm.exe --smoke-gui` termina con código 0.

**E2 — Errores fatales con diálogo y log (P1, S)**
- Evidencia: `geoform.spec:69` `console=False` deja `sys.stdout`/`sys.stderr` en `None`.
  `project.py:51` usa `print` como log por defecto. No hay `sys.excepthook` ni `logging` en todo
  el paquete. `BuildThread` (`gui.py:82-88`) captura la excepción pero solo conserva `str(e)`:
  se pierde la traza. Un `.geoform` corrupto pasado por doble clic falla en `__main__.py:27`
  antes de que exista ventana: la app simplemente no abre.
- Qué hacer (unas 15 líneas en `entry_point.py`): `logging.basicConfig` a
  `%LOCALAPPDATA%\GeoForm\geoform.log` (`RotatingFileHandler`, stdlib); `faulthandler.enable()`
  sobre ese archivo (caídas nativas de VTK/OpenGL); `sys.excepthook` que escribe la traza y
  muestra un `QMessageBox.critical` con el mensaje y la ruta del log (creando `QApplication` si
  aún no existe); en `BuildThread.run` registrar `traceback.format_exc()`.
- Terminado cuando: abrir un `.geoform` con JSON inválido muestra un diálogo legible, la app no se
  cierra sola y el log contiene la traza completa.

**E3 — Datos de usuario fuera de la instalación (P1, S)**
- Evidencia: `app.py:13` `DATA_DIR` es la carpeta del paquete (dentro de `_internal` al
  empaquetar). `project.py:242-251` `demo_project()` genera datos y escribe `demo.geoform` ahí si
  faltan. `gui.py:768-775`: «Guardar» con el demo abierto escribe directo en esa carpeta, sin
  preguntar. En `C:\Program Files` da `PermissionError` (hoy invisible, ver E2); en una
  instalación por usuario funciona pero se pierde al actualizar.
- Qué hacer: en `demo_project()`, cuando `sys.frozen`, copiar una vez `geoform/data` a
  `Documentos\GeoForm\Demo` (`shutil.copytree(..., dirs_exist_ok=True)`) y abrir desde ahí.
  La ruta sale de `QStandardPaths.DocumentsLocation` o `Path.home() / "Documents"`.
  Nada más: no hace falta una capa de «configuración».
- Terminado cuando: tras instalar, abrir el demo, cambiar un parámetro y guardar, no se modifica
  ningún archivo bajo la carpeta de instalación.

**E4 — Instalador Inno Setup (P1, S)**
- Qué hacer: un `installer/geoform.iss` de unas 30 líneas: `AppId` fijo (GUID, para que cada
  versión actualice la anterior), `AppVersion` desde la línea de comandos (`/DVersion=`),
  `PrivilegesRequired=lowest` (instala en `%LOCALAPPDATA%\Programs\GeoForm` **sin administrador**,
  lo habitual en equipos de faena con TI restrictiva), `[Files]` con `dist\GeoForm\*`
  recursivo, `[Icons]` menú Inicio y escritorio opcional, `[Registry]` en `HKCU\Software\Classes`
  para `.geoform` → `"{app}\GeoForm.exe" "%1"` con `ChangesAssociations=yes`,
  `SetupIconFile=geoform\assets\geoform.ico`. El desinstalador lo genera Inno solo.
- Terminado cuando: `GeoForm-Setup-0.2.x.exe` instala sin pedir administrador, aparece en menú
  Inicio y en «Aplicaciones instaladas», el doble clic en un `.geoform` lo abre, instalar una
  versión mayor encima conserva `Documentos\GeoForm`, y desinstalar no deja archivos en la
  carpeta del programa.

**E5 — CI de release (P1, S)**
- Qué hacer en `build.yml`: corregir la ruta a `dist/GeoForm`; correr `iscc installer/geoform.iss`
  en el job de Windows (si la imagen no trae Inno Setup, `choco install innosetup`); subir el
  `Setup.exe` y su SHA-256 al release del tag `v*`.
- Terminado cuando: empujar un tag `v0.2.1` deja el instalador descargable en GitHub Releases.

**E6 — Cambios sin guardar, recientes, última carpeta (P2, S)**
- Evidencia: no hay `closeEvent` ni `QSettings` en `gui.py`; los `QFileDialog` (`gui.py:763`, `773`,
  `794`) abren siempre en la carpeta de trabajo, que en un acceso directo es la de instalación.
- Qué hacer: `QSettings("GeoForm", "GeoForm")` (registro de Windows, nativo) con última carpeta y
  hasta 5 recientes; `closeEvent` que pregunta si `cfg` cambió respecto de lo guardado.
- Terminado cuando: cerrar con cambios pregunta, y el diálogo Abrir recuerda la carpeta.

**E7 — Firma de código y SmartScreen (P2, M)**
- Sin firma, Windows muestra «Windows protegió su PC» y hay que pulsar «Más información →
  Ejecutar de todas formas»; algunos antivirus corporativos bloquean. Onedir + sin UPX (E1)
  reduce los falsos positivos pero no quita el aviso.
- Opciones, de menor a mayor costo: (a) no firmar y entregar con instrucciones + SHA-256, válido
  para uso propio y colegas; (b) firma en la nube de Microsoft (Azure Trusted/Artifact Signing,
  del orden de US$10 al mes) — **verificar primero si acepta entidades de Chile**, históricamente
  ha estado limitada por país; (c) certificado OV de una autoridad certificadora (cientos de
  dólares al año; desde 2023 la clave vive en token físico o HSM, lo que complica el CI);
  (d) EV, más caro, reputación inmediata. Hay que firmar el `GeoForm.exe` y el `Setup.exe`.
- Recomendación: fase 1 sin firma; decidir (b) o (c) solo cuando se entregue a terceros.
- Terminado cuando: el instalador descargado desde internet se ejecuta sin aviso de editor desconocido.

**E8 — Actualizaciones (P3, S)**
- Un auto-actualizador no se justifica. Con `AppId` fijo (E4), actualizar es instalar encima.
- Qué hacer: al iniciar, en un hilo y con tiempo límite, leer el último release con `urllib`
  (stdlib) y, si es mayor que `__version__`, mostrar un enlace en la barra de estado. Solo sirve
  si los releases son públicos; si el repositorio es privado, omitir y avisar por correo.
- Terminado cuando: con una versión nueva publicada, la app lo indica sin bloquear el arranque ni
  fallar sin conexión.

**E9 — Tamaño (P3, M)**
- Qué hacer: en `excludes`, los módulos Qt no usados (`PySide6.QtQml`, `QtQuick`, `QtPdf`,
  `QtVirtualKeyboard`, `QtDataVisualization`, `QtNetwork`) y, con cuidado, los `vtkmodules.vtkIO*`
  y `vtkRendering*` que PyVista no carga para esta app. Medir antes y después.
- Terminado cuando: el instalador baja al menos 30 % y `--smoke-gui` más una exportación a cada
  formato siguen pasando.

**E10 — OpenGL en escritorio remoto (P3, M)**
- VTK necesita OpenGL 3.2. En sesiones RDP y máquinas virtuales (frecuentes en minería) el
  controlador puede no ofrecerlo y la escena queda en negro o la app cae. No verificado.
- Qué hacer: primero solo diagnosticar (E2 lo deja en el log y muestra diálogo). Si aparece el
  caso, incluir `opengl32.dll` de Mesa (llvmpipe) junto al `.exe` como respaldo opcional.
- Terminado cuando: la app abre el demo dentro de una sesión de Escritorio remoto.

### 3.2 Rendimiento

**Mediciones (demo: 136 sondajes, 58 km, grilla 58×58×109 = 366.676 nodos, 1.108 compósitos, 15.255 bloques en dominio)**

| Etapa | Tiempo |
|---|---|
| `python -m geoform --report` completo | 2,0 s |
| importar paquete | 0,9 s |
| `load` (CSV → SQLite) | 0,03 s |
| `GeoModel.build` celda 10 (primera vez / siguientes) | 1,6 s / 0,7 s |
| → `_body_field` (RBF 3D del intrusivo) | 0,50 s de 0,69 s |
| variograma | 0,02 s |
| kriging 15.255 bloques, 24 vecinos | 0,63 s (42 µs/bloque) |
| IDW 12 vecinos, mismos bloques | 0,29 s |
| validación cruzada (300) | 0,05 s |
| pit óptimo | 0,09 s |
| **SGS, 1 realización** | **3,7 s (243 µs/nodo)** |
| envolvente de ley (`grade_shell`, por corte) | 0,9 s |
| mallas de las 6 unidades | 0,14 s |

Escalamiento (datos sintéticos más densos, `synth.generate(spacing=…)`):

| Caso | Modelo | Estimación + pit | RAM máx. |
|---|---|---|---|
| 136 sondajes, celda 10 | 1,6 s | 0,9 s | — |
| 261 sondajes, celda 10 | 2,4 s | 1,0 s | — |
| 565 sondajes (243 km), celda 10 | **13,0 s** | 1,2 s | — |
| 565 sondajes, celda 5 (2,85 M nodos, 127 mil bloques) | 21,5 s | 6,3 s | **3,8 GB** |

RBF thin-plate global (`fit_field`), ajuste + evaluación en 100.000 puntos:

| N puntos | Ajuste | Evaluación | Matriz densa |
|---|---|---|---|
| 1.000 | 0,01 s | 0,35 s | 8 MB |
| 2.000 | 0,03 s | 0,70 s | 32 MB |
| 4.000 | 0,17 s | 1,44 s | 128 MB |
| 8.000 | 1,19 s | 2,96 s | 512 MB |
| 8.000 con `neighbors=64` | 0,00 s | 4,33 s | — |
| 50.000 con `neighbors=64` | 0,01 s | 4,34 s | — |

Kriging local (5.000 muestras): 42 µs/bloque constante → 100.000 bloques en 4,2 s. IDW actual:
77 µs/bloque (más lento que el kriging). Prototipo de kriging por lotes con la misma matemática:
100.000 bloques en **1,49 s** (2,8×), diferencia máxima con el actual 2·10⁻¹⁴.

**Dónde está el cuello de botella real**

1. `geomodel.py:63-70` `fit_field` → `RBFInterpolator` global: memoria O(N²), ajuste O(N³),
   evaluación O(M·N). Lo llama `_body_field` (`geomodel.py:164-181`) con una muestra cada 10 m de
   **todos** los sondajes (`hole_samples`, `geomodel.py:27-47`): 5.868 puntos en el demo, 24.481
   con 565 sondajes. Con ~40.000 puntos la matriz pesa ~13 GB: un proyecto real mediano
   (unos 400 km perforados) **no corre** en un PC de 16 GB. Este es el único límite duro.
2. `estimation.py:351-364` SGS: bucle Python por nodo y por realización. 127 mil bloques × 100
   realizaciones ≈ 50 minutos.
3. `kriging.py:96-110` y `:152-172`: bucle Python por bloque, y el kriging está **escrito dos
   veces** (con y sin varianza). `classify` (`estimation.py:307`) lanza una segunda pasada.
4. `kriging.py:15-21` IDW: fuerza bruta O(M·N) con `np.linalg.norm` sobre todas las muestras por bloque.
5. `project.py:90-102`: cualquier cambio de parámetro recalcula todo, también el modelo geológico
   cuando solo cambió el método de estimación.

No son cuello de botella: variograma, pit (flujo máximo de SciPy), desurvey, contactos 2.5D
(pocos puntos), marching cubes (VTK).

**R1 — RBF local sobre un umbral (P1, S)**
- Qué hacer: en `fit_field`, pasar `neighbors=64` a `RBFInterpolator` cuando `len(pts) > 3000`
  (bajo ese tamaño el global es más rápido y exacto). Aplicar lo mismo a `topo_field`
  (`geomodel.py:88`) si no hay DEM. Dejar el comentario `# ponytail:` con el umbral. Ya figuraba
  en Pendientes de `PROYECTO.md`.
- Terminado cuando: el caso de 565 sondajes a celda 10 baja de 13 s a menos de 5 s, el `demo()` de
  `geomodel` mantiene acierto > 85 %, y una prueba con 50.000 puntos no supera 2 GB.

**R2 — Kriging por lotes en una sola función (P2, S)**
- Qué hacer: reemplazar `ordinary_kriging_3d` y `ordinary_kriging_3d_variance` por una sola con
  `return_variance=False`: `tree.query` de todos los bloques de una vez, armar las matrices
  `(B, k+1, k+1)` y resolver con `np.linalg.solve` en trozos de 20.000. Borra ~60 líneas
  duplicadas. `domain_block_model` pide estimación y varianza en una pasada y se la entrega a
  `classify`.
- Terminado cuando: 100.000 bloques con 24 vecinos en menos de 2 s y el resultado coincide con el
  actual a 1·10⁻⁹ en el `demo()` de `kriging`.

**R3 — IDW vectorizado (P2, S)**
- Qué hacer: `d, idx = cKDTree(xyz).query(targets, k)` y pesos con operaciones de arreglo. Cinco
  líneas en lugar del bucle.
- Terminado cuando: 100.000 bloques en menos de 0,5 s y pasan los asserts de `kriging.demo()`.

**R4 — No recalcular el modelo geológico sin necesidad (P2, S)**
- Qué hacer: en `Project.build`, guardar la porción de `cfg` que afecta a `GeoModel`
  (estratigrafía, intrusivos, vetas, fallas, celda, picks, volúmenes, drift, anisotropía,
  refinamiento) y saltar `GeoModel(...).build()` si no cambió. Unas 8 líneas; es la versión
  mínima de la «actualización incremental» de Pendientes.
- Terminado cuando: cambiar solo `method` o `topcut` en Parámetros no vuelve a mostrar
  «Modelo geológico: …» en la consola.

**R5 — SGS (P3, M)**
- Qué hacer, por orden: (1) consultar los vecinos de datos de todos los nodos en una sola llamada
  antes del bucle; (2) repartir realizaciones con `concurrent.futures.ProcessPoolExecutor`
  (requiere `multiprocessing.freeze_support()` en `entry_point.py` para PyInstaller);
  (3) numba **solo** si alguien usa de verdad más de 50 realizaciones: es una dependencia pesada
  (LLVM) y complica el empaquetado.
- Terminado cuando: 20 realizaciones sobre 100.000 nodos en menos de 5 minutos.

**R6 — Memoria de la grilla (P3, S)**
- `GeoModel.build` guarda un arreglo `float64` por unidad, por bloque de falla y por superficie
  (`geomodel.py:274-318`). Guardarlos en `float32` reduce a la mitad el pico de 3,8 GB medido.
- Terminado cuando: el caso de celda 5 queda bajo 2 GB sin cambiar volúmenes más de 0,1 %.

**pybind11 / C++: no se justifica.** Tras R1–R3, el tiempo queda en LAPACK, pythran (SciPy) y VTK,
que ya son código nativo. Reconsiderar solo si un proyecto real supera el millón de bloques con SGS.

### 3.3 Robustez y calidad

**Pruebas existentes.** 14 módulos con `demo()` y asserts, todos pasan aquí (el más lento,
`project`, 8,5 s), más `tests/test_db_import.py` y `tests/test_scenarios.py` (8 escenarios contra
verdad conocida). No hay pruebas con datos reales sucios ni de la GUI más allá de `--smoke-gui`
(no ejecutado en esta revisión para no abrir ventanas). El CI solo corre 3 (`build.yml:21-23`).

**Q1 — Covarianza esférica mal escrita (P1, S) · error de cálculo**
- Evidencia: `kriging.py:53` usa `0.5 * (h/range_) ** 2`; el modelo esférico lleva **cubo**
  (`estimation.py:59` lo tiene bien). Medido con alcance 200: en h = 50, 100, 150 m el código da
  0,656 / 0,375 / 0,156 y lo correcto es 0,633 / 0,313 / 0,086. El kriging de bloques usa una
  función que no es el modelo que se ajustó ni el que se informa, y que no es garantizadamente
  definida positiva.
- Además `Variogram.kriging_kwargs` (`estimation.py:224-228`) no pasa `model_type` (siempre se
  estima con esférico aunque el variograma sea otro), ignora las estructuras anidadas y entrega
  la anisotropía dos veces (`aniso=` y `aniso_ratios=`, que `kriging.py:76-78` aplica ambas). Hoy
  no se nota porque `project.py:121` siempre crea el variograma isótropo.
- Qué hacer: ahora, cambiar `** 2` por `** 3` en `kriging.py:53` (una línea). Al hacer R2, que el kriging reciba directamente `vario.cov` (ya existe, `estimation.py:230-237`)
  y las coordenadas transformadas, como hace `sgs`. Con eso se pueden borrar `_cov_model` y
  `_transform_aniso`.
- Terminado cuando: un assert en `kriging.demo()` compara la covarianza usada con
  `sill - spherical(h)` y la curva ley-tonelaje del demo se vuelve a registrar en la bitácora.

**Q2 — Clasificación Medido/Indicado/Inferido (P1, S) · error de cálculo**
- Evidencia: `estimation.py:307` pide la varianza de kriging con `np.zeros(len(xyz))` como
  valores; `kriging.py:137-138` detecta «campo constante» y devuelve varianza **cero** para todo.
  `estimation.py:313-318` cuenta índices únicos de muestras, no sondajes: siempre da el máximo.
  Resultado: la clasificación depende solo de la distancia a la 3ª muestra. El demo reporta
  39,7 Mt Medido, 1,5 Mt Indicado y 0 Inferido. `estimation.py:293` además usa la varianza de la
  coordenada X como respaldo de la meseta.
- Qué hacer: usar la varianza que entrega la pasada única de R2; pasar `hole_ids` (ya los
  devuelve `domain_composites`, `estimation.py:32`) y contar sondajes distintos por bloque.
- Terminado cuando: un `demo()` con dos sondajes muy muestreados y un bloque lejano clasifica ese
  bloque como Inferido, y la varianza relativa no es cero en todos los bloques.

**Q3 — Geometría de sondajes con datos incompletos (P1, S) · error silencioso**
- Evidencia (verificado ejecutando): un sondaje sin filas en surveys queda con todos sus
  intervalos en el collar (`model.py:12-23`: profundidad 100 → `[0, 0, 0]`); un sondaje cuyo último
  survey está a 50 m ubica lo que hay a 100 m en los 50 m. `app.py:25-26` lee `azimuth`/`dip` del
  collar pero nadie usa `max_depth`. Un intervalo cuyo `hole_id` no está en collars lanza
  `KeyError 'X'` (`geomodel.py:35`).
- Qué hacer: en `hole_path`, si no hay surveys usar azimut/dip del collar, y siempre extender el
  último tramo hasta la profundidad pedida (extrapolación recta). En `load_project`, validar que
  todo `hole_id` de surveys/intervals/assays exista en collars y avisar con nombre de archivo.
- Terminado cuando: asserts nuevos en `model.demo()` para los dos casos y un mensaje claro para el
  sondaje huérfano.

**Q4 — Importador CSV para archivos reales (P1, M)**
- Evidencia (verificado): `csv_importer.py:11` abre solo `utf-8-sig` → un CSV guardado por Excel
  en español con «ñ» da `UnicodeDecodeError`; `:12` `DictReader` con separador por defecto → un CSV
  con `;` da «faltan columnas ['hole_id', 'x', 'y', 'z']»; `:30` `float(v)` rechaza `1000,5`.
  Los nombres de columna son fijos (`hole_id`, `from_depth`, `to_depth`…); las bases reales usan
  `BHID/HOLEID`, `EAST/NORTH/RL`, `FROM/TO`, `AT`. `topography.py:10` abre el DEM con la
  codificación del sistema.
- Qué hacer, todo en `_rows` y `_num` (stdlib): probar `utf-8-sig` y caer a `cp1252`; separador con
  `csv.Sniffer` acotado a `,;\t`; si el separador no es coma, tratar la coma como decimal; un
  diccionario de alias de encabezados. Mantener los mensajes con archivo y fila. Sin pandas.
- Terminado cuando: `tests/test_db_import.py` importa un juego Latin-1 con `;`, decimal coma y
  encabezados `BHID;EAST;NORTH;RL` y obtiene los mismos valores que el juego canónico.

**Q5 — Acciones de la GUI sin protección (P2, S)**
- Evidencia: `gui.py:762-766` (`Project.open`), `:791-799` (exportar, además en el hilo de la
  interfaz), `:283-304` (`_built`: render y pestañas) y `:967-990` (`apply`: `float()` sobre texto
  de la tabla de fallas y de `ratios`, que falla con coma decimal, `:975-976`, `:985`) no tienen
  `try`. Con E2 ya no serán silenciosos; aquí se trata de dar un mensaje útil y no dejar la
  ventana a medio dibujar.
- Qué hacer: un decorador de 6 líneas que muestre `QMessageBox.warning` y registre la traza,
  aplicado a los slots de acciones; en `apply`, `.replace(",", ".")` antes de `float`.
- Terminado cuando: escribir `70,5` en el manteo de una falla funciona, y exportar a una carpeta
  de solo lectura muestra un aviso en vez de no hacer nada.

**Q6 — Pruebas en CI (P2, S)**
- Qué hacer: en `build.yml`, correr el bucle completo de `demo()` del README en Windows y, tras
  PyInstaller, `dist\GeoForm\GeoForm.exe --smoke-gui`. No hace falta pytest.
- Terminado cuando: un error en cualquier `demo()` o un `.exe` que no arranca hace fallar el build.

**Q7 — Exportación en Windows (P3, S)**
- Evidencia: `export.py:18`, `:35`, `:63` abren sin `encoding` (en Windows sale `cp1252`, mientras
  el reporte `:172` sale UTF-8); `export.py:140-158` usa el nombre de la unidad o la falla como
  nombre de archivo: una litología «Brecha/Dique» o «Qz:Ser» falla en Windows.
- Qué hacer: `encoding="utf-8"` (CSV con `utf-8-sig` para que Excel lo abra bien) y limpiar
  `\/:*?"<>|` del nombre.
- Terminado cuando: exportar un proyecto con una unidad llamada `Brecha/Dique ñ` genera todos los archivos.

**Q8 — Documentación veraz (P3, S)**
- `README.md:75-81` (empaquetado) y `COMPARATIVE_REPORT.md` (da por hechos FastRBF,
  `sqlite_backend.py`, `validation.py`, kriging simple/universal; `PROYECTO.md:63` ya lo advierte)
  no describen el código actual. Corregir o borrar el informe.
- Terminado cuando: ningún documento del repositorio menciona archivos o funciones inexistentes.

Otros puntos revisados sin acción: el pit convierte valores a `int32` (`pit.py:61-68`, `:80-81`),
suficiente mientras el valor de un bloque dividido por 100 quepa en 2·10⁹; las fuentes caen a
Segoe UI en Windows (`theme.py:21-23`), no es necesario incluir Inter.

### 3.4 Brechas funcionales frente a Leapfrog (solo las que frenan a un usuario real)

1. **F1 (P2, M) — La estimación de leyes es siempre isótropa y el variograma no se puede editar.**
   `project.py:121` crea `Variogram(xyz, vals)` sin anisotropía; `estimation.py:122-127` calcula
   los experimentales horizontal y vertical pero ajusta solo el omnidireccional; el parámetro
   `anisotropy` del proyecto solo afecta a los RBF geológicos. No hay forma de fijar pepita,
   meseta y alcances a mano, que es lo primero que hace un geólogo de recursos. Hacer: clave
   `variogram` en `cfg` (modelo, pepita, meseta, alcances, rumbo/inmersión) editable en la pestaña
   Variograma; si está vacía, autoajuste. Terminado cuando: cambiar el alcance en la pestaña
   cambia la curva ley-tonelaje.
2. **F2 (P2, S) — Leyes en tabla ancha.** `csv_importer.py:76` exige una fila por elemento
   (`element`, `value`); los laboratorios entregan una columna por elemento (Cu, Mo, Au…). Hacer:
   si no hay columna `element`, tratar cada columna numérica extra como un elemento. Terminado
   cuando: un CSV `hole_id,from,to,Cu,Mo` permite elegir Cu o Mo en Parámetros.
3. **Importación con datos reales** — cubierta por Q3 y Q4; es la brecha número uno en la práctica.
4. **F3 (P3, S) — Proyectos transportables.** Un proyecto nuevo guarda rutas absolutas del diálogo
   (`gui.py:854-855`, `project.py:59-68`): no se puede copiar a otro PC. Hacer: al guardar,
   `os.path.relpath` para los archivos que estén bajo la carpeta del proyecto.
5. **F4 (P3, L) — Geología** — fallas curvas, pliegues volcados, exportación de bloques a
   Surpac/Datamine: ya están en Pendientes de `PROYECTO.md`; no adelantar hasta que un proyecto
   real lo pida.

Fuera de alcance por ahora: lenguaje de cálculos, equivalente a Central, sub-bloques, mallas adaptativas.

## 4. Hoja de ruta

**Fase 1 — Instalable mínimo (≈ 1 semana).** E1, E2, E3, E4, E5 y Q1 (es una línea y cambia
resultados). Resultado: `GeoForm-Setup-0.2.1.exe` sin firma, instalación por usuario, abre el
demo, asocia `.geoform`, y cualquier error deja diálogo y log. Requiere una máquina o VM con
Windows 10/11 limpio para probar.

**Fase 2 — Confiable con datos reales (≈ 1–2 semanas).** Q2, Q3, Q4, R1, Q5, Q6, F2. Resultado: una
base de sondajes exportada de Excel/acQuire entra sin editarla a mano, un proyecto de cientos de
sondajes calcula sin agotar la memoria, y la clasificación de recursos significa lo que dice.

**Fase 3 — Fluidez y entrega a terceros (≈ 1–2 semanas).** R2, R3, R4, E6, F1, E7 (si se va a
distribuir fuera del equipo), Q7, Q8, F3.

**Fase 4 — Según demanda.** E8, E9, E10, R5, R6, F4.

## 5. Riesgos

- **Build Windows no verificado.** El spec actual nunca se probó en Windows y el parche de VTK
  puede comportarse distinto allá. Mitigación: E1 es lo primero; no avanzar con el instalador sin
  un `--smoke-gui` verde en Windows limpio.
- **Antivirus y SmartScreen sin firma.** Puede bloquear en equipos corporativos. Mitigación:
  onedir, sin UPX, instalador por usuario, SHA-256 publicado; presupuesto de firma en fase 3.
- **OpenGL en RDP o VM.** Puede impedir la escena 3D en equipos de faena. Mitigación: E2 lo
  diagnostica; E10 si ocurre.
- **Corregir Q1 y Q2 cambia cifras ya reportadas** (ley-tonelaje, categorías, pit). Mitigación:
  anotar en la bitácora los valores antes y después con el demo.
- **RBF local (R1) no es idéntico al global**: puede dejar pequeñas discontinuidades entre
  vecindarios. Mitigación: umbral de 3.000 puntos (los proyectos chicos siguen exactos) y
  comprobar el acierto litológico con `tests/test_scenarios.py`.
- **Versiones sin fijar.** `pyproject.toml:10-18` no acota versiones; un `pip install` en el CI
  puede traer un VTK o PySide6 nuevo que rompa el empaquetado. Mitigación: un
  `requirements-build.txt` congelado con las versiones de este `.venv` y usarlo en `build.yml`.
- **Licencias.** PySide6 es LGPL: el modo onedir (DLL de Qt reemplazables) es compatible; no pasar
  a onefile ni enlazar estático. Incluir el aviso de licencias de terceros en el instalador.
- **Tamaño del instalador** (cientos de MB por VTK): molesto en faena con mala conexión, no
  bloqueante. Mitigación: E9.
