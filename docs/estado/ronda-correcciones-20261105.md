# Plan y estado de ronda: corrección de equidad DDI

## Objetivo alcanzable

Corregir la definición operativa de reducción de brecha DDI, verificarla con pruebas de regresión, recalcular desde rasgos cacheados y lector fijo reajustado y reconciliar documentación. Revisar semánticamente todos los archivos sueltos también es requisito de cierre. La limitación de rutas largas se resolvió durante la ronda; inventario expandido de 2.783 entradas, 95 modificados y 1 borrado preexistente. La revisión completa sigue en curso.

El lector DDI se reajustó con regresión logística sobre rasgos cacheados; no hubo entrenamiento nuevo del encoder. La cadena de configuración está preparada localmente, pero espera receipts COMPLETE. No se lanzó training ni se desplegó esta cadena. Sin commit/push.

## Tareas y dependencias

| Orden | Tarea | Dependencia | Criterio de cierre |
|---|---|---|---|
| 1 | Fijar raíz Git y registrar hashes de script, tests, datos predictivos y docs | — | Raíz del repositorio correcta y entradas del recálculo identificadas. |
| 2 | Distinguir diferencia firmada de cambio en valor absoluto | 1 | Métrica de estrechamiento usa `abs(gap_treated)-abs(gap_control)`; lectura no implica mejora si baja sensibilidad de un grupo. |
| 3 | Pruebas de regresión: brecha inicial negativa, positiva, cruce de cero, igualdad y entradas inválidas | 1 | Pruebas fallan antes y pasan tras el cambio. |
| 4 | Recalcular bootstrap con predicciones/cache existentes | 2–3 | Sin reentrenar encoders ni sobrescribir evidencia fuente; regenerar en `ddi_tone_gap.v2.json` (salida exclusiva) y registrar hashes, estimación e IC absoluto junto con sensibilidad por grupo.  |
| 5 | Sincronizar docs 65 y auditoría con código/salida | 4 | Cada cifra y etiqueta coincide; corrección auditada por agente principal después de revisión delegada. |
| 6 | Revisión semántica individual de TODOS los cambios y no rastreados | 1–5 | Cada archivo tiene propósito, origen, coherencia y destino; documentos, scripts, datos y archivos fuera del flujo habitual se abren y revisan; ilegibles se enumeran como deuda. |
| 7 | Validación final | 2–6 | Tests pertinentes, docs y estado Git reconciliados; cambios ajenos preservados. |

**Primera tarea:** inspección de entradas y fijación de raíz. Este documento define tareas; no acredita que estén completadas.

## Bloqueo conocido de cobertura

Inventario expandido con `git -c core.longpaths=true`: 2.783 entradas incluyendo archivos modificados, no rastreados y un borrado preexistente; sin avisos de rutas largas. La revisión semántica de todos sigue pendiente. El agente principal examinó los primeros 12 sueltos de raíz: hay artefactos UIAutomation/Vensim ajenos, `test_screen.ps1` roto y helpers remotos/evaluación con efectos laterales. No generalizar esa muestra a las 2.783 entradas.

## Estado heredado a verificar en esta ronda

PAD→DDI sensibilidad clara−oscura: −0,156037→−0,093537. Cambio firmado puntual +0,0625; cambio absoluto puntual −0,0625. La menor disparidad se obtiene con caída de sensibilidad oscura 31/48→28/48 y clara constante 24/49. Recálculo nuevo: cambio absoluto medio −0,049072, IC95 [−0,130449;+0,062500], 85,5% narrowing. El IC cruza cero; sin mejora confirmada. Sensibilidad oscura cae 31/48→28/48.

- [x] Plan y criterios definidos.
- [x] Identificar entradas y hashes actuales (recibo `entradas-y-preparador-actuales.json`).
- [x] Ejecutar tests de regresión contra el árbol real.
- [x] Recalcular bootstrap sin entrenamiento de encoders.
- [x] Documentar salida corregida y revisar cambio del agente.
- [ ] Completar revisión semántica de cambios y no rastreados.
- [ ] Verificar y conciliar estado final.


Salida fuente: `/home/jovyan/work/ddi-20261105/ddi_tone_gap.v2-round-20261105.json`.
Copia versionable: `evidencia-auditoria-20261105/ddi-v2-round-result.json`.
Agente principal cotejó igualdad semántica JSON; SHA remoto
`728b44424545eee9b9291c9cfdbe52b1609d40ddee43b980d6d5366624e0614f`.
Seis regresiones y Ruff pasan. Enlaces documentales y `git diff --check` pasan.

## Dependencias restantes

- Preparador y cadena local implementados; generar la configuración real solo después de confirmar control/dosis COMPLETE;
  criterio: construcción válida y sin borrados, pruebas negativas ante salida parcial,
  revisión previa a cualquier despliegue. No se desplegó ni relanzó remoto todavía.
- Revisar individualmente todas las entradas de `evidencia-auditoria-20261105/revision-semantica-en-curso.json`.
  Hashes, sintaxis y nombres no equivalen a semántica. Los 115 juicios de raíz y 11 lecturas documentales delegadas están
  registrados; restantes pendientes. El objetivo global sigue abierto.

## Preparación local del brazo sin constancia de color

Revisados en staging: `scripts/prepare_tone_nocc_config.py`, `tests/test_prepare_tone_nocc_config.py` y `cluster/tone-contrast-runtime/prepare_nocc_chain.sh`. El preparador solo crea configuración si ambos recibos dicen COMPLETE y 6.000 pasos; coteja parámetros efectivos del control, campos de tratamiento, wrapper, manifiestos, multiplicador LR y destinos nuevos. Escribe de forma exclusiva para no sobrescribir. El shell espera los receipts y llama al preparador; no ejecuta el trainer. Todavía no hay configuración real porque control y dosis no estaban COMPLETE en el último corte reportado (15:41 UTC). Diez tests, Ruff y `bash -n` pasan según el agente principal. DDI reajustó lector logístico con rasgos cacheados; no se reentrenó el encoder ni se lanzó SSL.

## Avance posterior verificado

Corte SSH 15:52 UTC: dosis w0,1 COMPLETE/6000 (hash de backbone en recibo); control sin constancia paso5350/sin result.json. Cadena original PID1830160 ya no aparece y log termina SyntaxError en Path(/launch_tono_s42.json); no se relanzó. Preparación sucesora local no desplegada ni lanzada.

Cobertura semántica registrada: 138 entradas, de 5336 inventariadas al ampliar alcance a archivos ignorados y commits recientes. Incluye lectura recuperada del doc54 borrado, cotejado con doc57. El resto permanece pendiente; inventario no equivale a revisión. 2412 artefactos ignorados incluyen capturas, imágenes y caches; ninguno se considera revisado por extensión.

## Preparación real verificada al 2026-11-05, 16:01 UTC

Ambos prerrequisitos terminaron COMPLETE/6000. Se creó únicamente
`/home/jovyan/work/source-fit-revision-20261104/launch_tono_nocc_s42.reviewed.json`,
SHA256 `d4f45bdb5b501e9a26cefc734b9744af2a1a45cdf80cdaa131ed9d859add70fc`.
Se verificaron hashes de los dos backbones contra sus recibos y el hash de
resolved-params. El gate de configuración admite exactamente los cinco campos
del tratamiento. No existía el directorio tratado en esa captura; esta acción
no ejecutó trainer. Los gates de recursos y runtime al lanzar siguen sin ejecutar.
Recibo: [preparación verificada](evidencia-auditoria-20261105/nocc-preparacion-verificada.json).

Correcciones documentales adicionales revisadas por el principal: doc64 ya no
llama cambio ITA realizado a la dosis nominal ni interpreta su cociente con
70,117 como porcentaje entregado; README de fragmentación conserva tabla y
predeclaración, pero anota que forma no exculpa máscaras incorrectas. Aplicación
con comparación de SHA inicial y conservación de todas las tablas.

La revisión de cachés no ejecutó sus módulos: comparó objetos de código con la
compilación actual (incluida reescritura pytest). 889 coinciden con fuente,12
son obsoletos y2sonhuérfanos. Los primeros se registran como artefactos derivados,
no como validación científica de sus fuentes; el código huérfano sigue pendiente.
