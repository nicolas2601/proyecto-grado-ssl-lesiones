# Encargo para Codex — 2026-11-05

Trabajo acotado, en paralelo a la linea de experimentos. No toca configuraciones
de entrenamiento, gates ni codigo de `src/dermssl/pretrain/`.

## Prioridad 1 — `chain_tono_nocc.sh` (ya NO bloquea el lanzamiento de esta noche)

SHA del archivo leido: `4ef290bd5ebb0f5b6a7673fa6994129723b9e1114f7506f1fdcd9bf30d733437`.

Tres defectos confirmados por la auditoria del 2026-11-05:

1. `ast.parse` del fragmento Python falla en `Path(/launch_tono_s42.json)` — falta
   el entrecomillado del literal de ruta.
2. Espera *existencia de `result.json`* en vez de *estado COMPLETE*. Un
   `result.json` parcial lo haria avanzar sobre una corrida incompleta.
3. Contiene un borrado recursivo posterior. En un script que ya demostro que no
   parsea bien, un borrado recursivo es el camino directo a perder una corrida.

Criterio de aceptacion: `bash -n` pasa; `ast.parse` del fragmento Python pasa;
prueba negativa ante `result.json` parcial (no debe avanzar); cero borrados
recursivos. No desplegar ni ejecutar: entregar el diff.

Nota de alcance: los dos prerrequisitos (`ctrl_nocc_s42_6000` y
`tono_026_w01_s42_6000`) ya estan COMPLETE/6000 y la configuracion sucesora ya
existe (`launch_tono_nocc_s42.reviewed.json`, SHA
`d4f45bdb5b501e9a26cefc734b9744af2a1a45cdf80cdaa131ed9d859add70fc`). El
encadenador se repara por higiene, no porque bloquee el lanzamiento.

## Prioridad 2 — Limpieza de las 4.202 entradas pendientes

El criterio actual ("cada archivo tiene proposito, origen, coherencia y destino"
sobre 4.202 entradas) no converge. Cambiar la unidad de trabajo: particionar por
decidibilidad, no por directorio.

### Fase 0 — Clasificacion automatica, sin juicio

Script que recorre las 4.202 y asigna cubo. Salida:
`evidencia-auditoria-20261105/cubos.json` con conteo por cubo.
Cierre: toda entrada tiene exactamente un cubo.

### Fase 1 — Cubo A: decidible por regla

Caches, `.pyc`, capturas, `.zip`, `scratch_*`, `.playwright-mcp/`,
`v8-validation-f1dc0d2.tar`. Se resuelven escribiendo reglas de `.gitignore` mas
una lista de excepciones explicitas. **No abrir estos archivos uno por uno.**
Entrega: reglas, diff del `.gitignore`, lista de excepciones con motivo escrito.
Cierre: `git status --short` deja de listarlos; ninguna excepcion sin motivo.

### Fase 2 — Cubo B: decidible por procedencia

Todo lo que tiene hash en un recibo o manifiesto. Script que cruza el arbol
contra `evidencia-auditoria-20261105/*.json` y los recibos del cluster, y
clasifica en tres: **acreditado** (hash coincide), **huerfano** (no aparece en
ningun recibo), **divergente** (aparece pero el hash no coincide). Solo los
divergentes suben a revision humana.
Cierre: cero entradas sin clasificar; lista de divergentes con su delta.

### Fase 3 — Cubo C: requiere juicio

Lo que queda. Expectativa: decenas, no miles. Lectura individual con ficha:
proposito, origen, destino, decision (conservar / versionar / descartar /
preguntar).

### Fase 4 — Concentrar la fuente de verdad

- `docs/ESTADO.md` como unico corte vivo.
- Crear `docs/CIFRAS.md`: una fila por cifra viva del proyecto, con columnas
  `cifra | valor | dueno (archivo) | hash del JSON fuente | corrida y fecha |
  estado`, mas una seccion de **cifras retiradas**. Generaliza al proyecto la
  tabla que `docs/63` ya tiene para ITA.
- Indice de `docs/` completo hasta el 65; documentos superados marcados.

Cierre: ninguna cifra del informe sin dueno en `CIFRAS.md`.

## Reglas de trabajo, no negociables

- **Nada se borra.** Se clasifica y se reporta. El borrado es decision de Pau.
- **Checkpoint al cerrar cada fase**, no al final: commit atomico + comando que
  pasa + linea en `docs/progress/`.
- **Lo ilegible se enumera como deuda**, no se omite ni se adivina.
- **Cobertura declarada siempre.** "Revisado sin hallazgos", "no aplica" y "no
  revisado" son tres cosas distintas; confundirlas es el error mas caro.
