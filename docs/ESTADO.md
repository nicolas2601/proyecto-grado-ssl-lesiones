# ESTADO — único corte vivo del proyecto

Corte: 2026-11-05, 13:48 Bogotá. Este archivo es el punto de entrada actual.
Los demás estados, checkpoints y reportes son cortes históricos de su fecha.
El estado anterior se conserva [íntegro](estado/ESTADO-anterior-al-corte-20261105.md).
No confundir las fases de organización de este encargo con los objetivos científicos.

## Línea actual y límites

La investigación activa integra segmentación semisupervisada DermLIP-SLIC,
máscaras del teacher 026, representación SSL y lectura de clasificación.
El lote semisupervisado 026–031 se liga al pool source-disjoint v3 por recibos
de identidad; la independencia completa por paciente sigue sin acreditarse.
El árbol preparado `experiments/023-ph2-ima100-prepared-20261028` es antecedente,
no sinónimo del lote posterior. [Procedencia observada](estado/evidencia-auditoria-20261105/semisupervisada-procedencia-remota.json).

La línea no supervisada existente se conserva intacta. V7 de clasificación es
referencia histórica de otro protocolo, no baseline intercambiable con la campaña
posterior. V7 del segmentador y v7 del clasificador no nombran el mismo artefacto.
La selección final del entregable de tesis continúa abierta en [doc 61](61-decision-entregable-algoritmo.md).

## Resultados respaldados y cifras

Toda cifra científica de este corte remite a [CIFRAS.md](CIFRAS.md):

- DDI: F1–F4. La reducción puntual de disparidad viene con pérdida de sensibilidad
  oscura; el intervalo del cambio absoluto cruza cero. No confirma mejora de equidad.
- Contraste tonal sobre clasificación: F7–F8. Resultado negativo en PAD de esta
  configuración; HAM no excluye cero. No refuta CIRCLe original ni todas las variantes.
- Medibilidad ITA: F5–F6. Asociación por imagen y concordancia condicional, no
  mecanismo causal ni replicación independiente acreditada.
- Preparación de ablación sin constancia: F9. El gate de configuración pasó en
  el recibo de preparación. Ese recibo no certifica gates de recursos/runtime.

Dosis Lab nominal y métricas v7 se consultan en sus fuentes históricas hasta
registrar el artefacto exacto que corresponda al contraste solicitado. No copiar
cifras heredadas ni mezclar protocolos.

## Ejecución observada, separada de preparación

En la consulta SSH del corte existe un trainer activo usando
`launch_tono_nocc_s42.reviewed.json`. Fue iniciado fuera de esta tarea; no lo
lanzamos, modificamos ni reiniciamos. No hay resultado final acreditado en este
corte ni constancia recuperada de gates de recursos/runtime de ese lanzamiento.
[Observación de proceso y último scalar](estado/evidencia-auditoria-20261105/estado-runtime-consulta.txt).

No usar el aviso anterior «trainer no lanzado» como estado vivo: sólo describía
la acción de preparación registrada en F9. Cualquier nueva operación exige comprobar
su estado y gates; no duplicar este entrenamiento.

## Encargo de organización: avance real

| Fase | Estado | Evidencia / siguiente acción |
|---|---|---|
| Clasificación inicial | Ejecutada sobre snapshot, sin juicio | [cubos](estado/evidencia-auditoria-20261105/cubos.json); no inventario eterno |
| Reglas de exclusión | Cerrada sobre ese snapshot, excepciones explícitas | [excepciones](estado/evidencia-auditoria-20261105/excepciones-cubo-a.md), [comprobación](estado/evidencia-auditoria-20261105/cubo-a-cierre.json) |
| Procedencia | Cruce local/remoto ejecutado; divergencias/deuda abiertas | [cruce ampliado](estado/evidencia-auditoria-20261105/proveniencia-local-ampliada.json), [divergencias](estado/evidencia-auditoria-20261105/divergencias.json) |
| Juicio individual | Parcial, no cerrado | [fichas C](estado/evidencia-auditoria-20261105/fichas-cubo-c.json); revisar pendientes, no decidir por extensión |
| Consolidación documental | Este corte y registro de cifras creados; cierre global pendiente | completar juicio y registrar cualquier cifra adicional con fuente exacta |

Los huérfanos del cruce sólo carecen de vínculo en el conjunto de recibos buscado:
no son descartables por esa etiqueta. Los acreditados coinciden con una identidad;
no quedan científicamente validados. Las divergencias históricas no son por sí
solas corrupción: deben cotejarse con la revisión que se esperaba reproducir.

## Prioridades para continuar

- Resolver fichas C pendientes y deltas de divergencias sin modificar código de
  la línea no supervisada, entrenamiento, gates ni pretrain.
- Determinar procedencia del último paquete semisupervisado: existe árbol y
  parches posteriores; no hay ZIP en la raíz remota examinada. No afirmar que
  se identificó el «último ZIP subido» ni volver a enviar paquetes de octubre.
- Registrar resultado de la ejecución activa cuando exista y conservar su
  procedencia. No ajustar retrospectivamente con el resultado que aparezca.
- Mantener [índice documental](README.md), cifras y este corte sincronizados.

Nada se elimina. Capturas operativas, cachés y paquetes de transporte antiguos
quedan fuera del versionado por reglas; no se inspeccionan individualmente como
si fueran ciencia nueva. Fuentes/recibos/entregables importantes permanecen visibles.
Sin commit ni push. [Checkpoints de fases](progress/encargo-codex-20261105.md).
