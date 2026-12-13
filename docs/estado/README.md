# Contratos de sesion

> **Reconciliación actual:** [auditoría de commits, memorias y clúster del
> 2026-11-05](auditoria-claude-20261105.md). Las filas de contratos conservan
> los estados registrados por sus autores; no equivalen a procesos vivos.
> Antes de reutilizar una conclusión del cierre del 5 de noviembre, consultar
> sus correcciones sobre DDI, dosis nominal y límites causales.

Canal de entrada y salida de cada sesion trabajadora, segun [SESIONES.md](../SESIONES.md).
La sesion maestra escribe el contrato; la trabajadora lee **solo su archivo** y completa el
bloque Reporte al terminar.

El formato esta definido en `SESIONES.md`. La seccion **Fuera de alcance** es obligatoria: sin
ella la sesion expande la tarea.

## Las dos vias

Ver `docs/ESTADO.md`, seccion «Las dos vias de trabajo».

- **Via A, documentacion**: produce el paper y la tesis. **Congelada** mientras siguen las
  pruebas. Solo admite material cerrado.
- **Via B, investigacion**: produce decisiones y configuraciones. Admite lo provisional, siempre
  marcado como tal. Todos los contratos de abajo son via B.

## Contratos activos

| Contrato | Via | Sesion | Estado | Reporte |
|---|---|---|---|---|
| [app-ux-producto.md](app-ux-producto.md) | B | Producto y experiencia de la app desplegada | Abierto 2026-10-30 | `app-ux-producto.reporte.md` |
| [app-tecnica-contrato.md](app-tecnica-contrato.md) | B | Contrato tecnico app ↔ servicio de inferencia | Abierto 2026-10-30 | `app-tecnica-contrato.reporte.md` |
| [config-modelos-investigacion.md](config-modelos-investigacion.md) | B | Proximas configuraciones de modelo y diseno del pipeline | Abierto 2026-10-30 | `config-modelos-investigacion.reporte.md` |
| [seg-imapp-holdout.md](seg-imapp-holdout.md) | B | Consolidar segmentacion 24-28 oct y dejar ejecutable el holdout IMA++ | Abierto 2026-10-30 | `seg-imapp-holdout.reporte.md` |
| [seg-mascaras-026-pipeline.md](seg-mascaras-026-pipeline.md) | B | Mascaras del teacher 026 sobre las 2.662 de desarrollo y brazo B listo para el lector | Abierto 2026-11-02 | bloque Reporte del propio contrato |
| [clf-contraste-ab-corridas.md](clf-contraste-ab-corridas.md) | B | Reproducir A0 con nuestra invocacion de los CLI del lector y medir el brazo B | A0 reproducido 2026-11-02; bloqueo de recibo de B resuelto 2026-11-03; la medicion de B pasa a `clf-medicion-completa-a0-b-t.md` | bloque Reporte del propio contrato |
| [clf-brazo-t-normalizacion-tonal.md](clf-brazo-t-normalizacion-tonal.md) | B | Medir el brazo T con referencia tonal ajustada por fold de entrenamiento | Abierto 2026-11-02 | bloque Reporte del propio contrato |
| [clf-medicion-completa-a0-b-t.md](clf-medicion-completa-a0-b-t.md) | B | Rejilla completa de B con pareado por encoder/semilla, y protocolo de seleccion y confirmacion unica sobre holdout | Medido 2026-11-03: B cae 18/18, auditado | bloque Reporte del propio contrato |
| [clf-tono-lab-augment.md](clf-tono-lab-augment.md) | B | Modulo de augmentacion tonal CIELAB de dos canales para la Via A | Entregado y revisado 2026-11-03 | bloque Reporte del propio contrato |
| [clf-trainer-pareado-tono.md](clf-trainer-pareado-tono.md) | B | Materializacion y lanzamiento pareado del brazo tonal en preentrenamiento | Abierto 2026-11-03 | bloque Reporte del propio contrato |
| [clf-espejo-png-pool.md](clf-espejo-png-pool.md) | B | Espejo PNG del pool y copias tonales de las tres semillas | **Entregado 2026-11-03**; criterio 4 con desvio declarado por cuantizacion | bloque Reporte del propio contrato |
| [clf-paridad-p2bis.md](clf-paridad-p2bis.md) | B | Acreditar corriendo que los dos brazos difieren en un solo factor | **Abierto 2026-11-03**, desbloqueado: el espejo PNG quedo entregado | bloque Reporte del propio contrato |
| [clf-ssynth-descarga.md](clf-ssynth-descarga.md) | B | Traer y catalogar S-SYNTH `output_10k.zip` como banco de prueba del estimador de ITA | **Abierto 2026-11-03, enviado a `impl`** | bloque Reporte del propio contrato |
| [clf-tono-estimador-ita.md](clf-tono-estimador-ita.md) | B | Estado del estimador de ITA y del anclaje de la transformacion tonal | **Cerrado 2026-11-04**: el estimador valida contra melanina (Spearman -0,758), falla contra la etiqueta de PAD; decision de anclaje abierta | es un documento de estado, no un contrato |
| [tono-analisis-primario-v1.md](tono-analisis-primario-v1.md) | B | Plan de analisis primario preinscrito del contraste tonal | Escrito 2026-11-04; el margen de equivalencia quedo sin base y se retiro | — |

Ademas, en curso fuera de contrato: un barrido cronologico del engram del equipo que produce
`indice-vps-20261030.md`. Lo lanzo la sesion maestra.

La app desplegada esta en `https://skin.tikno.pro` y se llama **«Image study — research
prototype»** en produccion. El nombre `Perma` corresponde a un rediseño local sin commitear;
no usarlo como nombre oficial hasta que esa decision este cerrada.

## Reglas

1. Una sesion trabajadora no lee `docs/ESTADO.md` completo: lee su contrato.
2. Si el contrato es insuficiente, la sesion lo dice en Bloqueos y **se detiene**. No improvisa
   alcance.
3. El reporte distingue siempre lo verificado de lo no verificado, con el comando que lo
   demuestra. Ver la regla de verificacion en `~/.claude/CLAUDE.md`.
4. Ninguna sesion trabajadora cambia un gate de ejecucion ni publica nada.
