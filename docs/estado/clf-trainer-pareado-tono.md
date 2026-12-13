# Sesion: impl  |  2026-11-03

## Tarea

Construir el **trainer pareado de preentrenamiento MoCo** que corre dos brazos identicos salvo
por la augmentacion tonal, y dejarlo acreditado para lanzar. Fase 3 de
`odd/tasks/v8-via-a-entrenamiento-tonal.md`.

**No lanzar el entrenamiento en esta sesion.** El lanzamiento lo autoriza la sesion maestra con
el trainer ya revisado.

## Por que este contrato es el mas delicado de la linea

Todo lo demas ya esta medido o acreditado. El resultado entero depende de una sola propiedad:
**que los dos brazos difieran en exactamente un factor.** Si difieren en dos, el delta no es
atribuible y las ~40 minutos de GPU se tiran.

Y esa propiedad no se consigue escribiendo codigo con cuidado: se consigue **demostrandola**.
Por eso los criterios de abajo piden replay y hashes, no revision visual.

Antecedente real del proyecto, no hipotetico: ya hubo un incidente de **controladores
duplicados** corriendo sobre la misma salida, registrado en
`docs/estado/seg-mascaras-026-pipeline.md` y en el commit `f548d75`.

## El error que este contrato existe para impedir

La trampa que ya nos costo una cifra publicada: **comparar contra la linea base equivocada.**

El preliminar del brazo B se reporto como `-0,047` comparando MoCo-42 contra el A0 de
SimSiam-42. El valor correcto era `-0,0934`, el doble. El auditor de evidencia lo reprodujo a
proposito el 2026-11-03 para dejar constancia.

Aca la trampa reaparece con otro disfraz. **El control NO es ningun checkpoint historico.**
Ni `moco-v3-s42-full-20261029`, ni la cifra 0,6438, ni nada medido antes. El protocolo
(`docs/estado/tono-ssl-protocolo-v1.md`) dice que **ambos brazos reinician desde el
inicializador DINOv2 publico**. El control es una corrida nueva, pareada, del mismo lote.
Los checkpoints historicos quedan como referencia, no como comparador.

## Hallazgo de arquitectura, 2026-11-03: no hay que escribir un trainer

Este contrato se escribio asumiendo que habia que construir el trainer pareado. **Al buscar que
produjo las corridas MoCo historicas aparecio que la mayor parte ya existe**, y escribir un
trainer nuevo habria sido duplicar codigo congelado y auditado.

Lo que ya existe en el cluster:

| Pieza | Donde | Que hace |
|---|---|---|
| Loop congelado | `dermssl.pretrain.torch_loop`, cargado desde un snapshot sellado (`frozen/code/src`) | el entrenamiento real |
| Patron de un solo factor | `scripts/one_factor_ssl_runtime.py` | *"Runtime-only hooks around the registered frozen loop; never edits its source"*. Verifica hashes de fuente **antes y despues** (`"Imported source changed during training"`), lleva `CoverageState` de accesos a batch contra pasos de optimizador, timeout por presupuesto de GPU-hora |
| Gate de un solo factor | `scripts/one_factor_gate.py` | `validate_one_factor` levanta si difiere mas de un hiperparametro del baseline sellado |
| **Pares de tono ya soportados** | `dermssl.pretrain.torch_data.SimSiamPairDataset.__getitem__` | si la entrada es `(original, transformado)`, toma **una vista de cada uno**. Se alimenta con `--transformed-image-root` |
| Materializador L\*-only | `dermssl.pretrain.tone_transforms.generate_tone_transformations` | escribe copias transformadas + `tone_transform_manifest.json`, bajo `TRANSFORM_NAME = "circle_lab_l_star_v1"` |

**Entonces el mecanismo establecido del proyecto para un brazo tonal en SSL no es una
augmentacion al vuelo dentro del loop: es materializar copias transformadas a disco y
alimentar pares.** Eso es mejor que lo que yo iba a construir — se hashea una vez, es
auditable, y el loop queda intacto.

Lo unico que faltaba era el materializador de **dos canales**. Entregado:

- `src/dermssl/pretrain/tone_augment_pairs.py`, `TRANSFORM_NAME = "lab_l_b_feathered_v1"`,
  hermano de `tone_transforms.py` con la **misma forma de manifiesto**, de modo que
  `--transformed-image-root` consume cualquiera de los dos sin que el loop note la diferencia.
- `tests/test_pretrain_tone_augment_pairs.py`, 7 pruebas.
- Una copia transformada **por imagen y por semilla**, no por paso: es el modelo de
  materializacion que el loop ya espera. `ita_delta` se saca con `step=0` y el digest de la
  fuente, asi que la magnitud **se reproduce desde el manifiesto solo**.

**Lo que queda de la fase 3 es la configuracion de lanzamiento pareada**, no codigo de
entrenamiento. Los pasos 3 a 6 de abajo quedan cubiertos por el runtime existente; verificar que
efectivamente lo cubren es parte del trabajo, no asumirlo.

## Entra

| Pieza | Que aporta | Estado |
|---|---|---|
| `src/dermssl/tone_augment_lab.py` | `sample_ita_delta`, `augment_skin_tone_from_mask_record`, `summarize_augmentation_records`. **Revisado el 2026-11-03**, 29 tests | listo, **no modificar** |
| `src/dermssl/moco_tone_views.py` | alineacion de crop/flip/mascara y restauracion de la region protegida en 224 | listo |
| `src/dermssl/pilot_adapters.py` | `protected_encoder_view`, `reference_free_qa`, `validate_rgb` | listo |
| `src/dermssl/mask_manifest.py` | `build_mask_record`, `mask_sha256` | listo |
| Cache de mascaras del pool | 33.620 en `~/work/seg_masks_026_pool_20261103/full/`, con `masks.source_fit.jsonl` | listo |
| Manifiesto del pool | `~/work/clf1_clinical_reference_20261024/config/ssl-overlay-v1/mixed-fit.jsonl`, SHA-256 `afcfab263229f8bf08ffb412344e49a70d650f880b518d88e1078a8d1201eabb`, 33.620 `source_fit` + 1.134 `pad_adapt` | listo |
| Presupuesto y receta | `docs/estado/tono-ssl-protocolo-v1.md` | listo |

Presupuesto heredado, **no reabrir**: 6.000 pasos, batch 16, bloques 0-7 y patch/pos/cls
congelados, teacher EMA 0,99, AdamW con LR backbone 1e-5 y cabezas 1e-4, weight decay 0,05,
temperatura 0,2, sin cosine anchor, sin early stopping por F1, checkpoint final del paso 6.000.
Son valores heredados del proyecto, **no optimos avalados por literatura**.

Costo medido, de `runs/moco-v3-s42-full-20261029/result.json`: **`wall_hours` = 0,2159947**, o sea
12,96 min por corrida, `max_memory_gib` 2,16. Seis corridas en dos GPU, de a pares: ~40 min.

## Sale

1. El trainer, con su configuracion deshabilitada (`execution_enabled: false`).
2. Un **recibo de paridad** que demuestre, no afirme, que los dos brazos difieren en un factor:
   hashes iniciales, replay de pasos, y el diff de lo unico que debe diferir.
3. El agregado de `summarize_augmentation_records` sobre el brazo tratado: imagenes,
   transformadas, fallbacks por motivo, capped, `gamut_clipped_pixels_total`,
   `b_sign_flipped_pixels_total`, deltas solicitados y realizados en **los dos canales**.
4. La **tasa efectiva de intervencion**: que fraccion de los 96.000 forwards del brazo tratado
   recibio realmente una vista tonal distinta de identidad.
5. El bloque Reporte de este archivo.

## Pasos

0. **Gate de entrada.** Verificar que S1 y S2 (join de orientacion y geometria del pool) hayan
   pasado. Si alguna imagen del pool cambia de pixeles bajo `exif_transpose`, la mascara y la
   imagen que lee el trainer estan transpuestas entre si y la proteccion de lesion protege los
   pixeles equivocados. **Si S1 falla, parar.**
1. **Manifiesto con hash por imagen.** Derivar y congelar el `image_sha256` de las 33.620. Es lo
   que consume `sample_ita_delta` y lo que cierra el gate
   `data.image_content_hashes_reverified`.
2. **Lectura de mascaras con verificacion.** Cada mascara se valida contra su `mask_sha256` del
   registro antes de usarse. `augment_skin_tone_from_mask_record` ya lo exige; el trainer no debe
   puentearlo.
3. **Dos brazos desde el inicializador publico.** Mismo init, mismo orden de filas, mismas
   fronteras de batch, mismas geometrias de crop y flip.
4. **Hashes antes del paso 1** de backbone, projector, predictor y teacher, en los dos brazos.
5. **Replay.** Re-ejecutar los primeros N pasos de los dos brazos desde el estado inicial y
   comprobar que reproducen los mismos batches y las mismas geometrias. N se declara antes.
6. **Controlador con lock** y destinos nuevos de escritura exclusiva.
7. **Configuracion deshabilitada** y entrega para autorizacion.

## Criterios (binarios)

1. **El control no es un checkpoint historico.** Los dos brazos arrancan del DINOv2 publico y se
   verifica por hash que el estado inicial del backbone es identico entre brazos.
2. **La asignacion tonal no consume el RNG del muestreador.** Se demuestra corriendo el brazo
   tratado y el control y comprobando que el **orden de filas y las fronteras de batch son
   identicos**, no leyendo el codigo. `sample_ita_delta` es hash puro y ya esta revisado; lo que
   se acredita aca es el cableado.
3. **Replay de N pasos reproduce batches y geometrias** en los dos brazos.
4. **Lo unico que difiere entre brazos es la vista tonal.** Se entrega el diff de configuracion
   efectiva, y debe tener exactamente esa entrada.
5. **Ninguna mascara se usa sin verificar su `mask_sha256`.**
6. **La evaluacion posterior es sobre imagenes naturales.** El trainer no escribe ninguna imagen
   transformada que pueda filtrarse a la evaluacion.
7. **La tasa efectiva de intervencion se mide y se publica.** Si cae por debajo del 80 %, se
   detiene antes de interpretar nada: un brazo donde casi todo fue identidad daria un nulo por el
   motivo equivocado.
8. `execution_enabled`, `launch_ready` y `training_started` quedan en `false`.
9. `ruff check .` pasa y los tests de frescura de tablas pasan.
10. Revision de `revisor-pipeline-ml` antes de entregar para lanzamiento.

## Fuera de alcance

- **No lanzar el entrenamiento.** La autorizacion es de la sesion maestra, accion por accion.
- **No modificar `tone_augment_lab.py`, `tone_normalization.py`, `circle.py` ni
  `moco_tone_views.py`.** Si parece necesario, el contrato esta mal: decirlo en Bloqueos.
- **No reabrir el presupuesto** (pasos, batch, LR, EMA, bloques congelados). Esta heredado.
- **No usar `ssl_runner_v2.py`**: tiene el overlay cableado en su linea 131.
- **No calibrar nada mirando macro-F1.** Ni el rango de `ita_delta`, ni el sigma, ni los pesos.
- **No componer con la supresion de fondo.** El brazo B esta cerrado en negativo: -7,75 pp en PAD
  con 9/9 intervalos excluyendo cero, auditado el 2026-11-03.
- **No tocar `pad_test` ni `ham_holdout`.** Ya se evaluaron una vez el 2026-10-24; cualquier
  lectura nueva la decide la sesion maestra.
- **No derivar FST ni afirmar nada sobre equidad.** Los terciles de ITA del pool caen en 48,05 y
  67,61: es todo piel clara.
- No cambiar ningun gate, no publicar en W&B, no commitear.

## Limites que se arrastran al reporte

- **Adaptacion de Corbin a SSL, no reproduccion.** Sus +5,6 pp de AUC vienen de fine-tuning
  supervisado sobre 37.648 imagenes etiquetadas en binario. No son la expectativa.
- `ita_delta` se **muestrea**, no se deriva de un ITA medido, porque el ITA es indefinido en el
  44,3 % del pool (b\* mediano 0,74, p05 -7,84). Medido el 2026-11-03.
- Las mascaras del pool vienen del teacher 026, que entreno sobre el **99,36 %** de esas mismas
  imagenes (33.406 de 33.620). Su calidad medida, 7,44 % con componente mayor bajo 0,90, es
  **cota superior por memorizacion**.
- La circularidad mascara->tono esta medida: el gap entre el ITA con y sin mascara es **2,5x
  mayor en el tercil mas oscuro** (mediana 0,867 contra 0,341).
- El pool **no tiene piel oscura**. Bencevic et al. (CMPB 245:108044, 2024) descartan ISIC para
  evaluar sesgo por esa misma razon, y sus mediciones muestran DSC de segmentacion cayendo de
  0,843 en piel clara a 0,532 en piel oscura fuera de muestra.
- Tres semillas SSL no permiten por si solas inferencia sobre futuros entrenamientos.
- `gamut_clipped_pixels` cuenta sobre la salida de la transformacion, antes de la mezcla. Es la
  correccion del hallazgo de revision del 2026-11-03; citarla con esa definicion.

## Densidad: caveman alto

Verificado y no verificado siempre separados, con el comando que lo demuestra.

---
## Reporte  (lo completa la sesion al terminar)
Verificado: <con que comando>
No verificado: <y por que>
Bloqueos:
