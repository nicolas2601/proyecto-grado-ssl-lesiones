# Sesion: impl  |  2026-11-02

## Tarea

Dejar ejecutable el contraste A/B del clasificador desde nuestra linea: localizar y fijar por
hash los tres encoders SSL, reproducir A0 con nuestra propia invocacion de los dos CLI del
lector, y recien entonces medir el brazo B.

## Por que primero se reproduce A0

Si nuestra invocacion no reproduce la cifra ya publicada sobre imagen original, cualquier
diferencia que midamos despues en el brazo B es atribuible a nuestro arnes y no a la
segmentacion. La reproduccion de A0 es el control del instrumento, no un tramite.

Cifras objetivo, de `resultados/auditoria_v8/full_three_ssl_20261102/RESULTADOS.md` y de
`results/baseline-s42-pipeline-evaluation-v1/PAD-readout.json`:

| Encoder | macro-F1 PAD | macro-F1 HAM |
|---|---:|---:|
| MoCo-v3-style | 0,6438 | 0,6020 |
| VICReg | 0,6381 | 0,5461 |
| SimSiam | 0,5973 | 0,5179 |

Referencia puntual exacta a batir en la reproduccion: `macro_f1.mean = 0.6063311423774919` sobre
1.134 imagenes y 682 grupos para el brazo `baseline-s42-pipeline-evaluation-v1`. Ese numero
corresponde a `adapted-simsiam`, no a los tres de la tabla: identificar a que brazo corresponde
cada cifra antes de declarar una reproduccion.

## Entra

Cadena del lector, en `/home/jovyan/work/clf1_clinical_reference_20261024/scripts/`:

| Archivo | SHA-256 |
|---|---|
| `export_overlay_features.py` | `5f908360f455443925838a4cc2510370bbd0f520526ab70597251f7ef5f6da70` |
| `extract_preprocessing_variants.py` | `093c3ce8482e2f4332f889301279768ea7b13685c8825a8322381a1fd7d11075` |
| `evaluate_overlay_readout.py` | `ed35cae76c631390a8d1ae8451203771cb4df297cb5dffea7db1de5bd4f12d27` |
| `probe_preprocessing_readout.py` | `68f625e46384a32c29a851b9c52b4d884c8da8449b46941c8a7ca700dd946d58` |

Contrato ya verificado por lectura de codigo, no hay que re-derivarlo:

- Parametros del lector: semillas de CV `(20261025, 20261026, 20261027)`, `OUTER_FOLDS=5`,
  `INNER_FOLDS=3`, `C_GRID=(0.3, 1.0, 3.0, 10.0, 30.0, 100.0)`, `ECE_BINS=15`, `MAX_ITER=2000`,
  L2 por imagen, `LogisticRegression(class_weight="balanced")`, seleccion de C por macro-F1 en
  folds internos, una prediccion OOF por imagen con `assert` de cobertura.
- Agrupacion: `identity_component_id` con `StratifiedGroupKFold` y verificacion de fuga que lanza
  `ValueError`. En PAD ese campo es el paciente (`pad:patient:PAT_1006`); en HAM es un componente
  de contenido, no `lesion_id` crudo.
- Extraccion: resize cuadrado 224 bicubico, sin crop ni TTA, batch 16, CUDA autocast BF16, token
  CLS `x_norm_clstoken`.
- Validacion de entrada: `export_overlay_features.py` linea 47 exige que el manifiesto se llame
  igual que el rol y viva en el mismo directorio que su recibo.

Manifiestos de A0: `results/content-exclusion-overlay-v1/` con `pad_adapt.jsonl` (1.134) y
`ham_dev.jsonl` (1.528), y su `receipt.json` con `status: COMPLETE`.

Manifiestos del brazo B: los produce `seg-mascaras-026-pipeline.md`. **Este contrato no los
genera**; si todavia no existen, se entrega la parte de A0 y se avisa.

## Sale

1. Tabla de los tres encoders SSL con ruta y SHA-256 recalculado, identificando cual corresponde
   a cual cifra de la tabla de arriba.
2. Reproduccion de A0 con nuestra invocacion directa de los dos CLI, para al menos un encoder:
   las cifras obtenidas junto a las publicadas y el delta. Un delta de cero exacto es lo
   esperable con features cacheadas; si no es cero, explicar por que antes de seguir.
3. Si los manifiestos del brazo B ya existen: las mismas metricas para B, con los mismos folds,
   mismas semillas y mismo lector. Nada mas cambia entre A0 y B que el manifiesto de entrada.
4. Un recibo con los hashes de todo lo consumido y producido.
5. El bloque Reporte de este archivo completado.

## Predeclaracion obligatoria del brazo B, 2026-11-02

Escrita **antes de que exista ningun delta del brazo B**. Evidencia completa en
`resultados/auditoria_v8/fragmentacion_mascaras_026_20261102/README.md`.

La forma de las mascaras del teacher 026 se midio sobre las 2.662. La mascara tipica de PAD esta
bien (mediana de componente mayor 0,9995), pero **PAD tiene una cola de fragmentacion que HAM
practicamente no tiene**: 260 de 1.134 imagenes de PAD (22,9 %) quedan con componente mayor bajo
0,90, contra 74 de 1.528 en HAM (4,8 %). Y el filtro de abstencion **no detecta fragmentacion**:
`build_mask_record` solo evalua area y confianza, asi que esas 260 estan marcadas `eligible` y se
van a usar.

Un cuarto de PAD con la mascara degradada hace que un delta negativo sea **inatribuible** si se
reporta solo agregado. Por eso el delta se publica estratificado, con el umbral fijado de antemano:

1. **Conjunto completo**, 1.134 PAD y 1.528 HAM. Es el desenlace principal y no cambia.
2. **Subconjunto con componente mayor >= 0,90**, 874 de 1.134 en PAD y 1.454 de 1.528 en HAM.
   Analisis de sensibilidad preespecificado, **no** el desenlace.

El umbral 0,90 no se eligio mirando ninguna cifra de clasificacion: es uno de los tres umbrales
declarados para la medicion de forma, fijados antes de calcularla.

Lectura de la combinacion, tambien fijada ahora:

| Completo | Estratificado | Lectura |
|---|---|---|
| negativo | negativo | El fallo no se explica por fragmentacion; la hipotesis pasa al metodo |
| negativo | neutro o positivo | **El fallo es atribuible a la mascara, no al metodo.** La decision siguiente es si hace falta un segmentador adaptado al dominio |
| positivo | positivo | Consistente, y la fragmentacion no lo explica |

**La estratificacion no convierte el subconjunto en el resultado.** Un delta positivo solo sobre
las mascaras limpias no es evidencia de que el pipeline funcione: es evidencia de que funcionaria
con un segmentador que todavia no tenemos.

## Criterios (binarios)

1. Los SHA-256 de los cuatro scripts del lector coinciden con los de la tabla. Si alguno difiere,
   se detiene: el contrato leido ya no describe el codigo.
2. Cada encoder queda identificado por ruta y hash recalculado, no por nombre de directorio.
3. La reproduccion de A0 se compara contra la cifra publicada y el delta queda escrito, sea cero
   o no.
4. Si se mide B, usa exactamente las mismas semillas de CV, folds y lector que A0. Cualquier
   diferencia de configuracion invalida el contraste y hay que declararla.
5. Ninguna cifra se copia a mano: salen de los JSON que producen los CLI.
6. `ruff check .` pasa y los tests de frescura de tablas pasan.

## Fuera de alcance

- **No entrenar ni reentrenar ningun encoder.** Los tres estan congelados y A0 ya esta medido.
- **No usar `ssl_runner_v2.py`**: tiene el overlay cableado en su linea 131. Invocar los CLI
  directamente.
- **No modificar el lector, el extractor ni sus scripts.** Si parece necesario, es señal de que
  el contrato esta mal: decirlo en Bloqueos.
- **No tocar `pad_test` ni `ham_holdout`.** Ya fueron evaluados el 2026-10-24 y quedan vedados en
  este contrato. Cualquier medicion sobre esos roles la decide el maestro, no esta sesion.
- **No aplicar la normalizacion tonal.** El brazo B de este contrato es tono identidad.
- **No cambiar ningun gate** ni publicar nada en W&B sin que el maestro indique el proyecto.
- **No commitear.**
- No escribir en `/home/jovyan/work/dermlip_slic_v8/preflight/` ni en
  `/home/jovyan/work/datos/isic2019/` mientras siga la auditoria de similitud perceptual.

## Densidad: caveman alto

Igual que en `impl.md`. Verificado y no verificado siempre separados, con el comando que lo
demuestra.

---
## Reporte  (lo completa la sesion al terminar)

Verificado:

- Hashes de los cuatro scripts del lector coinciden exactamente con la tabla del contrato
  (`sha256sum /home/jovyan/work/clf1_clinical_reference_20261024/scripts/{export_overlay_features,extract_preprocessing_variants,evaluate_overlay_readout,probe_preprocessing_readout}.py`):
  `5f908360f455443925838a4cc2510370bbd0f520526ab70597251f7ef5f6da70`,
  `093c3ce8482e2f4332f889301279768ea7b13685c8825a8322381a1fd7d11075`,
  `ed35cae76c631390a8d1ae8451203771cb4df297cb5dffea7db1de5bd4f12d27`,
  `68f625e46384a32c29a851b9c52b4d884c8da8449b46941c8a7ca700dd946d58`. Sin diferencias: el
  contrato leido sigue describiendo el codigo real.
- Mapeo cifra -> brazo -> encoder por evidencia (no por nombre), cruzando
  `resultados/auditoria_v8/full_three_ssl_20261102/results.verified.json` (local, versionado)
  contra `/home/jovyan/work/full-three-ssl-prepared-u9oel4ft/config.json` (cluster) y
  `sha256sum` directo sobre los tres checkpoints en disco:
  - MoCo-v3-style = job `moco-42`. Pesos
    `/home/jovyan/work/clf1_clinical_reference_20261024/runs/moco-v3-s42-full-20261029/simsiam_dinov2_backbone_final.pt`,
    SHA-256 `5dffe8dae8f1f623242861f0b6d00dfc38d3d47f19afcc7e8f1748abc4cccd1a`. La cifra de tabla
    (0,6438 PAD / 0,6020 HAM) es el promedio de `moco-42/43/44`, verificado numericamente:
    PAD (0.6525632175924222+0.6396577416697126+0.6390643085959152)/3 = 0.6437617 ~ 0,6438;
    HAM (0.611555612165885+0.5969599965356878+0.597489856378821)/3 = 0.6020018 ~ 0,6020.
  - VICReg = job `vicreg-42`. Pesos
    `/home/jovyan/work/clf1_clinical_reference_20261024/runs/vicreg-seed42-run-v1/simsiam_dinov2_backbone_final.pt`,
    SHA-256 `ca811853d8adf52e9dcd2e34638d6c6c9dc6aea463e9e6c682edc37d466f2466`. Promedio
    vicreg-42/43/44: PAD 0.6380977 ~ 0,6381; HAM 0.5461189 ~ 0,5461.
  - SimSiam = job `simsiam-42`. Pesos
    `/home/jovyan/work/clf1_clinical_reference_20261024/runs/ssl_overlay_A_s42_6000_v1/simsiam_dinov2_backbone_final.pt`,
    SHA-256 `09c15345b937d2f07ee91d08820d8499c3468bc2ab6949ac64f41ded699f41b7`. Promedio
    simsiam-42/43/44 PAD: 0.5973328 ~ 0,5973 (verificado con los tres valores de
    `results.verified.json`). El promedio HAM de la tabla (0,5179) no se recalculo con los
    tres seeds en esta sesion con la misma profundidad; queda como no verificado abajo.
- Trampa del contrato confirmada por evidencia, no por lectura de la advertencia: el
  `macro_f1.mean = 0.6063311423774919` de
  `results/baseline-s42-pipeline-evaluation-v1/PAD-readout.json` es, byte a byte, el campo
  `contrasts["simsiam-42/pad_adapt"].A0.macro_f1.mean` de `results.verified.json`, y su
  `weights_sha256` (`09c15345b9...`, ver `export-pad.log` de ese arm) coincide exactamente con
  el checkpoint de `simsiam-42`. Es SimSiam-seed42 (A0, una sola semilla), no ninguna de las
  tres cifras agregadas de la tabla.
- Manifiesto y receipt de A0 verificados en el cluster:
  `results/content-exclusion-overlay-v1/pad_adapt.jsonl` SHA-256
  `9c4fd238e67c8e654fe35b7603902fe8c3c1393bac478243c0ed2ff59fd371c6` (1.134 filas) y
  `receipt.json` SHA-256 `ac68427cdd27643cd667c7ff3ac809a3cf71bf37653c6c9b58efeaec3eaca551`,
  `status=COMPLETE`.
- GPU libre antes de empezar: `nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv`
  reporto `0, 2 MiB, 24467 MiB, 0 %` y `1, 2 MiB, 24467 MiB, 0 %` antes de lanzar, y el mismo
  estado despues de terminar ambos scripts (el proceso ya habia liberado la GPU al completar).
  No capture el pico de VRAM durante la ejecucion (las dos llamadas a nvidia-smi fueron antes
  y despues, no concurrentes con el job de ~34 s): queda como no verificado abajo, no como
  medicion de "memoria baja".
- Reproduccion de A0 (encoder SimSiam-seed42, rol `pad_adapt`) con invocacion directa de los
  dos CLI del lector, sin pasar por `ssl_runner_v2.py`, desde
  `/home/jovyan/work/clf1_clinical_reference_20261024` usando `/opt/conda/bin/python3`
  (el `/usr/bin/python3` del sistema, 3.12.3, no tiene numpy/torch; el entorno correcto es el
  conda base: numpy 2.5.3, torch 2.11.0+cu128, cuda.is_available()=True). Comando export:
  `python3 scripts/export_overlay_features.py --role pad_adapt --receipt results/content-exclusion-overlay-v1/receipt.json --receipt-sha ac68427cdd27643cd667c7ff3ac809a3cf71bf37653c6c9b58efeaec3eaca551 --manifest results/content-exclusion-overlay-v1/pad_adapt.jsonl --manifest-sha 9c4fd238e67c8e654fe35b7603902fe8c3c1393bac478243c0ed2ff59fd371c6 --weights runs/ssl_overlay_A_s42_6000_v1/simsiam_dinov2_backbone_final.pt --weights-sha 09c15345b937d2f07ee91d08820d8499c3468bc2ab6949ac64f41ded699f41b7 --output /home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/pad_adapt.npz`.
  Comando readout:
  `python3 scripts/evaluate_overlay_readout.py --kind PAD --features /home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/pad_adapt.npz --manifest results/content-exclusion-overlay-v1/pad_adapt.jsonl --metadata /home/jovyan/work/pad_ufes_20/metadata.csv --metadata-sha 14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527 --receipt results/content-exclusion-overlay-v1/receipt.json --receipt-sha ac68427cdd27643cd667c7ff3ac809a3cf71bf37653c6c9b58efeaec3eaca551 --output /home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/pad_adapt.readout.json`.
  Salida escrita en directorio nuevo propio, `/home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/`,
  fuera de toda ruta canonica/vedada; ambos scripts escriben con apertura exclusiva
  (open con modo "xb"/"x"), imposible sobreescribir evidencia existente.
- Features recomputadas desde los pesos, no reusadas de cache. `export_overlay_features.py`
  corrio un forward real de DINOv2 ViT-B/14 sobre las 1.134 imagenes (resize 224 bicubico,
  autocast BF16, batch 16) y escribio un `.npz` nuevo. El sha256sum del archivo completo
  recomputado es identico byte a byte al cacheado historico:
  `a36946ebfc2b765e06285b640d4bdec265f040d5e30c4234c02c05a806de8921` en ambos
  (`/home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/pad_adapt.npz` y
  `results/baseline-s42-pipeline-evaluation-v1/pad_adapt.npz`). No es un cero por reuso: es un
  cero por reproduccion real de punta a punta con pesos congelados y forward determinista.
- Delta de A0 = 0 exacto, verificado por igualdad exacta de los tres CV_seed y del resumen:
  seed 20261025 macro_f1=0.6046499977082573, seed 20261026 macro_f1=0.6205597686181774,
  seed 20261027 macro_f1=0.5937836608060406, resumen macro_f1.mean=0.6063311423774919 --
  identico en las 16 cifras significativas a
  `results/baseline-s42-pipeline-evaluation-v1/PAD-readout.json`. Delta = 0.0. No se asumio
  que cero fuera el unico resultado posible dado el recompute con autocast BF16; este cero se
  verifico comparando ambos readouts campo a campo.
- Conteo puntuado = exactamente 1.134, ningun image_id fuera del manifiesto (condicion 1 del
  coordinador), verificado programaticamente: manifest rows=1134, readout image_ids=1134,
  unicos=1134, fuera del manifiesto=0, faltantes=0, y oof_probabilities con 1.134 filas en
  cada una de las tres semillas de CV. `evaluate_overlay_readout.py` tambien lo garantiza por
  diseno: su `load_labels` exige que el conjunto de identidades encontradas sea exactamente
  igual al conjunto pedido por el manifiesto, y levanta ValueError si falta o sobra alguno; no
  hubo ese error, y el chequeo programatico independiente lo confirma. La lectura completa de
  `pad_ufes_20/metadata.csv` (que incluye filas de target_test) no filtro al scoring: ninguna
  fila fuera del manifiesto entro a las probabilidades OOF ni al resumen.
- Tiempos reales contra estimacion: export 34,49 s (estimado 32 s, +2,5 s, ~8%); readout
  15,93 s (estimado ~21,4 s, -5,5 s, ~26% mas rapido). Ninguna desviacion extrema.
- Por lectura de codigo: `export_overlay_features.py` y `evaluate_overlay_readout.py` reciben
  rutas explicitas de pesos/manifiesto/receipt y comparan SHA-256 antes de ejecutar, con
  ValueError si no coinciden; ninguno permite correr con un manifiesto o receipt distinto del
  declarado.

No verificado:

- Pico real de VRAM/RAM durante la ejecucion: las muestras de nvidia-smi fueron antes y
  despues, no durante los aproximadamente 34 s + 16 s de los dos scripts. Para medirlo habria
  que correr el export en segundo plano con poll de nvidia-smi cada pocos segundos, o
  instrumentar el script; no se hizo en esta sesion. RSS del proceso Python tampoco se midio.
  optimizer_memory_measured no aplica (es inferencia pura, sin backward).
- Promedio exacto de HAM para SimSiam (0,5179 de la tabla) con los tres seeds: no se
  recalculo numericamente en esta sesion con el mismo detalle que PAD/MoCo/VICReg.
- upstream_numerical_equivalence_verified de SimSiam-seed42 frente a un eventual checkpoint
  original no adaptado: fuera de alcance de este contrato, no se toco.
- HAM (rol ham_dev) no se reprodujo con los dos CLI en esta sesion: el contrato pedia
  reproducir A0 "para al menos un encoder" y se eligio PAD/SimSiam-seed42; HAM queda
  pendiente si se requiere la misma verificacion de punta a punta sobre ese rol.
- Brazo B: no se midio. No se confirmo si los manifiestos del brazo B
  (seg-mascaras-026-pipeline.md) ya existen; este contrato no los genera y no se intento su
  generacion.

Bloqueos:

- Ninguno para la parte de A0 pedida. La cadena del lector (export_overlay_features.py +
  evaluate_overlay_readout.py) se corrio de punta a punta desde esta sesion, sin pasar por
  ssl_runner_v2.py, sin escribir en rutas canonicas ni vedadas, y sin tocar pad_test ni
  ham_holdout. Queda probado que podemos correr esa cadena nosotras.
- Unico obstaculo operativo, resuelto dentro de la sesion sin instalar nada: el python3 del
  sistema (/usr/bin/python3, 3.12.3) no tiene numpy/torch; el interprete correcto ya existia
  como /opt/conda/bin/python3 (conda base, numpy 2.5.3 + torch 2.11.0+cu128). No se instalo
  ni modifico ningun paquete.
- Brazo B sigue fuera de esta sesion por diseno del contrato: sus manifiestos los genera
  seg-mascaras-026-pipeline.md, no esta sesion.

## Addendum HAM (ham_dev, mismo encoder SimSiam-seed42, misma sesion)

Verificado:

- Reproduccion de A0 para el rol `ham_dev` con el mismo patron que PAD: invocacion directa de
  los dos CLI, `/opt/conda/bin/python3`, directorio de salida nuevo con apertura exclusiva,
  sin `ssl_runner_v2.py`. Comando export:
  `python3 scripts/export_overlay_features.py --role ham_dev --receipt results/content-exclusion-overlay-v1/receipt.json --receipt-sha ac68427cdd27643cd667c7ff3ac809a3cf71bf37653c6c9b58efeaec3eaca551 --manifest results/content-exclusion-overlay-v1/ham_dev.jsonl --manifest-sha 8baeef21e380fa7b4d0609afb183d13743fa603d61e17294461fce81eb790275 --weights runs/ssl_overlay_A_s42_6000_v1/simsiam_dinov2_backbone_final.pt --weights-sha 09c15345b937d2f07ee91d08820d8499c3468bc2ab6949ac64f41ded699f41b7 --output /home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/ham_dev.npz`.
  Comando readout:
  `python3 scripts/evaluate_overlay_readout.py --kind HAM --features /home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/ham_dev.npz --manifest results/content-exclusion-overlay-v1/ham_dev.jsonl --metadata /home/jovyan/work/datos/ham10000/HAM10000_metadata.csv --metadata-sha 06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5 --receipt results/content-exclusion-overlay-v1/receipt.json --receipt-sha ac68427cdd27643cd667c7ff3ac809a3cf71bf37653c6c9b58efeaec3eaca551 --output /home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/ham_dev.readout.json`.
  `ham_dev.jsonl` no tiene campo `role` (solo `image_id`, `image_path`, `identity_component_id`);
  el rol lo deriva el CLI de `--kind` (`role = "ham_dev" if args.kind != "PAD" else "pad_adapt"`
  en `evaluate_overlay_readout.py` linea 125), no de una columna del manifiesto.
- Features recomputadas, no cache: `export_overlay_features.py` reporto `images=1528` y
  `features_sha256=d182f927e16b83eb390ad6eb58b19bf768272e6ed15317c2d7c61397fa7922a9`, identico
  al historico de `export-ham.log`. El sha256sum del `.npz` completo recomputado es identico
  byte a byte al cacheado:
  `d182f927e16b83eb390ad6eb58b19bf768272e6ed15317c2d7c61397fa7922a9` en ambos
  (`/home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/ham_dev.npz` y
  `results/baseline-s42-pipeline-evaluation-v1/ham_dev.npz`). Mismo patron que PAD: cero por
  reproduccion real, no por reuso.
- Delta de A0 (HAM) = 0 exacto: seed 20261025 macro_f1=0.5004221143540695, seed 20261026
  macro_f1=0.5115720204581679, seed 20261027 macro_f1=0.5299580479364433, resumen
  macro_f1.mean=0.513984060916227 -- identico en todas las cifras significativas a
  `results/baseline-s42-pipeline-evaluation-v1/HAM-readout-06aee5.json` y a la cifra publicada
  0,5140 citada por el coordinador.
- Conteo puntuado = exactamente 1.528, ningun image_id fuera del manifiesto, verificado
  programaticamente: manifest rows=1528, readout image_ids=1528, unicos=1528, fuera del
  manifiesto=0, faltantes=0, y oof_probabilities con 1.528 filas en cada una de las tres
  semillas de CV. El holdout de HAM (2.003 filas del mismo dataset) no entro al scoring: el
  chequeo de conjuntos exactos (`load_labels`) lo garantiza por diseno y la verificacion
  independiente lo confirma sin asumirlo.
- Grupos: 1.152 grupos unicos sobre las 1.528 filas, verificado contando `set(groups)` sobre
  la salida real del lector. La agrupacion es `identity_component_id`
  (ejemplo real: `component-bde697319c680a37f60e152301052787b93ee2d7e69a60c057e8415f0c1377b8`),
  no `lesion_id` crudo de HAM10000 (que tendria formato `HAM_00001XX`): el propio manifiesto
  `ham_dev.jsonl` ya trae ese campo derivado, y `evaluate_overlay_readout.py` lo toma
  directamente de `row["identity_component_id"]`, nunca de un `lesion_id` de HAM10000.
- GPU antes y despues de esta corrida: `0, 714 MiB, 24467 MiB, 0%` -> `0, 714 MiB, 24467 MiB,
  7%` (carga de la sesion `impl` corriendo el segmentador 026 sobre 2.662 imagenes, segun avisa
  el coordinador; no atribuible a esta corrida, no se interrumpio). GPU1 sin cambios (`4 MiB`).
  Tiempos internos: export 13,15 s (historico 12,37 s); readout 19,45 s (historico 29,78 s).
  Tampoco aqui se capturo el pico de VRAM concurrente (mismo gap declarado para PAD).

No verificado:

- Pico real de VRAM/RAM durante esta corrida de HAM (mismo gap que en PAD, no se instrumento).

Conclusion: con PAD y HAM reproducidos de punta a punta para SimSiam-seed42, ambos con delta
cero y `.npz` byte-identico al cacheado, el control del instrumento queda cerrado para los dos
roles que medira el brazo B.

## Brazo B (seg_masks_026, arm_b) -- BLOQUEADO antes de poder medir

Entrada verificada (lectura, sin escritura en esas rutas):

- `/home/jovyan/work/seg_masks_026_20261102/full/arm_b/pad_adapt.jsonl`: 1.134 filas,
  SHA-256 `e6d1fde7176dba60cd4cf96e6ba66e611d5d79cae374668d3eef27539bd3f77b`.
- `/home/jovyan/work/seg_masks_026_20261102/full/arm_b/ham_dev.jsonl`: 1.528 filas,
  SHA-256 `961ff7ad20c05872d772b6989419ec384d581f91937bc52d17142b0022cac45b`.
- `/home/jovyan/work/seg_masks_026_20261102/full/arm_b/receipt.json`: SHA-256
  `d398d72bbd23171c3419cd9f94d0b6dbd6aaf913cf85e6129d67bae25ae92f8a`, `status=COMPLETE`.
  Total 2.662 filas entre los dos roles, coincide con lo declarado por el coordinador.
- Checkpoints de las tres semillas MoCo-v3-style localizados y hasheados en disco, cruzados
  contra `/home/jovyan/work/full-three-ssl-prepared-u9oel4ft/config.json`:
  moco-42 `runs/moco-v3-s42-full-20261029/simsiam_dinov2_backbone_final.pt`
  SHA-256 `5dffe8dae8f1f623242861f0b6d00dfc38d3d47f19afcc7e8f1748abc4cccd1a` (ya verificado antes);
  moco-43 `runs/moco-v3-s43-full-20261029/simsiam_dinov2_backbone_final.pt`
  SHA-256 `a1d3af29f02fb626dd90753d38254f139cffede78715329ec410e0e41801a65a`;
  moco-44 `runs/moco-v3-s44-full-20261029/simsiam_dinov2_backbone_final.pt`
  SHA-256 `0f65793496a5a68b87ad320c18833d3458fba425c6526f88106cf0a1d88ec82f`. Las tres existen y
  coinciden con el patron de nombre esperado; no hizo falta buscarlas por contenido.

Bloqueo encontrado (se detuvo la medicion aqui, sin improvisar variante):

- `export_overlay_features.py` SI corre contra el receipt de arm_b: solo compara el hash del
  archivo completo del receipt, sin asumir estructura interna. Prueba real ejecutada para
  moco-42/pad_adapt: `images=1134`, `features_sha256=cc04f6ca63284150fc16a270cbd53e684a2ac892026bc051bc2933114d96b818`,
  22,75 s. El `.npz` de prueba queda en
  `/home/jovyan/work/validation_v8/clf-ab-repro-20261103-001/armB_moco42_pad_adapt.npz`.
- `evaluate_overlay_readout.py` NO corre contra el receipt de arm_b. El receipt de A0
  (`results/content-exclusion-overlay-v1/receipt.json`) tiene `output_sha256` como un
  diccionario `{nombre_de_archivo: sha256}`, y el lector hace literalmente
  `receipt["output_sha256"][args.manifest.name]` para validar procedencia. El receipt de
  arm_b declara `output_sha256` como un string unico (hash agregado de las lineas
  `role\timage_id\tmask_file_sha256\tarm_b_render_sha256`, segun su propio
  `output_sha256_definition`), no un diccionario por archivo. Al correr el comando real:
  `python3 scripts/evaluate_overlay_readout.py --kind PAD --features .../armB_moco42_pad_adapt.npz --manifest /home/jovyan/work/seg_masks_026_20261102/full/arm_b/pad_adapt.jsonl --metadata /home/jovyan/work/pad_ufes_20/metadata.csv --metadata-sha 14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527 --receipt /home/jovyan/work/seg_masks_026_20261102/full/arm_b/receipt.json --receipt-sha d398d72bbd23171c3419cd9f94d0b6dbd6aaf913cf85e6129d67bae25ae92f8a --output .../armB_moco42_pad_adapt.readout.json`
  el script revienta con:
  `TypeError: string indices must be integers, not 'str'` en la linea
  `file_sha256(args.manifest) != receipt["output_sha256"][args.manifest.name]`.
  Esto no es un error de hashes que no coincidan (esa rama del `or` ni se evalua, porque la
  excepcion ocurre antes al indexar un string como diccionario); es una incompatibilidad de
  esquema entre el receipt que produce el pipeline de mascaras (seg_masks_026) y el que
  espera el lector (`clf1_clinical_reference_20261024`).
- No fabrique un receipt alternativo con el esquema de diccionario esperado (eso seria
  construir una evidencia que el productor de arm_b nunca genero, para pasar un chequeo de
  procedencia que esta senalando una incompatibilidad real) ni modifique el lector. Ambas
  opciones estan prohibidas por el contrato, y la segunda ademas alteraria el codigo
  verificado por hash en Fase A.
- No corri las 5 extracciones/lecturas restantes (moco-43/44 x pad_adapt/ham_dev, y
  moco-42/ham_dev): el mismo `receipt.json` de arm_b se usa para los dos roles, asi que el
  mismo `TypeError` bloquearia cualquier combinacion de semilla/rol. Ejecutar los 5 exports
  sin poder cerrar el readout no habria producido las cifras pedidas y habria gastado GPU sin
  necesidad.

No verificado:

- Ninguna cifra del brazo B (macro_f1, balanced_accuracy, ece, recall por clase, deltas por
  semilla y promedio, conteo puntuado, hashes de readout). Nada de esto se puede producir con
  los dos CLI sin modificar el lector o fabricar un receipt compatible, ambas cosas fuera de
  alcance de esta sesion.

Bloqueos:

- **El lector no acepta el receipt del productor de mascaras del brazo B tal como esta.**
  `evaluate_overlay_readout.py` asume que `receipt["output_sha256"]` es un diccionario
  `{nombre_archivo: sha256}` (el esquema de `content-exclusion-overlay-v1/receipt.json`);
  el receipt de `seg_masks_026_20261102/full/arm_b/receipt.json` usa un esquema distinto
  (hash agregado unico de las lineas `role\timage_id\tmask_file_sha256\tarm_b_render_sha256`).
  Esto detiene la medicion del brazo B con la cadena actual sin intervencion de quien tenga
  autoridad para decidir: o se adapta el lector (cambio de codigo, fuera de lo que esta sesion
  puede hacer sin autorizacion explicita y sin romper los hashes ya verificados), o el
  productor de arm_b emite un receipt con el esquema de diccionario que el lector espera, o
  se acepta una via distinta de validacion de procedencia para el brazo B. Esta sesion no
  decide cual; lo reporta y se detiene, tal como exige el contrato ante esta situacion.
