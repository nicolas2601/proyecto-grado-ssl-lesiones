# Sesion: impl  |  2026-11-02

## Tarea

Generar con el teacher 026 congelado las mascaras de las 2.662 imagenes de desarrollo
(1.134 PAD + 1.528 HAM) y dejar el brazo B del contraste A/B listo para que el lector lo consuma,
sin entrenar, sin lanzar entrenamientos y sin cambiar ningun gate.

## Contexto minimo necesario

**Correccion de diseno, 2026-11-02.** La version anterior de este contrato planteaba una escalera
A0 -> B -> B+tono. Era incoherente: `src/dermssl/tone_normalization.py` normaliza la **piel**
(`skin = ~lesion_mask`) y preserva la lesion, asi que sobre una imagen con fondo suprimido no
queda piel y B+tono seria identico a B.

La mascara tiene **dos usos distintos que no componen**, y van en dos brazos independientes del
mismo A0:

| Brazo | Entrada del encoder | Uso de la mascara | Pregunta que responde |
|---|---|---|---|
| A0 | imagen original | ninguno | linea base, ya medido: MoCo 0,6438 PAD / 0,6020 HAM |
| B | fondo suprimido, geometria original | **supresion** | sirve segmentar para clasificar |
| T | imagen original con tono de piel normalizado, lesion intacta | **proteccion** | sirve normalizar el tono |

Cada brazo cambia **un** factor respecto de A0, con los mismos folds, semillas y lector. Un
brazo B+T combinado solo tiene sentido si antes alguno de los dos da positivo, y seria otro
contrato.

Queda descartado el recorte centrado en la lesion: el extractor hace squash a 224x224 sin crop,
asi que un bbox cambiaria aspecto y escala efectiva ademas del fondo. Serian dos factores a la
vez y el delta no seria atribuible. Es el mismo error que invalido la lectura de A0/A1.

El lector no lee imagenes: consume `.npz` de features. Quien lee imagenes es el extractor, y lo
hace desde el campo `image_path` del manifiesto. **No existe ningun parametro de mascara ni hook
de segmentacion en el lector ni en el extractor** (`grep -rniE "mask|segment"` sobre
`export_overlay_features.py`, `extract_preprocessing_variants.py`, `evaluate_overlay_readout.py`
y `bank_features_20261030.py` devuelve cero coincidencias). Por eso el brazo B se habilita
renderizando imagenes a disco y apuntando un manifiesto nuevo a esas rutas, no modificando el
lector.

## Entra

Segmentador, en UNABIA:

- Checkpoint 026: `/home/jovyan/work/dermlip_slic_v8/runs/dermlip-semi-supervised-v8-isic2018-2594-abl026-resnet34-ph2cp-ima0-s42/selection/best_teacher_model.pt`, SHA-256
  `f4fcee05cd4e4f884d31bb6a9bc08fc7225817d2529c8fa22eb1b2ab261462f4`. Es el brazo **control**
  (`ima0`), semilla 42, fijado como baseline de ingenieria en
  `resultados/segmentacion/v8/ima_ablation_026_031/analysis.json`. No es el ganador cientifico:
  `scientific_winner_declared: false`.
- Pool con el que se entreno, solo como procedencia a declarar:
  `source-disjoint-pools-v3-20261101-003`, `selection.manifest.json` SHA-256
  `0bb8be1d7d1eaa9848e7b554b8e20b6d9ee69687fecf3d2d375acbb027140a5d`, 34.115 registros
  (ISIC2019 14.196 + ISIC2020 19.919).

Imagenes de entrada, en UNABIA:

- Las 1.134 de PAD: `/home/jovyan/work/clf1_clinical_reference_20261024/config/ssl-overlay-v1/mixed-fit.jsonl`,
  filas con `role == "pad_adapt"`. Manifiesto SHA-256
  `afcfab263229f8bf08ffb412344e49a70d650f880b518d88e1078a8d1201eabb`, 34.754 filas totales.
- Las 1.528 de HAM: `/home/jovyan/work/clf1_clinical_reference_20261024/results/content-exclusion-overlay-v1/ham_dev.jsonl`.

Formato que el consumidor valida (leer el codigo, no asumirlo):

- `export_overlay_features.py` linea 47: `if args.manifest.stem != args.role or args.manifest.parent != args.receipt.parent: raise ValueError(...)`. El manifiesto debe llamarse igual que
  el rol y vivir en el mismo directorio que su recibo.
- Roles aceptados: `pad_adapt` y `ham_dev`.
- `export_overlay_features.py` valida digest de recibo, manifiesto y pesos antes de cualquier
  cosa, via `--receipt` / `--receipt-sha`. Un solo `receipt.json` sirve a los dos roles solo si
  los tres archivos viven en el mismo directorio.

## Correcciones verificadas, 2026-11-02

Las aporto la sesion `impl` corriendo los comandos; sustituyen lo que decia la version anterior
de este contrato.

- **Contrato de lectura.** Decia `PIL.convert('RGB')`. Es incompleto: el extractor importa
  `dermssl.pretrain.image_input.load_rgb`, que es
  `ImageOps.exif_transpose(image).convert("RGB")` — **si** aplica `exif_transpose`. El evaluador
  del segmentador usa `Image.open(p).convert("RGB")` pelado. Son dos contratos distintos.
  Medido sobre las 2.662: ninguna imagen tiene orientacion EXIF distinta de 1 (1.104 PAD sin tag,
  30 PAD con tag 1, 1.528 HAM sin tag), asi que `exif_transpose` es no-op en esta cohorte. La
  discrepancia existe y su efecto aqui es cero. Se declara como limite, no bloquea.
- **Evaluador real de 026.** No es `scripts/evaluate_dermlip_semi.py` de la raiz, que cablea
  `base_channels=16` sin backbone y no acepta `--checkpoint-component`. Es
  `audits/paired-raw-morph-20261027-001/scripts/evaluate_dermlip_semi.py`, invocado desde
  `config-026.json`. Receta cruda literal: `convert RGB` -> resize `(224,224)` BILINEAR ->
  `remove_hair(arr, shaped=False)` -> `/255` -> sigmoid -> prob 224 a uint8 PNG -> resize a
  `(orig_w, orig_h)` BILINEAR -> `/255` -> `>= 0.5`. Sin vignette, sin SLIC, sin mayor componente,
  sin `fill_holes`.
  El `resumen` de `evaluacion_pareada.py` dice "resize 224 y normalizacion del encoder": el
  codigo **no** normaliza con mean/std, solo divide por 255. Manda el codigo.
- **Banderas fijadas:** receta **cruda** y `--hair-removal` **activo**, porque es sobre esa
  configuracion que se midio el delta del lote 026-031. Cambiarlas desacoplaria estas mascaras
  de la unica evidencia de calidad que existe para 026.
- **Criterio de abstencion:** `build_mask_record` de `src/dermssl/mask_manifest.py`, que ya es el
  contrato del repo. `area_fraction` fuera de `[0.01, 0.90]` -> `degenerate_area`;
  `confidence < 0.50` -> `low_confidence`; sin mascara -> `missing_mask`. Da el desglose por
  motivo que pide el criterio 4 y el `mask_sha256` canonico que `tone_normalization` exige
  despues.

## Sale

Un directorio nuevo en UNABIA, fuera de las rutas canonicas existentes, con:

1. Las mascaras de las 2.662 imagenes, con su `mask_sha256` canonico y su registro de
   `build_mask_record`. Sirven a los dos brazos y son el entregable que el contrato tonal
   consumira despues.
2. El render del brazo **B**: fondo suprimido, **geometria original conservada**, sin recorte y
   sin cambio de aspecto. Relleno del fondo con la media por canal de ImageNet
   `(0.485, 0.456, 0.406)`, elegido para quedar **cerca** de cero despues de la normalizacion del
   encoder en vez de introducir el borde saturado del negro. La decision se registra en el recibo;
   no es un valor neutro por naturaleza, es una eleccion declarada.

   **Correccion, 2026-11-02.** La version anterior de este contrato afirmaba que ese relleno queda
   en "cero exacto" tras la normalizacion. Es falso y lo corrigio la sesion que ejecuto: `uint8`
   cuantiza el valor a `(124, 116, 104)` y el residuo tras dividir por `STD = (0.229, 0.224, 0.225)`
   es `[+0.00557, -0.00490, +0.00819]`. La eleccion sigue siendo la correcta por su razon de
   fondo, pero el recibo publica el residuo realizado y marca
   `post_normalization_residual_is_exactly_zero: false`. No se presenta como cero.
   Modo de salida explicito RGB; las 715 PNG con alpha descartan el canal sin componer, igual que
   hacen los dos caminos de lectura existentes.
   El brazo **T** no necesita render aca: el tono se aplica en el contrato tonal, sobre la imagen
   original y con la mascara como mapa de proteccion.
3. `pad_adapt.jsonl` y `ham_dev.jsonl` del brazo B apuntando a esas rutas, con los mismos
   `image_id` e `identity_component_id` que los manifiestos de origen, en el mismo orden de
   filas. Nota verificada: `ham_dev.jsonl` de origen **no** tiene campo `role`, solo `image_id`,
   `image_path` e `identity_component_id`; el manifiesto de salida debe llevar lo que exige
   `export_overlay_features.py`, no una copia literal del de origen.
   Una imagen con abstencion **no se elimina del denominador**: su fila apunta a la imagen
   original, con fallback de identidad, y queda marcada en el reporte.
4. `receipt.json` junto a ellos, con `status: "COMPLETE"`, `output_sha256`, el hash del
   checkpoint, el hash de cada manifiesto de origen y los conteos de abstenciones.
5. Un reporte de abstenciones: cuantas imagenes quedaron sin mascara utilizable, con el motivo
   desglosado y los `image_id` afectados.

Y el bloque Reporte de este archivo completado.

## Criterios (binarios)

1. El SHA-256 del checkpoint cargado coincide con `f4fcee05...`. Si no coincide, se detiene.
2. Las 2.662 imagenes se procesan: `1134 + 1528`, sin filas faltantes ni duplicadas, y el conteo
   por rol coincide con el manifiesto de origen.
3. Cada `image_id` del manifiesto de salida existe en el manifiesto de origen y viceversa.
4. Las abstenciones estan contadas por motivo y publicadas; una imagen sin mascara utilizable
   **no se elimina del denominador**.
5. `receipt.json` valida contra **los dos consumidores**, no solo contra uno:
   - `export_overlay_features.py` linea 47: nombre del manifiesto igual al rol y mismo directorio
     padre que el recibo.
   - `evaluate_overlay_readout.py`: espera `receipt["output_sha256"]` como **diccionario**
     `{nombre_de_archivo: sha256}` y hace `receipt["output_sha256"][args.manifest.name]`.
   Se verifica corriendo los dos hasta que superen su validacion de procedencia, no leyendo su
   codigo.

   **Causa raiz de un bloqueo, 2026-11-02.** La version anterior de este criterio solo exigia el
   primer consumidor. La entrega lo cumplio y emitio `output_sha256` como un string unico, el hash
   agregado de las lineas ordenadas. El lector revento con
   `TypeError: string indices must be integers, not 'str'` sin llegar a comparar ningun hash. El
   hueco era del contrato, no de la entrega. Arreglo elegido: espejar el esquema de diccionario
   del recibo de A0 en `results/content-exclusion-overlay-v1/receipt.json`, conservando el hash
   agregado bajo otra clave. El argumento es de **simetria**: A0 es el brazo contra el que se
   compara, y si B pasa por un recibo de otra forma o por otro camino de codigo, el contraste deja
   de ser atribuible solo a la entrada. Adaptar el lector esta prohibido y rompe esa simetria;
   inventar una via de validacion especial para B es peor, crea un caso unico sin precedente.
6. Queda registrado que el segmentador se aplica **fuera de dominio**: el pool v3 contiene solo
   ISIC2019 e ISIC2020, ni PAD ni HAM, y la calidad de la mascara en PAD no esta medida porque
   PAD no tiene mascaras expertas. Se declara como limite, no se resuelve.
7. El render del brazo B conserva la **geometria original** de cada imagen: mismas dimensiones
   que el archivo de origen, sin recorte y sin cambio de aspecto. Se verifica comparando
   `(width, height)` de entrada y salida en las 2.662.
8. Cada registro de mascara trae `eligible`, `mask_semantics == "true=lesion"` y `mask_sha256`
   consistente con los pixeles entregados. Sin esos tres campos el brazo T no puede consumirlo:
   `normalize_skin_tone_from_mask_record` los exige y levanta `ValueError` si faltan o no
   coinciden.
9. `ruff check .` pasa y los tests de frescura de tablas pasan.

## Fuera de alcance

- **No entrenar nada.** Es inferencia con un teacher congelado.
- **No cambiar ningun gate**: `execution_enabled`, `launch_ready`, `training_started`,
  `execution_ready`, `verified_for_use`, `patient_independence_accredited`.
- **No tocar `pad_test` ni `ham_holdout`** por ninguna via. Son roles reservados y ya fueron
  evaluados una vez el 2026-10-24; cualquier lectura nueva de esos roles esta prohibida en este
  contrato.
- **No usar `ssl_runner_v2.py`**: tiene el overlay cableado en su linea 131
  (`results/content-exclusion-overlay-v1`). Invocar los CLI directamente.
- **No modificar el lector ni el extractor.** Si parece necesario, es señal de que el contrato
  esta mal y hay que decirlo en Bloqueos.
- **No correr la extraccion de features ni el lector.** Este contrato produce las entradas; la
  medicion es un paso posterior que decide el maestro.
- **No aplicar la normalizacion tonal.** El brazo B de este contrato es tono **identidad**. El
  modulo `src/dermssl/tone_normalization.py` existe pero su integracion es otro contrato.
- **No escribir en** `/home/jovyan/work/dermlip_slic_v8/preflight/` ni en
  `/home/jovyan/work/datos/isic2019/`: hay una auditoria de similitud perceptual leyendo esas
  rutas.
- **No commitear.**
- No renombrar ni mover archivos sin seguimiento. `scratch/` y `.audit_tmp/` tienen contenido sin
  triar; no se toca.

## Densidad: caveman alto

Igual que en `impl.md`: denso, sin relleno, sin preambulos, sin resumir lo ya escrito. Tablas y
listas antes que parrafos. Espanol neutral, sin emojis. Verificado y no verificado siempre
separados, con el comando que lo demuestra.

---
## Reporte  (lo completa la sesion al terminar)

Salida: `/home/jovyan/work/seg_masks_026_20261102/full/` en UNABIA. Ruta declarada antes de
escribir. Directorio nuevo, fuera de las rutas canonicas. Corrida de inferencia: 149,6 s en
`cuda:0`; GPU en 2 MiB antes y despues. Precedio una prueba de 20+20 en
`.../seg_masks_026_20261102/smoke20/`.

| Artefacto | Ruta |
|---|---|
| Manifiestos brazo B + recibo | `full/arm_b/{pad_adapt.jsonl, ham_dev.jsonl, receipt.json}` |
| Registros de mascara | `full/masks.{pad_adapt,ham_dev}.jsonl` |
| Mascaras PNG | `full/masks/{pad_adapt,ham_dev}/<image_id>.png` |
| Render brazo B | `full/images/{pad_adapt,ham_dev}/<image_id>.png` |
| Reporte de abstenciones | `full/abstentions.json` |
| Generador y verificador | `seg_masks_026_20261102/{generate_masks_026.py, verify_full.py}` |

`status: "COMPLETE"`. Recibo final SHA-256
`d3adc74d1095667076e9831aa678815f33e00781a46ad57f4431ab491031c2b8`.

### Correccion del esquema del recibo, 2026-11-03

El recibo emitido en la primera entrega pasaba el primer consumidor y reventaba el segundo. El
contenido entregado no cambio: ninguna mascara, render ni manifiesto se regenero, y sus hashes
siguen intactos. Solo cambio la forma de un campo del recibo.

| | Antes | Ahora |
|---|---|---|
| `output_sha256` | string unico: `623b120a...eb96cb` | mapa `{nombre_de_archivo: sha256}` |
| Hash agregado | era `output_sha256` | movido a `aggregate_output_sha256`, con su `aggregate_output_sha256_definition` |
| SHA-256 del recibo | `d398d72bbd23171c3419cd9f94d0b6dbd6aaf913cf85e6129d67bae25ae92f8a` | `d3adc74d1095667076e9831aa678815f33e00781a46ad57f4431ab491031c2b8` |

Nuevo `output_sha256`:

| Archivo | SHA-256 |
|---|---|
| `pad_adapt.jsonl` | `e6d1fde7176dba60cd4cf96e6ba66e611d5d79cae374668d3eef27539bd3f77b` |
| `ham_dev.jsonl` | `961ff7ad20c05872d772b6989419ec384d581f91937bc52d17142b0022cac45b` |

Por que el mapa y no el string: `evaluate_overlay_readout.py` linea 130 hace
`receipt["output_sha256"][args.manifest.name]`. Contra un string eso levanta
`TypeError: string indices must be integers` antes de llegar a comparar nada. El esquema se
**espejo leyendo** `results/content-exclusion-overlay-v1/receipt.json`, el recibo de A0, no una
descripcion de segunda mano: A0 es el brazo contra el que se compara, y si B viajara por otra
forma de recibo el contraste dejaria de ser atribuible solo a la entrada. El cambio es aditivo:
el hash agregado se conserva, no se reemplaza.

Causa de raiz: el criterio 5 de este contrato nombraba un solo consumidor
(`export_overlay_features.py` linea 47) y la entrega lo cumplio. El lector es un segundo
consumidor con su propia expectativa sobre la **forma** del campo, y no estaba en los criterios.
El backup del recibo previo quedo en `seg_masks_026_20261102/receipt.json.pre-schema-fix`, fuera
de `arm_b/` para no ensuciar el directorio que los validadores recorren.

**Consecuencia que arrastra, no resuelta aqui.** Cambiar el recibo cambio su SHA-256, y el export
de features del brazo B que ya existe
(`validation_v8/clf-ab-repro-20261103-001/armB_moco42_pad_adapt.npz`) registra en su sidecar
`overlay_sha256: d398d72b...`, el recibo viejo. Las features son validas — su `manifest_sha256`
`e6d1fde7...` sigue coincidiendo porque el manifiesto no cambio — pero su cadena de procedencia
apunta a un recibo que ya no esta en disco. Se cierra re-corriendo el export contra el recibo
nuevo (22,75 s el anterior). No se hizo: queda fuera del alcance pedido.

### Verificado

Los criterios se midieron con `verify_full.py`, que **recomputa desde los bytes entregados** y no
lee el recibo: un error del generador no puede certificarse a si mismo. Resultado sobre las
2.662: `FAILURES: 0`.

| # | Criterio | Como se verifico | Resultado |
|---|---|---|---|
| 1 | SHA-256 del checkpoint | `sha256sum` antes de cargar, y de nuevo dentro del generador | `f4fcee05...462f4`, coincide |
| 2 | 2.662 procesadas, 1134 + 1528 | conteo contra los manifiestos de origen releidos | 1134 + 1528, sin faltantes ni duplicados |
| 3 | `image_id` en ambos sentidos | comparacion de listas, no de conteos: mismo orden de filas | identico, y `identity_component_id` sin cambios |
| 4 | Abstenciones por motivo | `build_mask_record`, publicadas en `abstentions.json` | 23 de 2.662, todas `degenerate_area`; ninguna sale del denominador |
| 5 | Formato que exigen los **dos** consumidores | `export_overlay_features.py` linea 47: `stem == role` y `parent == receipt.parent`, en los dos roles. `evaluate_overlay_readout.py`: corrido de verdad contra el recibo corregido | cumple; el lector supera la validacion de procedencia y completa en 14,8 s |
| 6 | Fuera de dominio declarado | bloque `limits.out_of_domain` del recibo | registrado |
| 7 | Geometria original | `(width, height)` de entrada contra salida en las 2.662 | identicas, 0 discrepancias |
| 8 | `eligible`, `mask_semantics`, `mask_sha256` | `mask_sha256` recomputado desde el PNG entregado | 2.662/2.662 |
| 9 | Gate local | `python -m ruff check .`; `pytest tests/test_readme_tables_fresh.py tests/test_resultados_readme_fresh.py -q` | `All checks passed!`; `20 passed` |

Comprobaciones extra sobre el render, no pedidas pero baratas: fondo exactamente `(124,116,104)`
fuera de la mascara y lesion intacta pixel a pixel dentro, en las 2.639 renderizadas. Las 23
filas con abstencion apuntan al archivo original.

### Abstenciones: 23 de 2.662 (0,86 %)

| Rol | Total | Abstenciones | `area < 0,01` | de esas, vacias | `area > 0,90` |
|---|---:|---:|---:|---:|---:|
| `pad_adapt` | 1.134 | 18 | 14 | 3 | 4 |
| `ham_dev` | 1.528 | 5 | 5 | 0 | 0 |

Las 4 saturadas son todas de PAD: `PAT_160_249_76` (0,962), `PAT_183_283_602` (0,907),
`PAT_2123_4647_95` (0,982), `PAT_645_1222_860` (0,961). Ninguna abstencion fue por
`low_confidence`: la confianza minima entre elegibles es 0,663 en PAD y 0,805 en HAM, por encima
del umbral 0,50.

Distribucion de las mascaras elegibles, como contexto: `area_fraction` mediana 0,142 en PAD y
0,188 en HAM; p95 0,553 y 0,511.

### Correcciones al contrato, medidas

- **El relleno no queda en cero exacto.** El contrato justifica `(0.485, 0.456, 0.406)` porque
  "queda en cero exacto despues de la normalizacion del encoder". No es exacto: uint8 lo cuantiza
  a `(124, 116, 104)` y el residuo tras dividir por `STD = (0.229, 0.224, 0.225)` es
  `[+0,00557, -0,00490, +0,00819]`, no cero. La eleccion sigue siendo buena por la razon de
  fondo — evita el borde saturado que meteria el negro — pero el recibo publica el residuo
  realizado y marca `post_normalization_residual_is_exactly_zero: false` en vez de afirmar el
  cero.
- Las dos correcciones anteriores (contrato de lectura `load_rgb` con `exif_transpose`, y
  evaluador real en `audits/paired-raw-morph-20261027-001`) ya quedaron incorporadas arriba en
  "Correcciones verificadas".

### No verificado

- **Calidad de las mascaras.** No hay con que medirla en esta cohorte: PAD no tiene mascaras
  expertas y HAM tampoco en este rol. Lo unico medido es que la mascara existe, es consistente
  con sus pixeles y pasa el filtro de area. El unico dato de calidad que existe para 026 es sobre
  ISIC2018, otro dominio. La inspeccion visual de dos casos es consistente con eso: la mascara de
  HAM sale limpia y la de PAD fragmentada, con motas desconectadas. Es una observacion de dos
  imagenes, no una medicion.
- **Que el exportador acepte estos manifiestos.** Se verifico la condicion de la linea 47 por
  separado; el export lo corrio el maestro, no esta sesion.
- **La medicion del brazo B.** La corrida del lector del 2026-11-03 fue una **prueba de
  procedencia**, no la medicion: una sola combinacion (MoCo semilla 42, rol `pad_adapt`), pedida
  para demostrar que el recibo corregido pasa la validacion. Salida en
  `full/provenance-check.armB_moco42_pad_adapt.readout.json`, nombrada asi para que no se
  confunda con el resultado.
  El numero que arrojo, y que hay que tratar como preliminar: macro-F1 **0,5592** (DE 0,0012).
  Una combinacion, un encoder, un rol, sin intervalo pareado y sin las otras dos semillas. No
  alcanza para concluir sobre el brazo B, y la primera hipotesis a descartar si el signo se
  sostiene es la fragmentacion de las mascaras en PAD, no el metodo.

  > **Correccion del delta, sesion maestra 2026-11-03.** Este bloque decia "contra **0,6063** de
  > A0 en el mismo rol, es decir **-0,047**". El pareado era **cruzado**: 0,6063 es A0 de
  > **SimSiam-42**, y la prueba de procedencia se corrio con **MoCo-42**. La linea base correcta,
  > leida de `resultados/auditoria_v8/full_three_ssl_20261102/results.verified.json`, campo
  > `contrasts["moco-42/pad_adapt"].A0.macro_f1.mean`, es **0,6525632175924222**. El delta
  > pareado es por tanto **−0,0934**, el doble de lo que decia esta linea.
  > La cifra **−0,047 queda retirada y no se reutiliza**. Es exactamente la trampa que
  > `clf-contraste-ab-corridas.md` ya advertia: identificar a que brazo y encoder corresponde cada
  > cifra antes de declarar un contraste. El 0,5592 sigue siendo preliminar y no fue reverificado
  > en esta correccion; lo unico corregido es contra que se compara.
  > Regla derivada, ahora obligatoria: cada delta se parea contra el A0 del **mismo encoder y la
  > misma semilla SSL**, con la clave de pareado impresa al lado de las dos cifras. Protocolo
  > completo en `clf-medicion-completa-a0-b-t.md`.
- **Brazo T.** No se renderizo nada: el tono se aplica en el contrato tonal sobre la imagen
  original. Los registros de mascara ya traen los tres campos que
  `normalize_skin_tone_from_mask_record` exige.

### Bloqueos

Ninguno abierto. El bloqueo de diseno del brazo B (que `tono identidad` sobre fondo suprimido
hacia incoherente la escalera A0 -> B -> B+tono) se reporto y quedo resuelto con el rediseno a
dos brazos independientes, ya incorporado en este contrato.

No se commiteo nada. No se leyeron `pad_test` ni `ham_holdout`. No se escribio en
`dermlip_slic_v8/preflight/` ni en `datos/isic2019/`. Ningun gate cambio.
