# Sesion: impl  |  2026-11-03

## Tarea

Materializar un **espejo PNG sin perdida del pool SSL** (33.620 imagenes de `source_fit`) y, sobre
el, generar las **copias tonales de dos canales** para las tres semillas. Dejarlo todo con recibo
hasheado y con los gates en `false`.

**No lanzar entrenamiento.** La autorizacion de corrida es de la sesion maestra, accion por accion.

## Por que existe este paso, que no estaba en el plan original

Lo encontro una verificacion previa a materializar, el 2026-11-03.

`src/dermssl/pretrain/config.py`, `_validate_transformed_paths`, exige que **los tres conjuntos de
rutas relativas coincidan exactamente** — original, transformada y manifiesto, extension incluida:

```python
if original_paths != manifest_paths or transformed_paths != manifest_paths:
    raise ValueError("las rutas original, transformada y del manifiesto deben coincidir exactamente")
```

Las fuentes del pool son `.jpg`. Entonces la copia transformada **tiene que escribirse como JPEG**,
y la compresion con perdida altera la lesion. Medido sobre un parche sintetico:

| Formato | Pixeles de lesion alterados | Delta maximo |
|---|---:|---:|
| JPEG por defecto | **100 %** | 36 |
| JPEG calidad 100 | 99,6 % | 20 |
| JPEG calidad 100 sin submuestreo | 83,9 % | 3 |
| **PNG** | **0 %** | **0** |

**El problema no es de formato, es de diseno experimental.** En el brazo tratado las dos vistas
diferirian en el tono sobre la piel **y** en ruido JPEG sobre la lesion; el brazo control, que lee
dos veces el mismo archivo, no tiene ese ruido. Eso es un **segundo factor**, y es exactamente lo
que todo el contraste existe para impedir.

**Consecuencia que no se debe perder: no alcanza con escribir PNG.** Los dos brazos tienen que leer
del **mismo** espejo. Si el control leyera el `.jpg` original y el tratado un PNG, la compresion
volveria a ser un segundo factor, solo que del otro lado.

## Advertencia que excede esta tarea

`dermssl.pretrain.tone_transforms.generate_tone_transformations` (`circle_lab_l_star_v1`, el
generador canonico de pares CIRCLe) tiene **exactamente el mismo problema**: escribe en
`output_root / relative` preservando la extension de la fuente. Si alguna corrida CIRCLe previa se
materializo sobre fuentes `.jpg`, su preservacion de lesion tampoco se cumplio.

**No es alcance de esta sesion verificarlo ni corregirlo**, pero si lo es dejarlo escrito en el
Reporte para que la sesion maestra decida. No modificar ese modulo.

## Entra

| Pieza | Donde | Estado |
|---|---|---|
| Cache de mascaras del pool | `~/work/seg_masks_026_pool_20261103/full/masks.source_fit.jsonl` + `masks/source_fit/*.png` | 33.620, join verificado |
| Materializador de dos canales | `src/dermssl/pretrain/tone_augment_pairs.py`, `generate_tone_augmentations_from_records` | revisado |
| Transformacion | `src/dermssl/tone_augment_lab.py` | revisado y corregido el 2026-11-03 |
| Gate de paridad entre brazos | `src/dermssl/pretrain/paired_factor_gate.py` | 14 pruebas |
| Protocolo | `plan-segmentacion/metodos-v8/launch-preparation/protocols/tone-lab-pairs-v1.draft.json` | gates en `false` |
| Manifiesto del pool | `.../config/ssl-overlay-v1/mixed-fit.jsonl`, SHA-256 `afcfab26...1201eabb` | 33.620 `source_fit` |

Fuentes: `/home/jovyan/work/datos/isic2019/` (14.072) y `/home/jovyan/work/datos/isic2020/` (19.548).
Raiz comun `/home/jovyan/work/datos`, que es la que gobierna las rutas relativas del emparejamiento.
Resoluciones observadas en muestra de 300: 256x256 y 224x224, ~20 KB por archivo.

## Sale

1. **Espejo PNG** del pool bajo una raiz nueva, con la misma estructura relativa
   (`isic2019/...`, `isic2020/...`) y extension `.png`. Un recibo con el SHA-256 de cada origen y
   de cada PNG escrito.
2. **Tres juegos de copias tonales**, uno por semilla 42/43/44, cada uno con su
   `tone_transform_manifest.json` y su `revision`.
3. El agregado de `summarize_augmentation_records` por semilla: imagenes, transformadas,
   `fallbacks_by_reason`, `capped`, `gamut_clipped_pixels_total`, `b_sign_flipped_pixels_total`,
   deltas solicitados y realizados en **los dos canales**.
4. La **tasa efectiva de intervencion realizada** por semilla, medida sobre las 33.620, no sobre
   una muestra.
5. El bloque Reporte de este archivo.

## Pasos

1. **Prueba de humo primero.** Espejo + transformacion sobre un subconjunto chico. Medir tiempo y
   tamano reales antes de escribir ~134.000 archivos. Es el mismo patron que se uso con las
   mascaras, donde la estimacion de 11 min resulto ser 7.
2. **Espejo PNG** de las 33.620, preservando la ruta relativa desde `/home/jovyan/work/datos` y
   cambiando solo la extension a `.png`.
3. **Verificar el espejo sin leer su propio recibo**: que cada PNG decodifique a pixeles identicos
   a su `.jpg` de origen. Un espejo que se certifica a si mismo no sirve.
4. **Generar las copias tonales** con `generate_tone_augmentations_from_records`, con
   `image_root` apuntando al **espejo**, no a `/datos`.
5. **Verificar la preservacion de lesion sobre los archivos escritos**, no en memoria: para una
   muestra, que los pixeles de lesion del PNG transformado sean identicos a los del espejo.
6. Recibo con hashes de todo lo consumido y producido.

## Criterios (binarios)

1. El espejo decodifica a **pixeles identicos** al origen en las 33.620. Verificado recomputando
   desde los bytes, no leyendo un recibo.
2. Las rutas relativas del espejo, del manifiesto transformado y de las copias **coinciden
   exactamente**, que es lo que `_validate_transformed_paths` exige.
3. **La preservacion de lesion se cumple sobre el archivo escrito**, no solo en memoria. Igualdad
   exacta sobre los pixeles de lesion, sin tolerancia.
4. Las tres semillas producen copias **distintas entre si** para la misma imagen, y cada
   `ita_delta` se **reproduce desde su manifiesto** via
   `sample_ita_delta(seed, 0, source_sha256)`.
5. La tasa efectiva de intervencion realizada **no cae por debajo del 80 %** en ninguna semilla.
   Medida sobre las 33.620. Si cae, se detiene y se reporta.
6. Ninguna mascara se usa sin verificar su `mask_sha256`.
7. `execution_enabled`, `launch_ready` y `training_started` siguen en `false`.
8. `ruff check .` pasa y los tests de frescura de tablas pasan.
9. Nada se escribe en rutas canonicas. Directorios nuevos, apertura exclusiva.

## Fuera de alcance

- **No lanzar ningun entrenamiento.** Ni humo, ni 40 pasos, ni nada.
- **No modificar** `tone_augment_lab.py`, `tone_augment_pairs.py`, `paired_factor_gate.py`,
  `tone_normalization.py`, `circle.py` ni `tone_transforms.py`. Si parece necesario, el contrato
  esta mal: decirlo en Bloqueos.
- **No corregir el generador canonico `circle_lab_l_star_v1`** aunque tenga el mismo defecto. Se
  reporta, lo decide la maestra.
- **No cambiar ningun gate.** No publicar en W&B. No commitear.
- **No tocar `pad_test` ni `ham_holdout`** por ninguna via.
- **No calibrar** `MAX_ABS_ITA_DELTA`, `feather_sigma` ni los pesos 0,50/0,12 mirando ninguna
  metrica de clasificacion.
- **No componer con la supresion de fondo.** El brazo B esta cerrado en negativo: -7,75 pp en PAD
  con 9/9 intervalos excluyendo cero, auditado.

## Limites que se arrastran al reporte

- El espejo PNG **no recupera** la informacion que la compresion JPEG original ya destruyo. Las
  fuentes del pool ya venian comprimidas; el espejo solo impide **anadir** una segunda perdida
  asimetrica entre brazos. Decirlo asi, no como "sin perdida" a secas.
- Adaptacion de Corbin a SSL, no reproduccion. Sus +5,6 pp de AUC no son la expectativa.
- `ita_delta` se muestrea, no se deriva de un ITA medido: el ITA es indefinido en el 44,3 % del
  pool (b* mediano 0,74).
- El 71,5 % de las imagenes cruza el signo de b*. En esas, la transformacion mueve el color a
  traves del eje azul-amarillo, no a lo largo del locus de tonos de piel.
- El teacher 026 entreno sobre el 99,36 % de las imagenes del pool. La calidad de mascara medida
  es cota superior por memorizacion.
- Las 421 imagenes no transformadas estan enriquecidas en ISIC2020 (+8,95 pp) pero **no difieren
  en tono** (Mann-Whitney p = 0,1657). El p05 del ITA si difiere; con p=0,17 no esta establecido
  ni descartado.
- El pool no tiene piel oscura. Ninguna afirmacion de equidad o fototipo se sostiene.

## Densidad: caveman alto

Verificado y no verificado siempre separados, con el comando que lo demuestra.

---
## Reporte  (lo completa la sesion al terminar)

Evidencia completa, con todas las cifras y los comandos:
`resultados/preparacion_v8/tone_mirror_pool_20261103/run_record.md` y su
`receipt.json` (SHA-256 `6d9186b939460007c4df6634fea64bf0fa78f5a5d8a81b68880c7489102a83e7`).

Todo corrio en UNABIA via `ssh unabia`, con
`/home/jovyan/work/pg_night_venv/bin/python` (3.12.3, numpy 2.5.3, Pillow 12.3.0,
scipy 1.18.0), bajo `~/work/tone-mirror-20261103/`. Driver:
`scripts/tone_mirror_pool_v1.py` (nuevo, solo **llama** a los modulos revisados).

### Verificado

**Prueba de humo antes de escribir (paso 1).** 300 imagenes. Espejo 567 img/s,
65,8 KB/img; transformacion 24,5 ms/img. Las tres extrapolaciones quedaron dentro
del 20 % del real.

**Espejo (criterio 1).** 33.620 PNG, 2.453.502.450 bytes, 51,3 s.
`tone_mirror_pool_v1.py verify-mirror` recomputa desde los bytes y compara arreglos
RGB: `pixel_identical: 33620, mismatched: 0`. El recibo se uso solo como contraste
posterior (`receipt_disagreements: 0`), no como veredicto.
**Control negativo:** invertir un canal de un pixel en una copia hace que el
verificador devuelva `mismatched: 1, max_abs_delta: 67, exit=1`.

**Mascaras (criterio 6).** `verify-masks` sobre las 33.620:
`mask_sha256_mismatched: 0, mask_file_sha256_mismatched: 0`. Ademas
`augment_skin_tone_from_mask_record` recomputa `mask_sha256` por imagen en las 33.199
elegibles. Las 421 inelegibles no usan mascara: copia identidad contada.

**Copias tonales.** `generate_tone_augmentations_from_records`, una corrida por
semilla, en paralelo. 988,1 / 981,7 / 965,0 s. Las tres: 33.199 aplicadas,
`fallbacks_by_reason {ineligible_mask: 421}`, `capped: 0`. Revisiones
`d2890115...`, `592b2bd4...`, `cc0bee05...`. Los agregados de
`summarize_augmentation_records` en los dos canales estan completos en el run_record
(incluidos `gamut_clipped_pixels_total` ~30,2-31,0 M y `b_sign_flipped_pixels_total`
~327-329 M por semilla).

**Que los dos brazos lean del mismo espejo.** El modulo deriva la ruta relativa de
`Path(record["source_image_path"]).relative_to(image_root)`, asi que apuntar
`image_root` al espejo con los registros nombrando `/datos` levantaba `ValueError`.
Se genero `full/masks.mirror.jsonl` (33.620 filas) que **reescribe solo
`source_image_path`** hacia el PNG del espejo y guarda `mirror_of`. Por eso el
`source_sha256` del manifiesto es el hash del PNG del espejo: el archivo que el loop
va a leer.

**Preservacion de lesion sobre el archivo escrito (criterio 3).** Las 33.620 por
semilla, no una muestra: 100.860 archivos, `violations: 0`, igualdad exacta sin
tolerancia. **Control negativo:** invertir un canal de un pixel de lesion da
`violations: 1, lesion_max_abs_delta: 65, exit=1`.

**Tasa efectiva de intervencion realizada (criterio 5), sobre las 33.620.** Medida
como "el archivo escrito difiere del espejo", distinta de `transformed_fraction`:
97,335 % (s42), 97,231 % (s43), 97,249 % (s44). Las tres sobre el 80 %. La brecha
contra el 98,748 % aplicado son las 421 copias identidad mas 475-510 imagenes cuyo
desplazamiento sorteado desaparecio al cuantizar a uint8.

**Reproduccion de `ita_delta` (criterio 4).** `sample_ita_delta(seed, 0,
source_sha256)` recomputado sobre las 99.597 filas aplicadas: `replay_mismatch_count:
0`, tolerancia cero.

**El gate real acepta el producto (criterio 2).** No se compararon nombres: se corrio
`config.collect_paired_images` con la revision real de cada manifiesto, que ademas
rehashea los 67.240 archivos por semilla. 33.620 pares validados en cada una
(20,0 / 17,5 / 16,5 s).

**Gates (criterio 7).** `execution_enabled`, `launch_ready`, `training_started`
siguen en `false` en `tone-lab-pairs-v1.draft.json`; esa ruta no aparece en
`git status`. No se lanzo entrenamiento, no se publico en W&B, no se commiteo, no se
toco `pad_test` ni `ham_holdout` (ni se resolvieron sus rutas).

**Criterio 8.** `ruff check .` → `All checks passed!`.
`pytest -q tests/test_readme_tables_fresh.py tests/test_resultados_readme_fresh.py`
→ `20 passed`.

**Criterio 9.** Todo bajo `~/work/tone-mirror-20261103/`, directorio nuevo. El espejo
se escribio con `O_CREAT|O_EXCL`.

### Desvio de un criterio, con su mecanismo identificado

**Criterio 4, primera mitad: no se cumple literalmente.** 449 de 33.620 filas
(1,34 %) tienen al menos dos semillas con salida byte-identica. 443 se explican
porque en >=2 semillas la salida es igual al espejo. Las 6 restantes son sorteos
distintos pero muy cercanos: la brecha maxima entre los deltas que colisionan es
**0,176 grados** (~0,088 unidades de b*), por debajo de un paso de uint8.

Lo medido que separa las dos lecturas: **filas donde dos semillas sortearon el mismo
`ita_delta`: 0**. El sorteo es distinto en el 100 % de las filas; lo que colisiona es
el entero de 8 bits que se escribe. Es cuantizacion, no un fallo de semillado. No se
presenta como criterio cumplido.

### No verificado

- **Si alguna corrida CIRCLe previa se materializo sobre fuentes `.jpg`.** Requiere
  auditar los manifiestos de esas corridas. Fuera de alcance por contrato.
- **Equivalencia numerica del espejo con la imagen original sin comprimir.** No
  existe tal referencia: las fuentes del pool ya venian en JPEG. El espejo impide
  **anadir** una segunda perdida asimetrica entre brazos; no recupera la primera.
- **Que el loop entrene.** No se lanzo nada, por contrato. El gate de emparejamiento
  si quedo verificado; que el entrenamiento corra, no.
- **Apertura exclusiva de los PNG transformados.** El `Image.save` del modulo
  revisado no usa `O_EXCL`. La garantia ahi es el chequeo previo de directorio vacio,
  no una apertura atomica. El espejo si usa `O_EXCL`.
- **Nombre engañoso en un artefacto propio:** la clave que imprime el driver se llama
  `files_byte_identical_outside_lesion`, pero mide igualdad del arreglo decodificado,
  no de los bytes del archivo. Se dejo como corrio: el recibo ya estaba hasheado y
  cambiar el artefacto despues de sellarlo es peor que el nombre.

### Reporte que excede esta tarea, para que lo decida la maestra

`dermssl.pretrain.tone_transforms.generate_tone_transformations`
(`circle_lab_l_star_v1`) escribe en `output_root / relative` preservando la extension
de la fuente. **Mismo defecto exacto:** sobre fuentes `.jpg`, su copia transformada
sale como JPEG y su preservacion de lesion no se cumple en el archivo escrito. Leido
en el codigo, no corrido. No se modifico el modulo.

### Bloqueos

Ninguno. El contrato alcanzo para ejecutar la tarea completa.

Dos decisiones quedan para la maestra, no son bloqueos de esta sesion:

1. Que hacer con `circle_lab_l_star_v1`.
2. Si el criterio 4 se reescribe en terminos del `ita_delta` sorteado (que se cumple
   al 100 %) o se acepta el 1,34 % de colisiones por cuantizacion en los bytes
   escritos.
