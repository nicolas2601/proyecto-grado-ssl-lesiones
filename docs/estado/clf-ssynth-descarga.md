# Sesion: impl  |  2026-11-03

## Tarea

Traer **S-SYNTH `output_10k.zip`** a UNABIA, verificarlo, descomprimirlo y construir el **indice
de parametros** que la sesion maestra va a consumir para validar un estimador de ITA.

**No implementar ningun estimador. No medir ITA. No lanzar entrenamiento.** La parte analitica
la hace la maestra; esta sesion deja el dato puesto y acreditado.

## Por que existe este paso

La linea tonal depende de un estimador de ITA cuya calidad **nunca se midio**. El paper
companion de Bencevic ([arXiv:2504.04494](https://arxiv.org/abs/2504.04494)) midio cuatro
metodos sobre S-SYNTH y los clasicos —la familia del nuestro— quedaron en **0,29 de exactitud
balanceada**. No sabemos donde cae el nuestro.

S-SYNTH permite saberlo porque es el unico conjunto con **tono verdadero conocido**: la
fraccion de melanosomas es un parametro del renderizado, no una estimacion sobre pixeles.

## Datos verificados por API antes de escribir este contrato

| Dato | Valor | Como se verifico |
|---|---|---|
| Archivo | `data/synthetic_dataset/output_10k.zip` | API de HF |
| Tamano | **37,971 GB** | `size` del arbol de HF |
| Licencia | **CC0-1.0**, dominio publico | tarjeta del dataset |
| Formato | **ZIP64** | `PK\x06\x06` al final del archivo |
| Descarga parcial | admitida (`accept-ranges: bytes`, codigo 206) | `curl -sIL` y `curl -r -64` |
| Rejilla | **50 niveles de melanina** (0,01 a 0,50) x **19 iluminaciones** (0 a 18) | `10k_dataset_release.csv`, 10.000 filas |
| Balance | ~200 imagenes por nivel (min 173, max 241) | conteo sobre el mismo CSV |

La maestra ya bajo `params_lists.zip` (596 KB) y de ahi salen las cifras de la rejilla.

**Decidido: se baja el archivo completo, no un subconjunto por rango.** Con las 10.000 imagenes
no hay decision de muestreo que tomar, y por lo tanto no hay sesgo de muestreo posible.

**Discrepancia que hay que arrastrar al reporte:** el paper dice *"18 distinct lighting
conditions"*; la rejilla real tiene **19** (indices 0 a 18). Si se cita el numero, se cita el
medido.

**Trampa verificada:** `dataset_splits/mel_var/test_images.txt` tiene 1.815 rutas pero **todas
son `mel_0.41`**. Es un split de una sola melanina. No usarlo como muestra balanceada.

## Restriccion operativa que no se puede violar

```
/home/jovyan/work   40T  1,1T usado   39T libre    3%
/            (overlay)   98G   74G usado   20G libre   80%
```

**Todo —descarga, descompresion y temporales— va a `~/work`.** El overlay tiene 20 GB libres;
un descomprimido de ~38 GB que se derrame a `/tmp` llena el pod y lo rompe.

Exportar `TMPDIR` dentro de `~/work` antes de descomprimir. Verificar el espacio **despues** de
descomprimir, no solo antes.

## Entra

| Pieza | Donde |
|---|---|
| Archivo | `https://huggingface.co/datasets/didsr/ssynth_data/resolve/main/data/synthetic_dataset/output_10k.zip` |
| Rejilla de parametros | `params_lists.zip` -> `params_lists/10k_dataset_release.csv` |
| Destino | directorio **nuevo** bajo `~/work/`, apertura exclusiva |

Forma de la ruta dentro del zip, ya observada:

```
.../skin_036/hairModel_018/mel_0.41/fB_0.002/lesion_11/T_020/
    HbO2x0.1Epix0.025/hairAlb_0.57-0.57-0.57/light_rural_asphalt_road_4k/image.png
```

## Sale

1. El zip descargado, con su **SHA-256 recomputado desde los bytes en disco**.
2. El contenido descomprimido bajo una raiz nueva.
3. **`ssynth_index.jsonl`**: una fila por imagen con, como minimo:
   `relative_path`, `image_sha256`, `mel` (float), `light` (nombre del HDRI), `skin_id`,
   `hair_model`, `lesion_id`, `time_point`, `frac_blood`, y la ruta de la mascara pareada si
   existe.
4. **Conciliacion contra `10k_dataset_release.csv`**: cuantas de las 10.000 filas del CSV
   encuentran su imagen, y cuantas imagenes no aparecen en el CSV. Los dos sentidos.
5. La **distribucion medida** de `mel` y de `light` sobre lo que realmente se descomprimio, no
   sobre el CSV.
6. Recibo con hashes de todo lo consumido y producido.
7. El bloque Reporte de este archivo.

## Pasos

1. **Prueba de humo primero.** Bajar los primeros ~200 MB por rango y medir velocidad real.
   Extrapolar el tiempo total **antes** de comprometer la descarga completa. Mismo patron que
   se uso con el espejo PNG, donde la estimacion de 11 min resulto ser 7.
2. **Espacio antes.** Registrar `df -h ~/work` y `df -h /` antes de empezar.
3. **Descargar** a un directorio nuevo bajo `~/work`, con reanudacion (`curl -C -`).
4. **Verificar el archivo**: SHA-256 recomputado desde el disco, y `unzip -t` o equivalente para
   confirmar que el ZIP64 no quedo truncado. Un archivo que se certifica por su tamano no sirve.
5. **Descomprimir** con `TMPDIR` dentro de `~/work`. Registrar `df` despues.
6. **Construir `ssynth_index.jsonl`** parseando los parametros **de la ruta**, no del CSV.
7. **Conciliar** index contra CSV en los dos sentidos y reportar los numeros.
8. Recibo.

## Criterios (binarios)

1. El SHA-256 del zip se **recomputa desde los bytes en disco**, no se toma de un encabezado
   HTTP ni del arbol de HF.
2. El zip pasa una prueba de integridad estructural antes de descomprimirse.
3. `df -h /` **despues** de descomprimir muestra que el overlay no se consumio. Si el overlay
   bajo de 10 GB libres, se detiene y se reporta.
4. `ssynth_index.jsonl` tiene una fila por imagen descomprimida, con `mel` y `light` parseados
   de la ruta.
5. La conciliacion contra el CSV se reporta **en los dos sentidos**, con los numeros, sin
   redondear ni omitir el lado que de peor.
6. La distribucion de `mel` cubre los **50 niveles** y la de `light` los **19**. Si falta
   alguno, se reporta cual, no se promedia por encima.
7. Nada se escribe fuera del directorio nuevo bajo `~/work`.
8. `execution_enabled`, `launch_ready` y `training_started` siguen en `false`.
9. `ruff check .` pasa y los tests de frescura de tablas pasan.

## Fuera de alcance

- **No implementar ningun estimador de ITA.** Ni el de Bencevic, ni CLAHE, ni Dullrazor, ni
  k-means. Eso lo hace la maestra.
- **No calcular ITA, L\*, b\* ni ninguna metrica de color.** Esta sesion mueve y cataloga datos.
- **No lanzar entrenamiento.** Ni humo, ni un paso.
- **No modificar** ningun modulo de `src/dermssl/`.
- **No tocar** el espejo PNG ni las copias tonales de `~/work/tone-mirror-20261103/`.
- **No tocar `pad_test` ni `ham_holdout`** por ninguna via.
- **No cambiar ningun gate.** No publicar en W&B. No commitear.
- **No bajar los otros zips** (`10k_hairDensity`, `calChart`, `frame`, `ruler1`,
  `mel_variation_selected`, etc.). Solo `output_10k.zip`.

## Limites que se arrastran al reporte

- S-SYNTH son **renders digitales con camara RGB**, no fotografias. Los autores declaran que
  falta evaluar realismo. No esta establecido que reproduzcan la optica real de un
  dermatoscopio (polarizacion, contacto, inmersion).
- Por eso **no sirve como destino absoluto** para desplazar el tono de nuestro pool. Sirve como
  banco de prueba de un estimador. No presentarlo de otra forma.
- La "verdad de terreno" de Fitzpatrick del paper companion **no es fototipo clinico**: sale de
  binear ITA medido sobre renders y despues derivar cortes de melanosomas.
- S-SYNTH no modela ninguna presentacion de enfermedad concreta.

## Densidad: caveman alto

Verificado y no verificado siempre separados, con el comando que lo demuestra.

---
## Reporte  (lo completa la sesion al terminar)

Evidencia completa:
`resultados/preparacion_v8/ssynth_10k_20261103/run_record.md`, con
`receipt.json` (SHA-256 `ae2f255abbfdedf3df7bc9cffa26f0eb3577e4ae43ccdd8f19e0f46d8abb6bcb`)
y `reconciliation.json` (`fbe8195560ec63308082acc3c1b4949f035753689de6075a9ea793f59bcb9f2e`).

Todo bajo `~/work/ssynth-20261103/` (directorio nuevo) en UNABIA, con
`/home/jovyan/work/pg_night_venv/bin/python`, **Python 3.13.15**. El campo de version
sale de `sys.executable`/`sys.version` en proceso, una sola fuente, y este reporte lo
lee del recibo.

### Verificado

**Prueba de humo, y lo que cambio.** El primer sondeo de 200 MB dio 2,4 MiB/s →
**272 min**. Un segundo sondeo desde el medio confirmo 1,7 MiB/s con un stream. Con
**8 streams en paralelo: 33,3 MiB/s**. HF limita por conexion, no por cliente. Se bajo
con **16 rangos HTTP paralelos** reensamblados por concatenacion: **~25 min reales**.

**Criterio 1 — SHA-256 desde los bytes en disco.** `sha256sum output_10k.zip` (2 min
16 s) →
`8e0e3de61ebc0c2e136493ea5448c966f112d356b6e9de91f5daa4c49ad0f412`, identico al que
declara el arbol de HF. Ese valor se uso **solo como contraste**; el veredicto lo dio
la recomputacion. Tamano en disco 37.970.926.943 bytes, igual al declarado. Eso
tambien valida el reensamblado paralelo: un orden de partes equivocado no sobrevive la
comparacion.

**Criterio 2 — integridad estructural antes de descomprimir.** Marcadores ZIP64
presentes (`PK\x06\x06`, `PK\x06\x07`, `PK\x05\x06`), 135.332 entradas en el
directorio central. Y la prueba real, **CRC-32 entrada por entrada** con 24 workers:
`entries_checked=50000 bytes_read=37947188741 crc_mismatches=0`.
**Control negativo:** invertir un byte dentro de un miembro de `params_lists.zip` hace
que el metodo reporte esa entrada como corrupta. Falla cuando debe.

**Criterio 3 — el overlay no se consumio.** `TMPDIR` dentro de `~/work` antes de
descomprimir. Medido **despues**, no solo antes: `/` sigue con **20G libres al 80 %**,
igual que antes y durante. `tmp/` quedo en **0 bytes**. Nunca se acerco al margen de
10 GB. Descomprimido: 37.947.188.741 bytes (casi igual al zip: los PNG ya venian
comprimidos), 50.000 entradas en 281,1 s. 40.000 PNG + 10.000 txt.

**Criterio 4 — `ssynth_index.jsonl`** (`771b48c8...a232fe91`). 20.000 filas, una por
imagen renderizada (10.000 `full` + 10.000 `cropped`), con `mel` y `light` parseados
**de la ruta**, no del CSV. Cada fila lleva su mascara pareada hasheada, asi que los
**40.000 PNG quedan cubiertos** (`pngs_accounted_for: 40000`,
`rows_missing_mask: 0`). Hasheo de los 40.000 PNG: 146,3 s.

**Criterio 5 — conciliacion en los dos sentidos.** Clave de join: los seis campos
compartidos entre ruta y CSV. La clave es **unica en el CSV** (10.000 claves distintas
para 10.000 filas, cero repetidas), asi que el join no es un colapso afortunado.

- Filas del CSV **con** imagen: **10.000 de 10.000**.
- Filas del CSV **sin** imagen: **0**.
- Muestras del indice **ausentes** del CSV: **0**.
- Matches ambiguos: 0.

Ningun lado queda peor. Correspondencia 1:1 exacta.

**Criterio 6 — distribucion medida sobre lo descomprimido.** `mel`: **50 niveles**,
0,01 a 0,50, **173 min / 241 max** por nivel, ninguno faltante. `light`: **19 nombres
de HDRI**, 479 min / 574 max, ninguno faltante.
El mapeo `light` se **derivo** (el CSV guarda indice 0-18, la ruta guarda el nombre) y
resulto **biyectivo**: 19 nombres ↔ 19 indices, ninguno con mas de uno. La tabla
completa esta en el run_record.

**La rejilla tiene 19 iluminaciones, no 18.** Confirmado en dos fuentes
independientes: 19 indices distintos en el CSV y 19 nombres distintos en las rutas. El
"18 distinct lighting conditions" del paper no coincide con el dato. Si se cita, es 19.

**Criterios 7 y 8.** Nada escrito fuera de `~/work/ssynth-20261103/`.
`execution_enabled`, `launch_ready`, `training_started` siguen en `false` en
`tone-lab-pairs-v1.draft.json`. No se tocaron gates, no se lanzo entrenamiento, no se
publico en W&B, no se commiteo, no se toco `~/work/tone-mirror-20261103/` ni ningun
modulo de `src/dermssl/`, y `pad_test`/`ham_holdout` no se resolvieron por ninguna via.
Se bajaron exactamente dos objetos: `output_10k.zip` y `params_lists.zip`.

**Criterio 9.** `ruff check .` → `All checks passed!`.
`pytest -q tests/test_readme_tables_fresh.py tests/test_resultados_readme_fresh.py`
→ `20 passed`.

**Fuera de alcance, respetado.** No se implemento ningun estimador de ITA y **no se
calculo ninguna metrica de color** — ni ITA, ni L\*, ni b\*. El indice contiene
parametros de renderizado y hashes, nada medido sobre pixeles.

### Dos correcciones de datos del contrato

1. **La ruta de `params_lists.zip` del contrato no existe.** `data/synthetic_dataset/`
   devuelve 15 bytes con cuerpo `Entry not found`. La real es
   `data/supporting_data/params_lists.zip`. Su SHA-256 desde disco
   (`25a4331d...391a3489`) coincide con el `lfs.oid` de la API.
2. **El arbol recursivo de la API trunca en 1.000 entradas** y `output_10k.zip` no
   aparece en esa pagina. Su tamano y hash declarados se obtuvieron consultando el
   arbol con el path del directorio, no el recursivo.

Las cifras de la rejilla que traia el contrato (50 mel, 19 light, 10.000 filas, ~200
por nivel con min 173 / max 241) quedaron **confirmadas de forma independiente**.

### No verificado

- **Realismo optico de los renders.** No se evaluo ni era alcance. Es el limite que
  mas pesa para como se puede usar este banco.
- **Que el estimador de ITA del proyecto rinda bien o mal sobre S-SYNTH.** Esta
  sesion no mide color. Es exactamente lo que queda para la maestra.
- **Los otros zips del dataset.** No se bajaron ni se inspeccionaron.
- **`dataset_splits/mel_var/test_images.txt`.** No se bajo; la trampa que avisa el
  contrato (todas `mel_0.41`) no se re-verifico, se toma como afirmacion de la
  maestra, no como dato propio.
- **Correspondencia de `id_lesionMat` y `id_hairAlbedo` con sus segmentos de ruta**
  (`HbO2x…Epix…`, `hairAlb_…`). Se guardan como string crudo en el indice; no se
  derivo su mapeo a indice porque el join ya cerraba 1:1 sin ellos. Si la maestra los
  necesita mapeados, es derivable del mismo modo que se derivo `light`.

### Lectura de criterio que conviene revisar

El criterio 4 dice "una fila por imagen descomprimida". Se interpreto como una fila
por **render**, con la mascara como campo pareado: 20.000 filas, no 40.000. Una
mascara no es una imagen renderizada. Los 40.000 PNG quedan igual cubiertos y
hasheados. Si preferis 40.000 filas planas, es un cambio de una linea; se deja dicho
en vez de elegirlo en silencio.

### Defecto propio, para registro

La primera version del parser chequeaba 12 segmentos de ruta porque lei "profundidad
12" de un conteo de **separadores**; son 13 segmentos. El parser levanto
`ValueError: unexpected path shape` en la primera ruta **en vez de adivinar**, y se
corrigio. Es el comportamiento deseado en un parser de procedencia, pero el error era
mio.

### Bloqueos

Ninguno. El contrato alcanzo, con las dos correcciones de ruta/API anotadas arriba.
