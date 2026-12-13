# Sesion: P2-bis  |  2026-11-03

## Tarea

**Acreditar, corriendo, que los dos brazos del contraste tonal difieren en exactamente un
factor.** No leyendo codigo, no confiando en el gate: midiendo los accesos reales de los dos
brazos y comparandolos.

Es el ultimo gate antes de pedir autorizacion de lanzamiento.

## Por que existe este contrato

`src/dermssl/pretrain/paired_factor_gate.py` compara **configuraciones**, no **ejecuciones**.
Que dos configuraciones difieran en un solo campo no implica que las dos corridas consuman las
mismas filas en el mismo orden con las mismas fronteras de batch.

El protocolo lo deja escrito asi
(`plan-segmentacion/metodos-v8/launch-preparation/protocols/tone-lab-pairs-v1.draft.json`):

> El gate compara configuraciones, no ejecuciones. Que el orden de filas y las fronteras de batch
> resulten identicas en la practica NO esta acreditado: se acredita corriendo los dos brazos y
> comparando sus accesos, no leyendo codigo ni confiando en el gate.

Este contrato cierra esa brecha.

## Lectura de codigo previa (2026-11-03): que mecanismo gobierna la paridad

Verificado leyendo las fuentes, no asumido. Esto **no reemplaza la medicion**: acota donde mirar.

| Mecanismo | Donde | Que implica |
|---|---|---|
| Orden de filas | `torch_resume.ResumableRandomSampler.__iter__` | `torch.Generator().manual_seed(seed * 1_000_003 + epoch)`, generador **propio**. No consume el RNG global, asi que la augmentacion no puede correrlo |
| Fronteras de batch | `torch_loop.py:314-326`, `drop_last=True` | deterministas dado `len(dataset)` y `batch_size_per_gpu` |
| Generador del loader | `torch_loop.py:320` | `manual_seed(cfg.seed)` propio, con el comentario explicito de que no debe tocar el RNG global |
| RNG por item | `torch_data.py:97` | `np.random.default_rng((seed, idx))`, **por indice**, no por orden de visita |
| Constancia de color | `color_constancy.apply_stochastic` | una sola extraccion (`sample_op`), independiente del contenido del pixel |

**Conclusion de la lectura: la paridad de orden deberia sostenerse, y el punto de falla no es el
RNG — es `len(dataset)`.**

Y ahi hay un riesgo real, no hipotetico. Los dos brazos construyen su lista de rutas por caminos
distintos (`torch_loop.py:74-85`):

```python
paths = config_mod.collect_images(cfg.image_root)                 # control
...
paths = config_mod.collect_paired_images(                          # tratado
    cfg.image_root, cfg.transformed_image_root, ...
)
```

Si `collect_paired_images` devuelve **una sola fila menos** que `collect_images`, entonces
`randperm(n)` produce una permutacion **enteramente distinta** y los dos brazos dejan de ser
comparables — sin que ningun gate de configuracion lo note, porque las configuraciones siguen
difiriendo en un solo campo.

Esa es la hipotesis principal que P2-bis tiene que falsar o confirmar. Es barata de medir.

### Pero la cardinalidad NO es el riesgo mas fino. El orden lo es.

Verificado leyendo `config.py:493-518`: la cardinalidad **si** esta garantizada, porque
`_validate_transformed_paths` exige igualdad de conjuntos y levanta si no se cumple
(`config.py:504`). O sea, el criterio de cardinalidad pasara siempre que la corrida arranque.

Lo que **no** esta garantizado es el **orden**, y los dos brazos lo derivan con claves de
ordenamiento distintas:

| Brazo | Linea | Ordena por |
|---|---|---|
| Control | `config.py:395` | `sorted(...)` sobre objetos `Path` (tupla de componentes) |
| Tratado | `config.py:510` | `sorted(manifest_paths)` sobre **cadenas** POSIX (`as_posix()`) |

No son la misma relacion de orden. `'-'` es 0x2D y `'/'` es 0x2F, asi que una cadena corta el
separador antes que un guion, y la comparacion por componentes no. Medido:

```
$ python -c "..."
sorted(str) : ['isic2019-extra/ISIC_0000002.png', 'isic2019/ISIC_0000001.png', 'isic2020/...']
sorted(Path): ['isic2019/ISIC_0000001.png', 'isic2019-extra/ISIC_0000002.png', 'isic2020/...']
IGUALES     : False
```

**Por que importa mas que la cardinalidad.** Con el mismo `len(dataset)`, `randperm` produce la
**misma permutacion de indices** en los dos brazos. Si el indice `i` apunta a imagenes distintas
en cada brazo, los dos brazos ven el mismo orden de **numeros** y distinto orden de **imagenes**.
Toda comprobacion que compare secuencias de indices daria identica, y la paridad real estaria
rota.

Es decir: **comparar indices no acredita nada por si solo.** Hay que comparar las **rutas**
resueltas en cada posicion.

Con la estructura actual del pool (`isic2019/` e `isic2020/`, dos directorios planos sin prefijo
compartido seguido de un caracter menor que `/`) las dos claves **deberian** coincidir. Eso es una
afirmacion sobre los datos, no sobre el codigo, y **no esta verificada**: se verifica sobre el
espejo PNG ya materializado, comparando las dos listas elemento a elemento.

## Segundo riesgo verificado: `world_size`

`torch_loop.py:309-313` elige el muestreador segun el mundo:

```python
sampler = (
    DistributedSampler(dataset, shuffle=True)
    if world_size > 1
    else resume_state.ResumableRandomSampler(len(dataset), cfg.seed)
)
```

`DistributedSampler(shuffle=True)` **no deriva su orden de `cfg.seed`** por esta via. Si un brazo
corriera con `world_size = 2` y el otro con `world_size = 1`, el muestreador no es el mismo objeto
y la paridad de orden no existe.

El plan es seis corridas en dos GPU **de a pares, una corrida por GPU**, o sea `world_size = 1` en
las seis. Eso hay que **acreditarlo en el recibo**, no darlo por sentado.

## Decision declarada que este contrato NO toma: el peso de consistencia tonal

Al leer el cableado aparecio que `adaptation_mode = "original_transformed_consistency"` admite
**dos brazos tratados distintos**, y no son el mismo experimento.

| | `tone_consistency_weight = 0` | `tone_consistency_weight > 0` |
|---|---|---|
| Dataset | `tone_view=False`: v1 del original, v2 de la copia tonal | `tone_view=True`: devuelve **tres** vistas |
| Perdida | la de SimSiam/MoCo, sin termino extra | `compose_objective` **suma** un termino de consistencia |
| Forward | sin cambios | `need_features=True`, `model(..., tone_view=v_tone)` |
| Factores que difieren del control | **uno** (la fuente de v2) | **dos** (el emparejamiento y un termino nuevo con peso propio) |
| `paired_factor_gate` | pasa | **levanta**: `tone_consistency_weight` no esta en `TREATMENT_FIELDS` |

El gate, tal como esta escrito hoy, **solo admite el brazo de sustitucion de vista**
(`weight = 0`). No es un descuido que haya que parchear: es la unica de las dos variantes que
preserva el contraste de un solo factor.

**Este contrato se escribe para `tone_consistency_weight = 0`.** Si la sesion maestra decide
correr la variante regularizada, P2-bis cambia de objeto y hay que reescribirlo.

## Correspondencia con la literatura, verificada

Verificado contra Pakzad et al., *CIRCLe: Color Invariant Representation Learning for Unbiased
Classification of Skin Lesions* (arXiv:2208.13528), seccion 2.3, leyendo el PDF:

- CIRCLe: `L_total = L_cls + lambda * L_reg`, con `lambda` en `[0, 1]` (ec. 1).
- `L_reg = || r_i - r'_i ||_2^2`, **distancia euclidea al cuadrado** entre las representaciones
  latentes del original y de la sintetica (ec. 4).
- `L_cls` es **entropia cruzada supervisada** (ec. 2).
- La imagen transformada la genera un **Skin Color Transformer StarGAN**, con un FST destino
  elegido al azar.

El lever del repo **no es CIRCLe**, es una adaptacion, y difiere en tres puntos medibles:

1. `torch_adaptation.tone_consistency` es `1 - cosine(h_tone, h_original.detach())`, no `L2`
   al cuadrado.
2. Lleva `.detach()` en el original; la ec. 4 de CIRCLe es simetrica.
3. Se suma a una perdida **SSL sin etiquetas**, no a una entropia cruzada supervisada.

**Consecuencia que no se debe perder: el rango `lambda` en `[0, 1]` del paper no es transferible.**
Esta calibrado contra la escala de una entropia cruzada y contra una distancia distinta. Citarlo
como aval de un valor de `tone_consistency_weight` seria un error de atribucion.

Y la transformacion de este proyecto tampoco es la de CIRCLe: es colorimetrica en CIELAB
(`lab_l_b_feathered_v1`), no un StarGAN entrenado. Se parece mas a la mezcla sintetica de Corbin y
Marques. Decirlo asi en el reporte.

## Entra

| Pieza | Donde | Estado |
|---|---|---|
| Espejo PNG del pool + copias tonales 42/43/44 | contrato `clf-espejo-png-pool.md` | **pendiente**, es la dependencia dura |
| Gate de paridad de configuracion | `src/dermssl/pretrain/paired_factor_gate.py` | 14 pruebas |
| Auditor de vistas | `src/dermssl/pretrain/torch_view_audit.py` | existe; `audit_item` ya contempla `tone_view` |
| Runtime de un solo factor | `scripts/one_factor_ssl_runtime.py` (cluster) | lleva `CoverageState` de accesos a batch |
| Loop congelado | `dermssl.pretrain.torch_loop`, snapshot sellado | **no modificar** |

**P2-bis no puede empezar antes de que exista el espejo PNG.** Sin las copias tonales no hay brazo
tratado que correr.

## Sale

1. **Recibo de paridad** con, por semilla:
   - `len(dataset)` de los dos brazos, y el **diff de las rutas relativas** si no coinciden.
   - La secuencia de indices de los primeros N batches de los dos brazos, hasheada y comparada.
   - `world_size` y la clase de muestreador efectivamente instanciada en cada brazo.
   - El conjunto de campos que devolvio `validate_paired_factor`, que debe ser exactamente
     `TREATMENT_FIELDS` o un subconjunto.
2. **Replay de N pasos** desde el estado inicial, en los dos brazos, reproduciendo los mismos
   batches y las mismas geometrias de crop y flip. **N se declara antes de correr**, no despues.
3. **Hashes del estado inicial** de backbone, projector, predictor y teacher en los dos brazos.
   El del backbone debe ser **identico** entre brazos.
4. **Tasa efectiva de intervencion** sobre los forwards del brazo tratado.
5. El bloque Reporte de este archivo.

## Pasos

1. **Declarar N por escrito antes de correr nada.** Un N elegido despues de ver el resultado no
   acredita nada.
2. **Orden primero, que es lo barato y lo que de verdad puede fallar.** Construir las dos listas
   —`collect_images(mirror)` y `collect_paired_images(...)`— y comparar **elemento a elemento la
   ruta relativa**, no solo la longitud. Si divergen en una sola posicion, **parar**.
3. **Instanciar los dos muestreadores** y comparar, para los primeros N batches, la secuencia de
   **rutas resueltas** (no de indices). Igualdad exacta, sin tolerancia. Comparar indices sola-
   mente no acredita nada: ver la subseccion de orden mas arriba.
4. **Correr N pasos de los dos brazos** con el runtime de un solo factor, registrando que indices
   toco cada batch.
5. **Comparar las geometrias**: con `torch_view_audit.audit_item`, que el crop y los flips de v1
   sean identicos entre brazos para los mismos indices.
6. **Replay** de los mismos N pasos desde el estado inicial y comprobar que reproducen lo mismo.
7. **Recibo** con hashes de todo lo consumido y producido.

## Criterios (binarios)

1. `len(dataset)` identico entre brazos **y** la lista de rutas relativas identica **posicion a
   posicion**. La igualdad de conjuntos no basta: las dos listas se ordenan con claves distintas
   (`Path` contra cadena POSIX), divergencia ya reproducida.
2. Para los primeros N batches, la secuencia de **rutas resueltas** es identica entre brazos.
   Comparar indices no satisface este criterio.
3. `world_size == 1` en los dos brazos, y el muestreador instanciado es
   `ResumableRandomSampler` en los dos.
4. El hash del backbone antes del paso 1 es **identico** entre brazos.
5. `validate_paired_factor` pasa y el conjunto devuelto no excede `TREATMENT_FIELDS`.
6. `tone_consistency_weight == 0` en los dos brazos.
7. Las geometrias de crop y flip de v1 coinciden entre brazos para los mismos indices.
8. El replay reproduce batches y geometrias.
9. **Si cualquiera de 1 a 4 falla, no se lanza.** No se ajusta el criterio para que pase.
10. `execution_enabled`, `launch_ready` y `training_started` siguen en `false`.
11. `ruff check .` pasa y los tests de frescura de tablas pasan.

## Fuera de alcance

- **No lanzar las seis corridas.** P2-bis corre N pasos para acreditar, no para medir efecto.
  La autorizacion de lanzamiento es de la sesion maestra, accion por accion.
- **No modificar** `torch_loop.py`, `torch_data.py`, `torch_resume.py`, `torch_adaptation.py`,
  `paired_factor_gate.py` ni `tone_augment_lab.py`. Si parece necesario, el contrato esta mal:
  decirlo en Bloqueos.
- **No agregar `tone_consistency_weight` a `TREATMENT_FIELDS`** para que el gate deje pasar la
  variante regularizada. Esa es una decision de diseno experimental, no un parche.
- **No reabrir el presupuesto** (pasos, batch, LR, EMA, bloques congelados).
- **No interpretar ninguna metrica de clasificacion.** P2-bis acredita el instrumento, no mide
  el efecto.
- **No tocar `pad_test` ni `ham_holdout`** por ninguna via.
- No cambiar ningun gate, no publicar en W&B, no commitear.

## Limites que se arrastran al reporte

- La paridad se acredita sobre **N pasos**, no sobre los 6.000. Es una cota, no una garantia para
  la corrida completa. Decirlo asi.
- El lever de consistencia tonal **no es CIRCLe**: distancia coseno con `detach` sobre una
  perdida SSL, contra `L2` al cuadrado simetrico sobre entropia cruzada supervisada. El
  `lambda` del paper no avala ningun valor aca.
- La transformacion es colorimetrica CIELAB, no el StarGAN de CIRCLe.
- Adaptacion de Corbin a SSL, no reproduccion. Sus +5,6 pp de AUC no son la expectativa.
- El espejo PNG **no recupera** lo que la compresion JPEG original ya destruyo; solo impide
  anadir una segunda perdida asimetrica entre brazos.
- El pool **no tiene piel oscura**. Ninguna afirmacion de equidad o fototipo se sostiene.
- Tres semillas SSL no permiten por si solas inferencia sobre futuros entrenamientos.

## Densidad: caveman alto

Verificado y no verificado siempre separados, con el comando que lo demuestra.

---
## Reporte  (parcial, 2026-11-03)

Instrumento: `scripts/p2bis_order_parity.py`. Corrio en UNABIA con
`/home/jovyan/work/pg_night_venv/bin/python` (torch 2.11.0+cu128) contra el src acreditado
`~/work/tone-mirror-20261103/src`, cuyos hashes de `config.py` (`da63f89c...`) y
`tone_augment_pairs.py` (`3609690d...`) se recomputaron y coinciden con el recibo del espejo.
Salidas en `~/work/p2bis-20261103/order_parity_s{42,43,44}.json`.

**Alcance declarado antes de correr**, no despues: la comparacion de listas cubre **todas** las
filas y la del muestreador cubre la **epoca completa**, no los primeros N batches. Nada de lo
que corrio entrena, carga un modelo ni toca una GPU.

### Verificado

**Criterio 1 — listas identicas posicion a posicion.** Las tres semillas: 33.620 contra 33.620,
`divergent_positions: 0`, y el **mismo digest de lista** en los dos brazos,
`fd3e4d63da402d2a...`, identico ademas entre semillas (la lista no depende de la semilla, solo
el orden de visita).

**Criterio 2 — secuencia de epoca sobre rutas resueltas, no sobre indices.** 2.101 batches,
4 imagenes descartadas por `drop_last`. Digest control contra tratado:

| Semilla | Digest de la secuencia (ambos brazos) |
|---|---|
| 42 | `60c9cc60ec7f6621...` |
| 43 | `dcf6c5a753b7ee0f...` |
| 44 | `7d93e8e302748da0...` |

Dentro de cada semilla los dos brazos coinciden; entre semillas difieren, que es lo que debe
pasar.

**La hipotesis principal del contrato queda falsada, y eso es bueno.** El riesgo era que
`collect_images` (ordena objetos `Path`) y `sorted(manifest_paths)` (ordena cadenas POSIX)
dieran ordenes distintos. Sobre **este** pool coinciden:
`path_object_sort_equals_posix_string_sort: true`. Es una propiedad de los nombres de archivo,
**no una garantia del codigo**: con un directorio `isic2019-extra` al lado de `isic2019` las dos
claves divergen, y eso se reprodujo.

**Controles negativos.** Un verificador que nunca fallo no acredita nada:

| Control | Resultado |
|---|---|
| CN1: transponer dos vecinos | conjunto igual, longitud igual, **digest cambia**, 2 posiciones divergentes |
| CN2: una ruta distinta en la posicion 16.810 | **digest cambia**, 1 posicion divergente |
| CN3: claves de orden sobre un caso adverso | `sorted(str) != sorted(Path)`, reproducido |

**CN1 es el que justifica todo el contrato.** Una transposicion conserva la igualdad de
conjuntos y la longitud, que es exactamente lo que `_validate_transformed_paths` comprueba
(`config.py:504`), y aun asi rompe la paridad. El gate existente no la habria visto.

**Criterio 10.** `execution_enabled`, `launch_ready` y `training_started` siguen en `false`.

**Criterio 11.** `python -m ruff check .` → `All checks passed!`.
`pytest -q tests/test_readme_tables_fresh.py tests/test_resultados_readme_fresh.py` → `20 passed`.

### Criterios 5 y 6, cerrados sin GPU (2026-11-03)

Instrumento: `scripts/p2bis_build_paired_configs.py`. Construye las dos configuraciones, las
normaliza con `config.validate` —asi el gate ve la **configuracion efectiva**, no las cadenas de
la linea de comandos— y **corre** `validate_paired_factor` sobre los dos diccionarios. El gate
se ejecuta; no se afirma que pasaria.

Las tres semillas: `PASS`. Campos que difieren, identicos en las tres:

```
['adaptation_mode', 'transformed_data_revision',
 'transformed_image_root', 'transformed_manifest_path']
fuera del set de tratamiento: []
```

Son exactamente los cuatro de `TREATMENT_FIELDS`, ni uno mas.

**El gate rechazo un error real, propio, antes de llegar a la GPU.** El primer intento declaraba
`data_revision` solo en el brazo tratado; el gate levanto `['data_revision']` como factor fuera
del tratamiento. Era correcto: los dos brazos leen del **mismo** espejo, asi que la procedencia
de la fuente es un invariante del contraste, no un campo de tratamiento. Corregido y
re-ejecutado. Esto es lo que vale de un gate que **rehusa** en vez de reportar.

Invariantes comprobados, no asumidos, en las tres semillas:

| Invariante | Valor |
|---|---|
| `tone_consistency_weight` en los dos brazos | `0.0` |
| `consistency_weight` del tratado | `1.0` (identidad) |
| `seed`, `image_root`, `split_hash` | coinciden |
| control sin `transformed_image_root` | si |

`consistency_weight = 1.0` importa y por eso se fija explicito: `torch_simsiam.paired_objective`
devuelve `weight * ssl_loss` (linea 156), de modo que cualquier valor distinto de 1,0 escalaria
la perdida del brazo tratado y seria un segundo factor encubierto. Con 1,0, el objetivo del brazo
tratado es **identico en forma** al del control; lo unico que cambia es de que archivo sale v2.

### Configuracion efectiva resultante

| Campo | Valor |
|---|---|
| `method` | `simsiam_dinov2` |
| `backbone` | `dinov2_vits14` (predeterminado del metodo) |
| `initial_weights` | `dinov2-public-lvd142m` |
| `max_steps` / `batch_size_per_gpu` | 6.000 / 16 |
| `freeze_blocks` | 8 (bloques 0-7) |
| `weight_decay` / `precision` / `resolution` | 0,05 / bf16 / 224 |
| LR efectiva (`world_size=1`) | **7,8125e-06** |

### Discrepancias entre el presupuesto heredado y lo que el loop implementa

Encontradas al construir la configuracion. **No se resolvieron inventando valores**; se reportan.

1. **No existe metodo MoCo en este loop.** `METHODS` son tres SimSiam y dos DINO
   (`config.py:29-41`). Ademas `original_transformed_consistency` **solo** admite
   `SIMSIAM_METHODS` (`config.py:170-176`). Los dos brazos son SimSiam, no MoCo. Las corridas
   historicas `moco-*` salieron de otro subsistema (`src/dermssl/segmentation_methods/common/`).
   Esto **no invalida el contraste**, porque los dos brazos son el mismo metodo y el control no
   es ningun checkpoint historico; pero la prosa del presupuesto describe otra receta.
2. **Temperatura 0,2 no aplica.** SimSiam no tiene temperatura.
3. **Teacher EMA 0,99 no aplica.** `momentum_teacher` esta documentado como «solo
   dino_continual» (`config.py:125`).
4. **LR por grupos no existe en esta via.** `effective_lr` toma un unico valor de `LR_RULES` y lo
   escala por lote; no hay LR de backbone contra cabezas. El valor resultante es 7,8125e-06,
   no el 1e-5 del texto.
5. **Backbone.** El contrato dice ViT-B/14; `simsiam_dinov2` resuelve a `dinov2_vits14`. Se dejo
   el predeterminado del metodo y **queda como decision abierta de la maestra**, no se forzo.

Ninguna de las cinco rompe la paridad: lo que se aplique, se aplica igual a los dos brazos. Pero
el texto del presupuesto heredado y esta via de ejecucion no describen la misma receta, y eso no
se debe citar como si lo hicieran.

### Criterios 3, 4, 7 y 8, acreditados CORRIENDO (2026-11-03)

Instrumento: `scripts/p2bis_accredit_run.py`. Conduce el **`torch_loop.train` real**, no una
reimplementacion. Toda observacion es un gancho de runtime alrededor del loop congelado, nunca
una edicion de su fuente — el patron de `scripts/one_factor_ssl_runtime.py`. El gancho de
geometria rebobina el estado del RNG despues de sondear el crop, para que el instrumento observe
en vez de intervenir.

**N = 40, declarado antes de correr.** Semilla 42, una GPU por brazo (`CUDA_VISIBLE_DEVICES`
0 y 1), `max_memory_allocated_gib` 1,53.

**Criterio 3 — el muestreador real.** Los dos brazos instanciaron
`ResumableRandomSampler`, `n = 33620`, `seed = 42`, con `world_size_effective = 1` y
`WORLD_SIZE` sin definir en el entorno. No se uso `DistributedSampler`.

**Criterio 4 — mismo estado inicial.** El SHA-256 del `state_dict` del backbone antes del paso 1
es **identico entre brazos**:

```
190859844203f530e178165b42ed96c811144b0c1945d8b8e8306e68e468ab48
```

**Criterio 7 — geometrias identicas.** Comparadas por worker y en orden, sobre el prefijo comun:

```
comparados: 832   divergencias de indice: 0   divergencias de crop: 0
interseccion de indices: 832  ->  crops distintos: 0
```

**El conteo bruto difiere y NO es divergencia: es artefacto del instrumento.** Control registro
864 accesos y tratado 848, porque los workers **precargan** de forma asincronica y la corrida
termina en `max_steps` con distinta cantidad de elementos ya traidos (32 de mas en control, 16 en
tratado). La comparacion honesta es sobre lo que los dos brazos efectivamente consumieron, y ahi
no hay una sola diferencia. Se deja escrito porque la lectura ingenua del digest agregado
(`98cab73d...` contra `a643985d...`) sugeriria lo contrario.

**Criterio 8 — replay.** Control re-ejecutado desde el estado inicial: 816 comparados,
**0 divergencias de indice y 0 de crop**, y el mismo hash de backbone inicial.

### Indicador de colapso, linea base medida

`collapse_indicator` = desviacion estandar de `z` normalizada, promediada por dimension.
`dim = 2048`, referencia teorica `1/sqrt(2048) = 0,02210`.

| Brazo | primero | ultimo | min | ultimo/ref |
|---|---|---|---|---|
| control | 0,02281 | 0,02281 | 0,02277 | **1,032** |
| tratado | 0,02281 | 0,02281 | 0,02278 | **1,032** |

Los dos **por encima** de la referencia: sano, sin deriva hacia cero. A 40 pasos los brazos
todavia no se diferencian, lo cual es esperable.

**Disparador propuesto, con su origen declarado:** detener e informar si el indicador cae por
debajo de **0,5x la referencia (0,01105)** en cualquiera de los dos brazos. Ese numero es **una
declaracion nuestra apoyada en esta medicion**, no un umbral de la literatura: la sesion de
investigacion que debia traer el valor de Chen & He 2021 **cayo por limite de cuota y no se
reemplazo con un numero inventado**.

**El disparador es seguridad, no criterio de seleccion.** Un brazo tratado que colapsa es **un
resultado que se reporta**, no una corrida que se descarta.

### Lo que esta acreditacion NO cubre

40 pasos son el **0,67 %** de los 6.000. Queda acreditado el **mecanismo** —muestreador, orden,
geometria, estado inicial, reproducibilidad— y **no la dinamica de entrenamiento**. El brazo
tratado de septiembre alcanzo `ssl_loss = -0,8475` recien hacia los ~5.700 pasos; nada de eso es
visible en el paso 40.

### No verificado

Lo que sigue abierto:

- **Las semillas 43 y 44** no se acreditaron corriendo. Solo la 42. Las otras dos tienen el
  orden y la configuracion verificados, no la corrida.
- **La dinamica a 6.000 pasos.** Ver la seccion anterior: lo acreditado es el mecanismo.
- **El umbral de colapso de la literatura.** La sesion de investigacion cayo por cuota; el
  disparador de 0,5x la referencia es declaracion propia.

### Limite que se arrastra

La paridad acreditada es de **enumeracion y orden de visita**. Que los dos brazos consuman las
mismas filas en el mismo orden **no implica** que consuman las mismas geometrias: eso depende del
RNG global dentro de `__getitem__`, y es lo que miden los criterios 7 y 8, que siguen abiertos.

### Bloqueos

Ninguno tecnico. El resto de P2-bis necesita **autorizacion explicita de la maestra** para correr
pasos de entrenamiento, aunque sean pocos.

### Actualizacion 2026-11-04: las seis corridas y la evaluacion downstream ya corrieron

**Este bloque se escribe desde una sesion posterior que encontro el estado por SSH, no por
continuidad de contexto.** El bloqueo de arriba quedo obsoleto: Pau autorizo el lanzamiento
(registrado en engram #2005, 2026-11-03 14:49:20, "autorizado por Pau") y las seis corridas de
6.000 pasos (control/treated x semillas 42/43/44) terminaron, seguidas de una variante **ViT-B14**
completa (`~/work/p2bis-20261103/runs_vitb/`) y una evaluacion downstream completa
(`~/work/p2bis-20261103/downstream_eval/`, termino 2026-11-04T01:31:50Z).

**VERIFICADO por SSH read-only** (`ls`, `cat`, sin tocar nada):
- `final_runs/` tiene `receipt.{control,treated}.s{42,43,44}.json` y sus logs.
- `runs_vitb/` tiene checkpoints completos (`simsiam_dinov2_backbone_final.pt` + 3 intermedios)
  para los 6 brazos.
- `downstream_eval/paired_bootstrap.json`: bootstrap pareado sobre `ham_dev` (1.528 img) y
  `pad_adapt` (1.134 img), 3 CV seeds (20261025/26/27) x 3 semillas SSL. **Resultado:** casi todos
  los IC95% del delta tratado-control incluyen cero. Unica excepcion: semilla SSL 42, CV
  20261026, `ham_dev`: delta -0,0269 IC[-0,0521;-0,0031], `excludes_zero: true` (el tratado
  pierde). Patron general: nulo o levemente negativo, no hay mejora.

**Decision tecnica no registrada en este contrato cuando se tomo:** `launch_vitb.sh` fuerza
`dinov2_vitb14` porque el lector congelado (`export_overlay_features.py -> load_encoder`) carga
**solo** `vitb14` con `strict=True` — `vits14` da *size mismatch* 384 vs 768 en `cls_token` y
`pos_embed`. Es la decision que este contrato dejaba "abierta a la maestra" (parrafo de
discrepancias mas arriba); se resolvio por necesidad del lector, no por preferencia, y el script
declara "re-acreditado bajo esta arquitectura: 640/640 accesos, 0 divergencias, mismo hash de
backbone inicial entre brazos" — **no verificado por esta sesion**, es lo que dice el comentario
del script.

**Incidente operativo, registrado en #2005:** el primer intento corrio los dos brazos en paralelo
(uno por GPU) y el control murio por agotar `/dev/shm` (64 MB, default de Docker, dos procesos con
`num_workers=8`). No se bajo `num_workers` porque es un campo que el gate ya habia acreditado;
se cambio el plan de ejecucion a cola secuencial (`launch_seq.sh`), no la configuracion.

**No verificado por esta sesion:** los `receipt.*.json` individuales (contenido no leido), si el
disparador de colapso (0,01105) salto en algun brazo, y la reacreditacion de 640/640 accesos de la
variante ViT-B (se cito el comentario del script, no se corrio nada para confirmarlo).

**Pendiente:** decidir si el override a ViT-B y las seis corridas completas quedan aceptadas como
estan o requieren una entrada propia de contrato con su autorizacion explicita por escrito (hoy
vive solo en engram, no en este archivo ni en `docs/ESTADO.md`). Guardado en engram local
(#2036) y engram-equipo (#2313) el 2026-11-04.

### Cierre del contraste tonal con seis semillas SSL (2026-11-04)

Semillas 45/46/47 agregadas y el lote cerrado. Analizado con el plan preinscrito
[`tono-analisis-primario-v1.md`](tono-analisis-primario-v1.md).

**Las seis corridas nuevas, VERIFICADO por recibo.** Las tres semillas: los dos brazos
`COMPLETED`, 6.000 pasos, `dinov2_vitb14`, `num_workers = 0`, `gate_differing_fields` **exactamente
los cuatro** de `TREATMENT_FIELDS`, disparador de colapso **sin saltar** en ninguna (minimos
0,0193-0,0206 contra piso 0,01105), seis hashes de artefacto distintos y coincidentes con sus
recibos. Tiempos: control ~33,5 min, tratado ~42,6 min — el tratado decodifica dos imagenes por
item en un loop limitado por CPU; **no es un confound**, el contraste es sobre pasos, filas y
orden, los tres acreditados aparte.

**Re-acreditacion P2-bis de las semillas nuevas, N = 40 declarado antes de correr.** Las tres:
hash de backbone inicial **identico entre brazos**, `ResumableRandomSampler` con
`world_size_effective = 1` en los dos, y `access_digest` **y** `geometry_digest` identicos con
896 = 896 accesos. Paridad de orden previa: `divergent_positions: 0`, mismo digest de secuencia de
epoca por semilla.

**Resultado primario — `pad_adapt` macro-F1, n = 6 semillas SSL, 5 gl:**

| | |
|---|---|
| Deltas por semilla | 42 −0,0074 · 43 −0,0130 · 44 +0,0006 · 45 −0,0141 · 46 +0,0071 · 47 −0,0038 |
| Media | **−0,0051** |
| DE entre semillas | 0,0081 |
| IC 95 % | **[−0,0137; +0,0034]** — incluye el cero |
| p bilateral | 0,185 |
| Secundario `ham_dev` | media −0,0029, IC 95 % [−0,0127; +0,0068], p 0,472 (Holm 0,472) |

**Las dos preguntas, respondidas.**

1. **¿Mejoro la potencia?** Si, pero no alcanza. Duplicar n bajo el error estandar de 0,0040 a
   0,0033. Y la estimacion de lo que haria falta **empeoro**: de 9 semillas con 3 datos a
   **20 semillas** con 6, porque la media se encogio (−0,0066 a −0,0051) y la DE crecio. En
   `ham_dev` el requerimiento es **78**. Agregar semillas tonales no es un camino.
2. **¿El delta se volvio distinguible de cero?** **No.** El IC 95 % sigue conteniendo el cero en
   los dos roles.

**Lo que si quedo establecido, y es el resultado reportable:** el diseno **acota** el efecto. Con
95 % de confianza el brazo tonal no mejora el macro-F1 en mas de **+0,0034** en `pad_adapt`. No hay
evidencia de beneficio, y el beneficio compatible con los datos es demasiado chico para importar.

**El veredicto de equivalencia se calculo y se RETIRA.** El agregado dio
`EQUIVALENTE DENTRO DEL PISO` (IC 90 % [−0,0118; +0,0016] dentro de ±0,014, `p_tost` 0,022). Pero
al cerrar el hueco declarado del margen el mismo 2026-11-04 resulto que este lector es **identico
bit a bit** entre 4 y 8 hilos BLAS — las tres semillas CV y las 6.804 probabilidades OOF, con
`max |Delta| = 0,0`. O sea: **la base de los 0,014 no transfiere a este lector**, y sin base el
veredicto de equivalencia no se sostiene. Se retira en vez de conservarlo por conveniencia. Ver
`tono-analisis-primario-v1.md`, seccion del hueco medido.

**Lo que esto NO dice.** Nada sobre equidad ni fototipo: el pool no tiene piel oscura (terciles de
ITA en 48,05 y 67,61), asi que la hipotesis de robustez tonal **no es testeable aqui**, con 6
semillas ni con 60. Protocolo transductivo de desarrollo; `pad_test` y `ham_holdout` no se tocaron.

**Artefactos.** `~/work/p2bis-20261103/downstream_eval/paired_bootstrap_6seeds.json` (el de tres
semillas quedo intacto en `paired_bootstrap.json`), `primary_aggregate_6seeds.json`,
`blas_sensitivity/threads_{4,8}.json`. Local: `scripts/tone_primary_aggregate.py`,
`tests/test_tone_primary_aggregate.py` (13 pruebas). `ruff` y los 20 de frescura pasan.
