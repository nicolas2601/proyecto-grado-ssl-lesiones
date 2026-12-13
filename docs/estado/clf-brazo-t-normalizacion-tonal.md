# Sesion: impl  |  2026-11-02

## Tarea

Medir el brazo **T** del contraste: imagen original con el tono de piel normalizado hacia un
objetivo estimado de los datos y la lesion intacta, con la referencia ajustada **solo con el
entrenamiento de cada fold**, y comparar contra A0 con los mismos folds, semillas y lector.

## Procedencia de este diseno

Reescrito el 2026-11-02 sintetizando tres propuestas de arquitectura pedidas en paralelo con
angulos distintos, segun el protocolo de `docs/SESIONES.md`. **Los tres coincidieron en que las
15 extracciones son necesarias**, y cada uno aporto algo que los otros no vieron. Esta version
sustituye por completo a la anterior; no es un parche sobre ella.

| Angulo | Lo que aporto |
|---|---|
| Minimo computo | El defecto fatal del diseno anterior (abajo) y el control de sanidad obligatorio del arnes |
| Maxima validez | Fuga de segundo orden acotable gratis, ponderacion por grupo, estadistico del delta |
| Maximo reuso | El patron de digest de splits que ya existe en el repo, y el gate de importabilidad |

## El defecto que el diseno anterior no veia

`evaluate_overlay_readout.py` corre su CV anidada completa desde **un solo `.npz` estatico, de
forma ciega al fold**. La version anterior de este contrato decia "correr el lector 15 veces" sin
notar la consecuencia: cada `.npz` normalizado con la referencia de un fold concreto es valido
**unicamente para ese fold externo de esa semilla**. Los otros cuatro folds externos de la misma
corrida quedan calculados con una referencia que no es la suya y **son invalidos**.

Entonces hay que descartar 4 de cada 5 folds de cada corrida y **reagregar las predicciones OOF
por fuera** del script congelado. Ahi esta el riesgo real, y no es la GPU: 15 extracciones son
~8,5 minutos mas ~4 de lectura. El riesgo es el cableado de la agregacion.

**De eso se deriva el gate mas importante de este contrato: el control de sanidad del arnes.** Hay
que recorrer el mismo camino de 15 extracciones y pooling externo **sobre A0, sin normalizacion**,
y comprobar que reproduce el A0 ya medido con una sola llamada directa. A0 ya esta reproducido
bit a bit en PAD y HAM con delta cero, asi que el control sale gratis. Si no coincide, la
agregacion externa esta mal y **ningun numero de T es confiable**.

## Gate 0, antes de escribir una linea

Todo el diseno se apoya en **importar** del lector su constructor de folds, su evaluador por fold
y su agregacion OOF, en lugar de transcribirlos. Transcribirlos a mano es el camino directo a un
contraste invalido: una diferencia sutil en el `StratifiedGroupKFold` y A0 y T dejan de ser
comparables sin que nada lo avise.

### Resultado del gate, verificado el 2026-11-02

Hashes de los dos archivos confirmados contra los esperados. **El gate pasa**, con un matiz que
cambia el mecanismo del paso 6.

| Pieza | Estado | Donde |
|---|---|---|
| Constructor de folds | **Importable**, y de hecho ya se importa | `probe_preprocessing_readout.py:70`, `def grouped_folds(labels, groups, n_splits, seed)`. Devuelve lista de `(train_idx, test_idx)`. `evaluate_overlay_readout.py:11-12` ya hace `from probe_preprocessing_readout import grouped_folds` |
| Agregacion OOF a metrica | **Importable** | `probe_preprocessing_readout.py:92`, `def metrics(truth, probabilities, classes)`. Calcula `macro_f1`, `balanced_accuracy`, `ece` con `ECE_BINS`, AUC OvR, recall por clase y matriz de confusion |
| Evaluacion de un fold externo aislado | **NO invocable** | `evaluate_overlay_readout.py:61-95`, `evaluate_encoder` tiene el doble bucle 5x3 completo en un solo cuerpo, con la CV interna y la seleccion de C embebidas inline, sin funcion intermedia |
| Efectos de import | Inocuo en lo verificable | Sin `argparse`, sin I/O de archivos, sin CUDA a nivel de modulo en ninguno de los dos. **No verificado:** si `dermssl.metrics` tiene efectos de import |

Las dos piezas que importaban estan disponibles: la particion no se transcribe y **la formula de
agregacion tampoco**, que era el riesgo mas alto. Eso elimina la pieza de codigo nuevo mas
peligrosa que identificaron dos de los tres arquitectos.

Que el evaluador por fold no sea invocable **no bloquea**: se corre `evaluate_encoder` completo
sobre cada `.npz` y se conservan solo las filas OOF del fold valido, identificadas con los
`test_idx` que devuelve el `grouped_folds` importado. Cuesta ~16 s por corrida y se descarta
cuatro quintos de la salida; es irrelevante. Y tiene una ventaja: al correr el evaluador entero se
hereda exactamente la misma CV interna y la misma seleccion de C que uso A0, asi que los brazos
quedan simetricos por construccion en vez de por cuidado.

Dato de entorno registrado: `scikit-learn 1.9.0` en `/opt/conda/bin/python3`, y
`probe_preprocessing_readout.py:78` construye
`StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)`. Es la unica instancia
en los dos archivos. Queda registrado porque la verificacion de los 15 pares de hashes es
justamente lo que detectaria un cambio de comportamiento del splitter entre versiones.

## Entra

Lo que ya existe y se reusa, con ruta real:

| Pieza | Que aporta |
|---|---|
| `src/dermssl/tone_normalization.py` | `skin_tone_statistic`, `fit_tone_reference`, `normalize_skin_tone` con guarda de `fold_id` que levanta `ValueError`, `normalize_skin_tone_from_mask_record` con verificacion de procedencia, `summarize_normalization_records`. Ya revisado por `revisor-pipeline-ml`. **No modificar.** |
| `src/dermssl/c1_split_identity.py` | `ids_sha256`, `identify_digest`, `compare_to_index`, `split_identity`. **Es el patron del repo para demostrar igualdad de particiones por digest**, y ya reconoce las dos construcciones conocidas (`join_newline`, `trailing_newline`). No escribir una tercera. |
| `src/dermssl/isic_eval/splits.py` | `SplitExpectation`, `verify_split`, `SplitMismatchError`. Patron hermano de refutacion de splits; referencia de forma. |
| `src/dermssl/mask_manifest.py` | `build_mask_record`, `mask_sha256`. Contrato de mascaras que exige `normalize_skin_tone_from_mask_record`. |
| Mascaras y registros de `seg-mascaras-026-pipeline.md` | Cada registro con `eligible`, `mask_semantics == "true=lesion"` y `mask_sha256`. Obligatorios. |

En el cluster, `/home/jovyan/work/clf1_clinical_reference_20261024/scripts/`, congelados y fuera de
alcance de modificacion: `export_overlay_features.py`, `extract_preprocessing_variants.py`,
`evaluate_overlay_readout.py`, `probe_preprocessing_readout.py`. Sus hashes estan en
`clf-contraste-ab-corridas.md` y fueron verificados hoy.

Hashes de folds historicos, ya verificados el 2026-11-02 sobre
`results/baseline-s42-pipeline-evaluation-v1/PAD-readout.json`:

```
runs[i]                      -> 3, uno por semilla de CV
  seed, metrics, oof_probabilities
  folds[j]                   -> 5 por semilla, fold = 0..4
    fold, C, tau, train_groups_sha256, test_groups_sha256
```

15 pares de hashes, cobertura completa. `settings.CV_seeds = [20261025, 20261026, 20261027]`.
Ejemplo de `runs[0].folds[0]`: `train_groups_sha256 = a5c2232446781e12c411d607c8cdaa16e67864ead44fc5a1556efb3b4ad7c664`,
`test_groups_sha256 = 71af96aa4de0a8114acd255822eb59878bcf8a70585ad27b6dfbca4723fae3f3`.
`image_ids` y `groups` estan como listas explicitas de 1.134 en el nivel superior: segunda via de
comprobacion ademas del hash.

Referencia a batir: SimSiam-seed42 da `macro_f1.mean = 0.6063311423774919` en PAD (1.134
imagenes, 682 grupos), reproducido hoy con delta cero y `.npz` byte-identico.

## Pasos

0. **Gate de importabilidad.** Resultado de la verificacion en curso. Si falla, parar y rediseñar.
1. **Chequeo de deduplicacion, casi gratis.** Derivar las 15 particiones y calcular sus 15
   `target_l` en CPU, sin encoder. Contar valores distintos. Lo esperable es 15 distintos
   (medianas continuas sobre conjuntos de entrenamiento distintos), y entonces no hay atajo. Se
   **mide** antes de asumirlo; cuesta segundos.
2. **Replicar los folds importando**, nunca transcribiendo. Verificar con
   `c1_split_identity.identify_digest` que los 15 pares reproducen los hashes historicos. Si uno
   falla, parar.
3. **Ajustar la referencia por fold, agregando por GRUPO.** `fit_tone_reference` hace
   `np.median` sobre la lista que recibe: si se le pasa una entrada por imagen, un grupo con
   cuatro fotos pesa cuatro veces. Con 1.134 imagenes en 682 grupos el sesgo es material. Se
   construye una entrada por `identity_component_id` **antes** de llamar a la funcion, en el
   orquestador, sin tocar el modulo revisado. El registro declara `aggregation_unit: "group"` y
   `n_groups_fitted` junto a `n_images_fitted`.
   `image_ids` de entrenamiento obligatorios: `ids_bound` tiene que ser true.
4. **Normalizar las imagenes de ese fold** —entrenamiento y evaluacion— con esa referencia y ese
   `fold_id`, via `normalize_skin_tone_from_mask_record`. Es correcto que compartan referencia:
   la fijo el entrenamiento de su propio fold.
5. **Materializar y extraer.** Manifiesto y recibo con el formato que exige
   `export_overlay_features.py` linea 47, e invocacion por CLI sin modificarlo.
6. **Leer con el lector completo** sobre cada `.npz` y conservar **solo las filas OOF del fold
   externo valido**, identificadas con los `test_idx` del `grouped_folds` importado. Los otros
   cuatro folds de esa corrida se descartan por construccion, no por criterio.
7. **Agregar las OOF por fuera** concatenando los 5 folds validos de una semilla en una matriz de
   1.134 filas y llamando a `metrics(truth, probabilities, classes)` importado de
   `probe_preprocessing_readout.py:92`. Es la formula real del lector, no una equivalente.
8. **Control de sanidad del arnes:** repetir 1-7 sobre A0 sin normalizacion y comprobar que
   reproduce el A0 medido con llamada directa. Gate duro.
9. **Acotar la fuga de segundo orden.** La seleccion de C ocurre en los folds internos, que son
   subconjuntos del entrenamiento externo con el que se ajusto la referencia. No se puede cerrar
   sin modificar el lector congelado. Se acota: por cada fold externo, ajustar la referencia tres
   veces mas, una por fold interno, y comparar `target_l` contra la del externo completo. 45
   comparaciones sobre estadisticas ya computadas, cero extracciones extra. El umbral se declara
   **antes** de mirar, como fraccion de `MAX_ABS_DELTA_L = 12.0`. Si queda por debajo, la fuga
   esta acotada con evidencia; si no, se declara sin maquillar.
10. **Incertidumbre del delta:** bootstrap pareado de cluster remuestreando **grupos** sobre las
    predicciones OOF, por semilla, mas las tres semillas como segunda fuente declarada.

## Sale

1. Los 15 registros de referencia con `fold_id`, `target_l`, `aggregation_unit`,
   `n_groups_fitted`, `n_images_fitted`, `fitted_ids_sha256`, `ids_bound`, y la interseccion
   explicita vacia contra los ids de evaluacion de su fold.
2. La prueba de los 15 pares de hashes de folds contra los historicos.
3. El resultado del control de sanidad del arnes sobre A0.
4. El resultado del chequeo de deduplicacion de `target_l`.
5. Las 45 comparaciones de la fuga de segundo orden y su veredicto contra el umbral declarado.
6. Metricas de T en el mismo formato que A0, y el delta con su bootstrap pareado de cluster.
7. El agregado de `summarize_normalization_records`: imagenes, transformadas, fallbacks por
   motivo, capped, `gamut_clipped_pixels_total`, `images_with_gamut_clipping`,
   `delta_l_applied_mean`, `delta_l_realized_mean`, `delta_l_realized_abs_max`, conteos de signo.
8. Recibo con hashes de todo lo consumido y producido, incluidos los 15 `.npz` y manifiestos.
9. El bloque Reporte de este archivo completado.

## Predeclaracion obligatoria del brazo T, 2026-11-02

Escrita **antes de que exista ningun delta**. Evidencia en
`resultados/auditoria_v8/fragmentacion_mascaras_026_20261102/README.md`.

Para T el modo de falla relevante **no es la fragmentacion, son los agujeros**. Un agujero es una
region interior que la mascara declara "no lesion": T la trata como piel y le cambia el color, o
sea **modifica tejido de lesion real**, que es justo lo que el contrato de proteccion existe para
impedir. Medido en PAD: p75 de 2 agujeros, p95 de 7, maximo 49. En HAM: p95 de 1, maximo 31. Al
menos un cuarto de las imagenes de PAD tiene agujeros.

Y el filtro de abstencion no los ve: `build_mask_record` evalua area y confianza, no forma.

Por eso el delta de T se publica estratificado, con umbrales fijados de antemano:

1. **Conjunto completo.** Desenlace principal, no cambia.
2. **Subconjunto sin agujeros**, es decir `n_agujeros == 0`. Sensibilidad preespecificada.
3. **Subconjunto con componente mayor >= 0,90**, el mismo corte que usa el brazo B, para que los
   dos brazos sean comparables sobre el mismo subconjunto de mascaras limpias.

Lectura fijada ahora: si el delta completo es negativo y el de los subconjuntos limpios no lo es,
el fallo es de la mascara y no de la normalizacion tonal. **La estratificacion no convierte el
subconjunto en el resultado.**

Ademas, la fraccion de pixeles de lesion efectivamente modificados por culpa de agujeros se mide y
se publica: es la unica cifra que dice cuanto se violo el contrato de proteccion en la practica, y
no se puede sustituir por la afirmacion de que la lesion esta preservada.

## Criterios (binarios)

1. **Gate 0:** las piezas del lector son importables. Si no, se detiene y se rediseña.
2. **Gate de arnes:** el camino de 15 extracciones mas pooling externo reproduce A0. Si no
   coincide, se detiene: ningun numero de T vale.
3. Los 15 pares de hashes de folds coinciden con los historicos.
4. `ids_bound` true en los 15 registros, e interseccion vacia verificada explicitamente entre los
   ids de ajuste y los de evaluacion de cada fold.
5. Ninguna referencia se aplica a un fold ajeno. Se confirma que el `ValueError` del modulo no se
   disparo por error de cableado en ninguna de las 15 corridas.
6. Se conserva **solo** el fold externo valido de cada corrida. Se verifica que no se colo ningun
   fold calculado con una referencia ajena.
7. Las abstenciones van a identidad, contadas por motivo, sin salir del denominador. El conteo
   puntuado sigue siendo 1.134.
8. Si la fraccion transformada cae por debajo del 90 %, se detiene antes de medir: un brazo donde
   casi todo fue fallback daria T igual a A0 por el motivo equivocado.
9. Se publican la magnitud solicitada y la realizada.
10. Las 15 extracciones se verifican al mismo nivel de evidencia que A0 —hash de pesos y
    manifiesto, log, conteo puntuado— no una muestra.
11. Ninguna cifra se copia a mano: sale de los JSON que producen los CLI.
12. `ruff check .` pasa y los tests de frescura de tablas pasan.

## Fuera de alcance

- **No entrenar ni reentrenar ningun encoder.**
- **No modificar el lector, el extractor ni sus scripts.** Si parece necesario, el contrato esta
  mal: decirlo en Bloqueos.
- **No modificar `src/dermssl/tone_normalization.py`.** Ya fue revisado. Si hace falta cambiarlo,
  decirlo en Bloqueos.
- **No ajustar la referencia tonal sobre todas las imagenes de desarrollo.** Es la fuga que este
  contrato existe para evitar.
- **No reimplementar la particion de folds, la seleccion de C ni la formula de agregacion.** Se
  importan. Si no son importables, es el Gate 0 y se para.
- **No escribir una tercera construccion de digest de ids.** Esta en `c1_split_identity`.
- **No tocar `pad_test` ni `ham_holdout`.** Vedados.
- **No calibrar `MAX_ABS_DELTA_L`, el umbral de la fuga de segundo orden ni ningun parametro
  tonal mirando el macro-F1.** Los umbrales se declaran antes de mirar.
- **No combinar supresion de fondo con normalizacion tonal.** No componen.
- **No medir el brazo B aca.** Ese es `clf-contraste-ab-corridas.md`.
- **No cambiar ningun gate**, no publicar en W&B sin indicacion del maestro, no commitear.

## Alcance de la primera pasada

**MoCo-v3-style sobre PAD.** MoCo porque es el mejor SSL disponible, PAD porque es el desenlace
primario. Extender a los tres encoders y a HAM solo despues de que los gates 0, 2 y 3 cierren en
verde. Medir todo de entrada multiplica por seis el costo de descubrir que el arnes esta mal.

Al extender: las cifras publicadas de los tres encoders son el **promedio de las semillas SSL
42/43/44**, no una corrida. Un T de una sola semilla no es comparable con 0,6438.

## Limites que se arrastran al reporte

- La fuga de segundo orden en la seleccion de C queda **acotada, no cerrada**. Nunca presentarla
  como cerrada.
- La normalizacion es de **adquisicion e iluminacion**, no de fototipo. No se infiere FST del ITA
  ni del color. Ninguna afirmacion de equidad se sostiene con estos datos.
- Las mascaras vienen del teacher 026 aplicado **fuera de dominio**: su pool contiene solo
  ISIC2019 e ISIC2020, y su calidad en PAD no esta medida porque PAD no tiene mascaras expertas.
  T depende de esas mascaras; A0 no depende de ninguna. Repetirlo junto al delta, no solo en el
  limite general.
- La evaluacion es de **desarrollo y transductiva**: el encoder vio las 1.134 de `pad_adapt` sin
  etiquetas. No es una cohorte no expuesta. Es una exposicion de naturaleza distinta a la fuga
  tonal: se declaran separadas, no sumadas en una sola frase.
- La ponderacion por grupo de la referencia es una eleccion declarada, con su justificacion.
- Composicion de batches: el ultimo batch de 16 puede tener resto distinto entre subconjuntos.
  Verificar, no asumir, que el ruido numerico de BF16 entre composiciones es despreciable frente
  al delta observado.
- Confirmar explicitamente en que paso se inyecta la normalizacion —sobre la imagen a resolucion
  original, antes del resize 224 del extractor— en vez de asumirlo por analogia con el camino de
  augmentacion de `circle.py`.
- Nota de entorno: alguna version de scikit-learn rompe `StratifiedGroupKFold(shuffle=True)`.
  Registrar la version del entorno del lector y el uso real del parametro.

## Densidad: caveman alto

Igual que en `impl.md`. Verificado y no verificado siempre separados, con el comando que lo
demuestra.

---
## Reporte de ejecución — 2026-11-03

Verificado con el paquete de medición autorizado, sin modificar lector, extractor, encoders ni normalizador originales. Corrida finalizada a las 00:41 de Bogotá.

Ruta UNABIA: `/home/jovyan/work/tone-T-20261103-9cz66tcl/attempt-001/`.

| Semilla SSL MoCo | A0 macro-F1 | T macro-F1 | Delta, pp | IC 95 % por grupos, pp |
|---|---:|---:|---:|---:|
| 42 | 0.65256 | 0.62668 | -2.59 | [-4.50; -0.53] |
| 43 | 0.63966 | 0.62154 | -1.81 | [-3.78; +0.27] |
| 44 | 0.63906 | 0.60852 | -3.05 | [-5.18; -0.98] |

Promedio de semillas SSL: A0 0,64376; T 0,61891; delta −2,49 pp. Los intervalos anteriores son por semilla; no se calculó un IC conjunto. La semilla 43 cruza cero.

Controles: 1.134 imágenes y 682 grupos; tres arneses A0 de quince extracciones cada uno reprodujeron exactamente las OOF históricas, diferencia máxima cero. Quince referencias externas, doce objetivos L* distintos; referencia agregada por grupo y solo con entrenamiento externo. En cada fold: 1.116 transformadas y 18 fallbacks, cobertura nominal 98,41 %. Mínimo de imágenes realmente alteradas por fold: 1.094. Cero píxeles de lesión predicha cambiados en las comprobaciones de materialización. Cap 12 L*; diferencia máxima de sensibilidad interna 0,66619 L*, bajo umbral nominal de 1,2 L*, sin afirmar eliminación de fuga interna.

Ruff del proyecto y veinte pruebas de frescura de tablas pasaron. Tres pruebas del arnés pasaron en Windows y Linux; control nulo del bootstrap pasó. Cotejo final con SHA-256 recién calculado: noventa archivos de features y once archivos de código coincidieron con recibos. Ambas GPU libres y proceso de comparación terminado al cierre.

Sensibilidad en los mismos casos de A0/T: sin agujeros, n=698, medias 0,63497→0,60806; componente mayor ≥0,90, n=874, medias 0,64368→0,62246. Las medias también descienden; la forma no acredita corrección anatómica ni atribución causal.

Límites: desarrollo transductivo y exploratorio; máscaras sin referencia experta en PAD; bootstrap de grupos de 2.000 repeticiones condicionado a modelos y OOF ya ajustados. Las semillas CV no son réplicas independientes de entrenamiento. No se entrenaron encoders ni se usaron holdouts; no se modificaron gates ni se publicó en W&B.

Cierre original: `completed.json`, SHA-256 `7af82b21f5bb373782bf1b4450238e8c4df003c98e6355bdd8d8976f4b4ed180`. Protocolo: SHA-256 `876df79e9297c645b44768750414578a2b434c3beb521872b94cf92020351f76`. Registros `results-ssl42.json`, `results-ssl43.json`, `results-ssl44.json`, referencias, QA, manifiestos, recibos y probabilidades individuales permanecen en UNABIA.

No verificado adicionalmente: reconstrucción independiente de OOF e IC agregado mediante un segundo auxiliar. La revisión automática rechazó enviar ese código adicional por no estar incluido en el paquete aprobado; no se transfirió ni ejecutó. Se cerró comparación con salidas del paquete autorizado y cotejos mediante herramientas existentes.

Bloqueos para la comparación solicitada: ninguno. Resultado medido: esta normalización concreta no mejoró clasificación de desarrollo en las tres semillas.
