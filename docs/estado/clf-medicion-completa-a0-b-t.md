# Sesion: impl  |  2026-11-03

## Tarea

Medir el contraste completo del clasificador sobre desarrollo con pareado correcto: brazo **B**
(supresion de fondo) en la rejilla completa de tres familias SSL x tres semillas x dos roles, y
dejar el brazo **T** (normalizacion tonal) extendido a esa misma rejilla una vez que sus gates
cierren. Un solo lector, unos solos folds, y **nada cambia entre brazos excepto el manifiesto de
entrada**.

## Por que este contrato existe

Tres cosas pasaron y ninguna esta recogida en los contratos previos:

1. El bloqueo de esquema del recibo de B **esta resuelto** (`seg-mascaras-026-pipeline.md`,
   2026-11-03). B es medible.
2. El unico numero de B que existe es una **prueba de procedencia**, no una medicion, y su delta
   esta mal pareado. Ver abajo.
3. Nadie ha declarado todavia el protocolo de seleccion y confirmacion de punta a punta. Sin eso,
   cinco brazos sobre las mismas 1.134 imagenes de desarrollo no producen un resultado
   reportable, por limpio que sea cada brazo por separado.

## El error de pareado, verificado el 2026-11-03

`seg-mascaras-026-pipeline.md` reporta el preliminar de B como macro-F1 0,5592 contra 0,6063 de
A0, delta −0,047. **El pareado es cruzado:** 0,6063 es A0 de SimSiam-42, y la prueba de B se
corrio con MoCo-42.

Linea base correcta, leida de `resultados/auditoria_v8/full_three_ssl_20261102/results.verified.json`:

| Brazo | macro-F1 PAD | Fuente |
|---|---:|---|
| A0 moco-42 | 0,6525632175924222 | `contrasts["moco-42/pad_adapt"].A0.macro_f1.mean` |
| B moco-42 (preliminar) | 0,5592 | `full/provenance-check.armB_moco42_pad_adapt.readout.json` |
| **delta pareado** | **−0,0934** | aritmetica sobre los dos anteriores |

La cifra −0,047 **queda retirada**. No se reutiliza en ningun documento. El 0,5592 sigue siendo
preliminar y no verificado por esta linea: una combinacion, un encoder, un rol, sin intervalo
pareado.

**Regla que se deriva y que gobierna todo este contrato:** cada delta se parea contra el A0 **del
mismo encoder y la misma semilla SSL**. Nunca contra una media de familia ni contra el A0 de otra
familia. Las nueve lineas base estan en la tabla de la seccion Entra; se releen del JSON, no se
transcriben.

## Que es "correr el pipeline completo", y que no

El pipeline acordado con el profesor el 2026-09-18 (`plan-segmentacion/README.md` §1) es:

```
segmentar sin etiquetas -> ITA/FST de la piel sana -> transformacion de color -> DINOv2 adaptado
```

Eso **es el brazo T**. La mascara entra para excluir la lesion al estimar el tono de la piel sana;
ese es el uso para el que se acordo y el unico para el que esta justificada ("la precision de los
bordes es secundaria", misma acta).

**El brazo B no es parte de ese pipeline.** Es una hipotesis independiente sobre el fondo. Y los
dos **no se componen**, por una razon medida, no por preferencia: B rellena todo lo que esta fuera
de la mascara con un gris plano `(124, 116, 104)`, asi que despues de B **no queda piel sana cuyo
tono normalizar**. La escalera A0 -> B -> B+tono se reporto incoherente y se rediseno en dos
brazos independientes (`seg-mascaras-026-pipeline.md`, Bloqueos).

Consecuencia operativa: "correrlo completo" significa **T en la rejilla completa**, no B seguido de
T. B se mide en paralelo como hipotesis propia, y su valor es diagnostico: si B cae y T cae, y los
dos se recuperan en el subconjunto de mascaras limpias, el fallo es de la mascara y no de ninguno
de los dos metodos.

## Entra

### Lineas base A0, las nueve, ya verificadas

De `resultados/auditoria_v8/full_three_ssl_20261102/results.verified.json`, campo
`contrasts["<familia>-<semilla>/<rol>"].A0.macro_f1.mean`. Se releen del JSON en tiempo de
ejecucion; esta tabla es para control de lectura, no es la fuente.

| Encoder | PAD |
|---|---:|
| moco-42 | 0,6525632175924222 |
| moco-43 | 0,6396577416697126 |
| moco-44 | 0,6390643085959152 |
| vicreg-42 | 0,6369466974261592 |
| vicreg-43 | 0,6433724585244304 |
| vicreg-44 | 0,6339740729795323 |
| simsiam-42 | 0,6063311423774919 |
| simsiam-43 | 0,5999809053570272 |
| simsiam-44 | 0,5856865130290444 |

Los nueve de `ham_dev` se leen del mismo JSON con la misma clave y rol `ham_dev`. No se
transcriben aqui para no crear una segunda fuente de verdad.

### Checkpoints, congelados y ya hasheados

En `/home/jovyan/work/clf1_clinical_reference_20261024/runs/`. Los nueve SHA-256 verificados estan
en `clf-contraste-ab-corridas.md`. Se recomputan antes de usar; si uno difiere, se detiene.

### Cadena del lector, congelada

`/home/jovyan/work/clf1_clinical_reference_20261024/scripts/{export_overlay_features,evaluate_overlay_readout}.py`.
Hashes en `clf-contraste-ab-corridas.md`, verificados el 2026-11-02. **No se modifican.**

### Entradas del brazo B

`/home/jovyan/work/seg_masks_026_20261102/full/arm_b/{pad_adapt.jsonl, ham_dev.jsonl, receipt.json}`.

| Archivo | SHA-256 |
|---|---|
| `pad_adapt.jsonl` (1.134 filas) | `e6d1fde7176dba60cd4cf96e6ba66e611d5d79cae374668d3eef27539bd3f77b` |
| `ham_dev.jsonl` (1.528 filas) | `961ff7ad20c05872d772b6989419ec384d581f91937bc52d17142b0022cac45b` |
| `receipt.json` (corregido) | `d3adc74d1095667076e9831aa678815f33e00781a46ad57f4431ab491031c2b8` |

El recibo **viejo** `d398d72b...` ya no esta en `arm_b/`; su respaldo quedo en
`seg_masks_026_20261102/receipt.json.pre-schema-fix`. No se usa.

### Estratificacion de forma de mascara, ya predeclarada

`resultados/auditoria_v8/fragmentacion_mascaras_026_20261102/README.md`. Umbral componente mayor
>= 0,90: PAD 874 de 1.134, HAM 1.454 de 1.528. Conteo de agujeros por imagen, para T.

## Deuda tecnica que se cierra primero

`validation_v8/clf-ab-repro-20261103-001/armB_moco42_pad_adapt.npz` tiene en su sidecar
`overlay_sha256: d398d72b...`, el recibo viejo. Sus features son validas (`manifest_sha256`
coincide porque el manifiesto no cambio) pero su cadena de procedencia apunta a un archivo que ya
no existe en disco. **Se descarta y se re-exporta** contra el recibo nuevo, 22,75 s. No se
reutiliza un `.npz` cuya procedencia no cierra, aunque los numeros salgan iguales.

## Protocolo, declarado antes de medir

Esta seccion es el nucleo del contrato. Se escribe **antes** de que exista cualquier delta de la
rejilla.

### Desenlace primario

macro-F1 OOF sobre el **conjunto completo**: 1.134 en `pad_adapt`, 1.528 en `ham_dev`. No cambia,
no se sustituye por ningun subconjunto.

Cifra publicable por brazo y rol = **media de las tres semillas SSL** (42/43/44), cada una ya
promediada sobre sus tres semillas de CV. Un brazo de una sola semilla SSL no es comparable con
una cifra de tabla.

### Las dos fuentes de varianza se declaran separadas

1. **Semillas de CV** `(20261025, 20261026, 20261027)`: varianza del lector sobre particiones, con
   el encoder fijo.
2. **Semillas SSL** `(42, 43, 44)`: varianza del preentrenamiento.

No se suman en una sola desviacion. Se reportan como dos columnas. Un promedio de tres semillas no
sostiene por si solo inferencia sobre futuros entrenamientos, y se dice.

### Incertidumbre del delta

Bootstrap pareado de cluster remuestreando **grupos** (`identity_component_id`: paciente en PAD,
componente de contenido en HAM), no imagenes, sobre las predicciones OOF. Por semilla SSL. Las
tres semillas SSL son la segunda fuente, declarada aparte. Reusa el patron del paso 10 de
`clf-brazo-t-normalizacion-tonal.md` y `src/dermssl/paired_bootstrap.py`.

### Efecto minimo detectable, declarado ahora

PAD tiene **27 melanomas** (recalculado desde
`full_three_ssl_20261102/class_diagnostic.json`, fila MEL de la matriz de confusion de A0). El
recall de MEL se cuantiza en **3,7 pp por caso**. Cualquier delta de MEL menor a ~4 pp es ilegible
por construccion y **no se interpreta**, en ninguna direccion. Se declara aqui para que no se lea
como hallazgo despues.

Soportes completos, misma fuente: ACK 362, BCC 418, MEL 27, NEV 116, SCC 95, SEK 116.

### Desenlace secundario predeclarado: la triada

El 69,4 % de los errores de A0 en PAD vive en ACK/BCC/SCC (BCC<->SCC 30,6 %, ACK<->BCC 25,9 %,
ACK<->SCC 12,9 %), recalculado de `class_diagnostic.json`. Se publica tambien el macro-F1 con esas
tres clases **colapsadas en una**, como desenlace secundario con mas potencia. **No sustituye al
primario** y no se promueve a resultado si sale mejor.

### Estratificacion, predeclarada

Cada delta se publica en tres cortes, en este orden:

1. Conjunto completo. Desenlace principal.
2. Componente mayor >= 0,90. Sensibilidad, misma definicion para B y T, para que sean comparables.
3. Solo T: `n_agujeros == 0`.

Lectura fijada ahora, identica a las predeclaraciones de B y de T:

| Completo | Estratificado | Lectura |
|---|---|---|
| negativo | negativo | El fallo no se explica por la forma de la mascara. Pasa al metodo |
| negativo | neutro o positivo | **Atribuible a la mascara, no al metodo.** La decision siguiente es si hace falta un segmentador adaptado al dominio |
| positivo | positivo | Consistente, la forma de la mascara no lo explica |

La estratificacion **no convierte el subconjunto en el resultado**.

### Multiplicidad y confirmacion: como no inflar el benchmark

Se declara el recuento de brazos corridos sobre desarrollo, sin esconderlo. A la fecha: **A0, A1
(L\* −8, ya medido y negativo en 6/6), B, T**. Cualquier brazo nuevo se suma a este recuento en
este archivo antes de correrse.

Regla de seleccion, escrita antes de ver la rejilla: se elige **un solo** brazo, por macro-F1 del
desenlace primario promediado sobre las tres semillas SSL, en `pad_adapt`, con el delta pareado
por encoder. Empate dentro del intervalo pareado se resuelve a favor de **A0**, el brazo mas simple
y el que no depende de mascaras.

`pad_test` y `ham_holdout` siguen **vedados**. La confirmacion del brazo elegido sobre holdout se
corre **una sola vez**, la decide la sesion maestra, y esa es la unica cifra que entra a la tesis.
Un brazo medido en desarrollo es un candidato, no un resultado. Confirmar mas de una vez sobre el
holdout, o reportar el mejor de varios brazos de desarrollo como si fuera confirmacion,
**es inflar el benchmark** y queda prohibido por este contrato.

### Lo que se publica siempre, no solo el agregado

macro-F1, balanced accuracy, ECE (15 bins), AUC OvR, **recall por clase** y matriz de confusion,
por brazo, rol y semilla. Con MEL n=27, publicar solo macro-F1 esconde el unico eje clinicamente
relevante.

## Pasos

0. **Gate de instrumento.** Recomputar los cuatro hashes de los scripts del lector y los nueve de
   los checkpoints. Cualquier diferencia detiene la sesion.
1. **Cerrar la deuda del `.npz`.** Descartar `armB_moco42_pad_adapt.npz` y re-exportar contra el
   recibo `d3adc74d...`.
2. **Rejilla de B.** 3 familias x 3 semillas x 2 roles = 18 export + 18 readout. Costo estimado:
   ~23 s export PAD y ~13 s HAM, ~16-20 s readout. Total ~12 min de GPU. Salida en directorio
   nuevo propio, apertura exclusiva, fuera de rutas canonicas y vedadas.
3. **Control de pareado.** Antes de reportar ningun delta, imprimir para cada combinacion el par
   `(A0 leido del JSON, B medido)` con su clave `<familia>-<semilla>/<rol>` **al lado**, y
   verificar que la clave de los dos coincide. Es el chequeo que habria atrapado el −0,047.
4. **Estratificar** los 18 deltas por los cortes predeclarados, reusando los conteos de forma ya
   medidos.
5. **Bootstrap pareado de cluster** sobre las OOF de cada combinacion.
6. **Desenlace secundario** con la triada colapsada, mismas OOF, sin recomputar features.
7. **T**: solo despues de que sus gates 0, 2 y 3 cierren en verde segun su propio contrato.
   Extender a la rejilla con el mismo pareado por encoder y semilla. **No arrancar la extension de
   T antes de ese cierre.**
8. **Recibo** con hashes de todo lo consumido y producido.

## Sale

1. Tabla de la rejilla de B: 18 filas con `encoder`, `semilla`, `rol`, `A0`, `B`, `delta pareado`,
   intervalo del bootstrap, y la clave de pareado explicita en las dos columnas.
2. Los mismos 18 deltas en los cortes estratificados predeclarados.
3. Recall por clase y matriz de confusion por combinacion.
4. Desenlace secundario con la triada colapsada.
5. Recuento declarado de brazos corridos sobre desarrollo.
6. Recibo de procedencia.
7. El bloque Reporte de este archivo completado.

Ninguna cifra se copia a mano: todas salen de los JSON que producen los CLI.

## Criterios (binarios)

1. Los cuatro hashes del lector y los nueve de los checkpoints coinciden. Si no, se detiene.
2. **Cada delta esta pareado contra el A0 del mismo encoder y la misma semilla.** La clave de
   pareado se imprime en la salida. Un delta sin su clave al lado no se acepta.
3. El `.npz` con procedencia rota se descarto y se re-exporto; ningun `.npz` con
   `overlay_sha256` apuntando a `d398d72b...` entra a ningun resultado.
4. Las 18 combinaciones usan las mismas semillas de CV, los mismos folds, el mismo `C_GRID` y el
   mismo lector que A0. Nada cambia entre A0 y B excepto el manifiesto.
5. Conteo puntuado exactamente 1.134 en `pad_adapt` y 1.528 en `ham_dev` en cada combinacion.
   Ninguna abstencion sale del denominador.
6. Ningun delta de MEL menor a 4 pp se interpreta.
7. Ningun subconjunto estratificado se reporta como desenlace principal.
8. `pad_test` y `ham_holdout` no se leyeron por ninguna via.
9. `ruff check .` pasa y los tests de frescura de tablas pasan.
10. La cifra −0,047 no aparece en ningun artefacto producido.

## Fuera de alcance

- **No entrenar ni reentrenar ningun encoder ni ningun segmentador.**
- **No modificar el lector, el extractor ni sus scripts.** Si parece necesario, el contrato esta
  mal: decirlo en Bloqueos.
- **No modificar `src/dermssl/tone_normalization.py`.**
- **No regenerar mascaras ni renders.** La entrega de 026 esta verificada con `FAILURES: 0`.
- **No fabricar recibos.** El de B ya fue corregido por su productor; no se emite otro.
- **No tocar `pad_test` ni `ham_holdout`.** Vedados hasta la confirmacion unica que decide la
  sesion maestra.
- **No componer B con T.** No componen, y la razon esta medida.
- **No sumar el brazo ROI de recorte por bbox de lesion** en esta sesion. Queda como candidato con
  sus tres objeciones escritas (desajuste de distribucion encoder/entrada, uso de la mascara para
  precision de localizacion que el acta del 2026-09-18 declaro secundaria y que no esta validada
  en PAD, y multiplicidad). No confundirlo con `src/dermssl/field_roi.py`, que es el campo del
  dermatoscopio y es otra cosa.
- **No elegir el brazo ganador mirando la rejilla y despues reescribir la regla de seleccion.**
- **No cambiar ningun gate**, no publicar en W&B sin indicacion del maestro, no commitear.

## Limites que se arrastran al reporte

- Las mascaras vienen del teacher 026 aplicado **fuera de dominio**: su pool contiene solo
  ISIC2019 e ISIC2020, ni PAD ni HAM. Su calidad en esta cohorte **no esta medida** porque no hay
  mascaras expertas. B y T dependen de esas mascaras; A0 no depende de ninguna. Se repite junto a
  cada delta, no solo en el limite general.
- La forma de la mascara esta medida; su **correccion** no. Una mascara compacta puede estar
  perfectamente ubicada en el lugar equivocado y esta medicion la reportaria como limpia.
- La evaluacion es de **desarrollo y transductiva**: el encoder vio las imagenes de `pad_adapt` y
  `ham_dev` sin etiquetas durante el SSL. No es una cohorte no expuesta.
- La independencia clinica por paciente **no esta acreditada**
  (`patient_independence_accredited=false`). No se acredita aqui.
- Hay **seleccion previa de metodos**: las tres familias SSL ya fueron elegidas sobre estos mismos
  datos. Se declara.
- El estimador de ITA **no es FST** y no esta validado. Ninguna afirmacion de equidad se sostiene
  con estos datos.
- El trabajo de cita y respaldo bibliografico del protocolo (potencia, multiplicidad, bootstrap
  de cluster) **no se hace en esta sesion**. Corresponde a `investigador-literatura-ml`. Este
  contrato declara el procedimiento, no sus referencias.

## Densidad: caveman alto

Verificado y no verificado siempre separados, con el comando que lo demuestra.

---
## Reporte  (lo completa la sesion al terminar)
Verificado: <con que comando>
No verificado: <y por que>
Bloqueos:
