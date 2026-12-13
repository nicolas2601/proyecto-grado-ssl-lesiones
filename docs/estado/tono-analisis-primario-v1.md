# Plan de analisis primario del contraste tonal — v1 | 2026-11-04

Plan de analisis del contraste tonal pareado (control contra tratado, `lab_l_b_feathered_v1`),
**escrito antes de que existan los resultados de las semillas 45/46/47**. Fija el estimador
primario, el margen de equivalencia y los veredictos posibles, para que ninguna de esas tres cosas
se elija despues de ver el numero.

Compania: contrato `clf-paridad-p2bis.md` (acreditacion del instrumento) y protocolo
`tono-ssl-protocolo-v1.md` (receta y presupuesto).

## Honestidad sobre el momento en que se escribe

**No es preinscripcion ciega, y no se debe presentar como tal.** Al escribir este plan:

- Los deltas de las semillas SSL 42/43/44 **ya estaban a la vista** (evaluacion downstream
  terminada 2026-11-04T01:31:50Z, `downstream_eval/paired_bootstrap.json`). Nueve deltas por rol,
  ya leidos.
- Los de 45/46/47 **no existian**: las seis corridas de 6.000 pasos arrancaron
  2026-11-04T02:35:48Z y estaban en curso.

O sea: la mitad de la evidencia ya estaba vista. Lo que este plan protege es la **segunda** mitad
y, sobre todo, el margen y la regla de veredicto, que es donde se cuela el ajuste retrospectivo.
Decirlo asi en la tesis. "Preinscripcion parcial" es la etiqueta correcta.

## Las tres fuentes de varianza, y cual es la unidad de replicacion

El diseno tiene tres niveles anidados. Confundirlos es la via mas rapida a un intervalo falsamente
angosto.

| Nivel | Que varia | Donde se mide hoy |
|---|---|---|
| Grupo (paciente en PAD, componente de contenido en HAM) | muestreo de las unidades de evaluacion | bootstrap por grupo dentro de cada celda, ya corre en `tone_paired_bootstrap.py` |
| Semilla CV (20261025/26/27) | muestreador del lector, a **encoder fijo** | 3 celdas por semilla SSL |
| **Semilla SSL (42-47)** | **preentrenamiento** | 6 corridas pareadas |

**La unidad de replicacion del reclamo cientifico es la semilla SSL.** La afirmacion que interesa
no es "en esta corrida el brazo tonal rindio X", es "si se vuelve a preentrenar, el brazo tonal
rinde X". Generalizar a un entrenamiento futuro exige tratar la semilla de preentrenamiento como
aleatoria. Las semillas CV son ruido de medicion del lector, **no** replicas independientes de la
pregunta: promediarlas como si lo fueran multiplicaria el n por tres sin agregar un solo
preentrenamiento.

Esto no es una eleccion nueva: es la misma separacion de dos fuentes de varianza ya establecida en
`clf-medicion-completa-a0-b-t.md`, extendida al tercer nivel que el bootstrap por grupo ya aportaba.

## Estimador primario

1. Por cada semilla SSL `s`, el delta de la semilla es el **promedio de sus tres celdas CV**:
   `d_s = mean_c (macro_F1_tratado[s,c] - macro_F1_control[s,c])`.
2. El estimador primario es la **media de los `d_s`** sobre las semillas disponibles.
3. Intervalo: **t de Student con `n-1` grados de libertad** sobre los `d_s`.
   Con `n = 6` son 5 gl.

**Por que t y no bootstrap en el nivel primario.** Con seis valores, un BCa no tiene con que
estimar aceleracion ni sesgo de forma creible; un percentil sobre 6 puntos esta dominado por el
remuestreo de los extremos. La t sobre 6 observaciones es una suposicion declarada (normalidad de
los deltas por semilla) y auditable, no un intervalo que aparenta no suponer nada.

**Lo que el intervalo primario NO propaga.** Es condicional al conjunto de evaluacion: refleja
variabilidad entre corridas de preentrenamiento, no el bootstrap por grupo. La propagacion de los
tres niveles queda como **analisis secundario de sensibilidad** (bootstrap parametrico de dos
niveles), nunca como el primario. Si los dos difieren en direccion, se reportan los dos.

## Endpoint primario unico

**Primario: `pad_adapt`, macro-F1.** Uno solo, declarado aca.

Razon: la intervencion tonal apunta a robustez de tono en **fotografia clinica**, y PAD-UFES-20 es
el dominio objetivo del proyecto (objetivo 3, validacion externa). HAM es dermoscopia de desarrollo.

Caveat que viaja con el primario: `pad_adapt` es el split **transductivo de desarrollo**, no un
holdout. Nada de lo que salga de aca es validacion clinica. `pad_test` y `ham_holdout` **no se
tocan** por esta via.

**Secundarios:** `ham_dev` macro-F1. **Exploratorios:** ECE y exactitud balanceada en los dos roles.

## Margen de equivalencia: 0,014 de macro-F1

`Delta = 0,014`.

**Procedencia, verificada leyendo el repo, no de memoria.** `resultados/TABLA_CIERRE.md`, fila L1:
el probe lineal tiene *"una sensibilidad de implementacion de hasta 0,014 de macro-F1 segun el
numero de hilos BLAS por proceso"*. El mismo documento ya trata esa cifra como piso: declara que el
umbral de P1 (<= 0,01) **esta por debajo de esa sensibilidad** y que por eso P1 se lee solo
parcialmente.

O sea: una diferencia menor que la reproducibilidad del propio instrumento no se puede reclamar
como efecto real. Ese es el margen, y su origen es una medicion **anterior e independiente** de
estas corridas.

**Por que importa la procedencia.** El margen (0,014) es **mayor** que la media de los deltas ya
vistos en 42/43/44 (|-0,0089| en `ham_dev`). Es decir, con este margen un veredicto de equivalencia
es alcanzable. Eso podria parecer un margen elegido para conseguirlo. No lo es, y la defensa es
documental: la cifra esta publicada en `TABLA_CIERRE.md` desde antes de que este contraste
existiera. Dejarlo escrito aca es precisamente para que se pueda auditar.

**Hueco declarado, NO VERIFICADO.** Los 0,014 se midieron sobre el probe de v7.1 (4 contra 8 hilos
BLAS, `probe_jobs` 10 contra 6, 3 unidades x 60 celdas). El lector de esta via es
`evaluate_overlay_readout.py`, que **no se demostro que tenga la misma sensibilidad**. Importar el
numero supone sensibilidad comparable en punto flotante, y eso es un supuesto, no un hecho.

Se cierra barato y sin GPU: correr un `readout` ya existente con otro numero de hilos BLAS y medir
el |Delta| de macro-F1 de **este** lector. Si da sustancialmente distinto de 0,014, el margen se
reemplaza por el medido — **y se reemplaza antes de aplicar el TOST**, no despues.

### Hueco medido el 2026-11-04: el margen de 0,014 NO se sostiene para este lector

Ejecutado segun lo declarado arriba. `evaluate_overlay_readout.py` sobre
`control-s42.pad_adapt.npz`, dos corridas con `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` /
`MKL_NUM_THREADS` en 4 y en 8 — el mismo eje que produjo los 0,014 en el probe de v7.1.
Salidas en `~/work/p2bis-20261103/blas_sensitivity/threads_{4,8}.json`.

**Resultado: identicas bit a bit.**

| Semilla CV | 4 hilos | 8 hilos | \|Delta\| |
|---|---|---|---|
| 20261025 | 0,535729611496 | 0,535729611496 | 0,0 |
| 20261026 | 0,541244254835 | 0,541244254835 | 0,0 |
| 20261027 | 0,521236332317 | 0,521236332317 | 0,0 |

Y no solo las metricas: las **6.804 probabilidades OOF** coinciden exactamente,
`max |Delta| = 0,0`. El lector es `balancedLR` con rejilla de C y CV anidada 5x3, y sus
`settings` no exponen el `probe_jobs` que el experimento de v7.1 variaba (10 contra 6), que es
probablemente el eje de donde salian los 0,014.

**Consecuencia, y es incomoda: el margen pierde su base declarada.** La regla preinscrita decia
reemplazar el margen por el medido. El medido es 0, y con margen 0 ningun TOST puede establecer
equivalencia. Asi que la lectura correcta **no** es "el margen ahora es 0": es que
**la justificacion de ruido de instrumento no transfiere a este lector**, y por lo tanto
**el veredicto de equivalencia no tiene base y se retira.**

**Limite de esta medicion, declarado.** Quedo medida sensibilidad nula a **un** eje (hilos BLAS
4 contra 8) sobre **un** conjunto de features. No esta demostrado que el lector tenga ruido de
reproducibilidad cero en general: otros ejes (otra libreria BLAS, otra CPU, otra version de numpy)
**no se midieron**. El piso es "no medible con esta sonda", no "probado cero".

**Lo que queda, y no depende de ningun margen:** el intervalo. Ver el resultado en
`clf-paridad-p2bis.md`. Elegir un margen nuevo *ahora*, con los numeros ya a la vista, seria
post hoc; si se toma esa decision, se declara como post hoc. Es decision de la maestra, no de
esta sesion.

**Que significa y que no.** Es un margen de **ruido de instrumento**. Equivalencia dentro de el
quiere decir "indistinguible del piso de medicion", **no** "clinicamente equivalente". No hay base
en el proyecto para un margen clinico y no se va a inventar uno.

## TOST

Dos pruebas unilaterales, `alpha = 0,05` cada una, sobre los `d_s`:

- `H01: delta <= -Delta` contra `delta > -Delta`
- `H02: delta >= +Delta` contra `delta < +Delta`

Equivale a exigir que el **IC del 90 %** de la t caiga enteramente dentro de `(-0,014, +0,014)`.
Se rechazan las dos o no hay equivalencia.

## Los cuatro veredictos, pre-declarados

Se decide con dos hechos independientes: si el IC95 excluye el cero (distinguibilidad) y si el IC90
entra en el margen (equivalencia). **No se colapsan.**

| # | IC95 excluye 0 | IC90 dentro del margen | Veredicto |
|---|---|---|---|
| 1 | si | no | **EFECTO REAL**, con signo y magnitud |
| 2 | si | si | **EFECTO REAL PERO BAJO EL PISO DEL INSTRUMENTO**: distinguible de cero y a la vez menor que la reproducibilidad del lector. Se reportan los dos hechos |
| 3 | no | si | **EQUIVALENTE DENTRO DEL PISO** |
| 4 | no | no | **INCONCLUSO**: el diseno no alcanza. Se informa el `n` que haria falta |

El caso 2 es el que hay que pre-declarar, porque es el que se puede girar para los dos lados: como
"hay efecto" o como "no hay efecto". Son las dos cosas a la vez y asi se dice.

En el caso 4 se reporta el `n` aproximado para 80 % de potencia con la desviacion observada
(aproximacion normal, declarada como aproximacion). Si ese `n` es inalcanzable con el presupuesto,
**la conclusion del proyecto es que este diseno no puede resolverlo**, y eso es un resultado, no un
fracaso.

## Multiplicidad

Un solo endpoint primario, asi que el primario **no lleva correccion**. La familia secundaria lleva
**Holm** a `alpha = 0,05` dentro de la familia. Los exploratorios se reportan sin correccion y
etiquetados como exploratorios: no sostienen ninguna afirmacion.

Las 18 celdas `(semilla SSL x semilla CV)` por rol del bootstrap existente son **marginales y sin
corregir**. Que 1 de 18 excluya el cero es lo que da el azar al 5 %. Ninguna celda suelta se cita
como hallazgo.

## Lo que este plan no hace

- No reabre el presupuesto (pasos, batch, LR, bloques congelados, backbone).
- No cambia ningun gate: `execution_enabled`, `launch_ready`, `training_started` siguen en `false`.
- No toca `pad_test` ni `ham_holdout`.
- No compara contra la tabla A0 historica: el control es el par fresco del mismo lote. Comparar
  contra A0 repetiria el error de pareado cruzado que ya costo una cifra (-0,047 contra -0,0934).
- No deriva FST ni sostiene ninguna afirmacion de equidad. El pool **no tiene piel oscura**
  (terciles de ITA en 48,05 y 67,61). La hipotesis de robustez tonal **no es testeable en este
  pool**; eso no lo arregla ninguna cantidad de semillas.

## Limites que se arrastran al reporte

- `n = 6` semillas SSL, 5 gl. Es mas que 3, y sigue siendo poco para hablar de entrenamientos
  futuros en general.
- El primario es condicional al conjunto de evaluacion (ver "lo que no propaga").
- El margen viene de un instrumento **pariente**, no del mismo lector, mientras no se cierre el
  hueco declarado arriba.
- Protocolo transductivo de desarrollo. No es validacion clinica.

## Requiere firma de la maestra antes de aplicarse

Tres decisiones de este plan son de diseno experimental, no tecnicas. Si alguna cambia, cambia
**antes** de que entren los numeros:

1. **`pad_adapt` como endpoint primario unico** (contra `ham_dev`, o contra los dos con Holm).
2. **`Delta = 0,014`** importado de L1, con el hueco de procedencia declarado; y si se cierra el
   hueco midiendo este lector, aceptar de antemano el valor que salga.
3. **La semilla SSL como unidad de replicacion**, con las semillas CV promediadas dentro de cada
   semilla y no contadas como replicas.

## Implementacion

`scripts/tone_primary_aggregate.py`, con `tests/test_tone_primary_aggregate.py`.
Lee `downstream_eval/paired_bootstrap.json`, no recalcula las celdas: consume los `point_delta` ya
producidos por el bootstrap pareado y agrega al nivel de semilla SSL.
