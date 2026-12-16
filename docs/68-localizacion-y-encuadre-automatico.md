# 68 — Localización y encuadre automático de la lesión: protocolo de prueba

**Estado:** lo más reciente está en la sección 18c: se adopta LO2. Protocolo fijado el 2026-12-14, antes de probar las variantes (commit `cf69daf`). Corrido el
mismo día; V3 confirmada (sección 6).

## 1. Problema

En DDI el DPT unificado obtiene un Dice de 0,585 con la foto completa y de 0,823 cuando la lesión se
encuadra con ayuda de la máscara de referencia. La diferencia, 0,237, es lo máximo que podría recuperar un
encuadre automático equivalente al asistido. El encuadre asistido **no** es un resultado automático: usa la
respuesta para ubicar el recorte. Se conserva solo como referencia superior.

En PAD la segmentación en dos pasos no ayudó (doc 67, sección 5), pero PAD ya viene encuadrado: la lesión
ocupa una mediana cercana al 9 % de la foto, contra 0,6 % en DDI. La hipótesis es que el encuadre sirve
cuando la lesión se ve chica.

## 2. Datos

- Las 333 fotos de DDI con máscara se dividen en **desarrollo** y **confirmación**, cerca de la mitad cada
  una, equilibradas por fototipo y por tercil de tamaño de la lesión (semilla 20261215). Como DDI no
  trae paciente, las fotos de número consecutivo con el mismo diagnóstico y fototipo quedan juntas.
- Las variantes se comparan solo en desarrollo. En confirmación se corre **una vez** y solo la elegida.
- Validación clínica de PAD (295 fotos): control de que no se daña lo que ya funcionaba.

**Contaminación conocida:** antes de fijar este protocolo ya se habían visto los promedios del modelo sin
encuadre sobre las 333 fotos. No se había probado ninguna variante. Después de esta prueba DDI deja de ser
un banco externo intacto para el encuadre; la evidencia final necesitará otra fuente.

## 3. Variantes (sin entrenamiento, DPT del artículo, semillas 42 a 44)

Ninguna usa la máscara de referencia. El recorte busca que lo detectado ocupe el 8,96 % del cuadro, la
mediana de PAD entrenamiento, y nunca es menor que 1,3 veces la caja de lo detectado. Si el lado supera el
80 % del lado corto de la foto, se deja la predicción original.

| Id | Procedimiento |
|---|---|
| V0 | Foto completa, sin encuadre (referencia inferior) |
| V1 | Recorte alrededor de todo lo detectado |
| V2 | Recorte alrededor de la región con mayor suma de probabilidad; las demás se descartan |
| V3 | V2 repetido una segunda vez sobre el resultado |
| V4 | Recorte por cada una de las cinco regiones principales; se unen las que E1 confirma dentro de su recorte |
| V5 | Barrido: foto completa más ventanas de la mitad del lado corto con 50 % de solapamiento; se promedian las probabilidades y se aplica V2 |

## 4. Reglas de decisión

1. **Elección, en desarrollo:** la variante con mayor Dice medio entre las que no bajan más de 0,005 el
   Dice en validación de PAD. Ante una diferencia menor de 0,005 se elige la que menos inferencias necesita.
2. **Confirmación:** la elegida se adopta como candidata si el límite inferior del intervalo del 95 % de su
   diferencia contra V0 es mayor que cero (bootstrap por grupo, 10.000, semilla 20261215).
3. Se informa la fracción recuperada de la distancia entre V0 y el encuadre asistido.

Descriptivo: fotos que empeoran más de 0,10, fotos sin solapamiento, Dice por fototipo y por tamaño, y
número de inferencias por foto.

## 5. Límites

- FEDD marca una lesión por foto en la mayoría de los casos. Elegir una sola región puede descartar otra
  lesión real sin que esta métrica lo muestre.
- Si la primera pasada no ve la lesión, V1 a V4 no pueden recuperarla; V5 es la única que busca de nuevo.
- Si ninguna variante recupera lo suficiente, el paso siguiente es entrenar un localizador, con fotos
  alejadas simuladas a partir de PAD, nunca con DDI.

## 6. Resultados (2026-12-14)

Resumen: `resultados/segmentacion/v8/ddi_external_20261214/auto_framing.json`. Los datos por foto quedan en
UNABIA (`ddi/auto/`), porque incluyen metadatos de DDI.

| Variante | Dice, desarrollo (n = 169) | Diferencia contra V0 [IC95] | Diferencia en PAD validación (n = 295) | Inferencias por foto en DDI |
|---|---|---|---|---|
| V0 | 0,585 | — | — | 1,0 |
| V1 | 0,719 | +0,135 [+0,114; +0,155] | −0,001 | 1,8 |
| V2 | 0,721 | +0,136 [+0,117; +0,156] | −0,001 | 1,9 |
| **V3** | **0,735** | **+0,151 [+0,129; +0,172]** | −0,002 | 2,7 |
| V4 | 0,715 | +0,130 [+0,109; +0,151] | −0,004 | 3,0 |
| V5 | 0,729 | +0,145 [+0,111; +0,178] | −0,045 | 19,9 |

Por la regla se eligió V3. V5 queda excluida por el daño en PAD.

**Confirmación, una sola corrida sobre las 164 fotos reservadas:**

| | Foto completa | V3, automático | Encuadre asistido |
|---|---|---|---|
| **Dice** | 0,586 | **0,740** | 0,820 |
| Lesiones chicas (n = 54) | 0,335 | 0,591 | 0,772 |
| Medianas (n = 56) | 0,630 | 0,789 | 0,825 |
| Grandes (n = 54) | 0,791 | 0,837 | 0,864 |
| Fototipo I–II (n = 51) | 0,560 | 0,697 | 0,765 |
| Fototipo III–IV (n = 64) | 0,604 | 0,790 | 0,859 |
| Fototipo V–VI (n = 49) | 0,588 | 0,718 | 0,827 |

Diferencia V3 − foto completa: **+0,154 [+0,128; +0,180]**. Recupera el 66 % [56; 75] de la distancia hasta
el encuadre asistido. Empeora más de 0,10 en el 0,6 % de las fotos.

**Qué falta.** Siete de 164 lesiones quedan sin tocar en las tres semillas, contra cinco con la foto
completa: V3 afina lo que la primera pasada detecta, pero no recupera lo que no vio y a veces elige otra
región. La mayor distancia que queda está en las lesiones chicas.

**Qué se puede afirmar.** El encuadre automático mejora la segmentación de fotos alejadas sin reentrenar y
sin una caída relevante en PAD (−0,002 [−0,010; +0,005]). **No** se puede afirmar que el filtro de presencia
sea seguro sobre este encuadre (se confirmó solo con encuadre asistido), ni que el resultado valga para una
tercera institución. DDI ya no es un banco intacto para decisiones de encuadre.

## 7. Localizador entrenado con fotos alejadas simuladas (fijado el 2026-12-14, antes de entrenar)

**Objetivo.** Encontrar las lesiones que la primera pasada no ve y mejorar las chicas, sin usar DDI para
entrenar ni para elegir.

**Simulación** (`cluster/localizer/far_sim.py`). Una lesión de PAD entrenamiento se achica hasta ocupar entre
0,05 % y 5 % de la foto y se mezcla sobre piel sin lesión de PAD entrenamiento, con el tono ajustado. Cada
foto lleva de uno a cuatro **señuelos**: parches de piel sin lesión mezclados con el mismo procedimiento, para
que el borde de la mezcla no indique dónde está la lesión. Se agregan reglas, trazos de marcador y bandas de
fondo. El 20 % de las fotos no tiene lesión. Se revisó a ojo una hoja de 40.

**Entrenamiento** (`cluster/localizer/train_localizer.py`). El del brazo C del doc 67, con el mismo lote base,
semillas (42, 43 y 44), duración y elección de punto de control, más dos fotos alejadas por paso con peso 0,5.
El codificador sigue congelado.

**Uso.** El localizador reemplaza solo la primera pasada de V3; los dos recortes los segmenta el DPT del
artículo. Dos formas de armar la primera pasada:

- **L1:** la probabilidad del localizador.
- **L2:** el promedio entre el localizador y el DPT del artículo.

**Reglas.**

1. *Elección sin DDI:* mayor Dice medio en 300 fotos alejadas simuladas con pacientes de **validación**,
   entre las formas que no bajan más de 0,005 contra V3 en validación de PAD. Ante una diferencia
   menor de 0,005 se elige L1, que usa una inferencia menos. Si ninguna supera a V3 en las simuladas o
   las dos dañan PAD, se descarta y no se corre DDI.
2. *Prueba en DDI, una sola corrida:* se adopta si el límite inferior del intervalo del 95 % de la
   diferencia contra V3, en las 333 fotos, es mayor que cero **y** no aumentan las lesiones sin tocar en las
   tres semillas. Bootstrap por grupo, 10.000, semilla 20261215.

**Límites.** DDI ya se usó para elegir V3 y motivó este localizador, así que un resultado positivo será
evidencia de desarrollo avanzado, no una confirmación independiente. Las simulaciones no
reproducen manos, pliegues, ropa real ni la pérdida de nitidez de una foto tomada de lejos.

## 8. ¿Conviene un filtro por región? Error de la máscara y efecto en el tono (2026-12-14, exploratorio)

**El filtro por región tiene poco margen.** Se borraron con la máscara de referencia todas las regiones que no
tocan la lesión, que es lo mejor que podría hacer cualquier filtro de ese tipo (DPT del artículo, tres semillas):

| Banco | Dice actual | Dice con filtro perfecto | Falsos positivos en regiones ajenas |
|---|---|---|---|
| PAD validación (n = 295) | 0,774 | 0,783 | 8 a 14 % |
| DDI, encuadre asistido (n = 333) | 0,823 | 0,838 | 13 % |
| DDI, foto completa (n = 333) | 0,585 | 0,599 | 19 % |

El resto del exceso está pegado a la lesión. La variante V4 ya filtraba por región con E1 y quedó por debajo
de V3 en desarrollo (0,715 contra 0,735). En la foto completa, el 12 % de las predicciones tiene regiones
ajenas, y ahí sí pesan: 0,402 contra 0,520 con el filtro perfecto. V3 ya descarta las regiones secundarias.

**La máscara sí cambia el tono estimado.** PAD entrenamiento y validación, sin test; error absoluto del ITA
contra el que da la máscara de referencia, en fotos donde ambos están definidos:

| Máscara | n | Mediana | Percentil 90 | Fotos con error mayor de 10 grados | Lesión que queda fuera |
|---|---|---|---|---|---|
| Teacher 026 | 723 | 0,9 | 14,5 | 15,1 % | 21,3 % |
| Sin máscara | 730 | 1,1 | 5,6 | 5,1 % | — |
| Teacher 026, solo validación | 121 | 1,0 | 18,3 | 18,2 % | 19,3 % |
| **DPT del artículo, solo validación** | 122 | **0,3** | **3,2** | **3,3 %** | 15,3 % |

La mediana de la piel protege el caso típico, pero la cola del 026 es peor que no usar máscara. Además, la
lesión que queda fuera de la máscara se trata como piel y recibe la transformación de color.

**Alcance.** El 026 generó las máscaras del brazo tonal. Esto **no** demuestra que haya causado el resultado
negativo: PAD es 1.134 de las 34.754 imágenes de ese entrenamiento y no se midió el error sobre la parte de
dermatoscopia. La referencia de PAD también tiene máscaras dudosas. Para cualquier corrida tonal nueva con
foto clínica corresponde usar las máscaras del DPT.

Códigos: `cluster/localizer/fp_split.py` y `tone_mask.py`. Datos por foto en UNABIA, `audit/tone_mask.csv`,
sha256 `6e157252314566be9f10a1d68cbe22890bafc009bff14ab46f2a05be0c0d7d78`.

## 9. Resultado del localizador (2026-12-14)

Tres entrenamientos completos (semillas 42, 43 y 44; 15 épocas; unos 12 minutos cada uno). Puntos de control,
sha256: `c22af19c…3923`, `52b8448e…c0c7`, `31f660ac…d5d5`. Datos por foto en UNABIA, `dpt/loc/eval_*.csv`:
simuladas `f31faf29…69cd`, PAD `e6dc0a3e…2a42`, DDI `9b60b851…ff02d21`.

**Elección sin DDI (regla 1).** Dice tras V3 con cada primera pasada; L0 es el localizador solo, sin recortar:

| | Simuladas, validación (n = 300) | PAD validación (n = 295), contra V3 |
|---|---|---|
| V3 (DPT del artículo) | 0,465 | — |
| **L1** | **0,778** | +0,003 [−0,003; +0,009] |
| L2 | 0,753 | +0,004 [+0,001; +0,008] |
| L0, descriptivo | 0,810 | +0,000 |

Se eligió L1: supera a V3 en las simuladas por más de 0,005 sobre L2 y no daña PAD.

**DDI, una sola corrida (regla 2), 333 fotos completas:**

| | Foto completa | V3 | **L1** | L0 | Encuadre asistido |
|---|---|---|---|---|---|
| **Dice** | 0,585 | 0,737 | **0,763** | 0,654 | 0,823 |
| Lesiones chicas | 0,332 | 0,571 | 0,645 | 0,464 | — |
| Medianas | 0,619 | 0,785 | 0,788 | 0,681 | — |
| Grandes | 0,804 | 0,856 | 0,856 | 0,817 | — |
| Fototipo I–II | 0,563 | 0,709 | 0,721 | 0,598 | 0,784 |
| Fototipo III–IV | 0,588 | 0,765 | 0,796 | 0,672 | 0,845 |
| Fototipo V–VI | 0,603 | 0,732 | 0,765 | 0,689 | 0,834 |
| Malignas (n = 53) | 0,650 | 0,744 | 0,743 | 0,661 | — |
| Lesiones sin tocar en las tres semillas | 10 | 14 | **8** | 3 | — |

L1 − V3: **+0,026 [+0,010; +0,042]**, y las lesiones sin tocar bajan de 14 a 8. **Pasa: se adopta L1.** Con
L1, el encuadre automático recupera el 75 % de la distancia entre la foto completa y el encuadre asistido.
El V3 de esta corrida (0,737) reproduce el promedio ponderado de las dos mitades de la sección 6.

**Lecturas.**

- La mejora está en las lesiones chicas (+0,074); en las grandes no cambia.
- En las malignas no mejora (0,743 contra 0,744). Con 53 casos no se puede descartar ni confirmar un efecto.
- El localizador solo (L0) acierta dónde está la lesión, con apenas 3 sin tocar, pero delimita mal en
  fotos reales: 0,654. En las simuladas daba 0,810. La simulación enseña a encontrar; el contorno lo sigue
  haciendo bien el DPT del artículo sobre el recorte.
- La diferencia entre simuladas y reales (0,810 contra 0,654 para L0) muestra que la simulación todavía no
  reproduce bien una foto alejada real.

**Límite principal.** DDI ya se había usado para elegir V3 y motivó este localizador. Es evidencia de
desarrollo avanzado, no una confirmación independiente. Para el artículo hace falta otra fuente de fotos
clínicas alejadas con máscara.

**Flujo resultante, sin máscara de referencia:** localizador sobre la foto completa → recorte de la región
principal → DPT del artículo → segundo recorte → DPT del artículo. Son unas cuatro inferencias por foto. El
filtro de presencia E1 no se probó sobre este flujo.

## 10. Pendiente: segundo banco externo (anotado el 2026-12-14, a pedido de María Paula)

Sin un segundo banco no se puede citar en el artículo la mejora del encuadre automático ni la del
localizador: DDI ya se usó para desarrollarlos. Se posterga para trabajar primero el borde de la
segmentación.

**Requisitos del banco:**

- Fotos clínicas tomadas de lejos, no dermatoscopia, en las que la lesión ocupe poco de la imagen.
- Máscara de lesión por imagen, idealmente hecha por dermatología.
- Sin solapamiento con PAD, ISIC ni DDI; agrupación por paciente si existe.
- Licencia que permita evaluar y publicar cifras. Fototipo anotado, si es posible, para seguir la lectura
  por tono.

**Búsqueda inicial (2026-12-15).** Ninguna cumple todo todavía:

| Candidato | Qué tiene | Problema |
|---|---|---|
| Waterloo VIP (DermIS y DermQuest) | Fotos clínicas de cámara común con segmentación manual | Los dos enlaces de descarga de la página del grupo redirigen a HTML: no se pudieron bajar. Hay que buscar un espejo o escribir al grupo. Licencia de las imágenes sin aclarar |
| Dermofit | 1.300 fotos con máscara | Pago; condiciones de toma estandarizadas |
| MED-NODE (Groningen) | 170 fotos clínicas | No se confirmó que traiga máscaras |
| Psoriasis de seis atlas (arXiv 2510.06655) | 754 fotos con máscara revisada por dermatología y fototipo | Placas difusas, otra tarea; publicación de los datos sin confirmar |
| Fitzpatrick17k, SCIN, SLICE-3D | Muchas fotos clínicas | Sin máscaras |

Opción realista si no aparece un banco: anotar nosotros un conjunto chico de fotos alejadas de una fuente
con licencia, con el mismo paquete de reanotación de P2.

**Al encontrarlo:** correr una sola vez, con la regla fijada antes, el flujo completo (localizador L1 →
V3) contra la foto completa y contra V3 sin localizador, con el piso de la elipse y la lectura por
tamaño y por fototipo.

## 11. Costo por foto (2026-12-15)

Mediana en milisegundos sobre fotos de validación de PAD, en UNABIA (Xeon w7-2495X con 4 hilos; RTX PRO
4000). Incluye el redimensionado y excluye la lectura de disco. Código: `cluster/localizer/latency.py`.

| | GPU (n = 40) | CPU (n = 12) |
|---|---|---|
| Solo el DPT del artículo | 30 | 566 |
| V3 | 45 | 653 |
| Localizador L1 + V3 | 36 | 717 |

En PAD casi nunca hace falta recortar, así que estas cifras son un piso. En fotos alejadas el flujo
completo llega a unas cuatro inferencias por foto.

## 12. Filtro de presencia E1 sobre el flujo con localizador (fijado el 2026-12-15, antes de correrlo)

**Pregunta.** ¿Puede E1 vaciar la salida cuando no hay lesión, una vez que el flujo L1 → V3 ya eligió una
región? En DDI el filtro solo quedó confirmado con encuadre asistido (doc 67, sección 11).

**Regla del filtro, sin umbral.** Se toma el cuadrado alrededor de la máscara final, con el mismo tamaño
que usa V3, o la foto entera si ese cuadrado no se aplica. Si E1, con la misma semilla, no marca ningún
píxel ahí, la salida queda vacía.

**Datos, sin DDI.**

- *Simuladas sin lesión:* 300 fotos alejadas, construidas como en la sección 7 con piel y señuelos de
  pacientes de validación, sin lesión pegada. Llevan reglas, marcas y bandas de fondo.
- *Simuladas con lesión:* las 300 de la sección 9.
- *Validación de PAD:* 295 fotos clínicas reales.

**Criterios.** Semillas 42 a 44 de L1, del DPT del artículo y de E1, apareadas; bootstrap por paciente,
10.000 remuestreos, semilla 20261215.

1. *Beneficio:* baja la proporción de simuladas sin lesión con alguna salida, y el límite superior del
   intervalo queda por debajo de cero.
2. *Seguridad:* fotos con lesión que el flujo marcaba y el filtro vacía en al menos una semilla. Se
   evalúa por separado en simuladas con lesión y en PAD, y el límite superior exacto (Clopper-Pearson,
   unilateral 95 %) no puede pasar el 3 % en ninguna de las dos.
3. *Calidad:* el límite inferior de la diferencia de Dice no baja de −0,01, en las dos.

Si pasan los tres, el filtro queda como **candidato** para el segundo banco: las fotos simuladas no
alcanzan para adoptarlo. Si falla alguno, se descarta sobre este flujo.

**Resultado (2026-12-15).** Datos por foto en UNABIA, `dpt/loc/gate_pipeline.csv`, sha256 `b12324c9d5f57149172be6e7e2d2ec2842ba49fca5ac8946cc9c604a7a109a0d`.

| Conjunto | Sin filtro | Con filtro | Diferencia [IC95] |
|---|---|---|---|
| Simuladas sin lesión, con alguna salida | 37,7 % | 37,1 % | −0,6 [−1,0; −0,1] puntos |
| Simuladas con lesión, vaciadas | — | 1 de 300 (límite 1,6 %) | Dice −0,0001 |
| PAD validación, vaciadas | — | 0 de 295 (límite 1,0 %) | Dice 0,0000 |

**Pasa la regla, pero el efecto es despreciable: no se lleva al segundo banco.** El filtro casi no actúa,
porque el flujo ya recortó la región que más se parece a una lesión y E1 la confirma. El problema real es otro:
el flujo con localizador marca algo en el 38 % de las fotos simuladas sin lesión. Resolver la presencia en
fotos alejadas requiere un detector de presencia a nivel de foto, entrenado con fotos alejadas sin lesión, y
no un filtro sobre el recorte. Las fotos simuladas no reemplazan a las reales.

## 13. Detector de presencia sobre la foto entera (fijado el 2026-12-15, antes de entrenar)

**Problema.** El flujo L1 → V3 marca algo en el 38 % de las fotos alejadas simuladas sin lesión, y E1 sobre el
recorte no lo corrige (sección 12).

**Modelo P1.** Usa el mismo codificador DINOv2 congelado del segmentador. Un cabezal chico puntúa cada parche con
las capas 5 y 11, y la foto recibe el promedio de los ocho parches más altos, para que una lesión chica no
se diluya. Tres semillas, 15 épocas, se usa la última sin elegir. Código: `cluster/localizer/presence.py`.

**Datos, solo pacientes de entrenamiento de PAD, sin DDI.** 4.000 imágenes, mitad con lesión:

- *Con lesión:* fotos alejadas simuladas (sección 7), fotos de PAD completas y acercamientos con lesión.
- *Sin lesión:* fotos alejadas simuladas sin lesión pegada, con señuelos, y recortes reales de piel limpia.

Los acercamientos con lesión se incluyen para que el recorte o la falta de nitidez no delaten la respuesta.
El 20 % de los pacientes de entrenamiento se aparta para **calibrar el umbral**: el que conserva el 99 % de las
imágenes con lesión. El umbral queda fijo antes de mirar validación.

**Uso.** Si la puntuación de la foto entera queda bajo el umbral, la salida del flujo se vacía.

**Evaluación, pacientes de validación:** las 300 simuladas sin lesión, las 300 con lesión y las 295 fotos de
PAD de la sección 12. Además, 172 recortes reales de piel limpia, solo descriptivos.

**Regla.** Queda como candidato para el segundo banco si se cumplen las tres:

1. *Beneficio útil:* en las simuladas sin lesión, la proporción con alguna salida baja **al menos 10 puntos** y
   el límite superior del intervalo de la diferencia queda bajo cero.
2. *Seguridad:* fotos con lesión vaciadas en al menos una semilla, con límite superior exacto (unilateral
   95 %) de hasta 3 %, por separado en simuladas y en PAD.
3. *Calidad:* el límite inferior de la diferencia de Dice no baja de −0,01, en las dos.

Referencia descriptiva **P0**, sin entrenar nada nuevo: la probabilidad máxima del localizador L1, con el umbral
calibrado igual. Su calibración es optimista, porque L1 ya vio a esos pacientes.

**Límite.** Un resultado positivo solo habilita a probarlo en fotos reales alejadas. No se adopta con esto.

**Resultado (2026-12-15): P1 no cumple la regla y no queda como candidato.** Tres semillas. Datos en UNABIA,
`dpt/presence/presence.csv`, sha256 `2b6acb4ea90a068ddd845f19c7d44e42661988170072b974f6fa4c2e0f48fda1`.

| Validación | Sin detector | Con P1 | Diferencia [IC95] |
|---|---|---|---|
| **Simuladas sin lesión, con alguna salida (n = 300)** | 37,7 % | 28,8 % | **−8,9 [−11,6; −6,2] puntos** |
| Piel limpia real, con alguna salida (n = 172) | 19,6 % | 17,2 % | −2,3 [−4,0; −0,8] puntos |
| Simuladas con lesión, vaciadas (n = 300) | — | 0 (límite 1,0 %) | Dice sin cambio |
| PAD, vaciadas (n = 295) | — | 0 (límite 1,0 %) | Dice sin cambio |

Pasan seguridad y calidad. Falla el beneficio: se exigían 10 puntos y bajó 8,9. P0, el localizador con umbral, no
cambia nada (0,0 puntos).

**Por qué quedó corto.** El detector separa bien (AUC de 0,98 entre simuladas con y sin lesión y de 0,99 entre PAD
y piel limpia; P0 da de 0,91 a 0,93 y de 0,97 a 0,98). Lo que limita es el umbral: al conservar el 99 % en
calibración, quedó fijado por las pocas lesiones más difíciles, y en validación conservó el 100 %.

**Hipótesis para datos nuevos, no un resultado.** Con un umbral elegido mirando validación para conservar el
98 % de las simuladas con lesión, las falsas salidas bajarían de 37,7 % a 16,6 %, conservando el 99,9 % de PAD.
Esa cifra es optimista porque el umbral se eligió sobre los mismos datos. Para probarla hacen falta fotos que no
hayan participado.

**Decisión.** Se deja de ajustar con fotos simuladas. Cada vuelta más sobre las mismas 300 fotos vale menos, y
la sección 9 ya mostró que la simulación no reproduce una foto alejada real. El detector queda guardado para
evaluarlo en el segundo banco, con el umbral fijado antes de abrirlo.

## 14. Segundo banco: candidatos verificados (2026-12-15)

Reemplaza la tabla de la sección 10. Reúne lo que encontró ChatGPT y lo que se verificó hoy en cada fuente. No se
descargó ninguna imagen ni se corrió ninguna predicción.

| Banco | Qué trae | Máscaras | Acceso | Para qué sirve |
|---|---|---|---|---|
| **DermaVQA-DAS** (Microsoft y Universidad de Washington, arXiv 2512.24340) | 2.945 fotos de 998 consultas, tomadas por pacientes | 8.864, tres por foto, de anotadores médicos | Fotos en OSF `72rp3` (1,1 GB, CC BY 4.0). Las máscaras **no** aparecen en OSF: la página de la tarea remite a AI4MediaBench, competencia 62 | **Encuadre automático y localizador.** Es el que más se parece al uso real |
| **Waterloo** (DermIS y DermQuest) | 206 fotos clínicas: 69 y 137 | Sí, de referencia, según la ficha | Copia en Mendeley `bfmpbx432k`, 63 MB, CC BY 4.0, sha256 `a53525511cae…2513`. La licencia advierte sobre contenido de terceros | Segmentación clínica externa. Es probable que sean encuadres cercanos: falta medirlo |
| MoleMapper (OHSU, Synapse `syn51520810`) | 1.000 fotos de contexto, 27.499 recortes de lunares y 7.305 de piel | No, solo el centro y el lado del recorte | Cuenta certificada y solicitud de uso | Localización y presencia, sin Dice |
| MED-NODE (Groningen) | 170 fotos clínicas, 70 de melanoma | No | Público | Detector de presencia, solo el lado de la seguridad |
| MCSI v2, clase sana (Zenodo 8360076) | 100 recortes de piel | No | CC BY 4.0 | Detector de presencia, solo el lado de las salidas falsas |
| Dermofit (Edimburgo) | 1.300 fotos | Sí | 75 libras y aprobación institucional | Borde; encuadre focal |
| MCR-SL v2 (Noruega, Zenodo 17306338) | 779 fotos clínicas de 60 personas | Sin verificar | Sin verificar | Pares de foto clínica y dermatoscopia |

**Orden recomendado:** DermaVQA-DAS para el encuadre y Waterloo como segundo respaldo con máscara. En DermaVQA hay
erupciones extensas y fotos con varias zonas, que no son el problema de una lesión focal. El subconjunto focal se
fija con las máscaras, antes de predecir, y se informa también el total. Un banco abierto sin mirar sirve una sola
vez: la regla se escribe antes de la primera predicción.

**Piloto del detector P1 en fotos reales.** ChatGPT dejó fijado un protocolo con MED-NODE y MCSI, sin cambiar
umbrales. A las 16:20 no había salidas ni procesos de ese piloto en UNABIA. No se repite desde esta sesión.


## 15. Waterloo como banco externo: regla (fijada el 2026-12-15, antes de abrir el archivo)

No se vio ninguna foto, máscara ni predicción de este banco. La descarga desde UNABIA falló porque Mendeley
exige una verificación de navegador; la baja María Paula y se acepta solo si el sha256 es `a53525511cae…2513`.

**Controles antes de predecir.** Contar fotos y máscaras (se esperan 206), verificar que cada máscara tenga el
tamaño de su foto y lesión no vacía, y confirmar que sea la referencia y no la salida del método de la ficha
(Filali). Buscar duplicados entre sí y contra PAD, PH2, ISIC 2018 y DDI, por huella exacta y perceptual. Los
duplicados y las máscaras inválidas se excluyen y se informan. Si no se puede distinguir la referencia de la
salida del método, el banco no se usa.

**Modelos, sin cambios ni ajustes.** DPT del artículo (tres semillas) sobre la foto completa; V3; L1 → V3; y
nnU-Net N-FULL (tres repeticiones) con las fotos chicas agrandadas a 512 px, como en la sección 13e del doc 66.
Se agrega el piso de la elipse.

**Preguntas, en orden.** Dice por foto, promedio de las corridas y bootstrap por foto (10.000, semilla
20261215), porque no hay paciente:

1. *Principal:* DPT − nnU-Net sobre la foto completa. Se confirma la ventaja externa si el límite inferior es
   mayor que cero.
2. *Encuadre, solo si se cumple la 1 o como lectura descriptiva:* (L1 → V3) − DPT sobre la foto completa. No daña
   si el límite inferior es al menos −0,01; mejora si es mayor que cero.

Descriptivo: V3, NSD con tolerancia del 10 % del radio, melanoma y no melanoma, DermIS y DermQuest por separado,
área relativa de la lesión, y fotos con lesión que el detector P1 vaciaría con su umbral ya fijado.

**Qué no puede probar.** Si las lesiones ocupan mucho de la foto, no confirma el encuadre en fotos alejadas. Son
fotos de atlas, sin paciente ni fototipo, y la ficha no dice quién trazó las máscaras. Se corre una sola vez.

**Waterloo: no se usa (2026-12-15).** El archivo llegó íntegro y trae 206 pares, pero **las fotos tienen el
contorno de referencia dibujado encima en azul** y no incluye las originales. El modelo vería la respuesta. Borrar
la línea tampoco sirve, porque deja una marca justo en el borde que se quiere medir. No se corrió ninguna
predicción. Se retoma solo si aparecen las fotos originales.

## 16. Detector P1 en fotos reales: MED-NODE y MCSI (2026-12-15)

Protocolo y código de ChatGPT, fijados antes de predecir (`p1-externo-20261215`; sha256 del código
`1393d0a2…4c71`, del protocolo `19f32bea…1d8e`) y corridos sin cambios en UNABIA. Copia en
`cluster/localizer/presence_external.py`, con dos retoques de lint que no cambian el cálculo. Resumen en
`resultados/segmentacion/v8/presence_external_20261215/summary.json`. Sin coincidencias con PAD, PH2, ISIC 2018 ni DDI por huella exacta o
perceptual; se excluyó un duplicado interno de MCSI.

| Banco | Fotos | Con salida, sin P1 | Con salida, con P1 | Lectura |
|---|---|---|---|---|
| **MED-NODE, todas con lesión** | 170 | 100 % | 100 % | **0 borradas** (límite 1,7 %) |
| — melanoma | 70 | 100 % | 100 % | 0 borradas (límite 4,2 %) |
| — nevo | 100 | 100 % | 100 % | 0 borradas (límite 3,0 %) |
| **MCSI, recortes de piel sana** | 99 | 24,6 % | 21,5 % | −3,0 puntos [−5,4; −1,0] |

- **Es seguro en estas fotos:** no vació ninguna lesión. Son fotos cercanas, donde detectar es fácil.
- **El beneficio real es chico:** quita cerca de una de cada ocho salidas falsas. Es menos que en las simuladas.
- Una salida no vacía no prueba que marque la lesión correcta: ninguno de los dos bancos trae máscara.
- El umbral no se tocó. P1 sigue sin adoptarse.

## 17. MoleMapper: regla (fijada el 2026-12-15, antes de bajar fotos)

Solo se vieron la descripción de las tablas y los nombres de algunos archivos. Acceso concedido a la cuenta de
María Paula. Los términos prohíben redistribuir los datos y piden medidas de seguridad, así que **se procesan en
su portátil**, no en UNABIA, y en el repositorio solo entran cifras agregadas. Cita obligatoria: Petrie et al.,
doi 10.7303/syn51520810.

**Datos.** Las fotos de zona disponibles (cerca de 1.000) que tengan al menos un lunar registrado con coordenadas
válidas, y 1.000 recortes de piel cercana, elegidos al azar (semilla 20261215) antes de mirarlos. Agrupación por
participante. Primero se verifica en 20 fotos, sin predecir, que las coordenadas caigan sobre lunares; esas 20 no
entran en el análisis. Si las coordenadas no calzan, se informa solo la parte de presencia.

**Modelos congelados**, semillas 42 a 44: DPT del artículo, V3, L1 → V3 y P1 con su umbral original.

**Preguntas.**

1. *Seguridad de P1:* fotos de zona con lunar cuya salida P1 vacía en al menos una semilla. Pasa si el límite
   superior exacto (unilateral 95 %) no supera el 3 %, por foto y por participante.
2. *Beneficio de P1:* recortes de piel con alguna salida, antes y después. Pasa si baja al menos 10 puntos y el
   límite superior del intervalo es menor que cero, la misma exigencia de la sección 13.
3. *Localización:* fotos donde la salida toca el cuadro de al menos un lunar registrado. Se confirma L1 si
   (L1 → V3) − V3 tiene límite inferior mayor que cero. Como una máscara enorme acertaría siempre, se informa
   también el área marcada y el acierto por azar, calculado con la misma máscara espejada.

Bootstrap por participante, 10.000 remuestreos, semilla 20261215. Una sola corrida.

**Límites.** Los lunares los marcó cada usuario: puede haber otros sin registrar, y marcar uno de esos no es un
error demostrado. Los recortes de piel no están certificados como sanos. No hay contornos, así que no se calcula
Dice, ni diagnóstico para evaluar malignidad.

### 17b. Resultado en MoleMapper (2026-12-15)

Corrida única y completa en el portátil de María Paula: 835 fotos de zona de 495 participantes y 1.000 recortes de
piel de 499. Agregados en `resultados/segmentacion/v8/molemapper_20261215/report.txt`; las fotos y los datos por
foto no salen de la carpeta privada. Antes de empezar, el portátil reprodujo las salidas de UNABIA en seis fotos de
PAD por semilla (diferencia máxima de 0,001 en la puntuación de P1 y de 0,0002 en Dice). Las fotos se rotaron
según su marca EXIF; con eso, el 100 % de los lunares cae dentro de la imagen.

**1. Seguridad de P1: pasa.** Vació 0 de 835 fotos (límite superior 0,4 %) y 0 de 495 participantes (0,6 %).

**2. Beneficio de P1: no pasa.** En los recortes de piel, las salidas bajan de 23,0 % a 17,2 %: −5,8 puntos [−7,0;
−4,6], y se exigían 10.

**3. Localización: L1 se confirma contra V3.** Salida que toca el cuadro de al menos un lunar registrado:

| | Foto completa | V3 | **L1 → V3** |
|---|---|---|---|
| **Toca un lunar registrado** | 36,5 % | 34,7 % | **41,8 %** |
| Por azar, con la máscara espejada | 33,2 % | 30,7 % | 32,6 % |
| Cubre el centro de un lunar | 30,5 % | 30,8 % | 37,2 % |
| Fotos con alguna salida | 81,8 % | 81,3 % | 96,1 % |
| Área marcada | 1,7 % | 1,6 % | 1,6 % |

- **L1 − V3: +7,0 puntos [+5,0; +9,1].** También supera a la foto completa: +5,2 [+2,0; +8,5].
- Es la primera confirmación del localizador en un banco que no intervino en su desarrollo.
- V3 sin localizador no mejora a la foto completa en localización: −1,8 [−4,2; +0,6].
- La mejora está en los lunares chicos y medianos (21 % contra 13 % y 43 % contra 32 %), no en los grandes.

**El nivel absoluto es bajo.** En casi seis de cada diez fotos no toca ningún lunar registrado, y supera al azar por
solo 9,1 puntos [5,4; 13,0]. No se puede presentar como un localizador resuelto.

**Por qué falla (exploratorio).** En las 20 fotos apartadas, revisadas a ojo con la semilla 42, lo que marca de más son
sobre todo **monedas**, que el usuario pone como escala, y también un ombligo y un pezón. Cuando acierta, el
contorno sigue bien al lunar. La simulación de la sección 7 incluía reglas, lapicera y fondos, pero no monedas ni
anatomía. El flujo además elige una sola región, así que si gana la moneda, el lunar se pierde.

**Límites.** Marcar un lunar que el usuario no registró cuenta como fallo, y hay fotos con varios. No hay
contornos ni diagnósticos. P1 no distingue una moneda de un lunar: solo decide si hay algo.

**Siguiente paso propuesto.** Agregar a la simulación monedas y otros objetos redondos, sin lesión, y volver a
entrenar L1. Para probarlo sin engañarse, MoleMapper se divide por participante: una parte para desarrollo y otra
que se usa una sola vez. Como ya se vieron los promedios de todo el banco, esa confirmación será más débil que la
de hoy.

## 18. Localizador LO, con objetos reales en la simulación (fijado el 2026-12-15, antes de entrenar)

**Motivo.** L1 marca monedas en fotos reales (sección 17b). María Paula propuso no limitarse a monedas: si el modelo
aprende solo ese objeto, fallará con el siguiente. Se le enseña que *un objeto llamativo no es una lesión*.

**Simulación** (`cluster/localizer/obj_sim.py`). Cambia un solo paso respecto de L1: los objetos. Lesión, señuelos y
mezcla quedan igual. El 85 % de las fotos alejadas lleva de uno a tres objetos del 3 % al 35 % del lado, con sombra:

- Recortes reales de COCO val2017, 80 tipos, personas incluidas (7.648 para entrenar y 2.384 para validar, separados
  por foto de origen).
- Monedas metálicas con relieve tomado de fotos reales, y piezas redondas de cualquier material.
- En el 40 %, una parte del cuadro es una escena real en lugar de piel.
- El 15 % restante conserva la simulación anterior.

Ningún objeto tapa la lesión ni lleva etiqueta. Se revisó a ojo una hoja de 40. **No se usa ninguna foto de
MoleMapper ni de DDI.** El entrenamiento es el de L1: mismo lote base, semillas 42 a 44, 15 épocas.

**Reglas, en orden.** LO reemplaza a L1 como primera pasada de V3. Bootstrap por paciente o participante, 10.000
remuestreos, semilla 20261215.

1. *Sin MoleMapper, pacientes y objetos de validación:* en 300 simuladas con objetos, LO − L1 en Dice con límite
   inferior mayor que cero; en las 300 simuladas de la sección 9, la media no baja más de 0,02; en PAD
   validación, la media no baja más de 0,005.
2. *MoleMapper, desarrollo:* la mitad de los participantes, elegida al azar (semilla 20261219). Si LO no toca lunares
   en más fotos que L1, se detiene y no se abre la otra mitad.
3. *MoleMapper, confirmación:* la otra mitad, una sola vez. Se adopta LO si la diferencia de fotos donde toca un lunar
   registrado tiene límite inferior mayor que cero.

**Límites.** La idea salió de mirar 20 fotos apartadas de MoleMapper y ya se conocen los promedios de L1 en todo el
banco, así que la confirmación será más débil que la de la sección 17b. Ombligos, pezones y pliegues siguen casi
sin representación: solo aparecen si están en los recortes de personas.

### 18b. LO no pasa la regla 1; se fija LO2 (2026-12-15)

Tres entrenamientos completos. LO − L1 en Dice tras V3, con pacientes de validación:

| | L1 | LO | Diferencia [IC95] | Exigido | ¿Pasa? |
|---|---|---|---|---|---|
| Simuladas con objetos (n = 300) | 0,533 | 0,731 | +0,197 [+0,162; +0,233] | límite > 0 | Sí |
| **Simuladas de la sección 9 (n = 300)** | 0,778 | 0,752 | **−0,027 [−0,043; −0,012]** | media ≥ −0,02 | **No** |
| PAD (n = 295) | 0,775 | 0,777 | +0,002 [−0,002; +0,007] | media ≥ −0,005 | Sí |

**LO no se adopta.** Aprende a descartar objetos, pero pierde lesiones que L1 encontraba: en las simuladas anteriores
toca la lesión en el 93,1 % contra el 95,7 %.

**LO2, fijado antes de entrenar.** LO reemplazó las fotos anteriores por las nuevas. LO2 usa las dos: cada paso lleva
las mismas dos fotos alejadas de L1 **más** dos con objetos, con el mismo peso total. No cambia nada más. Se
evalúa con las mismas tres reglas y umbrales de la sección 18. Si LO2 no pasa la regla 1, se cierra esta línea.

**Desvío declarado.** Las reglas iban en orden y LO se detuvo en la primera. Aun así se corre LO en la mitad de
**desarrollo** de MoleMapper, solo como diagnóstico, para saber si la idea se traslada a fotos reales. No habilita a LO
ni cambia LO2, que queda fijado aquí antes de ver ese número. La mitad de confirmación sigue cerrada.

### 18c. LO2 pasa las tres reglas: se adopta (2026-12-16)

Puntos de control, sha256: `f80e3d6c…76a5`, `145519c1…9d8b`, `e984c5ba…aa14`. Agregados en
`resultados/segmentacion/v8/molemapper_20261215/` (`lo2_rule1.txt`, `lo2_dev.txt`, `lo2_confirm.txt`).

**Regla 1, simuladas y PAD: pasa.** LO2 − L1 en Dice: +0,204 [+0,166; +0,242] con objetos; −0,007 [−0,022; +0,006] en
las simuladas anteriores; +0,001 [−0,003; +0,005] en PAD.

**Reglas 2 y 3, MoleMapper.** Fotos donde la salida toca al menos un lunar registrado:

| | Desarrollo (430 fotos, 247 personas) | **Confirmación (405 fotos, 248 personas)** |
|---|---|---|
| Foto completa | 36,4 % | 36,7 % |
| V3 | 33,7 % | 35,8 % |
| L1 → V3 | 43,7 % | 39,7 % |
| **LO2 → V3** | **68,7 %** | **64,8 %** |
| Azar, con la máscara de LO2 espejada | 29,1 % | 28,9 % |
| **LO2 − L1** | +25,0 [+20,0; +29,7] | **+25,1 [+19,9; +30,7] puntos** |
| Cubre el centro de un lunar, LO2 − L1 | +28,0 [+23,3; +32,6] | +26,1 [+21,3; +31,2] |

**Confirmado.** En la mitad de confirmación, el área marcada baja de 1,7 % a 0,5 % y la parte de lo marcado que cae en
lunares registrados sube de 25 % a 61 %: no acierta por marcar más. Mejora en lunares chicos (16 % a 41 %),
medianos (39 % a 69 %) y grandes (64 % a 85 %).

LO, la versión que no pasó la regla 1, dio 68,8 % en desarrollo, casi igual que LO2. La regla 1 no anticipó el
resultado en fotos reales; sí evitó adoptar una versión que perdía lesiones simuladas.

**Lo que falta.**

- En el 18,6 % de las fotos la salida queda vacía (L1: 3,8 %) y en el 16,6 % marca algo que no toca ningún lunar
  registrado. LO2 es más selectivo y por eso también calla más.
- MoleMapper no tiene contornos ni diagnóstico: esto mide **localización**, no calidad del borde ni sensibilidad
  para melanoma.
- La confirmación es más débil que una prueba en un banco nunca visto: los promedios de L1 en todo MoleMapper ya
  se conocían cuando se diseñó LO2.
- P1 se calibró con L1. No se probó sobre LO2, que ya reduce por sí solo las marcas falsas.

**Incidente.** La primera corrida de confirmación se cortó a las 23:50 por un reinicio del portátil, en la segunda
semilla y sin guardar resultados. Se repitió completa, con el mismo código y los mismos pesos, tras comprobar de
nuevo que reproduce a UNABIA.

**Flujo vigente:** LO2 sobre la foto completa → recorte de la región principal → DPT del artículo → segundo recorte →
DPT del artículo.
