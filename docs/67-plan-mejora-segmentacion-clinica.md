# 67 — Plan de mejora de la segmentación en foto clínica

**Estado:** aprobadas y corridas las pruebas sin entrenamiento (P0, P1 y P3) el 2026-12-14; ver sección 5.
No se entrenó nada de este plan.

**Alcance.** Mejorar el segmentador propio (DPT unificado). nnU-Net queda como está: es el baseline
del documento 66 y modificarlo invalidaría la comparación. Todo el diagnóstico se hizo con la
validación de PAD-UFES-20 (295 fotos), no con el test.

## 1. Diagnóstico

Fuente: N-1/8 (media de tres repeticiones) y N-FULL (repetición 1, `checkpoint_best`). Scripts
`audit/val_diag.py`, `audit/fp_diag.py` y `audit/ack_look.py` en la base del clúster.

| Dice de validación | N-1/8 (189 fotos clínicas) | N-FULL (1.485 fotos clínicas) |
|---|---:|---:|
| Total | 0,713 | 0,747 |
| Queratosis actínica (ACK, n = 73) | 0,610 | 0,651 |
| Lesiones pequeñas (tercil inferior) | 0,637 | 0,703 |

1. **Objetos fuera de la lesión.** El 15,9 % de las fotos tiene al menos una región predicha que no
   toca la lesión, pero esas regiones son el 10,3 % de los píxeles falsos positivos. Eliminarlas
   todas con un oráculo sube el Dice de 0,7471 a 0,7517. El resto del exceso está pegado a la lesión:
   es un problema de borde.
2. **Quedarse con la región más grande no ayuda:** −0,0032, IC95 [−0,0081; +0,0011]; en ACK baja de
   0,651 a 0,634, porque el 23 % de sus máscaras tiene varias regiones.
3. **Tamaño (N-1/8).** Las pequeñas se sobresegmentan (área predicha/real mediana 1,41) y las grandes
   se subsegmentan (0,87).
4. **ACK no es una clase escasa:** 460 de las 1.485 fotos de entrenamiento, la segunda más numerosa.
   Pasar de 56 a 460 la mejoró 0,04 y sigue siendo la peor.
5. **Referencia dudosa en ACK.** En las 15 peores de validación hay casos en que la máscara marca
   puntos diminutos o incluye el halo rojizo, y otros en que el modelo se equivoca de verdad (oreja,
   marcas de bolígrafo alrededor de la lesión). Es una lectura visual no clínica; no cuantifica cuánto
   error corresponde a la referencia.

**No medido:** qué predice el modelo cuando la foto no contiene ninguna lesión. Todas las fotos de
entrenamiento, validación y test tienen una.

Contexto: AKtransU-Net (doi 10.3390/diagnostics15141752) informa un Dice mediano de 65,13 % en ACK
sobre fotografía clínica completa, con 569 fotos de 115 pacientes anotadas por expertos. Es otro banco
y una mediana, así que no es comparable directamente; sí indica que la clase es difícil.

## 2. Intervenciones, en orden

| # | Intervención | Qué ataca | Costo |
|---|---|---|---|
| P0 | Reproducir el diagnóstico de la sección 1 con el DPT | Confirmar que falla donde falla nnU-Net | Inferencia |
| P1 | Banco negativo: recortes de piel sin lesión, marcas, pelo, orejas, tomados de fotos de validación | Objetos que no son lesión | Inferencia |
| P2 | Reanotación a ciegas por dermatología de unas 50 fotos, la mitad ACK, dos lecturas por foto | Techo de la referencia | Humano |
| P3 | Inferencia en dos pasos: localizar, recortar con margen y volver a segmentar | Lesiones pequeñas | Inferencia |
| E1 | Entrenar con recortes negativos y artefactos (solo de pacientes de entrenamiento) | Objetos que no son lesión | 3 semillas |
| E2 | Aumento de escala y muestreo equilibrado por tamaño de lesión | Lesiones pequeñas | 3 semillas |
| E3 | E1 + E2, solo si cada uno pasa por separado | Conjunto | 3 semillas |

Los recortes negativos se toman fuera de la máscara con margen y se revisan a ojo: con máscaras no
expertas, un recorte «negativo» puede contener otra lesión, sobre todo en ACK.

**Más fotos de ACK** queda después de P2. Hay 100 fotos de ACK en PAD sin máscara válida; anotarlas
con el mismo criterio dudoso agregaría ruido. Antes de anotar se separan las de pacientes de
validación y test. La búsqueda del 2026-12-14 no encontró un banco público de ACK con máscaras.

## 3. Reglas de decisión

- Control: DPT unificado 50/50 actual, mismas particiones y semillas 42, 43 y 44.
- Cada intervención se compara sola contra el control, con bootstrap pareado por paciente.
- Se adopta en validación si mejora su objetivo con IC95 que excluye cero (E1: fracción de recortes
  negativos con alguna predicción; E2 y P3: Dice del tercil pequeño) **y** el Dice clínico total y el
  de dermatoscopia no bajan más de 0,01.
- El test clínico se usa una sola vez, con la configuración ya elegida. Sus resultados por estrato
  para nnU-Net ya se conocían al escribir este plan, y eso se declara.
- DDI es la confirmación externa, con las dos condiciones de la sección 4f del documento 66.
- Los resultados negativos se informan.

## 4. Especificación de P0, P1 y P3 (fijada el 2026-12-14, antes de correrlas)

Modelo: los tres ONNX FP32 de `unified_50_50_protocol_a` (semillas 42, 43 y 44), con su preprocesado
`unified_seg_preprocess.py`. Datos: las 295 fotos de validación de PAD y las 39 dermatoscopias de PH2.
Compuerta previa: el Dice clínico de validación debe coincidir con el registrado en cada `summary.json`
(0,7761; 0,7738; 0,7713) con tolerancia de 0,005. Si no coincide, se investiga antes de seguir.

- **P0.** Mismas cifras que la sección 1, promediadas sobre las tres semillas.
- **P1.** Un recorte cuadrado por foto, el mayor que quede fuera de la máscara dilatada un 3 % del lado
  corto, con lado mínimo del 25 %. Medida principal: fracción de recortes con alguna región predicha de
  al menos 0,5 % del recorte. Se miran a ojo los recortes activados para separar objetos, otras
  lesiones sin anotar y piel sana.
- **P3.** Configuración principal: recorte cuadrado de lado 2,5 veces el lado mayor de la caja que
  encierra la predicción, centrado en ella; se omite si supera el 80 % del lado corto. Dentro del
  recorte manda la segunda pasada; fuera queda la primera. Sensibilidad: factores 2,0 y 3,5. Cota
  superior: el mismo recorte ubicado con la máscara real. Medida principal: diferencia de Dice en el
  tercil pequeño, bootstrap pareado por paciente.

## 5. Resultados de P0, P1 y P3 (2026-12-14, solo validación)

**Compuerta: pasa.** Dice clínico reproducido 0,7766 / 0,7744 / 0,7718 contra 0,7761 / 0,7738 / 0,7713
registrados. Inferencia en GPU con onnxruntime 1.22 (CUDA 12); difiere de la CPU en menos de 0,0002.
Todas las cifras son medias de las tres semillas; IC95 por bootstrap agrupado por paciente.

**P0. El DPT falla donde falla nnU-Net.** Dice total 0,774; ACK 0,676 (la peor clase); tercil pequeño
0,719, con área predicha/real mediana de 1,24; tercil grande 0,778 y razón de 0,85. El 17,9 % de las
fotos tiene regiones que no tocan la lesión, y suman el 10,2 % de los falsos positivos. Quedarse con la
región mayor no ayuda (−0,0016 [−0,0067; +0,0034]). Descartar las menores al 10 % de la mayor suma
+0,0010 [+0,0004; +0,0017]: consistente, pero irrelevante en tamaño.

**P1. El modelo marca algo en el 60,8 % [54,5; 66,9] de los recortes sin lesión anotada** (n = 292). Con
un umbral de 5 % del recorte baja a 28,7 % [23,6; 34,0]. En 30 recortes activados, revisados a ojo, hay
de todo: piel sin nada evidente, vello, pliegues, sombras y marcas de bolígrafo, pero también lesiones
o continuaciones de lesión que la referencia no marca. Por eso el 60,8 % es una cota superior del error.
Además, un recorte ampliado no equivale a una foto real de piel sana.

**P3. Rechazada.** Con factor 2,5 se aplicó al 46 % de las pequeñas y el cambio fue +0,0008 [−0,0107;
+0,0109]. Los factores 2,0 y 3,5 tampoco mejoran. Con el recorte ubicado por la máscara real la ganancia
sería +0,0381 [+0,0176; +0,0606], pero esa cota usa información que no existe al desplegar.

**Consecuencias.** E1 pasa a ser la prioridad: es el defecto más grande encontrado y no se ve en el
Dice, porque todos los bancos traen una lesión por foto. Los recortes de entrenamiento necesitan
revisión manual antes de usarse como negativos. E2 queda segunda. P2 sigue pendiente.

## 6. Diseño de E1 (fijado el 2026-12-14, antes de revisar recortes y de entrenar)

**Brazos**, tres semillas cada uno (42, 43 y 44), todos entrenados de nuevo en el clúster porque el
entorno no es el de Colab:

| Brazo | Lote | Para qué |
|---|---|---|
| C | 3 clínicas + 3 dermatoscopias, como el original | Control |
| Z | C + 2 acercamientos con lesión | Separar el efecto de ampliar la foto |
| E1 | C + 1 acercamiento sin lesión + 1 con lesión | Intervención |

El acercamiento con lesión evita un atajo: sin él, el modelo podría aprender que «foto ampliada»
significa «no hay lesión». Las seis imágenes del lote original, la receta (15 épocas de 200 pasos, tasa
2e-4, recorte de 392, EMA) y la regla de elección del checkpoint no cambian entre brazos. Las dos
imágenes extra suman `0,5 ×` su pérdida: entropía cruzada en las negativas, y entropía cruzada con Dice,
a partes iguales, en las que tienen lesión. El peso 0,5 se fija de antemano y no se ajusta.

**Negativos de entrenamiento.** 480 candidatos, uno por paciente, solo de pacientes de entrenamiento:
el mayor cuadrado fuera de la máscara dilatada un 6 %, con lado de al menos 160 px y 25 % del lado
corto. Revisión visual sin ver predicciones. Se descarta el recorte que muestre una lesión delimitada,
la continuación de una lesión o una duda razonable. Vello, pliegues, sombras, marcas de bolígrafo,
pecas pequeñas dispersas y enrojecimiento difuso se conservan. La revisión la hace el asistente, no un
profesional clínico; es un filtro, no una referencia.

**Medidas en validación.** Los 292 recortes de la sección 4 se revisan con el mismo criterio.

- *Primaria:* E1 − C en la fracción de recortes limpios con predicción de al menos 0,5 % del área.
  Pasa si el IC95 (bootstrap por paciente, media de tres semillas) queda entero por debajo de cero.
- *Guardas:* Dice clínico, Dice de dermatoscopia y Dice en ACK no bajan más de 0,01 en promedio;
  fracción de fotos con lesión y predicción vacía no sube más de 1 punto.
- *Atribución:* E1 − Z en la misma medida. Si no mejora a Z, el efecto es del acercamiento.
- *Secundarias:* umbrales de 2 % y 5 %, los 292 recortes sin filtrar, tercil pequeño.

No se evalúa el test clínico ni ISIC 2018 en esta etapa. La confirmación queda para DDI y, si se
consigue, un banco real de piel sin lesión.

**Preparación (2026-12-14, antes de entrenar).** Tras la revisión quedan 336 de los 480 recortes de
entrenamiento y 172 de los 292 de validación. La lista de descartes está en
`cluster/dpt_negatives/review_exclusions.json`. *Salvedad:* la revisión no fue ciega del todo, porque 30
recortes de validación ya se habían visto con la predicción de la semilla 42 en la sección 5; por eso se
informa también la medida sobre los 292. Código: `train_arms.py`, `analyze_arms.py` (contrastes fijados
antes de ver resultados) y `tests/test_dpt_negatives.py`. Modelo de TiSage en el commit
`e60de980f5cd737d4539dc3a953818a35b0465f2`; la corrida original no registró el suyo. El lado de los
acercamientos con lesión se sortea de la misma distribución que el de los negativos. La prueba corta de
los tres brazos, de 12 pasos, terminó bien y no se usa como resultado.

## 7. Acuerdo entre modelos y máscara (2026-12-14, exploratorio, solo validación)

Pregunta: cuando el Dice es bajo, ¿falla el modelo o la máscara? Se comparan el DPT (tres semillas),
nnU-Net N-FULL (repetición 1, `checkpoint_best`) y la referencia en las 295 fotos. Script:
`cluster/dpt_negatives/agreement_val.py`.

| | nnU-Net y máscara | DPT y máscara | nnU-Net y DPT |
|---|---:|---:|---:|
| Total | 0,747 | 0,774 | 0,816 |
| ACK | 0,651 | 0,676 | 0,707 |
| Tercil pequeño | 0,703 | 0,719 | 0,788 |

- Los dos modelos coinciden entre sí más que el DPT con la máscara: +0,042 [+0,022; +0,064].
- En 31 fotos ambos quedan por debajo de 0,6. En 21 de ellas (7,1 % de las 295) los modelos coinciden
  entre sí con Dice de al menos 0,75; en 6 discrepan. En las 15 peores de esas 21, a simple vista, la
  máscara suele marcar solo el centro de la lesión, abarcar una zona mucho mayor o señalar otra cosa.
- El acuerdo entre las tres semillas ordena la calidad sin usar la máscara (Spearman 0,62): el 50 % de
  las fotos con más acuerdo tiene un Dice de 0,848, frente a 0,774 en todas.
- Combinar nnU-Net con el DPT no mejora (−0,005 [−0,016; +0,006]).

**Límites.** Coincidir no prueba tener razón: ambos modelos aprendieron de las mismas máscaras y pueden
compartir sesgos. La lectura visual no es clínica. No se excluye ninguna foto ni se corrige ninguna
cifra. La ventaja del DPT sobre nnU-Net en validación usa una sola repetición y no reemplaza los
contrastes del documento 66.

**Consecuencia para P2.** La muestra para dermatología debe ser aleatoria y estratificada (mitad ACK),
porque elegir solo las sospechosas inflaría el error atribuido a la referencia. Las 21 se agregan
aparte, identificadas como grupo dirigido, y se mezclan sin avisar a quien anota.

## 8. P2: reanotación a ciegas (diseño fijado el 2026-12-14, antes de tener anotaciones)

**Muestra**, toda de la validación de PAD (semilla 20261215):

- *Grupo aleatorio:* 25 fotos de ACK y 25 de otros diagnósticos, al azar, una por paciente. Es el único
  grupo que sostiene conclusiones generales; las medias se ponderan por el peso real de ACK (73/295).
- *Grupo dirigido:* las 21 fotos de la sección 7. Las que también salgan al azar cuentan en los dos. Se
  informa aparte porque está elegido por sospecha.
- *Repeticiones:* 4 de ACK y 4 de otras del grupo aleatorio vuelven al final, sin aviso, para medir
  cuánto varía una misma persona.

**Cegamiento.** Quien anota no ve diagnóstico, zona, máscara, predicciones, grupo ni identificador, y
no sabe que hay repeticiones hasta terminar. Una foto de práctica queda fuera del análisis.

**Qué se marca.** Contorno a mano alzada de la lesión principal, de otras lesiones si las hay y,
aparte, del halo inflamatorio si se considera reacción y no lesión. También puede responder «no puedo
delimitarla» o «no veo lesión», y en cada foto indica si el borde es claro o dudoso.

**Análisis** (`tools/reanotacion/analizar.py`). Contorno clínico = lesión principal más otras, sin halo.

- *Primario:* en el grupo aleatorio, Dice del DPT contra el contorno clínico menos Dice del DPT contra
  la máscara actual, IC95 por paciente. Mayor que cero indica que la referencia actual subestima al
  modelo; menor, que lo favorece.
- *Techo:* Dice entre el contorno clínico y la máscara actual, y Dice entre repeticiones.
- *Secundarios:* lo mismo con nnU-Net, solo con la lesión principal, en ACK y en el grupo dirigido. Con
  dos personas, Dice entre ellas.
- Las fotos sin contorno se cuentan y se informan; no entran al Dice.

No se corrige ninguna cifra publicada con estos contornos: se informa el resultado al lado.

**Paquete construido (2026-12-14).** Identificador `7d3d6718fe88`: 1 foto de práctica, 67 fotos distintas
(50 aleatorias, 21 dirigidas, 4 en ambos grupos) y 8 repeticiones. El HTML y la clave no se versionan
(`reanotacion-pad/`); se reconstruyen con `tools/reanotacion/construir.py`. Prueba con un anotador
simulado que calcó las máscaras actuales: Dice de 0,996 contra la máscara y de 1,0 entre repeticiones.
Las fotos se muestran con un lado mayor de 1.280 px.

## 9. Resultados de E1 (2026-12-14, solo validación)

Nueve entrenamientos terminados (3 brazos × 3 semillas). El servidor se reinició a mitad de la corrida:
C/42 y C/43 ya habían terminado y se conservaron; Z/42 y Z/43 se repitieron desde cero con el mismo
código. Resumen: `resultados/segmentacion/v8/dpt_negatives_e1_20261214/summary.json`, sha256
`06162afe691bf09b07b8435aaa3a7a10fc4ef1cff197e7782730647c76522ed5`.

| Medida | C | Z | E1 | E1 − C [IC95] |
|---|---|---|---|---|
| **Recortes limpios con predicción ≥ 0,5 % (primaria)** | 43,4 % | 62,4 % | 17,6 % | −25,8 [−32,7; −19,2] puntos |
| Los 292 recortes, sin filtrar | 59,9 % | 75,8 % | 41,2 % | −18,7 [−23,4; −14,2] puntos |
| Dice clínico | 0,775 | 0,772 | 0,771 | −0,004 [−0,009; +0,002] |
| **Dice en ACK** | 0,677 | 0,666 | 0,663 | **−0,014** [−0,033; +0,004] |
| Dice, tercil pequeño | 0,716 | 0,706 | 0,713 | −0,004 [−0,016; +0,009] |
| Dice en dermatoscopia | 0,950 | 0,947 | 0,948 | −0,002 [−0,004; +0,001] |
| Fotos con lesión y predicción vacía | 0 | 0 | 0 | 0 |

**Decisión: E1 no reemplaza al modelo.** La primaria pasa y supera a Z (−44,8 puntos), pero falla la
guarda de ACK: bajó 0,014 y el máximo fijado era 0,01. La sección 3, más antigua, no incluía esa guarda;
rige la sección 6, que es la específica de E1 y la que estaba programada en `analyze_arms.py` antes de
entrenar. E3, que exigía que E1 pasara, queda descartada como estaba escrita.

**Lecturas:**

- La mejora viene de los recortes sin lesión, no de ampliar la foto: Z, que solo amplía, empeora.
- La caída en ACK aparece en las tres semillas (−0,014, −0,003 y −0,025), pero el intervalo incluye el
  cero y la mediana por foto es −0,001. Se concentra en pocas fotos. En las cinco que más empeoran,
  el DPT original ya coincidía poco con la máscara (Dice de 0,33 a 0,54); no se puede separar un daño real de una
  referencia dudosa hasta tener P2.
- En fotos completas con lesión la precisión no mejora (−0,004 [−0,010; +0,002]). E1 reduce las marcas
  en piel sin lesión vista de cerca; no demuestra que limpie las marcas sueltas alrededor de una lesión.
- Los recortes de validación salen del mismo procedimiento que los de entrenamiento. Falta comprobarlo
  en imágenes de otro origen.

### 9a. E1 como filtro de presencia (exploratorio, ideado después de ver los resultados)

Se conserva la máscara del modelo original y E1 solo decide si hay lesión: si E1 no marca nada, la salida
queda vacía. Sin umbral que ajustar:

| | Modelo original | Con filtro | Diferencia [IC95] |
|---|---|---|---|
| Recortes limpios con predicción | 43,4 % | 20,0 % | −23,4 [−29,3; −18,0] puntos |
| Fotos con lesión silenciadas por error | 0 de 885 | 0 de 885 | — |
| Dice clínico | 0,775 | 0,775 | 0 por construcción, al no silenciar ninguna |

Las 885 son 295 fotos × 3 semillas, no fotos independientes. Con 0 casos en 295 fotos, el error real
todavía puede llegar a cerca del 1 %. Con un umbral de 0,5 % del área el filtro ya silencia 6 de 885, así
que no conviene endurecerlo. Como el codificador DINOv2 está congelado y es común, el costo adicional es
un segundo decodificador, no un segundo modelo completo; la latencia no se midió.

**No es un resultado confirmado.** Para adoptarlo hace falta fijar la regla de antemano y probarla en
imágenes externas. Códigos: `cluster/dpt_negatives/e1_look.py` y `e1_gate.py`.

## 10. Prueba externa del filtro en DDI (fijada el 2026-12-14, antes de cualquier predicción sobre DDI)

Responde dos preguntas: si el filtro de la sección 9a funciona en fotos de otra institución, y cómo se
comparan el DPT unificado y nnU-Net fuera de PAD (doc 66, sección 4f). Hasta esta fecha solo se miraron
las fotos y las máscaras, no las predicciones.

**Regla del filtro, sin umbral que ajustar.** La salida es la máscara del modelo original. Si E1, con la
misma semilla, no marca ningún píxel (probabilidad ≥ 0,5), la salida queda vacía.

**Cuatro conjuntos, todos de las 333 fotos con máscara de FEDD:**

| Conjunto | Cómo se arma | Para qué |
|---|---|---|
| Foto completa | Sin cambios | Uso sin asistencia |
| Encuadre asistido | Doc 66, 4f. La mediana de área de PAD entrenamiento es 0,0896 | Uso con la lesión encuadrada |
| **Piel sin lesión, misma escala** | Cuadrado del mismo lado que el encuadre asistido de esa foto, en un lugar al azar (semilla 20261214), con al menos 90 % de la clase piel y a más del 6 % del lado corto de la lesión | **Primaria** |
| Zona sin lesión amplia | El mayor cuadrado sin lesión, con el procedimiento de la sección 6; puede incluir regla, marcador o fondo | Secundaria |

Los recortes sin lesión se revisan a ojo **antes** de predecir y se descartan los que muestran otra
lesión o no dejan verlo. La lista queda versionada. La foto donde no cabe el recorte no entra.

**Criterios.** Promedio de las semillas 42, 43 y 44; bootstrap por imagen (10.000, semilla 20261214).

1. *Beneficio:* en piel sin lesión a la misma escala baja la proporción de recortes con ≥ 0,5 % de área
   marcada, y el intervalo del 95 % queda por debajo de cero.
2. *Seguridad:* fotos con lesión que el original marcaba y el filtro deja vacías en **al menos una**
   semilla. El límite superior exacto (Clopper-Pearson, unilateral 95 %) no supera el 3 %.
3. *Calidad:* el límite inferior del intervalo de la diferencia de Dice no baja de −0,01.

Los criterios 2 y 3 se evalúan por separado en encuadre asistido y en foto completa:

- Pasan 1, 2 y 3 con encuadre: el filtro queda confirmado **solo para fotos encuadradas**.
- Además pasan 2 y 3 en foto completa: queda confirmado también sin encuadrar.
- Falla 1, o fallan 2 o 3 con encuadre: el filtro se descarta. No se prueban otros umbrales en DDI.

**Modelos.** Primario: el control C de la sección 6, el mismo par en el que surgió la idea. Secundario:
el DPT unificado del artículo (ONNX, semillas 42 a 44) con el mismo filtro. Si los dos no coinciden, se
informa y no se adopta para el modelo del artículo.

**Comparación externa, descriptiva.** DPT unificado contra nnU-Net con todas las etiquetas (3 repeticiones
y el punto de control ya elegido en validación), en foto completa y en encuadre asistido, con el piso de
la elipse. No cambia los contrastes primarios del doc 66.

**Descriptivo, sin decidir:** silenciadas por diagnóstico maligno y por fototipo, Dice por fototipo en el
encuadre asistido, y recortes marcados por nnU-Net.

**Límites.** El encuadre asistido usa la máscara de referencia para ubicar el recorte: no es un resultado
automático. Las lesiones de DDI son chicas (mediana de 0,6 % de la foto), así que muchos recortes tendrán
pocos píxeles; se informa el tamaño. No hay agrupación por paciente verificada.

## 11. Resultado de la prueba externa del filtro (2026-12-14)

Resumen: `resultados/segmentacion/v8/ddi_external_20261214/summary.json`, sha256
`d6d804e4b3002c328e14b9c9d071b8b6bc0f09e6487c86cf118dee48c905e3e7`. Antes de usar DDI, los nueve DPT
reprodujeron exactamente su Dice guardado en las 295 fotos de validación de PAD. Las medias principales se
recalcularon desde las máscaras con otro código (`cluster/ddi_external/check.py`) y coinciden.

| Medida | Control C | DPT del artículo |
|---|---|---|
| **Recortes de piel sin lesión marcados (n = 212)** | 20,8 % → 9,8 % | 22,2 % → 9,8 % |
| Diferencia [IC95] | −11,0 [−14,6; −7,7] puntos | −12,4 [−16,2; −9,0] puntos |
| Zona amplia sin lesión (n = 191) | 13,6 % → 7,7 % | 14,5 % → 8,0 % |
| Lesiones silenciadas, encuadre asistido | 0 de 333 (límite superior 0,9 %) | 0 de 333 (0,9 %) |
| Lesiones silenciadas, foto completa | 10 de 333 (límite superior 5,0 %) | 11 de 333 (5,4 %) |
| Cambio de Dice, foto completa | −0,002 [−0,004; −0,000] | −0,003 [−0,006; −0,001] |

**Decisión según la regla fijada: confirmado solo para fotos encuadradas.** El beneficio y la seguridad
pasan con encuadre, en los dos modelos. Con la foto completa falla la seguridad: el límite superior supera
el 3 %. No se usa el filtro sobre fotos sin encuadrar.

- El encuadre de esta prueba se hizo con la máscara de referencia. Lo confirmado vale para una foto donde
  una persona ya encuadró la lesión; no demuestra nada sobre un encuadre automático.
- Ninguna silenciada fue maligna (0 de 53), pero con 53 casos el error real podría llegar al 5,5 %.
- La mayoría de las silenciadas son nevos (6 de 10 en C y 7 de 11 en el DPT del artículo).
- Los recortes sin lesión los revisó una sola persona no dermatóloga (el asistente), antes de predecir.

## 12. Diagnóstico del borde (2026-12-15, solo validación de PAD, sin entrenar)

DPT del artículo, tres semillas, 295 fotos. Códigos: `cluster/localizer/border_diag.py` y `border_fix.py`.
Parte de las probabilidades se calculó en CPU porque un primer intento sin CUDA no se pudo detener; CPU
y GPU difieren en menos de 0,0002 de Dice.

**Corrección (2026-12-15): los terciles de esta sección se armaron con el área de la referencia, y eso exagera
el sesgo por tamaño. Ver la sección 13c antes de citar estas cifras.**

**Dónde está el error (medianas por tercil de tamaño real):**

| | Chicas | Medianas | Grandes |
|---|---|---|---|
| Dice | 0,790 | 0,858 | 0,835 |
| Área predicha / área real | **1,24** | 1,01 | **0,85** |
| Exceso, como fracción de la lesión | 0,31 | 0,10 | 0,04 |
| Faltante, como fracción de la lesión | 0,03 | 0,11 | 0,19 |
| Contorno dentro del 10 % del radio (NSD) | 0,34 | 0,50 | 0,47 |

Son dos errores opuestos: las chicas se marcan más grandes, con el exceso casi todo a menos de un 30 % del
radio, y las grandes quedan cortas.

**Arreglos sin entrenar, validación cruzada por paciente en dos mitades:**

| Arreglo | Ganancia [IC95] |
|---|---|
| Umbral global y promedio con la foto espejada | +0,001 [−0,000; +0,003] |
| Umbral distinto según el área predicha | −0,002 [−0,006; +0,001] |
| Mayor resolución de entrada (560 o 672 px) | −0,001 [−0,004; +0,001] |

Ninguno sirve. Con los anteriores (dos pasos, región mayor y LCC), se agotan los arreglos de posproceso.

**El mismo sesgo aparece en nnU-Net** (N-FULL, tres repeticiones), con otra arquitectura y otro
entrenamiento: chicas 1,17, medianas 1,01 y grandes 0,85. Foto por foto, la razón de área de los dos
modelos correlaciona 0,79 (Spearman). El sesgo no es propio del DPT. Viene de los datos de entrenamiento o
de cómo se trazaron las máscaras de referencia: por ejemplo, contornos ajustados en lesiones chicas y
holgados en las grandes.

**Origen de las máscaras de PAD (verificado el 2026-12-15).** Hay dos juegos distintos y no hay que mezclarlos:

| Juego | Quién lo hizo | Para qué se usa | Evidencia |
|---|---|---|---|
| Zenodo 16535327 | Estudiantes de primer año de ciencia de datos de la Universidad IT de Copenhague, a mano y con supervisión docente (Pedersen et al., 2025; CC BY 4.0) | **Referencia** del DPT unificado y de nnU-Net: entrenamiento, validación y test clínico | API de Zenodo; MD5 del ZIP `d7b5458e…`; la columna `mask_path` de `pad_ufes_full_audit.csv` apunta a `zenodo_masks/lesion_masks` |
| Teacher 026 | Nuestro segmentador semisupervisado | Máscaras del brazo tonal (`pad_adapt`), no la referencia de segmentación | `masks.pad_adapt.jsonl`, `producer = dermlip_slic_v8:abl026…` |

El Dice clínico se mide contra anotaciones humanas no expertas, no contra la salida de nuestro segmentador.

**¿El sesgo por tamaño aparece con máscaras de expertos?** Razón mediana entre el área predicha y la real,
por tercil de tamaño, en el test (las tres corridas de cada modelo promediadas):

| | Chicas | Medianas | Grandes |
|---|---|---|---|
| DPT, ISIC 2018 (máscaras expertas, n = 2.594) | 1,05 | 0,89 | 0,83 |
| nnU-Net, ISIC 2018 | 0,99 | 0,90 | 0,77 |
| DPT, PAD test (máscaras de estudiantes, n = 313) | 1,38 | 1,09 | 0,90 |
| nnU-Net, PAD test | 1,43 | 1,07 | 0,85 |

- **Quedarse cortos en lesiones grandes aparece también con máscaras expertas**, así que no es propio
  de PAD. No prueba que sea un defecto de los modelos: ver la sección 13b.
- **Agrandar las chicas aparece solo en PAD.** Puede venir de que los estudiantes trazaron ajustado en
  lesiones chicas o de que la foto clínica es más difícil. Con estos datos no se puede separar; los
  terciles tampoco son comparables, porque las lesiones de ISIC son mucho más grandes.

**Decisión: no se reentrena por el borde todavía.** Ajustar el modelo a estas máscaras podría solo copiar
esa convención de trazado. P2, la reanotación a ciegas por dermatología, es la prueba que separa un error
del modelo de una referencia dudosa. Si dermatología traza como el modelo, el borde ya está bien. Si
traza como la referencia, se justifica entrenar con una pérdida de contorno, con P2 como evaluación.

## 13. Lesiones grandes que quedan cortas (2026-12-15)

Pedido de María Paula: corregir que el modelo se quede corto en las lesiones grandes, porque ese sesgo
también aparece con las máscaras expertas de ISIC 2018 (sección 12).

**Diagnóstico, en validación** (DPT del artículo, medianas por foto; código `cluster/localizer/large_diag.py`):

| | PAD, tercil grande (n = 98) | PH2 validación, tercil grande (n = 13) |
|---|---|---|
| Área predicha / real | 0,85 | 1,00 |
| Faltante en una franja del 15 % del radio, junto al contorno | 82 % | casi todo |
| Faltante en huecos internos | 0 % | 0 % |
| Probabilidad media en el faltante | 0,20 | 0,23 |
| Lesiones que tocan el borde de la foto | 19 % | 77 % |
| Dice si la tocan / si no la tocan | 0,62 / 0,82 | 0,95 / 0,98 |

En PAD el faltante es un contorno que se queda corto hacia adentro, con probabilidad intermedia, y empeora
mucho cuando la lesión toca el borde de la foto. En PH2 validación, que es pequeño, no hay sesgo. El ISIC 2018
de la sección 12 es test y no se usa para decidir.

**Arreglos sin entrenar, fijados antes de probarlos:**

- **A, dilatación según tamaño:** si el área predicha es al menos *t* (con *t* entre 0,10 y 0,15 de la foto),
  la máscara se dilata en *k* veces su radio equivalente (con *k* entre 0,03, 0,06 y 0,10).
- **B, contexto en los bordes:** antes de predecir se agrega a la foto un borde espejado del 15 % o del
  30 % de cada lado, y después se recorta. B1 lo aplica siempre; B2, solo si la primera máscara toca el borde.

**Regla.** Validación cruzada por paciente en las dos mitades de PAD validación (295 fotos, tres semillas): la
configuración se elige en una mitad y se mide en la otra. Para adoptarla, el tercil grande debe mejorar con un
límite inferior mayor que cero y el Dice total no puede bajar (límite inferior ≥ −0,005). En PH2 validación
no puede bajar más de 0,005 de media. Si nada pasa, se propone un reentrenamiento.

**Resultado de A y B: ninguno pasa** (`cluster/localizer/large_fix.py`). La mejor configuración, elegida en
ambas mitades, fue A con t = 0,15 y k = 0,03. Con validación cruzada da −0,001 [−0,002; −0,000] en el total y
+0,000 [−0,003; +0,003] en el tercil grande. El espejado hace mucho daño (B1: 0,601 contra 0,774), porque
duplica la lesión. Dilatar tampoco sirve: entre las máscaras grandes hay muchas que ya se pasan de tamaño.

### 13b. Reentrenamiento con vistas completas (fijado el 2026-12-15, antes de entrenar)

**Causa probable.** El entrenamiento agranda cada foto con un lado mayor de 336 a 605 px, elegido al azar, y
recorta 392 × 392. El recorte cubre la foto entera solo cuando el lado mayor queda en 392 o menos, es decir, en
el 21 % de los casos. Al predecir, en cambio, la foto entra completa. El modelo casi nunca ve una lesión
grande con todo su contorno a la escala con la que se usa.

**Brazo F.** Es el brazo C (mismo lote base, semillas 42 a 44, duración y elección de punto de control),
más dos vistas completas por paso con peso 0,5. Cada vista es una foto clínica de entrenamiento escalada
para que su lado mayor mida 392, con giros, relleno ignorado y la fotometría suave de siempre. Código:
`cluster/localizer/train_fullview.py`.

**Regla.** Contraste pareado F − C en validación, promediando las tres semillas, con bootstrap por paciente
(10.000, semilla 20261215). Se adopta si se cumplen las cuatro condiciones:

1. En el tercil grande de PAD, el límite inferior de la diferencia es mayor que 0.
2. En el Dice total de PAD, el límite inferior es al menos −0,005.
3. En el tercil chico, la media no baja más de 0,01.
4. En PH2 validación, la media no baja más de 0,005.

Se informa además la razón de área por tercil. Ningún resultado de test interviene en la decisión.

**Resultado de F (2026-12-15): no se adopta, y la causa propuesta queda refutada.** Tres entrenamientos
completos (sha256 de los puntos de control: `158ef585…220f`, `f917c1d8…870e`, `b822c5af…325b`).

| Validación PAD | C | F | F − C [IC95] |
|---|---|---|---|
| Total | 0,775 | 0,774 | −0,001 [−0,004; +0,003] |
| **Tercil grande** | 0,783 | 0,777 | **−0,006 [−0,010; −0,002]** |
| Tercil chico | 0,717 | 0,723 | +0,006 [−0,001; +0,014] |
| Razón de área en las grandes | 0,865 | 0,869 | — |
| PH2 validación | — | — | −0,001 |

Ver la lesión grande entera al entrenar no corrige la razón de área (0,865 frente a 0,869) y empeora un poco
el Dice de las grandes. El faltante no viene de la diferencia de escala entre entrenamiento y uso.

**Lectura corregida de la sección 12.** Que aparezca también en ISIC 2018 no prueba que sea un defecto de los
modelos: indica que no es propio de PAD. La otra explicación posible es que los anotadores, también los
expertos, tracen holgado el contorno de las lesiones grandes. El faltante es justamente una franja delgada
junto al contorno, con probabilidad intermedia. Para separarlo, el paso siguiente es medir cuánto difieren
entre sí los anotadores de IMA++ en el área de lesiones grandes: si difieren un 15 %, el sesgo cabe dentro de
la variación humana. No se recomienda seguir reentrenando hasta medir eso.

### 13c. ¿El faltante cabe en la variación entre anotadores? (fijado el 2026-12-15, antes de calcular)

**Dos explicaciones a medir**, además de un defecto del modelo:

- **E1, variación humana.** Los anotadores difieren entre sí en el área de las lesiones grandes tanto como el
  modelo difiere de la referencia.
- **E2, artefacto de agrupar por la referencia.** Los terciles se armaron con el área de la propia referencia.
  Si esa área tiene error, en el tercil grande se acumulan las trazadas de más y en el chico las trazadas de
  menos (regresión a la media). Eso solo produce una razón menor que 1 en las grandes y mayor que 1 en
  las chicas, sin ningún defecto del modelo.

**Datos.** Máscaras humanas de IMA++ (se excluyen los consensos automáticos `ST` y `MV`) en imágenes con dos o
más anotadores. Para el modelo, las imágenes que también están en ISIC 2018, con las máscaras del DPT ya
generadas en la sección 13f del doc 66. Es una lectura descriptiva sobre test: no elige ni ajusta nada.

**Medidas.**

1. *E1.* Razón entre el área de cada anotador y la mediana de los **otros** anotadores de esa imagen, en el
   tercil de mayor área mediana. La misma razón para el DPT contra la mediana de todos los humanos. El
   sesgo cabe en la variación humana si la mediana del DPT cae dentro del rango intercuartílico de los
   anotadores.
2. *E2.* Razón área predicha / referencia en ISIC 2018 y en PAD validación, con los terciles armados de dos
   formas: por el área de la referencia (como hasta ahora) y por la media geométrica de predicción y
   referencia, que no favorece a ninguna. Si la tendencia desaparece con la segunda, era un artefacto.

**Resultado (2026-12-15).** 2.250 imágenes de IMA++ con dos o más anotadores y 4.822 máscaras humanas; 998 están
también en ISIC 2018. Código: `cluster/localizer/annotators.py`. Datos en UNABIA, `audit/annotators.csv`, sha256
`1da942a01396d6172d44ce2dc3ad48a29aecc51538822a406c515d48870c5402`.

**E2. En PAD el sesgo por tamaño era sobre todo un artefacto de cómo se agruparon las lesiones.** Razón mediana
entre área predicha y referencia:

| Banco | Terciles armados por | Chicas | Medianas | Grandes |
|---|---|---|---|---|
| PAD validación | la referencia (como en la sección 12) | 1,26 | 1,01 | 0,87 |
| PAD validación | media geométrica | 1,10 | 1,01 | 0,95 |
| PAD validación | la predicción | 0,99 | 1,04 | 1,03 |
| ISIC 2018 | la referencia | 1,05 | 0,89 | 0,83 |
| ISIC 2018 | media geométrica | 1,02 | 0,89 | 0,85 |
| ISIC 2018 | la predicción | 1,00 | 0,89 | 0,88 |

En PAD la tendencia casi desaparece con una agrupación neutral: queda cerca de un 10 % de más en las chicas y
un 5 % de menos en las grandes. Las secciones 12 y 13 leyeron como error del modelo algo que en su mayor parte
era error de la referencia, seleccionado por la forma de agrupar. En ISIC 2018, en cambio, el faltante persiste con
las tres agrupaciones: es real, de 11 a 15 % en las medianas y grandes.

**E1. Variación humana en las lesiones grandes de IMA++.** Área de cada uno contra la mediana de los demás:

| | P25 | Mediana | P75 |
|---|---|---|---|
| Anotadores, todas las imágenes | 0,82 | 1,00 | 1,23 |
| Anotadores, solo las imágenes de ISIC 2018 | 0,86 | 1,00 | 1,17 |
| Máscara oficial de ISIC 2018 | 0,95 | 1,09 | 1,25 |
| DPT | 0,73 | **0,86** | 0,95 |

Según la regla fijada, el DPT **cae dentro** de la variación humana (0,86 en [0,82; 1,23]). Pero el margen es
mínimo: en las mismas imágenes de ISIC 2018 queda justo en el borde (0,857 contra 0,862). Además, la dirección es
sistemática: en el 64 % de las grandes el DPT marca menos que todos los anotadores. El tamaño de la
diferencia es humano; su dirección constante, no.

**De dónde puede venir en ISIC.** La herramienta de trazado cambia el área: contra los demás anotadores, el
trazado manual (T1) da 1,14, el relleno semiautomático (T2) 0,86 y el automático aceptado por un experto (T3)
0,95. La máscara oficial de ISIC 2018 tira a holgada (1,09). El DPT aprendió dermatoscopia con PH2, donde no
tiene sesgo (1,00, sección 13). Es coherente con que haya aprendido un criterio de contorno más ajustado que el
de ISIC 2018, pero no se probó.

**Decisión: no se corrige el modelo por las lesiones grandes.** En foto clínica casi no hay sesgo que
corregir. En ISIC 2018 el desajuste tiene tamaño de convención de trazado; llevar el modelo hacia ese banco
sería ajustarlo al test.

**Correcciones tras una revisión independiente (2026-12-15).** Las señaló ChatGPT y se comprobaron sobre
`audit/annotators.csv`:

- **La mediana humana incluía una copia de la máscara oficial.** En las 389 imágenes grandes comunes con ISIC
  2018, una de las máscaras de IMA++ es la misma que la oficial. Al sacarla, la razón del DPT contra los demás
  anotadores pasa de 0,857 a **0,919**: el faltante frente a otros lectores es cercano al 8 %, no al 14 %.
- **Había anotadores repetidos:** 74 pares de imagen y anotador, con 76 filas de más. Al resumirlos quedan 387
  imágenes, con mediana 0,862 y 248 por debajo de todos los lectores. No cambia la lectura.
- **Quedar dentro del rango entre anotadores no prueba equivalencia**, y la mayoría de esas imágenes tiene solo
  dos lectores.
- **La agrupación por media geométrica atenúa la tendencia de PAD, pero no demuestra que no haya sesgo**, porque
  también depende de la predicción. Lo correcto es decir que los terciles por referencia lo exageran, no que
  era un artefacto. Hace falta un tamaño medido por un lector independiente.

La decisión no cambia: no se corrige el modelo por las lesiones grandes.

### 13d. Entrenar contra el faltante en lesiones grandes (fijado el 2026-12-18, antes de entrenar)

**Cambio de decisión.** La sección 13c decidió no corregir el modelo. María Paula la revisó el 2026-12-18: el
faltante de ISIC 2018 persiste con las tres agrupaciones (11 a 15 %), y la sección 12 ya agotó el posproceso.
Se pasa a entrenar. **Que el faltante sea un defecto del modelo es una inferencia, no un hecho demostrado.** Puede
ser una convención de trazado de las referencias, y por eso el protocolo termina con una prueba en máscaras
expertas.

**Diagnóstico de partida, verificado en las salidas del 2026-12-15 (`large_diag.py`).** En el tercil grande de PAD
validación el borde se encoge hacia adentro: no hay huecos, el 82 % del faltante está en la franja del 15 % del
radio y su probabilidad media es 0,20. El 19 % de esas lesiones toca el borde de la foto, con razón de área 0,664
contra 0,861 en las que no lo tocan. En PH2 validación la razón de las grandes es 0,995. El entrenamiento usa PH2 y
PAD; ISIC 2018 es cero-shot.

**Duración actual.** 15 épocas de 200 pasos con lote 6 son 18.000 muestras sobre 1.641 imágenes de entrenamiento:
unas 11 pasadas en total, pero 6,1 sobre las 1.485 fotos clínicas y 58 sobre las 156 dermatoscopias de PH2, por el
lote 50/50.

**Base común.** El brazo C de la sección 9 (`cluster/dpt_negatives/train_arms.py`): DPT unificado 50/50, mismas
particiones (1.485 / 295 clínicas y 156 / 39 dermatoscopias, sin pacientes compartidos), semillas 42, 43 y 44,
tasa 2e-4, EMA, evaluación cada 3 épocas y punto de control elegido solo por el Dice conjunto de validación. **C se
reutiliza** porque la receta es idéntica. Antes de usarlo se comprueba que el `train_arms.py` del clúster tenga el
mismo sha256 que el del repositorio. Ningún brazo carga test: `train_arms.load` verifica los conteos y que no haya
pacientes compartidos.

**Brazos** (código: `cluster/large_lesions/train_large.py`; cambia solo lo indicado):

| Brazo | Cambio | Base en la literatura |
|---|---|---|
| CE | Solo entropía cruzada | Sesgo de volumen del Dice suave (Bertels et al., 2019 y 2021) |
| BD | `(1 − α)·(0,5 CE + 0,5 Dice) + α·contorno`, con α lineal por paso de 0,01 a 0,5. La distancia con signo se mide en píxeles del recorte: negativa dentro, positiva fuera, cero en el relleno y en recortes sin lesión | Pérdida de contorno de Kervadec et al. (2019 y 2021) |
| EC | Cada foto clínica del lote, con p = 0,3, se recorta antes del aumento para que un borde de la foto corte la lesión. Se quita entre el 10 % y el 50 % de su extensión, desde un lado al azar | El 19 % de las grandes toca el borde, con razón de 0,66 |
| L45 | La receta de C con 45 épocas | Posible subentrenamiento |
| K | Combinación, solo si pasan dos o más brazos | — |

**Regla para K, fijada ahora.** Entran los componentes de los brazos que pasan. Si pasan CE y BD, que son
excluyentes, se queda el de mayor diferencia media en el tercil grande. Si pasan EC o L45, se suman al recorte o a
las 45 épocas. Si pasa un solo brazo, no hay K.

**Orden en las dos GPU.** GPU 0: CE y luego EC. GPU 1: BD y luego L45. Después, K si corresponde.

**Evaluación en validación** (`eval_large.py`, `analyze_large.py`). Se usan las 295 fotos de PAD y las 39 de PH2. La
predicción es la misma de siempre: aspecto nativo, lado mayor 448 y umbral 0,5. Por foto se registran el Dice, el
NSD con tolerancia del 10 % del radio equivalente (como en el doc 66, sección 13f) y la razón de área. Se promedian
las tres semillas y se calcula un bootstrap pareado por paciente, con 10.000 remuestreos y semilla 20261218.

- **Gate R0:** la evaluación de C con este código debe reproducir el Dice de `val_clinical.csv` de la sección 9.
  Si no lo reproduce, se para.
- **Terciles** por el área de la referencia, igual que en las secciones 13 y 13b. La sección 13c mostró que esta
  agrupación exagera la razón de área absoluta. El contraste no se afecta, porque compara las mismas fotos en los
  dos brazos. Como sensibilidad se informan terciles por la media geométrica de la predicción de C y la
  referencia, fijados desde C.
- **Primario:** Dice del tercil grande de PAD, brazo − C, con un IC95 entero por encima de cero.
- **Secundarios:** NSD 10 % y razón de área del tercil grande.
- **Condiciones para adoptar:** la razón del tercil chico no se aleja de 1 más de 0,02 que la de C. El Dice
  clínico total y el de PH2 validación no bajan, en media, más de 0,01.
- **Elección:** entre los brazos que cumplen todo, el de mayor diferencia media en el tercil grande. Se elige uno
  solo. **Multiplicidad:** hasta cinco contrastes (CE, BD, EC, L45 y K). Se informa también el IC99, que equivale
  a Bonferroni para cinco, pero no decide. La elección queda en `dpt/large/selection.json`, con el sha256 del
  resumen, antes de abrir test.

**Confirmación, una sola vez y solo con el elegido.** Se compara contra C en test de PAD (313 fotos, bootstrap por
paciente) y en ISIC 2018 (2.594, bootstrap por imagen). Se informan Dice, NSD 10 % y razón por tercil.

- Mejora en los dos: el arreglo generaliza a máscaras expertas.
- Mejora en PAD y no en ISIC: copia la convención de trazado de los estudiantes, y se informa igual.
- No mejora en PAD: no se confirma.

Si ningún brazo pasa en validación, no hay confirmación y se informa el negativo.

**Límites declarados.**

- ISIC 2018 no está intacto para esta pregunta: el sesgo se encontró mirando su test (sección 12). Aquí no ajusta
  nada.
- Los terciles chicos de PAD tienen referencias de estudiantes.
- nnU-Net no se reentrena todavía.

**Paradas.** Se para si el hash de C no coincide, si el gate R0 falla, si un entrenamiento da pérdida no finita o
si algo choca con este protocolo. Cada brazo se informa con su IC95 y el sha256 de su CSV por foto.
