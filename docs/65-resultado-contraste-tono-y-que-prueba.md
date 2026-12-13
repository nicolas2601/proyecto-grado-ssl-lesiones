# 65. Resultado del contraste de tono: qué salió, qué prueba, y qué quedó sin probar

> **Reevaluación PAD→DDI desde rasgos cacheados y lector fijo reajustado:** sensibilidad clara−oscura
> pasa de −0,156037 a −0,093537 (delta puntual firmado +0,062500; absoluto
> −0,062500). Sensibilidad oscura cae 31/48→28/48; clara sigue 24/49. No hay
> mejoría demostrada: el bootstrap pareado del cambio absoluto da media −0,049072,
> IC95 [−0,130449; +0,062500], con 85,5% de remuestreos estrechando el valor
> absoluto. El intervalo cruza cero y la sensibilidad oscura empeora.
> La media/IC firmado (+0,061875; [0; +0,139535]) mide otra cantidad. JSON nuevo:
> `evidencia-auditoria-20261105/ddi-v2-round-result.json` (generado CPU desde rasgos cacheados y lector fijo reajustado;
> sin entrenar encoders).
> [Auditoría y plan de corrección](estado/auditoria-claude-20261105.md).
> Las cifras macro-F1 de abajo coinciden con JSON remoto. Su alcance es s42,
> con tres semillas de validación cruzada, no tres réplicas de preentrenamiento.
> Dosis 12,5 es nominal. Atenuación por constancia no identifica la causa del
> daño; coseno alto no demuestra equivalencia ni ausencia de señal diagnóstica.
> Tratado sin constancia seguía sin `result.json` en el corte 15:28 UTC; el log
> de cadena esperaba dosis. Sin entrenamiento nuevo en esta ronda.

Estado: registro del contraste s42, con correcciones de interpretación del 2026-11-05.
Las ablaciones sin constancia y de dosis siguen abiertas.

Leer antes: `63-instrumento-ita-alcance-y-limites.md`,
`64-aporte-medibilidad-ita-y-desplazamiento-logrado.md`, y
`estado/contraste-tono-pareado-estado-20261105.md` secciones 3.10 a 3.12.

---

## 1. El resultado, sin adornos

Contraste pareado, semilla 42, 6.000 pasos, un solo factor verificado por
`paired_factor_gate`. Lectura en el orden predeclarado **antes** de que
existieran las cifras (sección 3.11 del documento de estado).

| | n | control | tratado | delta | IC95 bootstrap | % negativo |
|---|---:|---:|---:|---:|---|---:|
| **PAD completo** (desenlace) | 1.134 | 0,606331 | 0,593403 | **−0,012928** | **[−0,0249 ; −0,0015]** | 98,6 % |
| PAD, máscaras ≥0,90 | 874 | 0,604240 | 0,595610 | −0,008630 | [−0,0203 ; +0,0029] | 93,2 % |
| **HAM completo** (desenlace) | 1.528 | 0,513984 | 0,502782 | **−0,011202** | [−0,0315 ; +0,0064] | 89,5 % |
| HAM, máscaras ≥0,90 | 1.454 | 0,504933 | 0,493998 | −0,010936 | [−0,0314 ; +0,0064] | 88,7 % |

Bootstrap de 2.000 remuestreos **agrupando por `identity_component_id`**, no por
imagen: el 66 % del pool está en componentes de duplicados de más de una imagen.

**Aplicar la transformación tonal como término de consistencia en el
preentrenamiento SSL empeora el macro-F1 en torno a 1,1-1,3 puntos.** En PAD el
intervalo excluye el cero.

### Sensibilidad descriptiva a la estratificación por fragmentación

| | fragmentación de máscara | efecto de quitar las fragmentadas |
|---|---:|---|
| PAD | 22,9 % | atenúa el daño **un tercio** (−1,29 → −0,86 pp) |
| HAM | 4,8 % | **no cambia nada** (−1,12 → −1,09 pp) |

La dirección es compatible con esa hipótesis, sin probarla: el dataset con cola de
fragmentación mejora al quitarla y el que no la tiene, no. Si el daño fuera todo
de la máscara, HAM no debería empeorar, y empeora igual.

**Veredicto según la tabla predeclarada:** completo negativo con estratificado
también negativo significa que **la fragmentación por sí sola no queda apoyada como explicación completa
del resultado observado; no se excluyen otros errores de máscara**. La hipótesis pasa al método.

### Cuidado de lectura que se impone

No se lee "el subconjunto perdió significancia" como "el efecto desapareció":
el subconjunto de PAD tiene 23 % menos casos, así que parte del ensanchamiento
del intervalo viene del tamaño. Lo comparable es el punto estimado.

---

## 2. Por qué el experimento es válido, que es lo que permite concluir algo

Un negativo solo sirve si se puede atribuir. Las cuatro verificaciones:

1. **Un solo factor, por código.** `paired_factor_gate` pasó con los campos que
   difieren siendo exactamente los cinco del conjunto de tratamiento:
   `adaptation_mode`, `tone_consistency_weight`, `transformed_data_revision`,
   `transformed_image_root`, `transformed_manifest_path`. Ni uno más.
2. **El control reprodujo el original BIT A BIT.** Mismo `backbone_sha256`
   (`09c15345...`) y mismo `coverage.counts` —el conteo de accesos de cada una
   de las 34.754 imágenes— a pesar de leer PNG donde el viejo leía JPG y de
   correr bajo otro envoltorio. Eso confirma el hash final y los conteos en esta ejecución; no sustituye
   una comparación de píxeles ni acredita igualdad de todos los estados intermedios.
3. **Sin colapso de representación.** Al mismo paso, `embedding_std` 0,022555
   (control) contra 0,022542 (tratado): difieren en la quinta decimal. Era el
   riesgo real, porque en SimSiam una pérdida que baja con la representación
   colapsada se ve igual que una que baja por aprender.
4. **Dilución declarada:** 34.315 de 34.754 transformadas (98,74 %). Los 439
   restantes separados por causa: 421 `degenerate_area` de `source_fit` y 18 de
   `pad_adapt`.

---

## 3. Qué prueba el resultado, y qué NO prueba

### Lo observado en esta semilla y protocolo

Que **el término de consistencia tonal, aplicado en el preentrenamiento SSL con
peso 1.0, no ayuda y hace un daño pequeño pero medible.**

### Lo que NO se probó, y es la parte importante

**No se probó la hipótesis de CIRCLe.** Tres razones, todas estructurales:

1. **Falta el contrapeso supervisado.** La ecuación 1 de CIRCLe es
   `L_cls + lambda*L_reg`, y `L_cls` es entropía cruzada **supervisada**. Las dos
   partes tiran en direcciones opuestas: el regularizador le saca el tono a la
   representación y el término supervisado la obliga a conservar lo que hace
   falta para clasificar. **Este objetivo SSL no incluye esa pérdida supervisada de diagnóstico.**
   Ello no prueba que sus otros términos carezcan de señal útil ni identifica
   la causa del daño observado. Y SimSiam ya es de por sí un objetivo de invariancia: se
   apiló una segunda sin contrapeso.
2. **El objetivo medido es el equivocado para la hipótesis.** El delta es sobre
   macro-F1 global. La hipótesis de la línea tonal es sobre **equidad entre
   tonos de piel**, no sobre exactitud agregada. Un método puede costar algo de
   exactitud global y reducir la brecha; eso exige medir ambos desenlaces.
   **DDI ya se midió después: ver corrección al inicio**, con pérdida de
   sensibilidad oscura y reducción puntual de disparidad absoluta.
3. **Se midió sobre el encoder más débil.** El modo pareado solo corre sobre
   SimSiam (`config.SIMSIAM_METHODS`), que es el peor de los tres medidos: PAD
   0,5973 contra 0,6438 de MoCo-v3-style.

### Y la referencia más cercana de la literatura es negativa

**Benčević 2024** (CMPB 245:108044) reporta que la conversión a CIELAB **falló**
como mitigación de sesgo. Nuestra vía no es la suya —transformamos dentro de Lab
en vez de convertir el espacio de entrada— pero este resultado **va en la misma
dirección que la única evidencia publicada comparable**. No es una sorpresa; lo
novedoso habría sido un positivo.

**No se compara contra magnitudes de CIRCLe**, porque no son transferibles: cuatro
diferencias medibles (coseno contra L2 al cuadrado, `.detach()` contra ecuación
simétrica, SSL contra supervisado, CIELAB contra StarGAN entrenado).

---

## 4. Regularización supervisada sobre logits con backbone congelado: delta cero, y el diagnóstico que lo explica

Corrido el 2026-11-05 con `src/dermssl/finetune/circle_torch.py`, el módulo del
propio proyecto que **nunca se había usado**. Mismo protocolo que el lector
publicado: rasgos normalizados por fila, pesos de clase balanceados,
`StratifiedGroupKFold` de 5 pliegues agrupado por `identity_component_id`, las
mismas tres semillas. Único factor: `reg_weight`. La cabeza arranca del mismo
estado en los dos brazos de cada pliegue.

| `reg_weight` | macro-F1 | sd |
|---|---:|---:|
| 0,0 | 0,458610 | 0,008625 |
| 0,1 (CIRCLe, valor por defecto del repo oficial) | 0,458357 | 0,008904 |
| **delta** | **−0,000253** | |

**El delta observado es pequeño (−0,000253).** No se ha demostrado
equivalencia: falta margen predeclarado e intervalo del delta. La siguiente
similitud de rasgos es descriptiva, no una explicación causal del rendimiento:

```
cosine original vs tono, mediana: 0,990
569 de 1.134 por encima de 0,99
```

**El encoder congelado ya es casi invariante a la transformación.** La transformación usa
una dosis nominal de 12,5 unidades ITA y la representación se mueve un 2,4 % en coseno. La mitad tiene coseno mayor que 0,99; esto no implica desplazamiento nulo. Y como el backbone está congelado, lo único
entrenable es la cabeza lineal: sobre rasgos ya invariantes no tiene nada que
hacer.

**Advertencia de comparabilidad:** el 0,4586 absoluto **no es comparable** con el
0,6063 publicado. Ese usa `balancedLR` con grilla de C y selección anidada; este
usa una cabeza lineal con AdamW y 200 épocas. Solo el delta interno es válido.

---

## 5. Una hipótesis propia que la correlación no confirma ni refuta causalmente

Se propuso que el daño venía de **colores implausibles**: el código no acota
`b*` (`out_lab[..., 2] = lab[..., 2] + delta_b`, sin `clip`), el 44 % del pool
tiene `b*` de piel cerca de cero, y con dosis típica el desplazamiento de ±6,25
cruza el eje y deja piel azulada.

**Asociaciones observadas** del coseno entre rasgos con cada candidato:

| correlación con el desplazamiento de rasgos | Spearman | p |
|---|---:|---:|
| **magnitud del desplazamiento ITA** | **−0,8391** | **6,9e-297** |
| píxeles con `b*` invertido | −0,1221 | 4,3e-05 |
| píxeles recortados por gama | −0,1644 | 3,3e-08 |

El encoder responde **proporcionalmente al tamaño del desplazamiento**, como uno
esperaría, y nada indica patología por color implausible. El cuartil que más
mueve la representación tiene `|ita|` mediana 19,5 contra 3,0 del que menos.

**Consecuencia:** acotar `b*` sigue siendo correcto por rigor del método —el
código debería acotarlo y no lo hace— pero **no se demostró que sea el arreglo del negativo**, y
presentarlo como tal sería faltar a la verdad.

---

## 5-bis. Lo que no estábamos viendo: la línea base ya contiene la intervención

Encontrado el 2026-11-05 después de que María Paula insistiera en que faltaba
algo. La atenuación de color está medida; su papel como causa del resultado sigue
siendo una hipótesis que requiere la ablación pareada.

El control corre con `color_constancy_probs = identity:0.4, gray_world:0.3,
shades_of_gray:0.3`. Esos dos últimos son **algoritmos de constancia de color**,
y el docstring de `pretrain/color_constancy.py` declara su propósito sin
ambigüedad:

> *"v6 applies it STOCHASTICALLY and INDEPENDENTLY to each view of an SSL pair.
> The encoder then cannot rely on illuminant color to match views, so it is
> pushed to **become invariant to the dermatoscope's lighting**"*

Es la **novedad 2** de la tesis. Y la línea tonal ataca **el mismo eje**:
invariancia a cambios globales de color. `gray_world` escala cada canal para
igualar sus medias, que es exactamente deshacer un tinte global — y nuestro
desplazamiento en `b*` es, a primer orden, un tinte global.

### Cuánto del tratamiento sobrevive, medido

100 imágenes con `|ita_delta| > 8`, midiendo el `b*` mediano antes y después:

| | `delta_b` mediana absoluta | **fracción que sobrevive** |
|---|---:|---:|
| sin normalizar | 7,2461 | 1,000 |
| `gray_world` | 0,6184 | **0,0877** |
| `shades_of_gray` | 0,3674 | **0,0515** |

**La constancia de color destruye entre el 91 % y el 95 % del desplazamiento.**
Promediando sobre la distribución de aumentos del control:

```
0,40 x 1,000 + 0,30 x 0,0877 + 0,30 x 0,0515 = 0,44
```

**La mezcla ponderada de los resúmenes de esta muestra da ~44 %**
(no una medición de dosis efectiva por paso ni de fuerza del regularizador), y en el 60 % de los pasos
el término de tono compara dos imágenes que la normalización ya volvió casi
idénticas: trivialmente satisfacible, no aporta nada.

### Un confound que NO existe, y conviene decirlo

Se sospechó que las dos vistas podían recibir sorteos independientes de
constancia de color, lo que haría que el término midiera la elección del aumento
en vez del tono. **Es falso.** `torch_data._with_tone_view` rebobina el estado
aleatorio a propósito:

```python
torch_state, rng_before = torch.get_rng_state(), copy.deepcopy(rng)
view1 = _finish_view(self.geometric(original_img), rng, self.cc_probs, ...)
torch.set_rng_state(torch_state)
tone  = _finish_view(self.geometric(transformed_img), rng_before, self.cc_probs, ...)
```

La vista tonal replica el mismo recorte, los mismos volteos **y la misma
elección de constancia de color**. Quien lo escribió previno exactamente ese
problema. El efecto es dilución, no contaminación.

### Hipótesis que motivan la ablación, todavía no identificadas causalmente

1. Por qué los rasgos casi no se mueven (coseno mediana 0,990): el
   desplazamiento se normaliza casi entero antes de llegar al encoder.
2. Por qué el regularizador con contrapeso da cero: no hay varianza tonal que
   quitar, ya la quitó la línea base.
3. Por qué en SSL hace daño: añade presión sobre un eje **ya saturado** por la
   novedad 2, y lo poco que toca resulta ser información útil.

### El experimento que sigue, lanzado el 2026-11-05

**Contraste con `color_constancy_probs = identity:1.0` en LOS DOS brazos.**
Brazos `ctrl_nocc_s42_6000` y `tono_nocc_w1_s42_6000`.

- Elimina la dilución del 60 %: el tratamiento se entrega completo por primera
  vez.
- Es un cambio de un solo factor en la **línea base compartida**, así que el
  contraste sigue limpio y `paired_factor_gate` lo sigue validando.

**Costo que se declara, no se esconde:** quitar la constancia de color le saca a
la línea base la novedad 2, así que ese control es **otro** control; que sea más débil debe medirse.
El delta sigue siendo internamente válido, pero **sus números absolutos no son
comparables con v7** ni con los brazos de la sección 1.

Si el contraste sin constancia vuelve a dar negativo, describirá ese nuevo
protocolo; no demostraría por sí solo que el eje ya estaba cubierto por
constancia de color, porque precisamente esa pieza se habrá retirado.

## 6. Lo que falta medir, en orden

1. **La brecha por tono, sobre DDI: ya medida.** Ver corrección al inicio y
   auditoría enlazada: reducción puntual de disparidad absoluta por pérdida de
   sensibilidad del grupo oscuro, sin beneficio de equidad demostrado. DDI es el único dataset con **fototipo asignado por consenso de dos
   dermatólogos**, no estimado, así que permite evaluar equidad sin depender del
   instrumento ITA que este proyecto ya descartó. Verificado e indexado en el
   clúster el 2026-11-05: 656 imágenes, hash contra el valor pineado, y los tres
   conteos por fototipo coincidiendo con los publicados (208 / 241 / 207).
2. **Curva dosis-respuesta.** Brazo de peso 0,1 corriendo. Convierte "empeoró"
   en "empeoró proporcionalmente a cuánto se empujó", que es una afirmación
   mucho más fuerte que un punto solo.
3. **Contraste inspirado en CIRCLe con backbone entrenable y supervisión.** La prueba real: ni el
   contraste SSL (sin etiquetas) ni el probe congelado (representación fija) la
   hacen. Requiere afinar el encoder con etiquetas más el regularizador.

### Trampa a evitar en la evaluación de DDI, ya medida

**Mapear DDI a las 7 clases de HAM reintroduce el mismo sesgo que `docs/64`
documenta para el ITA:**

| fototipo | mapean a HAM | cobertura | tasa maligna |
|---|---:|---:|---:|
| FST I-II | 127 / 208 | 61 % | 28,3 % |
| FST III-IV | 168 / 241 | 70 % | 31,0 % |
| **FST V-VI** | **73 / 207** | **35 %** | **13,7 %** |

El grupo más oscuro pierde dos tercios de sus casos y su tasa de malignidad cae
de 23,2 % a 13,7 %. La causa está en las no mapeadas: `mycosis-fungoides` (32),
`squamous-cell-carcinoma` (25), `subcutaneous-t-cell-lymphoma` — **malignidades
que la ontología de HAM no contiene**, más frecuentes en piel oscura.

**Por lo tanto la evaluación corre sobre las 656 con la lectura binaria
maligno/benigno**, que conserva el balance, y el mapeo a HAM queda como
secundario. `dermssl.ddi` ya lo anticipaba: su docstring declara la lectura
maligno/benigno como **primaria**.

**Y esto generaliza el aporte de `docs/64`.** Ya no es un hallazgo sobre el ITA:
son **dos filtros distintos, cuya independencia no se ha acreditado** —medibilidad del ITA y mapeabilidad a HAM—
que sesgan la población en direcciones distintas. La regla es que **cualquier
filtro previo a un análisis de equidad debe auditarse por su interacción con el
atributo protegido y con la etiqueta**. Dos instancias en un día no es
coincidencia.
