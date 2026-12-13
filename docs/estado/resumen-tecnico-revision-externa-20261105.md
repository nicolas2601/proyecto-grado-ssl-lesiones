# Resumen técnico para revisión externa

Fecha de corte: 2026-11-05, 23:30 UTC. Rama `experiment/modular-audit-v8`.

Este documento reporta lo que se hizo y las cifras medidas. **No propone
soluciones ni interpreta más allá de lo necesario para leer un número.** Todo
valor no medido se marca explícitamente como `no medido`; no se estima ni se
infiere.

Alcance de lo revisado: resultados de la campaña de comparación de objetivos
autosupervisados, la línea de segmentación aplicada a clasificación y la línea
de transformación tonal. No cubre el histórico v7, la aplicación desplegada ni
los métodos de segmentación v8 distintos del teacher 026.

---

## 1. Objetivo y métrica

**Línea de comparación de objetivos SSL.** Criterio prerregistrado, declarado
antes del dato (campaña v3): **ΔPAD ≥ +0,02 y ΔHAM ≥ −0,01** sobre macro-F1.

**Línea tonal.** La hipótesis declarada es sobre **equidad entre fototipos**. El
desenlace que se midió primero fue **macro-F1 global**, con orden de lectura
predeclarado antes de que existieran las cifras. `docs/65` registra esa
discrepancia como limitación propia: el objetivo medido no es el de la
hipótesis.

**Margen de beneficio predeclarado para la línea tonal: no existe.** El plan de
integración lo registra como pendiente. Sin ese valor no hay regla ejecutable
para declarar beneficio o ausencia de beneficio.

---

## 2. Macro-F1 por objetivo autosupervisado

Media y desviación estándar muestral entre **3 semillas de preentrenamiento**
(42/43/44). Cada valor es el promedio de 3 semillas de validación cruzada por
encoder.

| Objetivo | PAD-UFES-20 | HAM10000 | DDI |
|---|---:|---:|---|
| Baseline SimSiam | 0,5973 (0,0106) | 0,5179 (0,0053) | no medido |
| MoCo-v3 sin ancla | 0,6438 (0,0076) | 0,6020 (0,0083) | no medido |
| MoCo-v3 con ancla | 0,6174 (0,0054) | 0,5489 (0,0086) | no medido |
| VICReg | 0,6381 (0,0048) | 0,5461 (0,0159) | no medido |
| Barlow+VICReg | 0,6369 (0,0070) | 0,5215 (0,0035) | no medido |
| Barlow Twins | 0,6325 (0,0127) | 0,5188 (0,0069) | no medido |
| DINO+iBOT | 0,6065 (0,0063) | 0,5273 (0,0106) | no medido |

Brazos con una sola semilla (42): rotation 0,5820 PAD; masked-pixel 0,5320 PAD;
SimSiam con muestreo balanceado 0,5973 PAD y 0,5131 HAM.

**Nota de nomenclatura.** `vicreg-*` y `barlow-vicreg-*` son familias distintas
según el `KNOWN` de `scripts/followup_finisher_20261029.py`. Confundirlas
cambia el valor de HAM de 0,5461 a 0,5215.

**Procedencia.** `results/<brazo>-evaluation-v1/PAD-readout.json` y
`HAM-readout-06aee5.json` en `~/work/clf1_clinical_reference_20261024`. Ruta del
dato: `summary.macro_f1.mean`. Cohorte única verificada:
`manifest_sha256` PAD `9c4fd238e67c8e654fe35b7603902fe8c3c1393bac478243c0ed2ff59fd371c6`.

### 2.1 Supresión de fondo y recorte dilatado

Encoders MoCo-v3, 3 semillas, pareado contra el mismo encoder sin máscara, mismo
`n` (PAD 1.134, HAM 1.528).

| Variante | PAD | HAM | Δ contra imagen completa |
|---|---:|---:|---|
| Imagen completa | 0,6438 | 0,6020 | referencia |
| Fondo suprimido (brazo B) | 0,5631 | 0,5552 | −0,0806 PAD, −0,0468 HAM |
| Recorte dilatado 1,4× | 0,6330 | 0,6088 | −0,0107 PAD, +0,0068 HAM |

Bootstrap pareado del recorte dilatado contra imagen completa, por semilla:

| | s42 | s43 | s44 |
|---|---|---|---|
| PAD | −0,0212 [−0,0414; −0,0014] | −0,0063 [−0,0264; +0,0146] | −0,0047 [−0,0245; +0,0142] |
| HAM | −0,0053 [−0,0347; +0,0209] | +0,0125 [−0,0143; +0,0369] | +0,0134 [−0,0182; +0,0411] |

Estratificación del brazo B por fragmentación de máscara:

| | fragmentadas | limpias | razón |
|---|---:|---:|---:|
| PAD (41,0 % fragmentadas) | −0,0892 | −0,0742 | 1,20 |
| HAM (9,3 % fragmentadas) | −0,1276 | −0,0395 | 3,23 |

**Procedencia.** Brazo B en
`~/work/validation_v8/clf-ab-repro-20261103-001/armB_moco{42,43,44}_{pad_adapt,ham_dev}.readout.json`.
Recorte dilatado en `~/work/validation_v8/dilated-crop-20261105/`, render en
`~/work/seg_masks_026_20261105_dilated/`, recibo SHA-256
`b4acb4adce0121ccac222b3935134f5abf38588cbc211c721ab9bda559fe601a`.

### 2.2 Consistencia tonal

**Una sola semilla SSL (42)**, encoder SimSiam. Bootstrap pareado de 2.000
remuestreos agrupando por `identity_component_id`, no por imagen, porque el
66 % del pool está en componentes de duplicados.

| Condición | PAD control | PAD tratado | Δ PAD | IC95 | % negativo |
|---|---:|---:|---:|---|---:|
| peso 1,0 con constancia | 0,606331 | 0,593403 | −0,012928 | [−0,024883; −0,001472] | 98,6 |
| peso 0,1 con constancia | 0,606331 | 0,602513 | −0,003818 | [−0,011554; +0,003961] | 83,6 |
| peso 1,0 sin constancia | 0,600776 | 0,596307 | −0,004468 | [−0,018390; +0,009786] | 74,3 |

| Condición | Δ HAM | IC95 | % negativo |
|---|---:|---|---:|
| peso 1,0 con constancia | −0,011202 | [−0,031527; +0,006374] | 89,5 |
| peso 0,1 con constancia | −0,006417 | [−0,025349; +0,010843] | 77,2 |
| peso 1,0 sin constancia | −0,005458 | [−0,018786; +0,007376] | 79,8 |

El control del brazo sin constancia es **otro control**: quitarle la constancia
de color a la línea base le retira un componente del método. Control sin
constancia 0,600776 contra control con constancia 0,606331. El delta interno es
válido; los valores absolutos no son comparables entre bloques.

**Hashes de backbone.** `ctrl_tono_0_s42_6000` `09c15345…`;
`tono_026_w1_s42_6000` `742a9fd8…`; `tono_026_w01_s42_6000` `84efbc74…`;
`ctrl_nocc_s42_6000` `a499b84a…`; `tono_nocc_w1_s42_6000` `4c3696df…`.

---

## 3. DDI por fototipo

Conteos verificados contra los publicados: **208 (I-II), 241 (III-IV), 207
(V-VI)**, total 656.

**Macro-F1 por grupo de Fitzpatrick: no medido.** La evaluación se hizo con
lectura **binaria maligno/benigno** y una partición **clara contra oscura**, no
con los tres grupos.

| | clara | oscura | brecha (clara − oscura) |
|---|---|---|---:|
| Control | 24/49 | 31/48 | −0,156037 |
| Tratado | 24/49 | 28/48 | −0,093537 |

Cambio puntual del valor absoluto: −0,0625. Bootstrap pareado del cambio
absoluto: media **−0,049072**, IC95 **[−0,130449; +0,062500]**, 85,5 % de
remuestreos reducen el valor absoluto. **El intervalo cruza cero.**

La reducción de disparidad se produce porque el grupo oscuro **pierde** tres
verdaderos positivos (31/48 a 28/48), mientras el grupo claro no cambia.

---

## 4. Estadística

**Comparaciones realizadas y no corregidas.**

| Familia de pruebas | Cantidad |
|---|---:|
| Welch entre semillas SSL (6 familias × 2 cohortes) | 12 |
| Pareadas para el efecto del ancla | 2 |
| Bootstrap recorte dilatado | 6 |
| Bootstrap consistencia tonal | 6 |
| Bootstrap DDI | 1 |

**Corrección por comparaciones múltiples: no se aplicó ninguna.**

**Métodos.** Objetivos SSL contra baseline: `scipy.stats.ttest_ind` con
`equal_var=False` sobre las 3 medias por semilla SSL. Efecto del ancla:
`ttest_rel` pareado por semilla. Tono, recorte dilatado y DDI: **no hay
p-valor**, solo IC95 por percentiles de 2.000 remuestreos agrupados y fracción
de remuestreos de un signo.

**Varianza entre semillas.** Desviación estándar muestral (ddof=1) de las 3
medias por encoder. Es distinta de la `sd_ddof0` que cada lectura reporta
internamente entre sus 3 semillas de validación cruzada; esas tres no son
réplicas de preentrenamiento.

**Límite estructural del diseño.** Con 3 contra 3 hay C(6,3) = 20 repartos
posibles, de modo que una prueba de permutación de dos colas tiene un valor
mínimo alcanzable de **p = 0,10**. No depende del tamaño del efecto.

---

## 5. DDI: mapeo de clases y lector

**El mapeo a las 7 clases de HAM10000 se analizó y se descartó como lectura
primaria.** Cobertura medida:

| Fototipo | mapean a HAM | cobertura | tasa maligna resultante |
|---|---:|---:|---:|
| I-II | 127 / 208 | 61 % | 28,3 % |
| III-IV | 168 / 241 | 70 % | 31,0 % |
| **V-VI** | **73 / 207** | **35 %** | **13,7 %** |

El grupo más oscuro pierde dos tercios de sus casos y su tasa de malignidad cae
de 23,2 % a 13,7 %. La causa son malignidades ausentes de la ontología de HAM:
`mycosis-fungoides` (32), `squamous-cell-carcinoma` (25), linfoma T subcutáneo.

**Lectura efectiva:** binaria maligno/benigno sobre los 656 casos.

**Lector:** regresión logística entrenada sobre **PAD-UFES-20 (1.134 imágenes)**
y aplicada a DDI. **No se ajusta en DDI.** La ruta HAM→DDI falló una guarda
heurística de balanced accuracy y no se usó. En la última ronda el lector se
reajustó sobre rasgos cacheados, sin reentrenar el encoder.

**Agrupación por paciente en DDI: no verificada.** El identificador único por
imagen no la acredita.

---

## 6. MoCo-v3: los dos factores de su comparación

**Factor 1.** El objetivo autosupervisado: contraste con momentum y negativos
solo dentro del lote, frente a SimSiam.

**Factor 2.** El ancla al DINOv2 público.

| | baseline / VICReg / Barlow | MoCo-v3 |
|---|---|---|
| `anchor_distill` | 1.0 | campo ausente, default apagado |
| `anchor_l2sp` | 1e-4 | no implementado en su runtime |

El campo `cosine_anchor` no aparece en la configuración de MoCo-v3; el runtime
lo lee con default apagado (`scripts/arms/moco_v3_20261029_runtime.py:176`) y el
generador `pretext_configs()` de `build_followup_queue_20261029.py` nunca lo
escribe. `grep -c l2sp` da **0** en ese runtime.

**No fue una decisión.** El texto `"Cosine anchor ...: disabled."` que aparece en
`recipe_deviations` se autogenera del estado del flag (línea 218), no es una
declaración humana.

**Efecto medido del ancla**, pareado por semilla, las tres en la misma
dirección:

| | sin ancla | con ancla | Δ | p pareado |
|---|---:|---:|---:|---:|
| PAD | 0,6438 | 0,6174 | −0,0264 | 0,033 |
| HAM | 0,6020 | 0,5489 | −0,0531 | 0,003 |

**Panorama completo del ancla entre brazos**, verificado leyendo cada runtime:

| Brazos | Ancla |
|---|---|
| baseline, VICReg, Barlow, SimSiam-cb | pública, coseno 1.0 + L2-SP 1e-4 |
| rotation, DINO+iBOT | pública, coseno 1.0, sin L2-SP |
| masked-pixel | ninguna, declarado |
| MoCo-v3 | tras flag, apagada por default |

---

## 7. Calidad de las máscaras de segmentación

Teacher de referencia: brazo control semilla 42 del lote IMA++ 026-031, SHA-256
`f4fcee05cd4e4f884d31bb6a9bc08fc7225817d2529c8fa22eb1b2ab261462f4`. Pool de
entrenamiento v3 `source-disjoint-003`, 34.115 registros, **solo ISIC2019 e
ISIC2020**.

| Referencia | Dice |
|---|---:|
| ISIC2018 (2.594 máscaras expertas) | 0,8320 declarado; 0,831938 en reproducción independiente |
| PH2 validación (39 casos) | 0,9375 declarado |
| **PAD-UFES-20** | **no medido** |
| Cota humana IMA++ contra consenso STAPLE | 0,8932 [0,8881; 0,8982] |
| Cota humana pareada entre anotadores | 0,7948 [0,7853; 0,8040] |

**El Dice sobre PAD no es medible hoy.** Ninguna cohorte de fotografía clínica
disponible tiene máscaras expertas: PAD contiene solo `images/` y
`metadata.csv`; DDI solo PNG y metadatos.

**Caracterización indirecta** sobre 36.282 máscaras (1.134 PAD + 1.528 HAM +
33.620 pool):

| | KS del área contra el pool | fragmentación significativa |
|---|---:|---:|
| PAD | 0,051 | 41,0 % |
| HAM | 0,148 | 9,3 % |
| pool (en dominio) | referencia | 12,6 % |

El área de PAD es indistinguible de su dominio de entrenamiento; el eje
desplazado es la topología. El pelo no lo explica: condicionando a pelo < 5 %,
PAD sigue 3,0× por encima del pool.

**Reparación medida contra verdad de campo (ISIC2018):** quedarse con el
componente mayor **empeora** el Dice, −0,0056 IC95 [−0,0090; −0,0023], que
excluye cero; sobre el subconjunto fragmentado, −0,0334. Abstenerse sube el Dice
retenido de 0,8319 [0,8244; 0,8393] a 0,8818 [0,8763; 0,8871], intervalos que no
se solapan, al costo de 16,8 % de cobertura en ISIC2018 y 41,0 % en PAD.

**Revisión visual ciega: no realizada.**

---

## 8. Implementación del término de consistencia tonal

**Pérdida.** Distancia coseno entre la representación de la vista original y la
de la vista transformada, con el original separado del gradiente.

**Peso.** `tone_consistency_weight`. Dosis probadas: **1,0 y 0,1**.

**Constantes verificadas en `src/dermssl/tone_augment_lab.py`:**

| Constante | Valor | Línea |
|---|---:|---|
| `MAX_ABS_ITA_DELTA` | 25.0 | 89 |
| `L_PER_ITA_DEGREE` | 0.12 | 83 |
| `DEFAULT_FEATHER_SIGMA` | 2.0 | 94 |

Desplazamiento por canal: `delta_b = applied_delta × B_PER_ITA_DEGREE` (0,5) y
`delta_l = −applied_delta × 0,12` (líneas 224-225). El anillo de protección es
un desvanecimiento gaussiano con sigma 2,0 que vale 1 en piel profunda y
**exactamente 0 sobre cada píxel de lesión**, aplicado después del desenfoque
(`_blend_weight`, líneas 133-149).

**Parámetro nominal aplicado** (semilla 42): media absoluta 12,4706, máximo
absoluto 24,99995, `capped` = 0.

**Desplazamiento realizado**, y difiere por semilla tonal:

| Semilla | `delta_l_realized_mean` | `delta_b_realized_mean` | `delta_l_abs_max` | `delta_b_abs_max` |
|---|---:|---:|---:|---:|
| s42 | +0,010634 | −0,068755 | 3,1647 | 12,5408 |
| s43 | +0,031875 | −0,150426 | 3,1750 | 12,9280 |
| s44 | +0,021918 | −0,115460 | 3,2225 | 12,4995 |

Las medias con signo están cerca de cero porque el sorteo del signo es
simétrico. **La media absoluta realizada por píxel no está medida**; el
manifiesto no la reporta.

**Cobertura.** 34.315 de 34.754 transformadas (98,74 %). Fallbacks: 421 por
máscara inelegible, 18 por área degenerada. Inversión de signo en b\*: 24.276
imágenes (70 %). Recorte de gama: 8.489 imágenes (24 %).

**Condiciones probadas.** Peso 1,0 con constancia de color; peso 0,1 con
constancia; peso 1,0 sin constancia. Las tres sobre SimSiam, semilla 42
únicamente.

**Procedencia.** Manifiesto consumido
`~/work/tone-mirror-20261103/full/tone_s42/tone_transform_manifest.pool34754.json`,
SHA-256 `6bc03227ea675127ed434b378ee02aa16d2e7cea60824dcd27dbc71a22815887`.
Existen tres archivos con ese mismo nombre, uno por semilla tonal, con valores
distintos; el SHA desambigua.

---

## 9. Recursos

**GPU disponible.** 2× NVIDIA RTX PRO 4000 Blackwell, 24.467 MiB cada una, en el
pod UNABIA. Compartidas con otras líneas del proyecto.

**Tiempos medidos de preentrenamiento** (6.000 pasos, batch 16, `num_workers=0`):

| Configuración | GPU-h |
|---|---:|
| MoCo-v3 | 0,216–0,220 |
| MoCo-v3 con ancla | 0,2637 |
| VICReg | 1,304 |
| Barlow Twins | 1,312 |
| SimSiam control | 1,198 |
| SimSiam con vista tonal | 1,795–1,799 |

Reloj de pared observado para la corrida tonal sin constancia: aproximadamente
103 minutos.

**Restricción del entorno.** `/dev/shm` del pod son 64 MB, lo que obliga a
`num_workers=0`. Medido: W=0 es el doble de rápido que W=1. Cambiar
`num_workers` altera el flujo de RNG de aumentación y por tanto qué recortes se
dibujan; cualquier acreditación de paridad hecha con otro valor debe rehacerse.

**Tiempo hasta la entrega: no sé la fecha exacta.** El dato disponible es que la
entrega es la semana siguiente al 2026-11-05.

---

## Anexo: límites de cobertura de este documento

- **No medido:** macro-F1 de los objetivos SSL sobre DDI; macro-F1 por grupo de
  Fitzpatrick en DDI; Dice del teacher 026 sobre PAD; media absoluta realizada
  por píxel del desplazamiento tonal; revisión visual ciega de máscaras;
  agrupación por paciente en DDI.
- **No aplicado:** corrección por comparaciones múltiples.
- **No revisado en este documento:** histórico v7, aplicación desplegada,
  métodos de segmentación v8 distintos del teacher 026, extensiones
  semisupervisadas.
- **Protocolos no comparables entre sí:** el protocolo v7 (PAD completo, 1.141
  imágenes, 3 clases, lectura zero-shot) y el de la campaña v3 (PAD
  `target_adapt`, 1.134 imágenes, 6 clases, validación cruzada anidada,
  naturaleza transductiva). Sus cifras no se mezclan en una misma tabla.
- **Carácter de la evaluación sobre PAD:** transductiva. Las 1.134 fotografías
  usadas para medir integran también el pool de preentrenamiento sin etiquetas.
