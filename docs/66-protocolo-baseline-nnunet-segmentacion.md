# 66 — Protocolo preregistrado: baseline nnU-Net para la segmentación dual (dermatoscopia + foto clínica)

**Estado:** preregistro, versión 2 (2026-12-14; la versión 1 es del 2026-12-12, ver sección 12). Congelado **antes** de cualquier entrenamiento o
evaluación de nnU-Net. Cualquier cambio posterior se registra en la sección 12 (desviaciones) con
fecha y motivo, sin reescribir este texto.

**Propósito.** El artículo candidato (revista *Computers in Biology and Medicine*, ver memoria del
proyecto) rechaza de entrada los trabajos de segmentación que carecen de una comparación contra
métodos reales del estado del arte o que tienen una división de datos poco clara. Este protocolo
agrega el baseline que falta, nnU-Net, bajo **el mismo presupuesto de etiquetas, las mismas
particiones congeladas y la misma métrica por imagen** que los métodos propios ya medidos.

## 1. Pregunta

¿Los segmentadores propios (DINOv2-DPT unificado 50/50 y sus variantes semisupervisadas) superan,
igualan o quedan por debajo de nnU-Net v2 entrenado con exactamente las mismas imágenes etiquetadas?

Fundamento: Isensee et al. (2024) mostraron que la mayoría de los métodos nuevos no supera a un
nnU-Net bien configurado cuando la validación es rigurosa; por eso nnU-Net es el baseline exigible
y no uno opcional.

## 2. Corridas de comparación (ya existentes, no se reentrenan)

| Id | Método | Etiquetas | Fuente de predicciones por imagen |
|---|---|---|---|
| U-FULL | DINOv2-DPT unificado 50/50, supervisado | 156 PH2 + 1.485 PAD | `resultados/segmentacion/v8/unified_50_50_protocol_a/seed_{42,43,44}/` en la copia local (**no versionado**: lo tapa la regla `*.csv` del `.gitignore`; las 6 copias locales coinciden byte a byte con las de Drive, verificado el 2026-12-14) |
| U-1/8-C | Control 1/8, supervisado | 156 PH2 + 189 PAD | Drive `tisage_clinical_v8_results`, brazo `sup_1_8_control` (no versionado) |
| U-1/8-UM | UniMatch-V2 50/50 | 156 PH2 + 189 PAD + no etiquetadas | Drive, brazo `unimatch_50_50` (no versionado) |
| U-1/8-TS | TiSage-DermLIP 50/50 | 156 PH2 + 189 PAD + no etiquetadas | Drive, brazo `tisage_dermlip_50_50` (no versionado) |

La arquitectura DINOv2-DPT y el marco semisupervisado de U-1/8-TS provienen del repositorio oficial
de TiSage (`carlosh93/TiSage`, licencia MIT; Sanchez, Hinojosa et al. 2026), que el lanzador clona
y usa sin modificar el modelo. Las predicciones por imagen de los tres brazos 1/8 están en Drive en
`unified_50_50_semisup_1_8/<brazo>/seed_{42,43,44}/`, verificadas el 2026-12-12.

Las cifras resumen de estas corridas están en `docs/tablas_latex/tab_segmentacion_benchmarks.tex`
y en `resultados/segmentacion/v8/unified_50_50_semisup_1_8/unified_semisup_all_arms_summary.json`.
Este protocolo **no las corrige ni las recalcula**: las usa como lado A de cada contraste.

## 3. Datos y particiones (congeladas, reutilizadas)

| Conjunto | Uso | n | Agrupamiento | Referencia |
|---|---|---:|---|---|
| PH2, partición `train` | entrenamiento | 156 | `case_group_id` | Mendonça et al. 2013; `ph2_156_39_manifest.json` |
| PH2, partición `val` | **no se usa** en nnU-Net | 39 | — | idem |
| PAD-UFES-20, `train`, régimen `full` | entrenamiento N-FULL | 1.485 imágenes / 919 pacientes | `patient_id` | `regimes.json["full"]` |
| PAD-UFES-20, `train`, régimen `1_8` | entrenamiento N-1/8 | 189 imágenes / 116 pacientes | `patient_id` | `regimes.json["1_8"]` |
| PAD-UFES-20, `test` | **evaluación primaria** | 313 imágenes / 184 pacientes | `patient_id` | `pad_ufes_valid_splits.csv` |
| ISIC 2018 Task 1 (training oficial) | evaluación secundaria, cero-shot | 2.594 | imagen | Codella et al. 2019 |

**Integridad verificada el 2026-12-12 sobre las copias locales** (no versionadas: las tapa el `.gitignore`) (`regimes.json` y los CSV
de predicciones de U-FULL): en los cuatro regímenes, cero imágenes y cero pacientes compartidos
entre etiquetadas y test; las etiquetadas de cada régimen son subconjunto de las de `full`. Los 313 casos de
test son idénticos en las tres semillas de U-FULL.

Controles que el notebook ejecuta antes de entrenar, y que detienen la corrida si fallan:

1. SHA-256 de `pad_ufes_valid_splits.csv` igual a
   `2fd695b7735b19ec212b04730b6746a19f277e2122398ed3a152fd413d0dd880` (el mismo valor que exige el
   lanzador de las corridas de comparación).
2. SHA-256 de los ZIP oficiales de ISIC 2018 (entrada `80f98572…`, máscaras `99f8b2bb…`).
3. SHA-256 de cada imagen y máscara de PH2 contra su manifiesto.
4. MD5 del ZIP de máscaras de Zenodo 16535327 contra el publicado (`d7b5458e…`).
5. Cero solapamiento de `patient_id` entre entrenamiento y test, recalculado.
6. Los 313 `img_id` de test coinciden exactamente con los de los CSV del lado A.

**Limitaciones de los datos que se declaran en el artículo:**

- **Las máscaras de PAD-UFES-20 no son de expertos.** El registro de Zenodo 16535327 indica que las
  trazaron estudiantes de primer año de ciencia de datos bajo supervisión docente (Pedersen et al.
  2025). La métrica clínica mide acuerdo con esa referencia, no con un dermatólogo.
- Las imágenes de PAD provienen del espejo de Hugging Face `SalmaneExploring/pad-ufes-20`. La
  equivalencia byte a byte con el depósito oficial de Mendeley no está verificada.
- En ISIC 2018 la independencia por paciente no está acreditada
  (`patient_independence_accredited=false`); allí la unidad de remuestreo es la imagen.

## 4. Brazos nnU-Net (nuevos)

| Id | Entrenamiento | Se compara con |
|---|---|---|
| N-FULL | 156 PH2 `train` + 1.485 PAD `full` | U-FULL |
| N-1/8 | 156 PH2 `train` + 189 PAD `1_8` | U-1/8-C, U-1/8-UM, U-1/8-TS |

Configuración fija:

- nnU-Net v2 (Isensee et al. 2021), configuración `2d`, entrenador por defecto, **fold `0` de un
  `splits_final.json` propio** (versión 2 del protocolo; ver la desviación del 2026-12-14):
  entrenamiento = las etiquetadas del régimen; **validación retenida** = PAD `val` + PH2 `val` (39),
  las mismas particiones que el lado A usó para elegir checkpoint. nnU-Net no toma gradiente de la
  validación, así que el presupuesto de etiquetas es idéntico al del lado A. La validación es
  disjunta por paciente del entrenamiento y del test (verificado en `prepare`).
- **Checkpoint:** se predice la validación con `checkpoint_final` y con `checkpoint_best` y se usa
  para el test el de mayor Dice medio **en validación** (empate: final). Es el mismo principio que
  el lado A: seleccionar en validación, nunca en test.
- Entrada RGB como imagen natural (`NaturalImage2DIO`, `.png`). Etiquetas 0 = fondo, 1 = lesión,
  máscara binarizada con umbral `> 127`, igual que el evaluador del lado A.
- **Redimensionado previo:** cada imagen y máscara se lleva a lado mayor 512 px conservando el
  aspecto (bilineal para imagen, vecino más próximo para máscara). El lado A infiere a lado mayor
  448. Se declara como diferencia de diseño, no se iguala porque nnU-Net planifica su propio
  tamaño de parche.
- **Sin TTA** en la predicción (`--disable_tta`), porque el lado A no la usa.
- La predicción guarda probabilidades; la probabilidad de lesión se lleva a la resolución original
  con interpolación bilineal y se umbraliza en `>= 0.5`, exactamente como `predict_native_aspect`
  del lado A.
- **Tres repeticiones independientes** por brazo. nnU-Net v2 no expone una semilla; cada repetición
  se entrena en un directorio de resultados propio y se reporta por separado.

**Regla de épocas, fijada ahora:** se corre primero un piloto de 5 épocas en N-1/8 y se mide el
tiempo mediano por época (épocas 2–5). Si la proyección de las 6 corridas con 1.000 épocas (valor
por defecto de nnU-Net) cabe en el 85 % del presupuesto de unidades de cómputo disponible, se usan
1.000 épocas; si no, se usan **250 épocas para todas** (`nnUNetTrainer_250epochs`). La decisión se
toma con el tiempo del piloto, nunca con una métrica de evaluación, y se registra en la sección 12.

### 4b. ¿El modelo aprende? Convergencia, sobreajuste y piso trivial (versión 2)

Todo esto se calcula sobre la **validación retenida** o sin etiquetas; ninguna decisión usa el test.

- **Curvas de aprendizaje** por repetición, leídas del log de nnU-Net: pérdida de entrenamiento,
  pérdida de validación y pseudo-Dice de validación por época, con su media móvil exponencial
  (α = 0,9, la misma que usa nnU-Net).
- **Convergencia:** época en que la media móvil alcanza el 99 % y el 99,5 % de su máximo, y época
  del máximo. Responde "¿hacían falta 1.000 épocas?" de forma descriptiva.
- **Sobreajuste, dos señales separadas** (versión corregida el 2026-12-14; ver desviación 4):
  - *Sobreajuste del Dice* (`fail`): la media móvil del pseudo-Dice de validación alcanzó su pico
    **antes** de las últimas 50 épocas, y el promedio de esas 50 cae más de 0,01 por debajo del pico.
  - *Divergencia de calibración* (`warn`): la pérdida de validación de las últimas 50 épocas supera
    en más de 0,02 a su mínimo alcanzado antes de ese tramo, mientras la pérdida de entrenamiento
    sigue mejorando. No invalida el Dice, que se elige en validación, pero sí las probabilidades que
    usan las compuertas por entropía.
  - Con menos de 100 épocas el veredicto es "insuficiente": nunca sí ni no.
- **Piso trivial:** una elipse centrada con el área media de las máscaras de entrenamiento y un
  umbral de Otsu sobre la luminancia. Un segmentador que aprende tiene que superarlos con holgura
  en validación y en test.

### 4c. Evaluación inspirada en la metrología (secundaria, descriptiva)

Tomada de un sistema de medición de baches con segmentación de instancias, cuya lógica de
evaluación se traslada así:

| Idea | Qué se mide aquí |
|---|---|
| Invarianza: el área métrica se mantiene (CV 3,5 %) mientras el área en píxeles crece | Prueba **sin etiquetas** sobre el test clínico (repetición 1): espejo, giro de 90°, brillo ×0,8, gamma 1,5, zoom 0,8 y 1,2. La predicción se lleva al marco original y se mide el Dice de consistencia contra la predicción base y el CV del área relativa |
| Propagación de incertidumbre de primer orden | Área esperada E[A] = Σpᵢ y Var[A] = Σpᵢ(1−pᵢ), suponiendo píxeles independientes; se verifica empíricamente qué fracción de imágenes tiene el error de área dentro de ±2σ, sin suponer que la cota es correcta |
| Dominio validado y compuertas que no reportan fuera de él | Compuertas sin etiqueta (entropía media, fracción incierta, fragmentación, contacto con el borde, inestabilidad ante las transformaciones) evaluadas con curvas de cobertura contra Dice y correlación de Spearman con el Dice |

Además se reporta el Dice por diagnóstico, región anatómica, anatomía difícil y tercil de tamaño
de lesión, los 20 peores casos, y se guardan las máscaras predichas para revisión visual.

### 4e. Dominio: dermatoscopia frente a foto de celular (fijado el 2026-12-14, antes de cualquier resultado de test)

El segmentador tiene que funcionar en los dos dominios, así que cada número se reporta por dominio:

- **Validación por dominio.** La validación retenida tiene 295 fotos de celular (PAD) y 39
  dermatoscopias (PH2), así que la curva y la elección de checkpoint pesan 88 % celular. La
  auditoría reporta además el Dice de validación de cada dominio contra **su propio** piso de
  elipse, y marca `fail` si alguno de los dos no lo supera por al menos 0,05.
- **Test por dominio.** Test primario de celular (PAD, 313) y test secundario de dermatoscopia
  (ISIC 2018, 2.594). No se reporta un Dice mezclando los dos.
- **Dilución de dominio (secundario, preregistrado).** N-FULL entrena con 1.485 fotos de celular y
  156 dermatoscopias (90/10), y N-1/8 con 189 y 156 (55/45). nnU-Net muestrea casos de forma
  uniforme, mientras que el lado A usa muestreo 50/50 por dominio. Se contrasta el Dice de ISIC 2018
  de N-FULL contra el de N-1/8 (pareado por imagen, bootstrap por imagen). Si N-FULL es peor en
  dermatoscopia teniendo más etiquetas, hay dilución de dominio, y esa diferencia de muestreo entra
  como explicación en la comparación C1.
- **Limitación declarada.** El test de celular viene de la misma fuente que el entrenamiento (PAD:
  mismo programa y protocolo de captura, con pacientes separados). La generalización a otro teléfono
  u otra clínica **no está medida**. Hace falta un banco externo de foto clínica con máscaras;
  todavía no se identificó ni se verificó ninguno.

### 4g. ¿La meseta del Dice de validación es un error? (diagnóstico del 2026-12-14, sin usar el test)

En la repetición de Colab el pseudo-Dice de validación se aplanó cerca de 0,73–0,74 desde la época
20. Antes de aceptarlo se descartaron errores de procesamiento sobre los 679 casos de N-1/8:
etiquetas solo {0, 1}; cero desajustes de tamaño entre imagen y máscara; IoU mínimo 0,946 (media
0,996) entre la etiqueta reducida y la máscara original; y, en 97 casos preprocesados, etiqueta
idéntica y canales en el orden correcto. La normalización (z-score por canal) es la que usa el
ejemplo RGB oficial de nnU-Net (Dataset120_RoadSegmentation).

El promedio mezcla dos dominios muy distintos. Dice por imagen en validación:

| Modelo | Foto clínica PAD (n = 295) | Dermatoscopia PH2 (n = 39) |
|---|---:|---:|
| Elipse ciega | 0,563 | 0,603 |
| nnU-Net N-1/8, solo 5 épocas (piloto) | 0,697 | 0,926 |
| DPT, control 1/8 (3 semillas) | 0,756–0,763 | 0,941–0,946 |
| DPT, UniMatch-V2 1/8 (3 semillas) | 0,759–0,762 | 0,947–0,949 |
| DPT, U-FULL con 1.485 etiquetas (3 semillas) | 0,771–0,776 | 0,949–0,950 |

En dermatoscopia el mismo modelo converge a valores altos; la meseta es del dominio clínico y
aparece también en otra arquitectura. Pasar de 189 a 1.485 etiquetas clínicas le aporta al DPT cerca
de 0,015. Es **compatible** con un límite impuesto por la referencia, trazada por personas no
expertas (Pedersen et al. 2025), pero no lo demuestra: no hay segundas anotaciones de PAD con las
que medirlo. En una lámina de 20 casos ordenados por Dice se observan referencias que no cubren la
lesión visible y también errores del modelo, sobre todo por tinta de marcador quirúrgico. Es una
impresión visual de una persona no experta, no una medición. Como referencia externa, en
dermatoscopia el Dice medio entre pares de anotadores es 0,781 (IMA++, arXiv 2512.21472, tabla IV).

**Corrección.** La sección 4d afirma que el pseudo-Dice sobreestima el Dice por imagen. En este
piloto no ocurrió: 0,72 de pseudo-Dice contra 0,724 de media por imagen. El control se mantiene
como advertencia, sin suponer el signo.

### 4f. Test externo de foto clínica: DDI con máscaras FEDD (planificado el 2026-12-14; todavía no se corrió)

Cubre la limitación de la sección 4e (un test de celular de la misma fuente que el entrenamiento).

- **Datos.** Las imágenes de DDI (Daneshjou et al. 2022; 656 fotos clínicas de 570 pacientes,
  Stanford, fototipos I–VI anotados por dermatólogos, diagnóstico por biopsia) se descargan del
  portal Stanford AIMI bajo su acuerdo de uso para investigación. Las máscaras vienen del
  repositorio de FEDD (Carrión y Norouzi, arXiv 2307.11654): **333 máscaras distintas**, contadas
  el 2026-12-14 con la API de GitHub (el paper declara 378), en 5 clases. Se usa
  `lesión (1)` contra el resto. Ninguna imagen de DDI entra al entrenamiento ni a la validación.
- **Conjunto.** Las 333 imágenes con máscara. Además se reporta aparte el subconjunto de test de
  FEDD (198: 59 de piel oscura, 80 media, 59 clara), para que sea comparable con su paper.
- **Métricas.** Las mismas de la sección 5, el piso de la elipse calculado sobre DDI, y el Dice por
  banda de fototipo (I–II, III–IV, V–VI). La brecha entre bandas se estima con bootstrap pareado
  por imagen, porque la agrupación por paciente de DDI no está verificada.
- **Lectura.** Descriptiva. Ningún contraste primario cambia. El objetivo es medir si la
  segmentación generaliza a otra institución y si cae en piel oscura.
- **Geometría (verificada el 2026-12-14, antes de predecir sobre DDI).** Las 333 máscaras miden
  256×256 y corresponden a la foto completa **estirada**, no recortada ni con relleno: es la
  hipótesis con mejor ajuste de bordes en el 98,1 % de las 259 fotos no cuadradas (contraste de
  borde 6,62, contra 2,48 y 2,60). Se llevan al tamaño original por vecino más próximo. No hay
  copias contradictorias ni máscaras sin lesión. Por fototipo: 104 (I–II), 125 (III–IV) y 104 (V–VI).
- **Dos condiciones, fijadas antes de predecir.** En DDI la lesión ocupa una mediana del 0,6 % de
  la foto, un orden de magnitud menos que en PAD, así que la foto completa mezcla el cambio de
  institución con el de encuadre.
  - *Foto completa:* uso sin asistencia.
  - *Encuadre asistido:* recorte cuadrado alrededor de la lesión de referencia, con lado elegido para
    que la lesión ocupe la mediana de área de las máscaras de entrenamiento de PAD, recortado a los
    bordes de la foto y con el centro desplazado al azar hasta un 15 % del lado (semilla 20261214).
    Imita a una persona que encuadra la lesión. Usa la referencia para ubicar el recorte, por lo que
    **no** es un resultado automático y se rotula siempre así.
  - El piso de la elipse se calcula en cada condición por separado.
  - La comparación por fototipo se lee en el encuadre asistido; en la foto completa la confunde el
    tamaño relativo de la lesión.
- **Limitaciones declaradas.** Las máscaras de FEDD tuvieron una revisión secundaria de calidad,
  pero no está documentada la validación por un dermatólogo. El repositorio no tiene licencia
  explícita: se cita y, antes de publicar, se consulta al autor. DDI es foto clínica, no
  estrictamente de celular.

### 4d. Auditoría crítica de cada corrida (fijada el 2026-12-14, antes de cualquier resultado de test)

Ninguna cifra de test de una repetición se usa sin pasar estos controles
(`nnunet_baseline.py audit`). Cada control reporta su valor medido y su estado; un `fail` excluye
la repetición hasta explicarlo.

| Control | Regla | Por qué |
|---|---|---|
| Aprende más allá del sesgo de centrado | Dice de validación − Dice de la elipse ciega ≥ 0,05 | La elipse centrada logra 0,517 en el test clínico y 0,568 en validación (medido el 2026-12-14) |
| Sin firma de sobreajuste | Regla de la sección 4b | — |
| El pseudo-Dice del log no engaña (advertencia) | pseudo-Dice EMA − Dice de validación por imagen ≤ 0,05 | El pseudo-Dice de nnU-Net se calcula sobre parches con sobremuestreo de lesión y agregando tp/fp/fn de todo el lote, así que sobreestima el Dice por imagen |
| Sin predicciones degeneradas | vacías ≤ 2 %, más de 90 % del cuadro ≤ 1 % | — |
| Área sin sesgo (advertencia) | mediana del área predicha / área de referencia entre 0,8 y 1,25 | — |
| Referencias no vacías | 0 máscaras de referencia vacías | Dice = 1 en vacío contra vacío inflaría la media |
| Test no sospechosamente mejor que validación | Dice de test − Dice de validación ≤ 0,05 | Un salto así es la firma de una fuga |
| Test no muy por debajo de validación (advertencia) | caída ≤ 0,10 | Si cae más, hay un corrimiento de distribución que hay que explicar |
| Estabilidad entre repeticiones | CV del Dice de test entre las 3 ≤ 2 % | — |

**Cómo se reporta el Dice (para no inflarlo):** media de los Dice por imagen, nunca un Dice global
con tp/fp/fn sumados de todas las imágenes, que pondera por área y favorece las lesiones grandes
(en el DPT unificado, 0,778 ponderado contra 0,743 por imagen). Siempre junto al piso de la elipse
y desglosado por tercil de tamaño. Las cifras de la literatura de ISIC 2018 que usan el Jaccard
con umbral del desafío (IoU < 0,65 cuenta como 0) no son comparables con estas.

**Aplicado al comparador el 2026-12-14** (DPT unificado, 3 semillas, CSV locales idénticos a los de Drive):
- Predicciones vacías: 0,32 % en clínica y ≤ 0,04 % en ISIC. Más de 90 % del cuadro: 0.
- Área mediana predicha/referencia: 1,05–1,06 en clínica y 0,90–0,92 en ISIC.
- Referencias vacías: 0.
- CV entre semillas: 0,28 % en clínica y 0,40 % en ISIC.

Pasa todos los controles que no requieren su validación por imagen, que no está versionada.

## 5. Métricas

Por imagen, con la misma función que el lado A (`seg_metrics` de
`scripts/train_unified_dpt_segmenter.py`; la paridad está cubierta por un test):

- **Primaria:** Dice. Si la predicción y la referencia están vacías, Dice = 1.
- Secundarias: IoU, sensibilidad, especificidad, precisión, porcentaje de imágenes con Dice < 0,20
  y conteo de imágenes sin solapamiento.
- Estratos clínicos preespecificados: anatomía difícil (`is_hard_region == 1`, n = 113) y piel plana
  (n = 200), con la misma definición que el lado A.

**Costo de despliegue (secundario, descriptivo).** El DPT unificado no se desplegó en VERA por
latencia: según su manifiesto de release, 704,8 ms por imagen en CPU (ONNX Runtime, Xeon de Colab)
y 39,7 ms en una GPU L4, con 97,2 M de parámetros. Para nnU-Net se reporta el número de parámetros
y el tiempo de pared por imagen de `nnUNetv2_predict -device cpu` sobre las primeras 50 imágenes del
test clínico, en el mismo tipo de máquina. Son runtimes distintos (PyTorch contra ONNX Runtime) y el
tiempo de nnU-Net incluye la carga del modelo; la comparación es orientativa y no entra en los
contrastes.

**El 026 no es el lado A.** El teacher 026 fue el segmentador de VERA, pero su Dice clínico es 0,584
contra 0,741 del DPT unificado. Los resultados medidos solo sobre el 026, como la abstención por
fragmentación, no se trasladan al artículo sin volver a medirlos sobre el DPT unificado.

Siguiendo a Maier-Hein et al. (2024), una métrica de solapamiento sola no captura el error de
contorno. Las predicciones del lado A no conservan sus máscaras, así que una métrica de contorno no
se puede parear; se declara como limitación.

## 6. Contrastes y estadística

Para cada brazo y cada imagen se promedia el Dice de las tres repeticiones o semillas. El contraste
es `Δ = Dice(lado A) − Dice(nnU-Net)` por imagen.

- **Test clínico:** bootstrap pareado **agrupado por `patient_id`** (184 grupos), 10.000 remuestreos,
  semilla 20261212, IC95 por percentiles. Se remuestrean pacientes completos, porque varias imágenes
  de un mismo paciente no son observaciones independientes. El lado A reportó IC por imagen; aquí
  se corrige.
- **ISIC 2018:** bootstrap pareado por imagen, mismos parámetros, con la limitación de la sección 3.
- Valor p bilateral del bootstrap: `2·min(P(Δ* ≤ 0), P(Δ* ≥ 0))`.

**Contrastes primarios (dos), sobre el test clínico, con corrección de Holm:**

- **C1:** U-FULL contra N-FULL.
- **C2:** U-1/8-UM contra N-1/8.

Todo lo demás es secundario o exploratorio y se reporta sin corrección, marcado como tal: U-1/8-C y
U-1/8-TS contra N-1/8, todos los contrastes en ISIC 2018, los estratos clínicos, las métricas
secundarias, y el teacher 026 (un solo checkpoint, predicciones en
`eval_baselines/teacher026_v10_4_1_pad_test313.csv`) contra N-FULL, como contexto del segmentador
que estuvo en VERA.

**Reglas de lectura, fijadas antes de ver resultados:**

- Superioridad del lado A: el límite inferior del IC95 de Δ es mayor que 0 y C sobrevive a Holm.
- Inferioridad del lado A: el límite superior del IC95 es menor que 0.
- Equivalencia práctica: el IC95 completo cae dentro de ±0,02 de Dice.
- Cualquier otro caso: no concluyente, y se reporta así.

## 7. Presupuesto y control de ejecución

- Plataforma: Google Colab con el plan de la usuaria (200 unidades de cómputo al mes, según la
  captura del 2026-12-12). Las unidades por hora dependen de la GPU y se leen del panel de recursos
  de Colab; el notebook las pide como dato y no las supone.
- Orden de corrida: piloto → N-1/8 (3 repeticiones) → N-FULL (3 repeticiones). Si el presupuesto no
  alcanza para N-FULL, se reporta N-1/8 completo y N-FULL queda pendiente; no se mezclan brazos con
  distinto número de repeticiones en un mismo contraste.
- Cada repetición terminada se copia a Drive con su recibo antes de lanzar la siguiente.

## 8. Lo que este protocolo no hace

- No reentrena ni reevalúa el lado A.
- No usa la partición de validación clínica ni la de PH2 en nnU-Net.
- No toca el clasificador ni la línea de tono.
- No evalúa SAM/MedSAM, excluidos por una regla previa del proyecto.

## 9. Trazabilidad

Cada repetición escribe un `receipt.json` con: commit del repositorio, versión de `nnunetv2` y de
PyTorch, GPU, entrenador y épocas, hashes de las particiones, lista de identificadores de
entrenamiento, duración y estado. Los CSV de predicciones por imagen usan las mismas columnas que
los del lado A.

Código: `src/dermssl/segmentation_baselines/nnunet_protocol.py` (lógica probada),
`scripts/nnunet_baseline.py` (CLI) y `notebooks/colab/nnunet_baseline_segmentacion.ipynb`
(orquestación). Tests: `tests/test_nnunet_protocol.py`.

## 10. Lista de verificación de reporte

El artículo se redacta contra CLAIM 2024 (Tejani et al. 2024): datos y particiones (secciones 3–4),
referencia y su calidad (sección 3), métricas e intervalos (secciones 5–6), baseline (sección 4) y
disponibilidad del código (sección 9).

## 11. Referencias

- Codella N, Rotemberg V, Tschandl P, et al. *Skin Lesion Analysis Toward Melanoma Detection 2018:
  A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* arXiv:1902.03368, 2019.
- Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. *nnU-Net: a self-configuring method
  for deep learning-based biomedical image segmentation.* Nature Methods 18(2):203–211, 2021.
  doi:10.1038/s41592-020-01008-z.
- Isensee F, Wald T, Ulrich C, et al. *nnU-Net Revisited: A Call for Rigorous Validation in 3D
  Medical Image Segmentation.* MICCAI 2024, LNCS 15009:488–498. doi:10.1007/978-3-031-72114-4_47.
- Maier-Hein L, Reinke A, Godau P, et al. *Metrics reloaded: recommendations for image analysis
  validation.* Nature Methods 21(2):195–212, 2024. doi:10.1038/s41592-023-02151-z.
- Mendonça T, Ferreira PM, Marques JS, Marçal ARS, Rozeira J. *PH² — A dermoscopic image database
  for research and benchmarking.* IEEE EMBC 2013:5437–5440. doi:10.1109/EMBC.2013.6610779.
- Pacheco AGC, Lima GR, Salomão AS, et al. *PAD-UFES-20: A skin lesion dataset composed of patient
  data and clinical images collected from smartphones.* Data in Brief 32:106221, 2020.
  doi:10.1016/j.dib.2020.106221.
- Pedersen et al. *Robustness and sex differences in skin cancer detection: logistic regression vs
  CNNs.* arXiv:2504.11415, 2025. Máscaras: Cheplygina V. *Segmentations of lesions from the
  PAD-UFES-20 dataset.* Zenodo 16535327, 2025, CC BY 4.0.
- Sanchez K, Hinojosa C, Ávila Álvarez AA, et al. *LUTSeg: A Longitudinal Multi-Expert Dataset for
  Ulcer Tissue Segmentation.* Eleventh ISIC Skin Image Analysis Workshop at MICCAI, 2026
  (Spotlight). Código TiSage: https://github.com/carlosh93/TiSage. Referencia provisional según el
  repositorio; el DOI todavía no es público.
- Carrión H, Norouzi N. *FEDD — Fair, Efficient, and Diverse Diffusion-based Lesion Segmentation
  and Malignancy Classification.* arXiv:2307.11654, 2023. Máscaras:
  https://github.com/hectorcarrion/fedd (`ddi_labels/`).
- Daneshjou R, Vodrahalli K, Liang W, et al. *Disparities in dermatology AI performance on a
  diverse, curated clinical image set.* Science Advances, 2022.
- Tejani AS, Klontzas ME, Gatti AA, et al. *Checklist for Artificial Intelligence in Medical Imaging
  (CLAIM): 2024 Update.* Radiology: Artificial Intelligence 6(4):e240300, 2024.
  doi:10.1148/ryai.240300.
- Yang L, Zhao Z, Zhao H. *UniMatch V2: Pushing the Limit of Semi-Supervised Semantic
  Segmentation.* IEEE TPAMI 47(4):3031–3048, 2025. doi:10.1109/TPAMI.2025.3528453.

## 12. Desviaciones registradas

- 2026-12-12, antes de cualquier corrida: se agregaron la cita de TiSage, la ubicación exacta de
  los brazos 1/8 en Drive, la lectura secundaria de costo de despliegue y el contraste de contexto
  contra el teacher 026. No cambian los contrastes primarios, las métricas ni las reglas de lectura.
- 2026-12-14, aplicación de la regla de épocas (no es desviación). Colab Pro, NVIDIA L4 de 23 GB,
  commit `4885cc0`, nnU-Net 2.8.1, torch 2.14.1. Piloto de 5 épocas en N-1/8: 171,13 s la primera
  y 57,89 · 57,43 · 57,46 · 57,47 s las siguientes; mediana 57,465 s. Con 2,73 unidades por hora
  (leídas del panel, sin confirmar que correspondan a la L4) y 420 disponibles: 1.000 épocas
  proyectan 269,7 unidades frente a un límite de 357, así que se eligen **1.000 épocas**
  (`nnUNetTrainer`). El "Mean Validation Dice" que imprime el piloto se calcula sobre las imágenes
  de entrenamiento (fold `all`) y no es un resultado. Lo que la regla no contempló: cada corrida
  dura unas 16 h de reloj y las seis unos 4 días, con reanudaciones por corte de sesión. La
  usuaria eligió mantener 1.000 épocas antes de ver cualquier resultado de test.
- **2026-12-14, desviación 2 (versión 2 del protocolo), antes de cualquier resultado de test.** La
  versión 1 entrenaba con `fold all`, y en ese modo nnU-Net valida sobre las mismas imágenes de
  entrenamiento (`val_keys = tr_keys` en `nnUNetTrainer.do_split`). Verificado en la corrida: a
  la hora de entrenamiento, el "pseudo Dice de validación" ya marcaba 0,957, que es ajuste al
  conjunto de entrenamiento y no aprendizaje. Con eso no se podía saber dónde converge el modelo ni
  si sobreajusta. Se detuvo la repetición 1 de N-1/8 (~1 h de cómputo, guardada como
  `rep1_aborted_foldall`) y se pasó a `fold 0` con validación retenida por paciente (sección 4),
  selección de checkpoint en validación y los análisis de las secciones 4b y 4c. No cambian los
  conjuntos de entrenamiento ni de test, las métricas, los contrastes primarios ni las reglas de
  lectura. La decisión de 1.000 épocas se conserva: el tiempo por época se midió con la misma
  cantidad de iteraciones de validación (50 por época).
- **2026-12-14, desviación 3: 250 épocas, antes de cualquier resultado de test.** El piloto midió
  57,5 s por época en una máquina virtual de Colab. La corrida real de N-1/8 (repetición 1, en otra
  máquina virtual de la misma clase L4) midió **82,6 s** de mediana en 45 épocas. Con ese tiempo, la
  misma regla de la sección 4 proyecta 383,6 unidades para 1.000 épocas frente a un límite de 351,6
  (85 % de 413,6 disponibles), y 102,0 para 250, así que la regla elige **250 épocas**
  (`nnUNetTrainer_250epochs`). Se aplica en el notebook leyendo el log real
  (`epoch_decision_remeasured.json`), no a mano. La corrida de 1.000 épocas quedó guardada como
  `rep1_aborted_nnUNetTrainer`. Sus curvas, sobre la validación retenida, mostraban que el pseudo-Dice
  seguía subiendo despacio (0,707 → 0,734 de media entre las épocas 0–9 y 40–44), mientras la pérdida
  de validación estaba estancada desde la época 4 y la de entrenamiento seguía bajando (brecha de
  0,45): la primera señal de sobreajuste en la calibración. Las 6 repeticiones usan el mismo número
  de épocas.
- **2026-12-14, desviación 4: corrección de la regla de sobreajuste, antes de cualquier resultado
  de test.** Al leer las curvas en vivo (9 épocas de la corrida de 250), la regla original marcó
  "sobreajuste" sobre una curva que **subía**: comparaba el máximo de la media móvil con el promedio
  de "las últimas 50 épocas", que con menos de 50 épocas es la corrida entera, y la pérdida contra un
  mínimo que incluía las primeras épocas. Era un falso positivo por construcción. Se reemplazó por la
  versión de la sección 4b (caída medida después del pico, dos señales separadas y un mínimo de 100
  épocas), cubierta por tests de regresión. La auditoría recalcula la convergencia desde las curvas
  guardadas con la regla vigente, sin usar el resumen escrito durante la corrida.
- **2026-12-14, desviación 5: las corridas pasan al clúster UNABIA, antes de cualquier resultado de
  test.** Dos NVIDIA RTX PRO 4000 Blackwell de 24 GB, torch 2.11.0+cu128, nnU-Net 2.8.1. Las 6
  repeticiones corren desde cero en el mismo hardware; no se mezclan con las de Colab. Se mantienen
  las 250 épocas aunque ya no rija el presupuesto de Colab: cambiarlas después de ver curvas sería
  decidir a posteriori.
- **2026-12-14, corrección de una falla del lanzador, antes de que afectara a una corrida
  terminada.** El código buscaba checkpoints `.safetensors`, pero nnU-Net 2.8.1 escribe `.pth`. Al
  terminar el entrenamiento la predicción habría fallado, y un relanzamiento lo habría repetido
  desde cero. Ahora se detecta la extensión real (`find_checkpoint`, con test de regresión). Antes
  de las corridas definitivas se ejecuta una prueba de punta a punta con 5 épocas (`SMOKE=1`) que
  usa las imágenes de validación en lugar de las de test.
- **2026-12-14, desviación 6: adaptación de nnU-Net al contenedor de UNABIA.** La política AppArmor
  del contenedor prohíbe enviar señales entre procesos y `/dev/shm` tiene 64 MB; las dos cosas
  rompen nnU-Net 2.8.1 sin modificar. `cluster/nnunet_baseline/nnunet_entry.py` cierra los grupos de
  procesos en lugar de terminarlos, hace el aumento de datos con 3 hilos dentro del mismo proceso,
  predice en el modo secuencial propio de nnU-Net y omite la validación final interna, porque el
  protocolo evalúa la validación por su cuenta. No cambian los datos, las transformaciones, el
  muestreo ni la optimización. Como no se puede terminar un proceso, se detiene con un archivo
  `STOP`, que se consulta al final de cada época. Piloto con las dos GPUs a la vez: unos 44 s por
  época, contra 82,6 s en Colab. El piso de la elipse calculado en el clúster coincide dígito a
  dígito con el de Colab en validación (0,56783) y en el test clínico (0,51654).
- **2026-12-14, auditoría independiente de las particiones** (sin usar el módulo del protocolo).
  PAD: 1.485 imágenes / 919 pacientes de entrenamiento, 295 / 184 de validación y 313 / 184 de
  test, con cero pacientes compartidos. Cero archivos idénticos y cero casi duplicados (dHash de
  256 bits, distancia ≤ 20) entre particiones sobre 4.882 imágenes de PAD, PH2 e ISIC 2018. Control
  positivo del detector: 53 de 53 copias reducidas y recomprimidas detectadas; la distancia mínima
  entre pacientes distintos en una muestra de 200 imágenes fue 30.
- Prepare N-1/8 verificado en Colab: 345 de entrenamiento (189 PAD + 156 PH2), 2.907 de
  evaluación (313 + 2.594), cero solapamiento de imágenes y de grupos, `verify_dataset_integrity`
  sin errores, y todos los hashes de datos coincidentes.

## 13. Resultados (2026-12-14)

Las secciones anteriores son el preregistro y no se reescribieron. Las 6 repeticiones terminaron en
UNABIA sin errores. Artefactos: `resultados/segmentacion/v8/nnunet_baseline_20261214/`
(`contrasts_dice.json`, sha256 `0a733ba2bfa584f33116ccc2f8235cad17e70b1759df1df2d70bc18be4863992`,
más auditoría y recibo de cada repetición).

### 13a. Contrastes preregistrados (Dice)

| Id | Contraste | Test | Lado A | Lado B | Δ [IC95] | Lectura |
|---|---|---|---|---|---|---|
| **C1** | U-FULL − N-FULL | clínico | 0,741 | 0,711 | +0,030 [+0,016; +0,044] | superior (primario, Holm) |
| **C2** | U-1/8-UM − N-1/8 | clínico | 0,719 | 0,665 | +0,054 [+0,036; +0,072] | superior (primario, Holm) |
| S1 | U-1/8-C − N-1/8 | clínico | 0,720 | 0,665 | +0,055 [+0,037; +0,073] | superior, sin corrección |
| S2 | U-1/8-TS − N-1/8 | clínico | 0,719 | 0,665 | +0,054 [+0,036; +0,072] | superior, sin corrección |
| S3 | U-FULL − N-FULL | ISIC 2018 | 0,845 | 0,819 | +0,026 [+0,021; +0,032] | superior, sin corrección |
| S4 | U-1/8-UM − N-1/8 | ISIC 2018 | 0,852 | 0,786 | +0,066 [+0,060; +0,072] | superior, sin corrección |
| S5 | Teacher 026 − N-FULL | clínico | 0,584 | 0,711 | −0,126 [−0,154; −0,101] | inferior, sin corrección |
| S6 | N-FULL − N-1/8 | ISIC 2018 | 0,819 | 0,786 | +0,033 [+0,028; +0,037] | sin señal de dilución |

Ningún remuestreo de los primarios cruzó el cero; con 10.000 remuestreos eso se reporta como
p < 0,001, no como p = 0.

### 13b. Auditoría

- Las 6 repeticiones aprenden más allá del piso de la elipse, sin predicciones degeneradas. Las 6
  quedan en `warn` por un solo motivo: la pérdida de validación sube al final mientras el Dice se
  mantiene. Las probabilidades de nnU-Net quedan mal calibradas; las máscaras no empeoran.
- Estabilidad: coeficiente de variación del Dice clínico de 0,26 % (N-1/8) y 0,61 % (N-FULL).
- El intervalo remuestrea pacientes, no entrenamientos. Como control, la peor semilla del DPT supera
  a la mejor repetición de nnU-Net en C1 (+0,025), C2 (+0,050), S3 (+0,019) y S4 (+0,058).
- `cluster/nnunet_baseline/contrast_check.py` recalcula C1, C2, S3 y S4 con código independiente y
  otra semilla de bootstrap: mismos Δ y límites con diferencias menores que 0,001.

### 13c. Dónde está la diferencia (C1, descriptivo y sin corrección)

| Estrato | n | DPT | nnU-Net | Δ [IC95] |
|---|---|---|---|---|
| ACK | 97 | 0,627 | 0,579 | +0,048 [+0,015; +0,083] |
| BCC | 125 | 0,750 | 0,729 | +0,021 [+0,003; +0,040] |
| MEL | 9 | 0,838 | 0,869 | −0,031 [−0,183; +0,057] |
| NEV | 39 | 0,901 | 0,883 | +0,018 [+0,007; +0,031] |
| SCC | 16 | 0,738 | 0,697 | +0,041 [−0,003; +0,090] |
| SEK | 27 | 0,844 | 0,806 | +0,037 [+0,013; +0,062] |
| Anatomía difícil | 113 | 0,710 | 0,660 | +0,050 [+0,027; +0,074] |
| Piel plana | 200 | 0,758 | 0,739 | +0,019 [+0,003; +0,035] |
| Lesión pequeña (tercil) | 105 | 0,610 | 0,594 | +0,016 [−0,009; +0,042] |
| Lesión mediana | 104 | 0,808 | 0,786 | +0,022 [+0,008; +0,038] |
| Lesión grande | 104 | 0,805 | 0,753 | +0,052 [+0,027; +0,078] |

La ventaja viene de la sensibilidad (+0,042 [+0,024; +0,059]); en precisión no hay diferencia
demostrada (+0,005 [−0,011; +0,022]).

### 13d. Qué se puede afirmar y qué no

**Verificado:** con las mismas imágenes etiquetadas, el DPT supera a nnU-Net v2 (2D, 250 épocas) en
el test clínico y en ISIC 2018, y la ventaja es mayor con pocas etiquetas.

**No demostrado:**

- *Que la causa sea la arquitectura.* El DPT parte de DINOv2 preentrenado y nnU-Net arranca de cero.
  El diseño no separa preentrenamiento de arquitectura. La ventaja mayor con 1/8 de las etiquetas es
  compatible con el preentrenamiento, pero es una inferencia.
- *Que el método semisupervisado aporte en foto clínica.* El control supervisado (0,720) rinde igual
  que UniMatch (0,719) y TiSage (0,719): la ventaja de C2 no se puede atribuir a las imágenes sin
  etiquetar.
- *Que la diferencia de C1 sea relevante en la práctica.* El límite inferior (+0,016) queda dentro del
  margen de ±0,02 fijado para equivalencia. La diferencia existe; su tamaño puede ser modesto.
- *Ventaja en lesiones pequeñas con todas las etiquetas* ni en melanoma (9 imágenes).
- Los resultados del lado A se conocían antes de escribir el protocolo; lo preregistrado es el
  baseline y la regla de comparación. El test externo (DDI) quedó en la sección 13e y la métrica de contorno en la 13f.

### 13e. Prueba externa en DDI (sección 4f, descriptiva)

DPT unificado contra nnU-Net con todas las etiquetas, tres corridas por modelo, 333 fotos. Bootstrap por
imagen, porque DDI no trae paciente.

| Dice | DPT | nnU-Net, protocolo | nnU-Net, fotos agrandadas | DPT − nnU-Net agrandado [IC95] | Elipse |
|---|---|---|---|---|---|
| Encuadre asistido | 0,823 | 0,711 | 0,760 | +0,062 [+0,047; +0,077] | 0,558 |
| Foto completa | 0,585 | 0,364 | 0,377 | +0,208 [+0,184; +0,232] | 0,118 |

**Desviación posterior a los resultados.** La conversión de este protocolo nunca agranda una imagen, mientras
que el DPT lleva todo a 448 px. La mitad de los recortes de DDI mide 150 px o menos, así que nnU-Net los veía
más chicos que en su entrenamiento. Se repitió la predicción llevando el lado mayor a 512 px. Se debe
informar la versión pareja como principal y la original al lado. Con encuadre, la ventaja en fototipos V–VI
pasó de +0,172 a +0,064, igual que en los otros grupos: no se puede afirmar que el DPT saque más ventaja en
piel oscura.

**El resultado en PAD no parece venir de esto.** En el test clínico, 63 de 313 fotos miden menos de 512 px, igual
que el 25 % del entrenamiento. La ventaja del DPT es +0,027 en esas fotos y +0,031 en el resto.

Sobre 212 recortes de piel sin lesión, nnU-Net marca al menos 0,5 % del área en el 98,9 % (92,1 % agrandado)
y el DPT en el 22,2 %. Ninguno vio imágenes sin lesión al entrenar.

Archivos: `resultados/segmentacion/v8/ddi_external_20261214/summary.json` y `nnunet_upscaled.json`.

### 13f. Métrica de contorno (fijada el 2026-12-15, antes de calcularla)

Resuelve la limitación de la sección 5: se vuelven a generar las máscaras del DPT unificado (ONNX del
artículo, semillas 42 a 44) sobre el test, con el mismo preprocesado. Las de nnU-Net ya estaban guardadas:
las tres repeticiones en clínica y solo la primera en ISIC 2018.

- **Principal:** NSD (Maier-Hein et al., 2024), con una tolerancia del 10 % del radio equivalente de la
  lesión de referencia (√(área/π)). Se usa una tolerancia relativa porque las fotos tienen resoluciones y
  tamaños de lesión muy distintos.
- **Secundarias:** NSD con tolerancia del 5 % y HD95 dividido por el mismo radio. Una predicción vacía vale
  NSD 0 y no entra en el HD95; se informa cuántas hay.
- **Contraste:** DPT − nnU-Net (N-FULL), promediando semillas y repeticiones por imagen. Bootstrap por
  paciente en clínica y por imagen en ISIC 2018 (10.000, semilla 20261212). Es descriptivo: no entra en
  Holm. En ISIC, nnU-Net aporta una sola repetición.

**Resultados (2026-12-15).** Datos por imagen en UNABIA, `audit/contour/contour_parallel.csv`, sha256
`9891ed8852759bed27242634b6b94713b755b6af6ca59b362dfe8f4895de57a6`. El Dice recalculado sobre las máscaras
regeneradas reproduce C1 (+0,030) y S3 (+0,025), lo que confirma que el DPT se regeneró igual que en el
lado A. El primer cálculo, en un solo núcleo, no se pudo detener; se repitió en paralelo con el mismo código.

| Test | Métrica | DPT | nnU-Net | DPT − nnU-Net [IC95] |
|---|---|---|---|---|
| Clínico (n = 313) | **NSD 10 %** | 0,451 | 0,398 | **+0,053 [+0,032; +0,074]** |
| | NSD 5 % | 0,263 | 0,222 | +0,041 [+0,026; +0,057] |
| | HD95 / radio | 1,16 | 1,26 | −0,09 [−0,24; +0,05] |
| ISIC 2018 (n = 2.594) | **NSD 10 %** | 0,603 | 0,583 | **+0,020 [+0,011; +0,029]** |
| | NSD 5 % | 0,395 | 0,376 | +0,019 [+0,011; +0,028] |
| | HD95 / radio | 0,58 | 0,76 | −0,17 [−0,23; −0,11] |

Predicciones vacías: en clínica, 2 del DPT (entre las tres semillas) y 1 de nnU-Net; en ISIC, ninguna.

- **El contorno del DPT está más cerca del de referencia en los dos bancos.** Confirma lo que mostraba el
  Dice con una métrica que no depende solo del solapamiento.
- La ventaja se concentra en las lesiones grandes: NSD +0,111 en clínica y +0,070 en ISIC. En las chicas
  es nula (+0,005 y −0,002).
- En clínica el contorno se mide contra anotaciones de estudiantes (sección 3), y la ventaja en HD95 no es
  concluyente.
