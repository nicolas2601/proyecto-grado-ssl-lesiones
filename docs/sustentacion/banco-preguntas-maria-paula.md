# Banco de preguntas: línea de María Paula

Cubre la introducción y la problemática, los datos, la segmentación, la transformación de tono y
las limitaciones. Cada respuesta tiene dos capas: **la respuesta corta** (decirla primero, unos
20 segundos) y **si insisten** (detalle técnico para el jurado especialista). Las cifras salen de
las láminas o de documentos del proyecto, citados al final de cada respuesta.

Regla para responder: contestar primero en una frase, dar una cifra si la hay y parar. Si algo no
se midió, decirlo así: «eso no lo medimos; lo que sí medimos es…».

---

## 1. Transformación de tono

### ¿Qué hace la transformación de tono y por qué no se confirma?

**Respuesta corta.** Durante el entrenamiento cambia la claridad de la piel en la imagen, sin
cambiar su color, para que el modelo vea la misma lesión en tonos distintos. Frente a la versión
anterior, que teñía la piel de amarillo, subió el AUC en piel oscura de 0,648 a 0,688 y redujo la
brecha entre fototipos; en ambos casos el intervalo excluye el cero. Frente a no transformar
nada, la mejora apunta en la misma dirección, pero el intervalo incluye el cero: es exploratorio.

**Si insisten.** Contrastes pareados en DDI con 10.000 remuestreos (n = 656, tres semillas): AUC
de V–VI, luminancia menos cromático, +0,041 [+0,004; +0,077]; brecha I–II menos V–VI, luminancia
menos cromático, −0,061 [−0,111; −0,014]; brecha frente a no transformar, −0,034 [−0,076; +0,005].
**No decir «confirmatorio»:** la hipótesis se declaró antes de entrenar, pero el estadístico se
escribió después de ver el control, y el propio registro dice que no es un preregistro estricto.

*Fuente: lámina 17; `primario-lum-vs-c1m-20261110.json` y `t3-zeroshot-20261109.json`.*

### ¿Por qué cambiaron de la transformación de color a la de luminancia?

**Respuesta corta.** Porque la primera versión movía sobre todo el amarillo de la imagen y casi
no cambiaba qué tan clara u oscura se veía la piel. Al revisar la imagen transformada vimos que
teñía en vez de oscurecer, así que cambiamos el canal que se modifica.

**Si insisten.** A la misma dosis, el operador cromático movía la piel ΔL* −3 y Δb* +12,5; el de
luminancia mueve ΔL* −10 y Δb* ≈ 0. Medido sobre las imágenes de la lámina 17.

*Fuente: medición del 2026-11-22 sobre el operador real (`crom_vs_lum.json`).*

### ¿El ITA no sirve para saber el fototipo?

**Respuesta corta.** No directamente. El ITA mide el color de la imagen, y ese color depende de
la luz y de la cámara, no solo de la piel. Por eso los grupos de evaluación se definieron con el
fototipo clínico registrado por especialistas, no con el color medido.

*Fuente: lámina 17; docs/63 del repositorio.*

### ¿VERA cambia el tono de la foto del usuario?

**Respuesta corta.** No. La transformación se usa solo durante el entrenamiento. VERA analiza la
foto tal como llega.

*Fuente: lámina 11, recuadro «Solo entrenamiento SSL».*

---

## 2. Datos

### ¿Cómo evitaron la fuga de datos entre entrenamiento y prueba?

**Respuesta corta.** Con tres controles. Agrupamos por lesión o por paciente, para que las fotos
de una misma lesión nunca quedaran a la vez en entrenamiento y en prueba. Eliminamos duplicados
y casi duplicados por similitud de imagen. Y las colecciones externas, DDI y BOSQUE, nunca se
usaron para entrenar ni para ajustar el umbral.

**Si insisten.** HAM10000: 1.528 imágenes agrupadas en 1.152 lesiones. PAD-UFES-20: 1.134
imágenes en 682 pacientes. Duplicados con pHash y dHash: el 66 % de las 34.754 imágenes de
preentrenamiento pertenecía a algún grupo de copias, y cada grupo quedó entero en una sola
partición.
Hay que reconocer un matiz, y conviene decirlo antes de que lo pregunten: las 1.134 imágenes de
desarrollo de PAD-UFES-20 participaron, sin diagnóstico, en la adaptación autosupervisada. El
codificador ya las había visto, aunque sin etiqueta. Por eso existen la reserva final y las
evaluaciones externas, que no tienen esa exposición.

*Fuente: lámina 8; tesis, `metodologia.tex` líneas 105–118 y `desarrollo_proyecto.tex` 53–90.*

### ¿Por qué hay tan pocas imágenes de piel oscura?

**Respuesta corta.** Porque las colecciones públicas disponibles tienen muy poca. En
PAD-UFES-20, de las 1.494 imágenes con fototipo registrado, el 68,9 % son de tipo I o II y solo
11 son de tipo V o VI.

**Si insisten.** Además, el fototipo no está registrado en 804 de las 2.298 imágenes de
PAD-UFES-20, y ese faltante no es al azar: depende del diagnóstico. Por eso no reportamos
métricas de equidad dentro de PAD-UFES-20 y las medimos en colecciones externas con fototipo
registrado (DDI y BOSQUE).

*Fuente: lámina 9; análisis del 2026-11-08 (`analisis-equidad-fst-20261108.json`).*

### ¿Pueden usar imágenes públicas libremente?

**Respuesta corta.** No del todo. En Colombia, las imágenes de salud son datos sensibles según la
Ley 1581 de 2012, y que una colección sea pública no autoriza por sí solo cualquier uso. En este
trabajo usamos colecciones publicadas para investigación y no recolectamos datos de pacientes.

*Fuente: tesis, `marco_normativo.tex:17`.*

---

## 3. Segmentación

### Si el nuevo segmentador es mejor, ¿por qué VERA usa el anterior?

**Respuesta corta.** [COMPLETAR CON LA RAZÓN REAL. No la escribo yo porque no está documentada
en lo que revisé.] Lo verificable: VERA usa hoy una U-Net ResNet-34 (versión v10.4.1),
y el DINOv2–DPT se evaluó por separado y no se integró.

*Fuente: estado de VERA consultado en vivo el 2026-11-22; láminas 14 y 16.*

### ¿Por qué no usaron la máscara para mejorar la clasificación?

**Respuesta corta.** Lo probamos, y empeoró. Al quitar el fondo con la máscara, el F1 macro bajó
0,081 en PAD-UFES-20 y 0,047 en HAM10000. El modelo usa información de la piel alrededor de la
lesión, así que el clasificador trabaja con la imagen completa.

**Si insisten.** PAD-UFES-20 pasó de 0,6438 a 0,5631 y HAM10000 de 0,6020 a 0,5552. Esa prueba
se hizo con las máscaras del segmentador anterior.

*Fuente: `docs/estado/resumen-tecnico-revision-externa-20261105.md:70`.*

### ¿Los ocho casos de la lámina son representativos?

**Respuesta corta.** No, y lo decimos en la lámina: son los ocho casos donde el modelo anterior
falló más. Sirven para ver la diferencia. Los contornos de esos casos son del DINOv2–DPT supervisado (misma arquitectura); el desempeño
del semisupervisado está en la gráfica: Dice de 0,85 en dermatoscopia y 0,72 en foto clínica.

*Fuente: lámina 16; `gt_before_after_8cases_v8.json`.*

### ¿Qué significa un Dice de 0,72? ¿Es bueno?

**Respuesta corta.** El Dice mide cuánto se superpone el contorno del modelo con el de
referencia: 1 es coincidencia perfecta. En foto clínica es más bajo que en dermatoscopia porque
la foto es más variable y porque la referencia en PAD-UFES-20 no la trazó un experto. El 5,22 %
de los casos clínicos tiene un Dice menor a 0,20.

*Fuente: lámina 16.*

### ¿Cómo aprende con solo 156 máscaras?

**Respuesta corta.** Combina dos fuentes: las imágenes que sí tienen contorno marcado y miles que
no lo tienen. Para estas últimas, un modelo profesor propone un contorno y el modelo alumno
aprende a reproducirlo aunque la imagen se altere. Además, la parte que reconoce la imagen,
DINOv2, ya venía entrenada y la dejamos fija; solo se entrena la parte que dibuja el contorno.

*Fuente: lámina 10.*

---

## 4. Problemática y alcance

### ¿De dónde sale que un dermatólogo acierta el 80 % o el 62 %?

**Respuesta corta.** De Morton y Mackie (1998), *British Journal of Dermatology*. Compararon el
diagnóstico clínico de melanoma con el resultado de la histopatología en una clínica de Glasgow.
Lo usamos para mostrar que la experiencia pesa, no como la tasa actual en Colombia.

*Fuente: PubMed 9602875.*

### ¿Por qué Santander, si no hay datos de Santander?

**Respuesta corta.** Porque el problema de acceso a especialistas y las cifras de cáncer de piel
sí son locales. El trabajo construye y evalúa la herramienta con datos públicos, y la validación
en Santander es justamente el paso siguiente que proponemos.

*Fuente: láminas 3, 24 y 25.*

### ¿Esto ya se puede usar en una clínica?

**Respuesta corta.** Todavía no. VERA es un prototipo de laboratorio (TRL 3). Para usarlo en la
clínica hace falta un protocolo de consentimiento, el acompañamiento de una institución y de
dermatólogos, una validación con pacientes y la certificación ante la autoridad sanitaria.

*Fuente: tesis, `marco_normativo.tex:29`; láminas 24 y 25.*

---

## 5. Pregunta que responde Nicolás, por si llega a ti

### ¿Por qué la sensibilidad cae en piel oscura?

**Respuesta corta.** Hay varias causas posibles, y no podemos separarlas del todo. El modelo vio
muy poca piel oscura al entrenar, el umbral se fijó con otra colección y, sobre todo, en DDI los
diagnósticos no se distribuyen igual entre fototipos. Parte de la diferencia viene de qué
lesiones hay en cada grupo, no solo del tono.

**Si insisten.** En DDI, la variación del puntaje entre diagnósticos es unas 22 veces mayor que
entre bandas de fototipo, y no hay ningún diagnóstico maligno con al menos 5 casos en las tres
bandas. Por eso no se puede comparar la detección de malignos entre fototipos controlando por
diagnóstico. Sensibilidad medida: 89,8 % en I–II y 64,6 % en V–VI.

*Fuente: lámina 20; análisis del 2026-11-09 (`composicion-vs-fototipo-20261109.json`).*

---

## 6. Preguntas tomadas del cuaderno de defensa (revisadas)

Estas vienen del cuaderno de estudio (que cita páginas de la tesis). Las respuestas están
ajustadas donde el cuaderno contradice las láminas o la tesis.

### Su tesis dice Dice 0,8320 con una U-Net, pero la lámina muestra otro modelo. ¿Cuál es?

**Respuesta corta.** El informe documenta la U-Net semisupervisada adaptada de TiSage, que es la
que corre en VERA (Dice 0,8320 en ISIC 2018). Lo que presentamos es la evolución: el mismo esquema
TiSage (profesor, estudiante y guía DermLIP sobre superpíxeles), pero con DINOv2–DPT como
estudiante y lotes mitad clínicos y mitad dermatoscópicos. Con un octavo de las máscaras clínicas
llega a 0,72 en foto de celular y 0,85 en dermatoscopia. Todavía no está integrado en VERA.

*Fuente: `unified_50_50_semisup_1_8/tisage_dermlip_50_50/multi_seed_summary.json`.*

### ¿El ITA sirve para estimar el fototipo?

**Respuesta corta.** No. Como estimador de fototipo acertó en el 21,74 % de los casos en
PAD-UFES-20, por debajo del 59,37 % que se obtiene diciendo siempre la clase más frecuente. Por
eso lo usamos para describir el color y para guiar la transformación, y los grupos se definen con
el fototipo registrado.

*Fuente: tesis, Tabla 17, p. 87.*

### Con tantas comparaciones, ¿la mejora de la luminancia no es un falso positivo?

**Respuesta corta.** Es posible, y por eso no la afirmamos. Frente a no transformar el intervalo incluye cero. La
presentamos como una pista que requiere una réplica con un protocolo definido de antemano.

*Fuente: tesis, pp. 118 y 120.*

**Evitar** citar el «AUC global de 0,7349» de la luminancia: el registro del proyecto del
11 de noviembre indica que esa cifra no se pudo reproducir. Si el jurado la lee en la tesis,
responder con la brecha frente al cromático, que sí está respaldada.

### ¿El AUC de DDI usa imágenes independientes? Hay pacientes repetidos.

**Respuesta corta.** Es una limitación declarada: DDI tiene 656 imágenes de 570 pacientes y el
remuestreo fue por imagen, no por paciente. Además, en V–VI hay 48 malignos entre 207 imágenes,
así que la sensibilidad en piel oscura se lee como indicio, no como estimación precisa.

*Fuente: tesis, p. 118.*

### ¿Tienen aval del comité de ética?

**Respuesta corta.** Todavía no: la tesis indica que la aprobación o exención está en consulta
institucional. Lo presentamos como requisito de la siguiente fase, antes de cualquier uso con
pacientes. **Antes de la defensa, confirmar con el director el estado real**: si ya hay concepto,
esta respuesta cambia.

*Fuente: tesis, pp. 33–34.*

### ¿Por qué no usaron imágenes de Santander, si es el contexto de la tesis?

**Respuesta corta.** Santander es el contexto de aplicación previsto. No había un conjunto de
Santander con diagnóstico verificado; la evaluación colombiana se hizo con BOSQUE, de Bogotá. Por
eso la primera recomendación para quien continúe es construir esa colección local.

*Fuente: tesis, p. 117.*

### ¿Qué harían distinto si empezaran de nuevo?

**Respuesta corta.** Fijar desde el inicio las particiones por lesión o paciente y el protocolo
estadístico antes de ver resultados, y tramitar el aval del comité y el convenio con una IPS
desde el primer mes.

*Fuente: tesis, sección 11.2, p. 121.*

### Cómo decirlo bien (del cuaderno)

| En lugar de | Decir |
|---|---|
| «No funcionó en piel oscura» | «Medimos el desempeño por fototipo, hay una brecha y la documentamos; es el punto de partida» |
| «La luminancia mejora el modelo» | «Redujo la brecha frente a la versión anterior; frente a no transformar es una pista para confirmar» |
| «Usamos datos de Santander» | «Santander es el contexto de aplicación; la evaluación se hizo con datos públicos» |
| «Tenemos aval del comité» | «El aval está en consulta institucional» (salvo que el director confirme otra cosa) |

### ¿Qué resolución usa el segmentador y cómo funciona el profesor?

**Respuesta corta.** La imagen entra a 448 × 448 píxeles. El estudiante es el modelo que se
entrena: DINOv2 fijo más el decodificador DPT. El profesor es una copia suya cuyos pesos se
actualizan como promedio móvil (EMA, hasta 0,996). El profesor ve una versión suave de la imagen
y propone un contorno; el estudiante ve una versión fuerte y aprende de ese contorno solo donde el
profesor está seguro (confianza ≥ 0,9). Las 189 máscaras de PAD y las 156 de PH2 supervisan
directamente.

*Fuente: `scripts/train_unified_dpt_segmenter.py` (EMA, umbral de confianza, vistas débil y
fuerte); `tisage_dermlip_50_50/multi_seed_summary.json` (training_regime).*

### ¿Usaron superpíxeles?

**Respuesta corta.** Sí. En el modelo semisupervisado que presentamos, DermLIP, un modelo
congelado entrenado con imágenes dermatológicas, estima la lesión sobre superpíxeles SLIC y ajusta
los contornos que propone el profesor. Es la misma guía que usaba la U-Net del informe.

### ¿Los resultados de tono usaron las máscaras del segmentador nuevo?

**Respuesta corta.** No. Las imágenes de ejemplo de la lámina 17 usan las máscaras del DINOv2–DPT,
pero el entrenamiento evaluado en DDI usó las máscaras de la U-Net (teacher 026), porque se hizo
antes de que existiera el segmentador nuevo. Repetirlo con las nuevas máscaras es un paso
siguiente.

*Fuente: `v10_lum_unified_s42_result.json` (mask_provenance: teacher 026); `t3-zeroshot-20261109.json`.*

### Si el semisupervisado no mejoró frente al supervisado con las mismas máscaras, ¿por qué lo presentan?

**Respuesta corta.** Porque responde a la pregunta de investigación: aprender cuando hay pocas
etiquetas. Con un octavo de las máscaras clínicas (189) llega a 0,72 en foto de celular, a solo
0,02 del supervisado entrenado con todas (1.485, Dice 0,742). Medimos que la parte sin etiquetas
no sumó en foto clínica: −0,0005 [−0,0065; +0,0050] frente al supervisado con las mismas 189. En
dermatoscopia sí subió, de 0,833 a 0,847.

*Fuente: `pad_ufes_clinical_tisage/paired_summary.json`; `unified_50_50_semisup_1_8/`.*

### ¿Las imágenes sin contorno se cruzan con las de prueba?

**Respuesta corta.** No. El entrenamiento verifica por código que las 4.457 imágenes sin máscara
no compartan ninguna imagen ni paciente con validación y prueba
(`validate_unlabeled_disjoint_from_eval`), y no usa ninguna máscara de ISIC 2018.

*Fuente: `scripts/train_unified_dpt_segmenter.py`.*

### Dónde el cuaderno se equivoca (no usar esas respuestas)

- Dice que PAD-UFES-20 **no** tiene fototipo registrado. Sí lo tiene en 1.494 de 2.298 imágenes
  (lámina 9); lo que pasa es que falta en el resto y ese faltante depende del diagnóstico.
- Habla de **nueve** colecciones; la tesis (`metodologia.tex:242`) y la lámina 7 dicen **ocho**.
- Presenta la luminancia con «el mayor AUC global (0,7349)»: ver la advertencia de arriba.


**Nota de verificación (23-nov):** el cuaderno de defensa cita «más de 50 comparaciones sin
corrección global» (p. 118), pero esa frase no aparece en el texto actual de la tesis. No usarla
salvo que se confirme en la versión entregada.
