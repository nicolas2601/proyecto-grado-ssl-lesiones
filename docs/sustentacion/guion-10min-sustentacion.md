# Guion de sustentación, 10 minutos

Presentación: `Sustentacion-VERA-entrega-r35` (29 láminas). Se presentan de la 1 a la 25 y la 27;
la 26 (referencias), la 28 (recursos) y la 29 (arquitectura detallada de segmentación) quedan
para preguntas. Los anexos A1 a A4 (láminas 30 a 33) responden las preguntas previstas: A1, ITA y
dosis por fototipo; A2, entrenamiento del TiSage; A3, parámetros y contrastes del tono; A4, datos,
fuga y ética.

El texto de cada lámina es la idea que hay que dejar, no un párrafo para leer. El público es
mixto (técnico y general): cada término técnico que se dice va con su explicación en una línea,
y los nombres de herramientas quedan en las láminas para preguntas. Entre corchetes
va el **tiempo acumulado al terminar esa lámina**: en el ensayo, si el cronómetro va más de
20 segundos por encima, recortar en las láminas marcadas *recortable* (11).

## Reparto y tiempos

| Bloque | Láminas | Quién | Tiempo | Acumulado |
|---|---|---|---|---|
| Apertura, problema y propuesta | 1–11 | María Paula | 6:12 | 6:12 |
| Arquitectura del sistema, del clasificador y de VERA | 12–14 | Nicolás | 1:07 | 7:19 |
| Resultados de segmentación y tono | 15–17 | María Paula | 1:21 | 8:40 |
| Resultados del clasificador, aplicativo y conclusiones | 18–23 | Nicolás | 1:47 | 10:27 |
| Limitaciones y trabajo futuro | 24–25 | María Paula | 0:59 | 11:26 |
| Cierre | 27 | Ambos | 0:05 | 11:31 |

Cómo se calculó: palabras de cada lámina a 140 por minuto, más 2 segundos por cambio de lámina
(1.491 palabras en total; María Paula unas 1121 y Nicolás unas 363). Las marcas entre corchetes
salen del mismo cálculo. No incluye el tiempo que se quede mirando el video de la lámina 22 ni
pausas largas: el margen real frente a los 10 minutos es de alrededor de un minuto y se
confirma solo con un ensayo cronometrado en voz alta.

Cambios hechos en la presentación para este guion: se retiró «Lo que dejan las decisiones» (sus
ideas van marcadas con ►); la arquitectura del sistema pasó a abrir el bloque de Nicolás; y en
la lámina 16 la U-Net comparada se nombra «U-Net en VERA (v10.4.1)», igual que en la 14.

---

## María Paula: apertura, problema y propuesta (6:12)

**El hilo.** El bloque cuenta una sola historia: la atención clínica no alcanza y la IA podría
apoyarla, pero enfrenta tres problemas: **etiquetas escasas, poca piel oscura y cambio de
dominio**. Cada lámina responde a alguno, y los resultados vuelven a ellos. La metodología se
nombra, no se explica: el detalle técnico lo da Nicolás.

**1. Portada** [0:20]
*(Mirar al jurado, no a la pantalla. Tono de conversación: contar, no recitar.)*
Buenos días. Mi nombre es María Paula Saavedra y, junto con mi compañero Nicolás Moreno, les
presentamos nuestro proyecto de grado titulado «Algoritmo de aprendizaje autosupervisado para
la detección de lesiones cutáneas en imágenes dermatológicas aplicado al contexto clínico de
Santander».

**2. Introducción** [0:48]
Las lesiones de la piel pueden ser inofensivas o ser el primer signo de un cáncer, y
distinguirlas a simple vista no siempre es sencillo. Para eso existen la dermatoscopia y, cuando
hay dudas, el estudio histopatológico de una biopsia. La inteligencia artificial se ha propuesto
como un apoyo adicional en esa decisión.
*Puente:* «Y en nuestro contexto, ese apoyo hace mucha falta.»

**3. Problemática** [1:59]
Solo en 2024 se atendieron en Colombia 11.064 melanomas, y en el área de Bucaramanga el
carcinoma basocelular llega a 124,2 casos por cada 100.000 personas. Pero hay 2,28 dermatólogos
por cada 100.000 habitantes, cuando se recomiendan 4, y llegar a un diagnóstico correcto depende
de la experiencia del profesional: acierta un 80 % de las veces con más de diez años y un 62 %
con tres a cinco. *(Pausa.)*
Las herramientas de diagnóstico asistido por computador han surgido como apoyo, pero llevarlas a
nuestro contexto exige resolver tres retos. El primero son las etiquetas: cada una demanda el
tiempo de un especialista, y, como vimos, no hay muchos; además, en Colombia las imágenes médicas
son datos sensibles por ley. El segundo, el tono de piel: en las colecciones públicas predomina
la piel clara. Y por último, el dominio: un modelo entrenado con imágenes de dermatoscopio no
rinde igual con fotos de celular.
**Atención, etiquetas, tono y dominio.** *(Despacio: los cuatro frentes del problema.)*

*Fuentes, si las piden:* el 80 % y el 62 % vienen de Morton y Mackie (1998), *British Journal
of Dermatology* 138(2): 283–287, PMID 9602875: clínica de lesiones pigmentadas de Glasgow,
1992–1994, diagnóstico clínico contrastado con histopatología; con 1 a 2 años de experiencia el
acierto fue de 56 %, y los melanomas delgados e intermedios fueron los más fallados. Es un solo
centro y de hace casi tres décadas: prueba que la experiencia pesa, no es la tasa actual en
Colombia. Que la biopsia es la técnica invasiva más usada lo respalda Pathania et al. (2022),
PMID 34724325. La caída de 40,0 a 45,7 puntos en BOSQUE es de cinco redes publicadas
(lámina 21; tesis p. 5): por ejemplo, ResNet-50 pasó de 0,897 a 0,484. Que las imágenes médicas son datos sensibles y que la disponibilidad
pública no autoriza por sí sola cualquier reutilización: Ley 1581 de 2012, según el marco
normativo de la tesis (`marco_normativo.tex:17`). La cifra 156 de 34.271 imágenes con contorno experto es
cálculo propio de la tesis: no está en la lámina 3 y se dice en la lámina 10.

**4. Pregunta** [2:20]
A partir de este panorama, planteamos la siguiente pregunta de investigación: ¿cómo diseñar un
algoritmo de inteligencia artificial basado en aprendizaje autosupervisado para clasificar
lesiones cutáneas a partir de imágenes dermatológicas y apoyar el análisis clínico en el
contexto del departamento de Santander?
*(Es la pregunta literal de la lámina 4 y de la tesis.)*

**5. Objetivos** [2:45]
Para responderla planteamos un objetivo general, que sale directamente de la pregunta:
desarrollar un algoritmo de aprendizaje autosupervisado que clasifique lesiones cutáneas y apoye
el análisis clínico en Santander. *(Señalar las cuatro columnas.)* De él se desprenden cuatro
objetivos específicos: caracterizar los datos, diseñar el clasificador, evaluarlo con métricas
reportadas en la literatura e implementarlo en un prototipo.

**6. Diseño metodológico** [3:07]
Para cumplirlos seguimos CRISP-ML(Q), una metodología que organiza los proyectos de aprendizaje
automático en un ciclo con controles de calidad. *(Señalar el ciclo.)* Cada etapa responde a un
objetivo: datos, modelo, evaluación e implementación. Nuestra adaptación fue evaluar cada pieza
por separado, para saber qué aporta cada una.

**7. Conjuntos de datos** [3:44]
El ciclo empieza por los datos, que es el primer objetivo. *(Señalar el mapa.)* Reunimos ocho
colecciones públicas de distintos países, entre ellas BOSQUE, de Bogotá. *(Señalar los bloques.)*
Cada una cumple un papel: ISIC aporta más de 33.000 dermatoscopias sin diagnóstico, para aprender
sin etiquetas; HAM10000 y PAD-UFES-20 traen el diagnóstico para entrenar el clasificador, en
dermatoscopia y en foto de celular; DDI y BOSQUE traen el fototipo, para evaluar por tono de
piel, y PH2 e ISIC 2018 traen el contorno de la lesión.

**8. Tratamiento de los datos** [4:25]
Antes de usarlas aplicamos tres controles. *(Primera fila.)* Quitamos copias y casi copias: el
66 % del preentrenamiento estaba repetido de alguna forma, y cada grupo de copias quedó junto.
*(Segunda fila.)* Agrupamos por lesión o por paciente: las 1.528 imágenes de HAM10000 son 1.152
lesiones y las 1.134 de PAD-UFES-20, 682 pacientes; así ninguna lesión queda a la vez en
entrenamiento y en prueba. *(Tercera fila.)* Y cada colección cumple una sola función: las barras
muestran qué parte sirve para aprender y cuál para evaluar; DDI y BOSQUE solo evalúan.

**9. Caracterización** [4:47]
Y al caracterizarlas confirmamos el problema del tono: en PAD-UFES-20, el conjunto que registra
el fototipo de Fitzpatrick, el 68,9 % de las imágenes es de piel clara y solo 11 son de piel
oscura. *(Pausa.)* ¿Funcionaría igual un modelo que casi no la ha visto?

**10. Entrenamiento de la segmentación** [5:30]
Con esos hallazgos pasamos al diseño, el segundo objetivo. La primera línea es la segmentación:
marcar el contorno de la lesión. Como los contornos dibujados a mano son escasos, usamos solo una
octava parte de las máscaras clínicas. *(Señalar el codificador.)* DINOv2, que ya sabe reconocer
imágenes, queda fijo, y solo entrenamos el decodificador DPT, que combina cuatro niveles de detalle
para decidir, píxel por píxel, si es lesión. *(Señalar la parte de abajo.)* Para aprovechar las
imágenes sin contorno, un profesor propone contornos y el estudiante aprende a reproducirlos sobre
la imagen alterada; donde el profesor duda, DermLIP lo corrige región por región.

*Versión completa (respaldo para preguntas; no se dice):*
Con esos hallazgos pasamos al diseño, el segundo objetivo. La primera línea es la segmentación:
que el modelo marque dónde está la lesión, dibujando su contorno. Para aprender necesita contornos
dibujados a mano, y son escasos. Para simular ese escenario real usamos solo una octava parte de
las máscaras clínicas: 189 de PAD-UFES-20, junto con 156 de PH2. *(Señalar la entrada.)* Las
imágenes entran a 448 por 448 píxeles, en lotes mitad clínicos y mitad dermatoscópicos.
*(Señalar el codificador.)* Partimos de DINOv2, un modelo que ya sabe reconocer imágenes, y no lo
modificamos, porque con tan pocas máscaras se sobreajustaría. *(Señalar el decodificador.)* Lo que
entrenamos es el decodificador DPT, un transformador de predicción densa: toma lo que DINOv2 ve en
cuatro niveles, de los detalles finos al contexto, y los combina para calcular, píxel por píxel,
la probabilidad de que sea lesión. *(Señalar la salida.)* Desde 0,5, el píxel se marca como
lesión. *(Señalar la parte de abajo.)* Para aprovechar las imágenes sin contorno usamos un
esquema de profesor y estudiante. El profesor es una copia del modelo que cambia despacio: mira
una versión casi intacta de la imagen y propone un contorno. Al estudiante le mostramos esa misma
imagen alterada, con otro brillo, otros colores, desenfoque o sombras, y debe dibujar el mismo
contorno; así aprende a reconocer la lesión y no los detalles de la foto. *(Señalar DermLIP +
SLIC.)* Y cuando el profesor duda, lo ayudamos: SLIC divide la imagen en superpíxeles, pequeñas
regiones de color parecido, y DermLIP, un modelo ya entrenado con imágenes de piel, estima en
cada región si parece lesión. Esa estimación corrige la propuesta del profesor solo donde él no
está seguro. Como solo entrenamos el decodificador, bastan pocas épocas: el mejor resultado en
validación llegó entre la sexta y la novena, y es el que guardamos.

*Preguntas previstas (no se dicen; responder si las hacen):*
- *¿Quién es el estudiante y quién el profesor?* El estudiante es el modelo que se entrena:
  DINOv2 fijo más el decodificador DPT. El profesor es una copia del estudiante cuyos pesos se
  actualizan como promedio móvil (EMA, hasta 0,996): cambia despacio y da contornos estables.
- *¿Qué significa «imagen alterada»?* El profesor ve una versión suave; el estudiante, una
  fuerte: cambios de brillo, contraste y saturación, paso a gris, desenfoque, sombras sintéticas y
  recortes mezclados entre imágenes (CutMix). Si dibuja el mismo contorno, aprendió la lesión y
  no la apariencia de la foto.
- *¿Aprende de todos los píxeles del profesor?* No: solo donde el profesor tiene confianza
  ≥ 0,9; los píxeles dudosos se ignoran.
- *¿Qué aporta DermLIP?* Es un modelo congelado, entrenado con imágenes dermatológicas, que da una
  estimación de lesión por superpíxel (SLIC) y ajusta la propuesta del profesor. Solo interviene
  donde el profesor tiene confianza menor a 0,85, con peso que crece hasta 0,25 cuanto más duda.
  El TiSage original usaba MedSigLIP; lo cambiamos por DermLIP por ser específico de dermatología.
- *¿Con qué pérdida aprende?* En las imágenes con máscara, mitad entropía cruzada y mitad Dice.
  En las demás, la consistencia con el profesor, con peso 0,5 y entrada gradual.
- *¿Qué es DPT y por qué lo usaron?* *Dense Prediction Transformer* (Ranftl et al., 2021): un
  decodificador que toma rasgos de varios bloques del transformador (aquí los bloques 3, 6, 9 y 12
  de DINOv2), los reorganiza en mapas de 16 a 128 píxeles de lado y los fusiona para dar una
  predicción por píxel. Así recupera bordes finos que una sola capa perdería.
- *¿A qué resolución y con qué lotes?* 448 × 448 píxeles, en lotes mitad clínicos y mitad
  dermatoscópicos, para que la foto clínica, que es minoría, pese lo mismo.
- *¿Cuántas imágenes sin contorno?* 4.457: 1.457 clínicas y 3.000 dermatoscópicas.
- *¿Las imágenes sin contorno se cruzan con las de prueba?* No: el entrenamiento verifica por
  código que no compartan ninguna imagen ni paciente con validación y prueba, y no usa ninguna
  máscara de ISIC 2018.
- *¿De dónde son las máscaras clínicas?* De Zenodo 16535327, trazadas sin especialista; por eso
  decimos «referencia no experta». Las de PH2 sí son expertas.
- *¿Cómo eligieron el modelo final?* En validación, con el promedio del Dice clínico y el
  dermatoscópico; en cada semilla se queda el mejor entre estudiante y profesor (épocas 6 a 9).
- *¿Por qué tan pocas épocas? ¿Qué pasa si se entrena más?* Aquí una época son 200 pasos fijos, no
  una pasada por todos los datos: con los valores por defecto (15 épocas, lotes de 6) cada imagen
  con máscara se ve unas 50 veces. Solo se entrena el decodificador, así que converge rápido. En
  las tres semillas el mejor punto de validación llegó entre las épocas 6 y 9 y después no mejoró;
  entrenar más arriesga memorizar las 345 imágenes con máscara, aunque siempre se guarda el mejor
  punto. Entrenamientos más largos no los medimos.
- *¿Por qué la U-Net del informe usó 300 épocas?* Es otra red, entrenada completa, y sus épocas
  se definen distinto (cada paso usa 16 imágenes de PH2): los números no se comparan.
- *¿Cuántas épocas y cuánto tardó?* Unos 29 minutos por semilla (42, 43 y 44). El lanzador usa
  por defecto 15 épocas de 200 pasos, y el mejor modelo salió entre las épocas 6 y 9; el resumen
  no registra el total de épocas, así que el 15 se confirma con el registro de la corrida.
- *¿Usaron remoción de pelo?* No.
- *¿Cómo se decide qué es lesión? ¿Por qué 0,5?* El modelo tiene dos clases, lesión y fondo, y
  sus probabilidades suman 1: «lesión si es ≥ 0,5» equivale a quedarse con la clase más
  probable. No probamos otros umbrales; ajustar uno exigiría elegirlo en validación, no en prueba.
- *¿Por qué la consistencia pesa 0,5 y la confianza es 0,9?* Son los valores del esquema TiSage y
  UniMatch que adaptamos; no hicimos un barrido de esos parámetros.

**11. Transformación tonal** [6:12]
La segunda línea responde al tono. *(Señalar el centro.)* En el espacio CIELAB separamos la
claridad del color. El tono se mide con el ITA: entre mayor, más clara la piel. La versión
anterior cambiaba el amarillo y casi no llegaba a la piel oscura: 15 grados en piel clara contra
3,6 en oscura. Por eso la nueva cambia solo la claridad, y llega parejo a todos los fototipos.
*(Señalar abajo.)* La lesión cambia un poco menos, para no crear un borde falso.

*Versión completa (respaldo para preguntas; no se dice):*
La segunda línea responde al problema del tono: que el modelo vea la misma lesión en distintos
tonos de piel. *(Señalar el centro.)* Para cambiar el tono usamos el espacio de color CIELAB, que
describe cada píxel con su claridad y su color por separado. El tono de la piel se mide con el
ITA, un ángulo que combina la claridad con el amarillo: entre mayor, más clara la piel. Por
encima de 40° es el grupo más claro y por debajo de −25°, el más oscuro. La versión anterior cambiaba sobre todo el
amarillo, y descubrimos que en piel oscura eso casi no mueve el tono: a la misma dosis entregaba
15 grados en piel clara y solo 3,6 en piel oscura. Por eso la nueva cambia solo la claridad, y el
cambio llega parejo a todos los fototipos. *(Señalar abajo.)* La lesión cambia un poco menos que
la piel, para que no aparezca un borde falso. *(Señalar abajo a la derecha.)* Así el modelo
entrena con la misma lesión en piel más clara y más oscura.

*Preguntas previstas:*
- *¿Cuáles son los grupos de ITA?* Según Groh et al. (2021), como en la tesis: I, más de 40°; II,
  23° a 40°; III, 12° a 23°; IV, 0° a 12°; V, −25° a 0°; VI, menos de −25°. Son grupos de color de
  la imagen, no el fototipo clínico.
- *¿Qué es el ITA exactamente?* Un ángulo calculado con la claridad y el amarillo de la piel:
  ITA = arctan((L* − 50) / b*). A mayor ITA, piel más clara. Aquí se usa como unidad de dosis
  (cuántos grados mover el tono), no para clasificar el fototipo.
- *¿Por qué mover el amarillo no funciona en piel oscura?* Porque en piel oscura L* está cerca
  de 50, y en la fórmula del ITA eso hace que cambiar b* casi no cambie el ángulo. Medido en DDI:
  15,0° entregados en I–II, 10,4° en III–IV y 3,6° en V–VI.
- *¿Y con la luminancia?* 0,40 unidades de L* por grado, hasta 10 a 25°: entrega 25,1°, 21,9° y
  21,0° por banda. La dosis varía 1,20 veces entre fototipos, frente a 4,17 veces antes.
- *¿Cuánto menos cambia la lesión?* Un 86 % de lo que cambia la piel (acople m = 0,86).
- *¿Cuáles son los límites?* No baja la piel de L* 28 ni satura el color; si una imagen no lo
  permite, la dosis se reduce.
- *¿Dónde entra en el entrenamiento?* En la adaptación autosupervisada (MoCo-v3), sobre una de
  las dos vistas de cada imagen. VERA nunca modifica la foto.

*Paso:* «Y en el centro de ese diseño está el clasificador, que les presenta Nicolás.»

---

## Nicolás: arquitectura del sistema, del clasificador y de VERA (1:07)

**12. Arquitectura del sistema** [6:26]
Así se integra todo: la pieza principal es el clasificador, que mira la imagen completa; la
segmentación y el tono son módulos de apoyo que evaluamos por separado.

**13. Arquitectura del clasificador** [6:53]
Partimos de DINOv2, un modelo público que aprendió a reconocer imágenes sin etiquetas. Lo
adaptamos a la piel con MoCo-v3: le mostramos dos versiones de la misma lesión y aprende que son
la misma, sin necesitar diagnósticos. Solo al final usamos los diagnósticos para entrenar dos
clasificadores sencillos: siete tipos de lesión en dermatoscopia y seis en foto clínica.

**14. Arquitectura de VERA** [7:19]
VERA es una aplicación web: la persona toma la foto, se envía de forma segura a un servidor y el
modelo responde. El contorno que muestra hoy proviene de una versión anterior de la
segmentación; la que presentará María Paula todavía no se integró.

*Paso:* «Pasamos a los resultados; María Paula empieza por la segmentación.»

---

## María Paula: resultados de segmentación y tono (1:21)

**Cómo se conecta.** Los resultados responden a los problemas del inicio. Hay que nombrarlos
de nuevo para que el jurado cierre el círculo.

**15. Resultados** [7:26]
Volvamos a los problemas del inicio y veamos qué logramos con cada uno.

**16. Evaluación de la segmentación** [8:05]
Primero, la segmentación. El Dice mide de 0 a 1 cuánto coincide el contorno con el del experto.
Con un octavo de las máscaras llegamos a 0,72 en celular y 0,85 en dermatoscopia: solo 0,02 menos
que con todas. *(Señalar los ocho casos.)* La línea punteada es la U-Net de VERA, que casi no
encontraba la lesión, y la roja, un DINOv2–DPT de la misma arquitectura. *(Pausa.)* Y un
hallazgo: recortar el fondo con la máscara empeoró la clasificación, así que el clasificador usa
la imagen completa.

*Versión completa (respaldo para preguntas; no se dice):*
Primero, la segmentación. Para medir el contorno usamos el Dice: 1 significa que coincide
perfectamente con el del experto, y 0, que no coincide nada. Con solo una octava parte de las
máscaras clínicas, el modelo semisupervisado llega a 0,72 en foto de celular y a 0,85 en
dermatoscopia; con todas las máscaras se llega a 0,74, así que anotar ocho veces menos cuesta
apenas 0,02. En celular es más bajo porque esas fotos varían más y porque su referencia no la
trazó un experto. *(Señalar los ocho casos.)* Aquí se ve qué tan difícil era: la línea punteada
es la U-Net que hoy usa VERA, que casi no encontraba la lesión, y la línea roja es un DINOv2–DPT
con la misma arquitectura, entrenado con todas las máscaras. *(Pausa.)* Y un hallazgo: un buen
contorno no ayudó a clasificar. Cuando recortamos el fondo, el clasificador acertó menos, así que
trabaja con la imagen completa.

*Preguntas previstas:*
- *Si el semisupervisado no mejoró frente al supervisado con las mismas máscaras, ¿por qué lo
  presentan?* Porque responde a la pregunta de investigación: aprender con pocas etiquetas. Con
  un octavo de las máscaras queda a 0,02 del supervisado completo. Medimos que la parte sin
  etiquetas no sumó en foto clínica (−0,0005 [−0,0065; +0,0050]); en dermatoscopia sí subió, de
  0,833 a 0,847.
- *¿Por qué un octavo y no todas?* Para simular el caso real de pocas anotaciones y medir cuánto
  aporta lo no etiquetado.
- *¿Los ocho casos son del modelo semisupervisado?* No: son del DINOv2–DPT supervisado con todas
  las máscaras, la misma arquitectura. Del semisupervisado no hay predicciones por caso
  exportadas en este equipo; sus cifras son las de la gráfica.
- *¿Qué es la barra de error?* La variación entre las tres semillas; en Dice clínico, ±0,002.
- *¿Por qué no está en VERA?* [COMPLETAR con la razón real.] Lo verificable: VERA usa la U-Net
  (v10.4.1) y el DINOv2–DPT se evaluó por separado.
- *¿Cuánto empeoró al quitar el fondo?* −0,081 de F1 macro en PAD-UFES-20 y −0,047 en
  HAM10000, con las máscaras de la U-Net.
- *¿Qué es un caso fallido?* Dice menor a 0,20: 5,22 % en clínica y 0,78 % en dermatoscopia.

**17. Transformación tonal** [8:40]
Segundo, el tono. *(Señalar las imágenes.)* La versión anterior dejaba la piel amarilla; la nueva
solo la aclara u oscurece. *(Señalar las barras.)* En DDI, que el modelo nunca vio, el AUC en piel
oscura subió de 0,648 a 0,688 y la brecha entre fototipos se redujo, con intervalos que no cruzan
el cero. *(Señalar los intervalos.)* Frente a no transformar también mejora, pero su intervalo
cruza el cero: todavía no podemos afirmarlo.

*Versión completa (respaldo para preguntas; no se dice):*
Segundo, el tono. *(Señalar las imágenes.)* Arriba se ve la diferencia: la versión anterior dejaba
la piel amarilla; la nueva solo la aclara u oscurece. *(Señalar las barras.)* Para saber si sirve,
la evaluamos en DDI, una colección con el fototipo de cada paciente que el modelo nunca había
visto. La medida es el AUC: qué tan bien distingue una lesión maligna de una benigna, donde 1 es
perfecto. En piel oscura subió de 0,648 a 0,688, y la diferencia entre piel clara y oscura se
redujo. *(Señalar los intervalos.)* Esas dos mejoras son claras, porque su intervalo no cruza el
cero. Frente a no transformar nada también mejora, pero su intervalo sí cruza el cero, así que
todavía no podemos afirmarlo.

*Preguntas previstas:*
- *¿Esto es confirmatorio?* No: la hipótesis se declaró antes de entrenar, pero el estadístico
  se escribió después de ver el control (anexo A3).
- *¿Con qué máscaras se entrenó?* Con las de la U-Net (teacher 026); las imágenes de ejemplo
  usan las del DINOv2–DPT. Repetirlo con las nuevas es un paso siguiente.
- *¿Por qué la casilla «Sin cambio»?* Esa piel ya está cerca del límite de L* 28 y el operador
  no la oscurece más: es el mismo control de la lámina 11.

*Paso:* «Y el clasificador, ¿cómo responde a esos mismos problemas? Nicolás.»

---

## Nicolás: resultados del clasificador, aplicativo y conclusiones (1:47)

**18. Comparación de clasificadores** [9:04]
Para medir la clasificación usamos el F1 macro, que promedia el acierto en todos los tipos de
lesión, incluso los menos frecuentes. Frente a ocho arquitecturas, la nuestra es la única que
supera a la mejor en los dos tipos de imagen: 0,675 en foto clínica y 0,621 en dermatoscopia.

**19. Desempeño por diagnóstico** [9:18]
En la prueba final llega a 0,695 y 0,655. Lo más difícil son los tipos con pocos ejemplos, como
el dermatofibroma, con solo 23 casos.

**20. Evaluación externa** [9:46]
Después lo probamos en colecciones que nunca vio, sin ajustar nada. El AUC fue de 0,72 en DDI. Pero la sensibilidad, la proporción de malignos
que reconoce, baja de 89,8 % en piel clara a 64,6 % en piel oscura.
► Y en BOSQUE, aun con 0,93 de precisión, se le escapaba cerca de un tercio de los malignos.

**21. Comparación con la literatura** [9:48]
*(Pasar sin hablar, o una frase si sobra tiempo: «En esa colección, el nuestro mantiene la
precisión en piel oscura, a diferencia de los modelos publicados».)*

**22. Aplicativo VERA** [10:03]
VERA clasifica una imagen en menos de medio segundo en un computador común y da el mismo
resultado que el modelo original. Es un prototipo de laboratorio y no guarda datos personales.

**23. Conclusiones por objetivo** [10:27]
En resumen: caracterizamos datos con poca piel oscura y pocos contornos expertos; diseñamos un
clasificador que supera a las ocho referencias; al evaluarlo encontramos una brecha en piel
oscura que hay que cerrar, y lo llevamos a un prototipo funcional.

*Paso:* «María Paula cierra con los límites y lo que sigue.»

---

## María Paula: limitaciones y trabajo futuro (0:59)

**24. Limitaciones y recomendaciones** [11:06]
Este trabajo se desarrolló con datos públicos y en un entorno de laboratorio. Para llevarlo a
la práctica clínica hará falta trabajar con imágenes de pacientes bajo un protocolo de
consentimiento y contar con el acompañamiento de una institución de salud y de dermatólogos.
*(Señalar las recomendaciones en verde.)* A quien continúe este trabajo le recomendamos definir
el consentimiento antes de recolectar imágenes, establecer desde el inicio un convenio con una
IPS y sus dermatólogos, revisar la licencia de cada conjunto y construir una colección local con
el fototipo clínico registrado.

**25. Trabajo futuro** [11:26]
Así, este trabajo queda como un punto de partida: abre investigación en adaptación al tono de
piel y al tipo de imagen. Y para llegar a un software clínico faltan la validación con pacientes
y dermatólogos y la certificación ante la autoridad sanitaria.

## Ambos: cierre

**27. Gracias** [11:31]
Muchas gracias. Quedamos atentos a sus preguntas.

---

## Preguntas probables y quién responde

| Pregunta | Quién | Lámina de apoyo |
|---|---|---|
| Si el DINOv2–DPT es mejor, ¿por qué VERA usa la U-Net? | María Paula | 14, 16 y 29 |
| ¿Qué hace la transformación de tono y por qué no se confirma? | María Paula | 11 y 17 |
| ¿Cómo evitaron la fuga de datos entre entrenamiento y prueba? | María Paula | 8 |
| ¿Por qué DINOv2 y MoCo-v3 y no entrenar desde cero? | Nicolás | 13 y 18 |
| ¿Por qué la sensibilidad cae en piel oscura? | Nicolás | 20 |
| ¿Es comparable con la literatura si las imágenes no son las mismas? | Nicolás | 21 |
| ¿Qué falta para usarlo en una IPS de Santander? | María Paula | 24 y 25 |

La primera pregunta es la más probable. La respuesta debe darla el equipo con la razón real por
la que no se integró el DINOv2–DPT; este guion no la inventa.
