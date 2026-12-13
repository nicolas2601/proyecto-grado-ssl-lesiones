# MoCo-v3-style: ablación prospectiva de pares tonales protegidos, fase exploratoria v8

Fecha de preparación: 2026-11-02. Versión: `tone-ssl-moco-v1`.
Estado: diseño y componente de vistas preparados; entrenamiento **no habilitado**.
La preparación es posterior al resultado negativo A0/A1. No es un prerregistro
de aquel resultado, ni una evaluación confirmatoria de la propuesta de tesis.

## Pregunta y criterio de cierre de la preparación

¿Añadir una perturbación protegida de luminosidad a una vista durante el
aprendizaje MoCo-v3-style cambia la clasificación posterior de imágenes naturales,
frente a repetir la misma receta sin esa perturbación?

Esta entrega debe dejar fuentes verificables, contraste y análisis definidos,
configuración deshabilitada, vistas alineadas con pruebas y pendientes explícitos.
La condición de ejecución es distinta: manifiestos y máscaras vinculados,
trainer integrado y revisado, presupuesto y autorización concretos registrados.

## Literatura y alcance de las decisiones

[CLAIM 2024](https://doi.org/10.1148/ryai.240300) orienta transparencia y
reproducibilidad en imagen médica. Se consultaron la página editorial y el
[checklist oficial de RSNA](https://rsna.github.io/claim/checklist.html).
El mapa de trabajo es: datos/preprocesamiento, ítems 7–13; referencia, 14–18;
particiones e independencia, 19–20; muestra, 21; modelo/inicialización y
entrenamiento, 22–27; evaluación e incertidumbre, 28–33; flujo de casos y
fallos, 35–39; límites y acceso al protocolo, 40–43. El registro de ensayo
clínico, ítem 34, no corresponde a esta comparación retrospectiva técnica.
No se declara cumplimiento integral: faltan comprobaciones de datos y referencia.

[TRIPOD+AI 2024](https://doi.org/10.1136/bmj-2023-078378) complementa el reporte
del modelo de predicción. Se consultó su
[suplemento oficial](https://www.tripod-statement.org/wp-content/uploads/2024/04/TRIPODAI-Supplement.pdf):
fuentes y participantes (5–6), preprocesamiento (7), definición del desenlace
(8), tamaño muestral (10), faltantes (11) y uso de los datos sin fuga entre
particiones (12a). Se documentarán por separado desarrollo y evaluación,
incluyendo exposición sin etiquetas. No se inventará un cálculo de potencia
ni se interpretará la disponibilidad de imágenes como suficiencia estadística.

Ambas son guías de **reporte**, no recetas de transformación. Ninguna prescribe
±8 L*, un margen de dos píxeles, MoCo, este presupuesto ni los criterios de
avance siguientes. Esas son decisiones propias y se registran como tales.

[CIRCLe, Pakzad et al.](https://workshop.isic-archive.com/2022/paper_pakzad.pdf)
usa StarGAN y consistencia supervisada entre representaciones. No es la receta
de este ensayo. La variante aquí propuesta usa el objetivo contrastivo existente,
sin diagnósticos para el encoder. Es una adaptación propia, no reproducción
de CIRCLe ni de MoCo v3 oficial. El examen previo de fuentes y tesis está en
[el informe de investigación](tono-investigacion-decision.reporte.md).

## Datos, unidades y exposición previa

- Fuente histórica de entrenamiento: manifiesto SHA-256
  `afcfab263229f8bf08ffb412344e49a70d650f880b518d88e1078a8d1201eabb`;
  el recibo MoCo informa 33.620 filas `source_fit` y 1.134 `pad_adapt`.
  Se verificaron su hash, campos y conteos en
  `config/ssl-overlay-v1/mixed-fit.jsonl` de la campaña remota. Hay otra copia
  binariamente idéntica bajo `config/skindisnet-phone-pair-v1/`.
  Falta vincular cada imagen y máscara con sus hashes; la igualdad del
  manifiesto no sustituye verificar el contenido de las imágenes.
- PAD de desarrollo: 1.134 imágenes; HAM de desarrollo: 1.528. Ya se vieron
  sus resultados A0/A1 y errores: ninguno es ahora una confirmación intacta.
- PAD participa sin etiquetas en el encoder: evaluación **transductiva de
  desarrollo**. CV del lector no corrige esa exposición. No atribuir alcance
  inductivo por omitir diagnósticos del manifiesto SSL.
- La unidad de agrupación disponible es `identity_component_id`. Hay que auditar
  sus vínculos a pacientes y lesiones; no llamarla automáticamente paciente.
  Original, copias, transformaciones y todas las imágenes del grupo permanecen
  en el mismo fold. Duplicados de contenido y casi duplicados se inspeccionan
  antes de congelar datos, sin consultar el rendimiento de los brazos nuevos.
- Registrar además la exposición del segmentador a imágenes, pacientes y
  máscaras de evaluación. El teacher 026 usa supervisión y no constituye
  segmentación completamente sin etiquetas. Sus métricas históricas no
  certifican piel pura en PAD ni independencia de una cohorte nueva.
- Las máscaras expertas, si existen para una auditoría, sirven como referencia
  de evaluación: no sustituyen la máscara predicha que consume la intervención.
  FOV/QA/ITA no son anotaciones de fototipo ni una referencia clínica de piel.

## Contraste fijado antes de obtener resultados nuevos

| Componente | Control M0 | Intervención M1 |
|---|---|---|
| Inicio | Mismo DINOv2 público y estados iniciales de cabezas | Idénticos a M0 de la misma semilla |
| Entrenamiento | Receta MoCo-v3-style histórica | Misma receta |
| Vistas | Dos crops independientes y flips históricos | Mismos crops/flips; una vista recibe tono protegido |
| Objetivo | InfoNCE simétrico existente | El mismo, sin pérdida adicional |
| Piel/lesión | Misma lectura y QA, sin alterar RGB | Máscara 026 congelada y restauración final |
| Evaluación principal | RGB natural | RGB natural |

Ambos brazos reinician desde el inicializador público. No se presentan como
continuación de los checkpoints adaptados. Los checkpoints históricos MoCo,
VICReg y SimSiam permanecen referencias; no reemplazan el control nuevo.
La primera comparación de aprendizaje cubre **MoCo**. Extender a VICReg/SimSiam
requiere un protocolo de su objetivo, sin seleccionar solo la familia que gane.

Presupuesto fijado: 6.000 pasos, batch 16, semillas SSL 42/43/44 en ambos brazos;
seis entrenamientos. Bloques 0–7 y patch/pos/cls congelados; teacher EMA 0,99;
AdamW con LR backbone 1e-5, cabezas 1e-4 y weight decay 0,05; temperatura 0,2;
sin cosine anchor. No early stopping por F1; checkpoint final del paso 6.000.
Son valores heredados del proyecto, no parámetros óptimos avalados por literatura.

Dentro de cada par se registrarán hashes de backbone, projector, predictor,
teacher y estados RNG antes del primer paso. Se reproducirán muestreo de filas,
fronteras de batch y geometrías. La asignación tonal usa hash de semilla, paso
e imagen, sin consumir los RNG del muestreo. Igualar pasos, datos y forwards;
registrar también tiempo, memoria y coste adicional de máscaras/transformación.

## Intervención propia: contrato preciso

1. Imagen RGB con el mismo contrato de lectura que el trainer histórico:
   `PIL.convert('RGB')`. No introducir simultáneamente una corrección EXIF.
   Las máscaras deben corresponder a esa orientación y al hash exacto de imagen.
2. `RandomResizedCrop(224, scale=(0.4,1.0), ratio=(3/4,4/3))`, bilineal, y
   flip horizontal con probabilidad 0,5, como el helper inspeccionado.
3. Proyectar máscaras con el mismo crop y flip. Conservar cualquier ocupación
   de lesión o exterior del FOV mediante BOX flotante; proteger además un margen
   fijo de dos píxeles en 224. No calibrar ese margen mirando F1.
4. Un hash independiente elige una de las dos vistas y signo de perturbación.
   Un paso histórico equivale a 8 L*: signos simétricos ±8, sin usar luminancia,
   diagnóstico, fototipo ni predicción del lector para decidir intensidad.
   Es simetría de asignación; clipping y fallback pueden desbalancear el efecto.
   Registrar dirección, magnitud efectiva, saturación y frecuencias realizadas.
5. Aplicar cambio a piel predicha y restaurar píxeles protegidos desde la vista
   natural final. Después solo `ToTensor` y normalización ImageNet. Queda
   prohibido otro crop/resize posterior que invalide la protección.
6. QA padre y QA de crop conservan umbrales técnicos existentes. Si fallan,
   usar identidad y contar el caso. Si la forma, dtype, hash o vínculo de la
   máscara son incorrectos, detener: no convertir corrupción en fallback.

La lectura debe tolerar imágenes truncadas según la política del proyecto.
Un archivo ilegible tendrá placeholder determinista, identidad tonal y recibo
de fallo compartidos por los dos brazos; no se elimina del denominador ni se
introducen reintentos que cambien el muestreo. Si el contenido cambia respecto
al hash congelado, detener por integridad. La carga y este comportamiento aún
requieren implementación y prueba en el wrapper de entrenamiento.

±8 L* es una hipótesis acotada de luminosidad, no una transferencia validada
de fototipo ni normalización fisiológica. Se conserva esa escala histórica
para limitar cambios, no porque haya mejorado el benchmark; el contraste previo
de oscurecimiento fijo fue negativo. No se probará una grilla de magnitudes,
márgenes o pesos hasta obtener un positivo.

El módulo `src/dermssl/moco_tone_views.py` implementa la vista y asignación.
Todavía no implementa el join de máscaras ni el loop completo del trainer.
Los pares siguen teniendo crops independientes: el contraste mide añadir tono
a esa receta, no aislar invariancia tonal pura frente a una tercera vista idéntica.

## Análisis y decisiones posteriores

Resultado principal exploratorio: diferencia M1−M0 de macro-F1 **PAD natural**.
Para cada semilla SSL, promediar macro-F1 de las tres semillas CV; después
promediar las tres diferencias SSL. No sustituir esa definición por F1 de
probabilidades promediadas si resulta más favorable. HAM es secundario y se
reporta aparte. Publicar también cada semilla, recall por clase, matriz de
confusión, NLL, Brier multicategoría y ECE top-label de 15 bins fijos de igual
ancho. No ajustar temperatura o umbrales con folds externos.

Lector histórico: features CLS, L2 por imagen, LR balanceada, C en
`[0.3,1,3,10,30,100]`, máximo 2.000 iteraciones; CV externa 5, interna 3;
semillas CV `20261025/20261026/20261027`. Congelar listas concretas de grupos y
clases, no solo semillas. Reajustar C y lector dentro de los folds de cada brazo.
La extracción natural conserva resize cuadrado 224 bicúbico, sin crop ni TTA,
CUDA BF16 y fronteras/orden de batches de 16 de la campaña; no confundir este
contrato de evaluación con los crops bilineales de entrenamiento.
Si se necesita normalización aprendida, ajuste solo en el entrenamiento del
fold; no agregarla ahora de forma unilateral.

Incertidumbre descriptiva: bootstrap pareado por componente de identidad,
5.000 réplicas, RNG 20261102; mismos remuestreos para brazos, semillas y folds.
Calcular la estadística principal definida arriba en cada réplica. IC percentil
95% condicionado a los modelos entrenados, sin independencia clínica acreditada
ni incertidumbre de nuevas semillas. Reportar las tres diferencias SSL sin
tratar los tres CV como nueve entrenamientos independientes. No declarar
significancia por comparar muchos IC secundarios; no habrá pruebas múltiples
confirmatorias en este lote exploratorio.

Criterio de avance **de ingeniería**, propuesto antes de los nuevos resultados:
considerar una confirmación únicamente si delta medio PAD >0, delta medio HAM
≥0 y el recall medio de melanoma no cae en ninguno de los dos datasets, además
de cumplir integridad y ausencia de colapso. No es un margen clínico validado,
ni prueba de superioridad. Si hay mejor F1 con peor recall de melanoma, no
declarar éxito del pipeline. Si no se cumple, conservar resultado y estudiar
fallos; cualquier cambio posterior será otra versión, con sus intentos completos.

Colapso/olvido: panel sin etiquetas fijado por hash, 16 imágenes distintas,
seguido en ambos brazos cada 1.000 pasos. Registrar norma, varianza por dimensión,
coseno entre ejemplos, rango efectivo y deriva respecto al inicializador.
Detener por tensores/loss no finitos o varianza exactamente cero en CLS de
entradas distintas; otros indicios se reportan, no generan selección oportunista
del mejor checkpoint. El primer smoke test verifica plumbing, no decide por F1.

## Confirmación y límites de afirmación

La cohorte confirmatoria **no está identificada ni acreditada**. Antes de abrir
sus etiquetas o resultados se necesitan origen/licencia, referencia diagnóstica,
grupos verificables y auditoría frente a todo entrenamiento/selección, incluido
el segmentador. Congelar pipeline, lector, clases, exclusiones, estimando y
tamaño requerido según precisión; no reutilizar PAD/HAM de desarrollo como
prueba intacta. Una CV nueva sobre casos ya examinados no crea independencia.

El protocolo actual no mide equidad por Fitzpatrick. No se inferirá FST de ITA
o del color sintetizado. Evaluar equidad requerirá anotaciones y soporte
adecuados, objetivos y análisis propios; evitar conclusiones clínicas causales.

## Trazabilidad, desviaciones y ejecución

La [configuración deshabilitada](../../plan-segmentacion/metodos-v8/launch-preparation/protocols/tone-ssl-moco-v1.draft.json)
contiene pins y bloqueos. La evidencia técnica está en
[`tone_ssl_protocol_20261102`](../../resultados/auditoria_v8/tone_ssl_protocol_20261102/README.md).
Se preservaron antes de editar el task y el informe anteriores.

Antes de lanzar faltan: hash por imagen del manifiesto verificado, caché de máscaras de
todo el pool con recibos, fuentes del wrapper de entrenamiento, paridad del
batch completo, estados iniciales y replay de varios pasos, cierre de revisión,
controlador con lock y destinos nuevos, inspección actual de recursos y acción
de lanzamiento explícita. La confirmación clínica tiene bloqueos adicionales.
Dos GPU permitirán ejecutar un par por semilla en paralelo; no lanzan seis
procesos a la vez. No reasignar automáticamente un fallo a otra configuración.

Toda desviación tendrá fecha, motivo, archivos/hash, etapa y conocimiento de
resultados al decidir. Mantener negativos, fallos de preparación y denominadores.
Los JSON son fuente de tablas. No cambiar cifras, gates ni historia publicada.
