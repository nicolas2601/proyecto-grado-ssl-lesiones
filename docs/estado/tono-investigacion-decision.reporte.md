# Transversal v8: revisión del transformador de tono y decisión experimental

Fecha: 2026-11-02. Revisión narrativa acotada; no es una revisión sistemática ni
una validación clínica. Se revisaron secciones de método, entrenamiento y
limitaciones de fuentes primarias y los archivos locales descritos en
`resultados/auditoria_v8/full_three_ssl_20261102/tone_literature_sources.json`.
No se modificó el documento LaTeX abierto ni se lanzó entrenamiento.

## Decisión principal

Conservar el experimento negativo como una ablación de perturbación L* fija,
no como evaluación definitiva de CIRCLe ni de todo el pipeline de la tesis.
La siguiente prioridad es verificar el contrato de color y protección de píxeles
al tamaño de entrada del encoder y definir en qué fase debe aprenderse invariancia.
No ajustar intensidad y repetir el mismo contraste hasta conseguir un positivo.

## Tres procedimientos distintos

| Procedimiento | Transformación | Qué aprende | Alcance de la evidencia |
|---|---|---|---|
| CIRCLe original | StarGAN condicionado por dominio de tono | Extractor y clasificador con clasificación y distancia entre representaciones original/sintética | Fitzpatrick17K, clasificación supervisada; no prueba directa del pipeline SSL actual |
| Diseño SSL del proyecto, docs/22 y docs/28 | Pares de la misma imagen, geometría y fotometría controladas salvo cambio de tono | Encoder SSL con un término de consistencia propio | Propuesta/adaptación que debe auditarse y evaluarse por separado |
| Lote completo recién ejecutado | Perturbación L* −8 en piel predicha, aplicada a las imágenes de cada brazo | Encoders congelados; lector LR reajustado en CV por brazo | Prueba de desarrollo negativa para esta intervención, sin pérdida de consistencia del encoder |

Fuente CIRCLe: Pakzad, Abhishek y Hamarneh, método §2.3, pp. 4–5; entrenamiento
§3.2, p. 7 del [PDF primario](https://workshop.isic-archive.com/2022/paper_pakzad.pdf).
Utiliza un generador entrenado por dominios y una pérdida cuadrática entre
representaciones. No describe un simple reemplazo de imágenes por oscuras con
encoder congelado. Sus resultados no garantizan beneficios en PAD/HAM.

Hay además una cuarta pieza histórica en el código: `finetune/circle_torch.py`
regulariza **logits del probe** con MSE, manteniendo congelado el encoder. Eso
tampoco equivale a la consistencia entre embeddings descrita en la tesis.

## Hallazgos comprobados y límites causales

1. **Desalineación del experimento con parte de la propuesta.** El lote A0/A1
   no entrenó invariancia en el encoder. No permite concluir que ese mecanismo
   haya fallado. La sustitución de imágenes cambia la distribución que ve el
   encoder congelado; el ajuste del lector no obliga a recuperar información
   que ya se haya perdido en sus embeddings.
2. **Protección anterior al resize.** El código conserva píxeles nativos de la
   lesión predicha y fuera del FOV. Después, el resize bicúbico mezcla vecinos.
   El diagnóstico sobre los primeros diez casos de cada dataset encontró cambios
   en píxeles de la máscara de lesión proyectada al tamaño del encoder en los
   veinte casos. Los detalles se generan en `resize_diagnostic.json`. La
   proyección por vecino más cercano es un control geométrico, no una máscara
   experta: no acredita daño a tejido real ni cuantifica su efecto sobre F1.
3. **Errores de segmentación y diferencias de dominio.** El QA por cobertura
   no certifica piel pura. Un falso negativo puede incluir lesión real en la
   región modificada; un Dice ISIC alto no acredita ese contrato en PAD.
4. **Intensidad fija y significado de color.** Oscurecer siempre L* no estima
   un objetivo de tono, iluminación ni cambio fisiológico de fototipo. El
   contraste lesión–piel puede cambiar aun cuando se conserve el interior de
   la máscara. Es una hipótesis explicativa, no causa ya aislada.
5. **Pérdida concentrada por clase.** `class_diagnostic.json` contiene recall y
   matrices promedio de las predicciones existentes. Por ejemplo, en PAD la
   pérdida de recall de melanoma con SimSiam es importante. Son descripciones
   de desarrollo con pocos melanomas; requieren inspección y no prueban por sí
   solas si falló máscara, color o representación.

Los problemas de batch BF16 y preprocesamiento ya se corrigieron para reproducir
A0. No deben usarse como explicación automática del efecto A1: A0 reproduce
exactamente las referencias en los resultados finales verificados.

## Qué aporta la literatura adicional

- **Seth y Pai, preentrenamiento y equidad.** El PDF local compara head tuning
  y full tuning y encuentra dependencia del dataset; no respalda una receta
  universal ni que mayor rendimiento SSL implique mayor equidad. Se revisaron
  abstract, secciones de metodología y discusión/resultados. El archivo incluye
  aviso de descarga autorizada UNAB; eso no equivale a un acceso institucional
  en vivo durante esta sesión.
- **Alipour, Burke y Courtney, límites del ITA.** Abstract y discusión del PDF
  local advierten sensibilidad a iluminación y mala correspondencia con FST
  bajo condiciones no controladas. No usar ITA como verdad de fototipo para
  entrenar un transformador o certificar equidad sin validación adicional.
- **Galdran et al.** Proponen augmentación durante entrenamiento usando
  iluminantes estimados, no una dirección fija de luminosidad como tono destino.
  Es una alternativa si el objetivo es variación de adquisición; no demuestra
  mitigación por fototipo. Se verificó el resumen primario y la descripción del
  método disponible en [arXiv](https://arxiv.org/abs/1703.03702).
- **FairDisCo.** Advierte que color de lesión y atributo sensible pueden compartir
  información: eliminar indiscriminadamente atributos puede perjudicar el
  diagnóstico. Propone aprendizaje supervisado con ramas adicionales; no es una
  sustitución directa compatible con la promesa de encoder SSL sin diagnósticos.
  Se revisaron introducción y método del [PDF de autores](https://www.cs.sfu.ca/~hamarneh/ecopy/eccv_isic2022b.pdf).

Los PDFs identificados de LUTSeg/TiSage y TriDermNet-HAGO tratan principalmente
segmentación. Se verificaron título, abstract y alcance; no se usan como evidencia
de que una transformación tonal mejore el clasificador. El artículo de Cassidy
sobre ISIC se identificó, pero no se revisó íntegramente para esta decisión.

## Secuencia recomendada, antes de gastar otra corrida completa

1. **Contrato de píxeles y geometría:** ejecutar control de transformación
   identidad y comprobar igualdad en la entrada final del encoder. Fijar una
   protección de máscara en ese tamaño y verificar frontera, FOV y saturación.
   Si hay referencias expertas en la cohorte pertinente, auditar también falsos
   negativos; en PAD declarar explícitamente su ausencia.
2. **Diagnóstico visual y de representación:** elegir por regla reproducible
   casos que pasan de acierto a error y controles comparables. Revisar máscaras,
   diferencias RGB/Lab, regiones alteradas, confusiones y distancias de features.
   No escoger únicamente ejemplos que apoyen una explicación.
3. **Elegir objetivo y mecanismo:** si buscamos robustez del encoder SSL,
   preparar pares original/transformada durante entrenamiento sin diagnósticos,
   evaluando después imágenes naturales. Si buscamos normalización en uso,
   definir un objetivo de color y supuestos de adquisición verificables antes
   de llamarlo normalización. Son preguntas experimentales diferentes.
4. **Ablación mínima de aprendizaje:** comparar continuación SSL con igual
   presupuesto, datos y augmentaciones; luego añadir pares de tono y, en un
   brazo separado, consistencia. Mantener MoCo como primer candidato y VICReg
   como respaldo; reservar SimSiam como referencia. La pérdida debe adaptarse
   al método elegido, controlar colapso/olvido y no introducir diagnósticos al
   encoder. Elegir pesos de consistencia solo en desarrollo interno.
   Esta es una hipótesis de adaptación propia del proyecto; no una receta
   verificada del artículo CIRCLe ni una mejora garantizada.
5. **Evaluación natural y por grupos:** conservar A0, usar mismos pacientes y
   folds para las comparaciones y reportar macro-F1, recall de melanoma y ECE.
   Evaluar cambios de brecha solo con anotaciones/grupos adecuados y soporte
   suficiente; terciles de luminancia no acreditan equidad clínica por FST.
   Toda corrección seleccionada después de mirar desarrollo necesita
   confirmación separada; no prometer una mejora antes de medirla.

Esta secuencia es una recomendación de investigación; no hay un nuevo plan de
entrenamiento habilitado ni una nueva corrida autorizada por este reporte.

## Reconciliación necesaria del capítulo abierto

### Decisión posterior: preparación prospectiva, 2026-11-02

La recomendación de aprendizaje se concretó en
[`tone-ssl-moco-v1`](tono-ssl-protocolo-v1.md), con contraste desde el mismo
inicializador público, no continuación informal de un checkpoint adaptado.
Se mantiene primero el objetivo MoCo existente; una tercera vista o pérdida
adicional requerirá una variante separada. CLAIM 2024 y TRIPOD+AI orientan el
reporte y la separación de datos; no avalan la perturbación ±8 L* propuesta.
La protección de vistas pasó controles sintéticos, pero faltan el trainer,
las máscaras del pool y una confirmación independiente. No hay resultado nuevo
de eficacia ni modificación del capítulo LaTeX.

`Anteproyecto/capitulos/resultados_discusion.tex`, apartado C2 y párrafo siguiente,
describe desacoplamiento/protección contra sesgos y una comparación que ratifica
modularidad. No están demostrados por el lote actual. El mismo documento y la
metodología señalan que el efecto tonal permanece pendiente, y `estado_arte.tex`
reconoce que no reproduce el StarGAN de CIRCLe. Debe distinguirse propuesta,
implementación y experimento ejecutado. No se editó ese archivo en esta revisión.

## Limitaciones del acceso

El navegador institucional quedó bloqueado por la herramienta al no poder
verificar su URL; no se afirma consulta de una base suscrita. Se usaron PDFs
locales y fuentes públicas primarias. La biblioteca amplía el acceso al texto
completo, pero no elimina diferencias metodológicas ni garantiza resultados
positivos. Las citas, PDFs y secciones consultadas están identificados; no se
afirma una cobertura exhaustiva de toda la literatura.
