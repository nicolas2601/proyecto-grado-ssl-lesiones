# 68 — Localización y encuadre automático de la lesión: protocolo de prueba

**Estado:** protocolo fijado el 2026-12-14, antes de probar cualquier variante de encuadre automático en DDI.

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
