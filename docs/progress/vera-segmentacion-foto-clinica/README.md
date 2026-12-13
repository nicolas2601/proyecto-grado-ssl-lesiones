# Segmentador de VERA sobre fotografía clínica: reproducción de la falla

Fecha: 2026-11-16. Estado: evidencia exploratoria, n = 9, juicio visual sin verdad de campo.

## Qué se probó

- Servicio: `POST https://vera.tikno.pro/api/analyze?model=MOCO_HAM7`.
- Segmentador que respondió (`segmentation.identity`): `dermlip-resnet34-unet-teacher`,
  corrida `abl026-resnet34-ima0-s42`, release v10.4.1, SHA-256 `8077055d…68203b1`, entrada 224.
- Imágenes: nueve fotografías de PAD-UFES-20 tomadas del espejo
  `huggingface.co/datasets/SalmaneExploring/pad-ufes-20`. **El espejo no se verificó contra
  la publicación original en Mendeley.** Selección con `random.seed(42)` por región
  anatómica (`seleccion.csv`). El SHA-256 de cada archivo enviado está en `mediciones.json`.
- Referencia dermatoscópica: la imagen pública de ejemplo de la aplicación (P. Tschandl,
  CC BY-SA 4.0): área 0,0138, una región, cero píxeles en el borde.

## Resultado

`mediciones.json` trae las cifras por imagen y `hoja-contornos.png` el contorno
superpuesto (verde) sobre cada fotografía.

| Lectura visual | n | Imágenes |
|---|---:|---|
| Falla clara: la máscara cubre anatomía o fondo, no la lesión | 4 | `PAT_844_1605_308` (labio completo), `PAT_181_281_54` (bigote y labio), `PAT_299_1455_759` (pliegue de la oreja y fondo que no es piel), `PAT_1414_1433_570` (mano) |
| Dudosa | 3 | `PAT_904_1737_511` (sigue la tinta del marcador quirúrgico), `PAT_31_43_129`, `PAT_380_1540_525` |
| Limpia | 2 | `PAT_1451_1560_616`, `PAT_1275_955_131` |

La clasificación en «falla», «dudosa» y «limpia» es una lectura visual de quien corrió la
prueba. PAD-UFES-20 no tiene máscaras expertas, así que no hay Dice.

## Qué distingue a las fallas en esta muestra

| Señal | 4 fallas claras | 5 restantes |
|---|---|---|
| Píxeles de máscara sobre el borde de la imagen | 238 a 700 | 0 en todas |
| Fracción de área | 0,34 a 0,68 | 0,08 a 0,25 |
| Más de una región significativa (≥ 0,5 % del área de máscara) | 2 de 4 | 3 de 5 |

La fragmentación, que es el criterio de abstención ya implementado
(`docs/progress/abstencion-fragmentacion.md`), detecta solo dos de las cuatro fallas
claras. El contacto con el borde las separa a las cuatro. Con n = 9 esto es una hipótesis
de criterio, no una validación: falta medirlo contra verdad de campo.

## Paridad local

El ONNX publicado en el release v10.4.1 (mismo SHA-256 que informa el servicio) se corrió
en local con el preprocesamiento del propio release. IoU entre la máscara local y la que
devolvió el servicio: 1,0000 en ocho imágenes y 0,9999 en una. Los experimentos
siguientes pueden correr en local sin tocar el servicio.

## Variantes de inferencia (mismas nueve imágenes, corrida local)

`variantes-inferencia.png`, columnas: cuadro completo, sin remoción de pelo, recorte
central al 60 %, promedio de mosaicos 2×2 con el cuadro completo. Lectura visual:
ninguna corrige las fallas. Sin remoción de pelo las máscaras se reducen (labio 0,47 a
0,16; bigote 0,68 a 0,29) pero siguen sobre anatomía; el recorte central traslada el
contacto al borde del recorte; los mosaicos no mejoran. Las dos imágenes limpias se
mantienen en las cuatro variantes.

## Prevalencia en una muestra aleatoria de 300 fotografías

Muestra: `random.seed(42)`, 300 de las 2.298 filas de `metadata.csv` ordenadas por
`img_id` (`muestra300.csv`). Corrida local con el ONNX del release; cifras por imagen en
`prevalencia300.jsonl`. Las señales se miden sobre el mapa de 224×224. Intervalos:
aproximación normal al 95 %.

| Señal | Casos | Proporción |
|---|---:|---:|
| Máscara vacía | 1 | 0,003 |
| Toca el borde (`border_frac` > 0) | 121 | 0,403 ± 0,056 |
| Más de una región significativa (`n_sig` > 1) | 120 | 0,400 ± 0,055 |
| Área ≥ 0,30 | 63 | 0,210 ± 0,046 |
| Toca el borde o fragmenta | 165 | 0,550 ± 0,056 |
| Firma limpia: no toca el borde, una región, área < 0,30 | 124 | 0,413 ± 0,056 |

Mediana de área 0,137. Dos cifras coinciden con las medidas el 2026-11-05 en UNABIA
sobre las 1.134 imágenes de `pad_adapt` (fragmentación 41,0 %, mediana de área 0,141;
`docs/progress/mascaras-026-caracterizacion-y-cota-humana.md`), lo que respalda que el
espejo y la corrida local reproducen aquel insumo.

Contacto con el borde por región: tronco y muslo (pecho, espalda, abdomen, muslo) 14 de
89; cara, nariz, oreja, labio, cuero cabelludo y mano 65 de 126.

## Revisión visual de 24 + 24 máscaras

`revision-toca-borde.png` y `revision-no-toca-borde.png`: 24 imágenes al azar de cada
grupo (`random.seed(7)`). Lectura visual de quien corrió la prueba, sin cegamiento y sin
criterio clínico:

- No tocan el borde: alrededor de 21 de 24 delimitan una lesión de forma plausible.
- Tocan el borde: alrededor de 17 de 24 cubren piel sana, pliegues, sombras, vello o
  tinta; en las 7 restantes la lesión está bien delimitada y lo que toca el borde es una
  región secundaria espuria.

Estas proporciones no son una medición: sirven para decidir qué medir con verdad de
campo.

## Qué queda por hacer

1. Medir sobre ISIC 2018 (2.594 máscaras expertas, filas ya calculadas en UNABIA) si el
   contacto con el borde predice Dice bajo en dermatoscopia y cuánta cobertura cuesta.
   En dermatoscopia una lesión grande puede tocar el borde de forma legítima.
2. Anotar a mano una muestra de PAD-UFES-20 para tener Dice en fotografía clínica. No se
   encontró un banco público utilizable: el de la Universidad de Waterloo tiene los
   enlaces de descarga rotos (redirigen a la portada, verificado el 2026-11-16) y
   Dermofit es de pago.
3. Con ese banco, evaluar un reentrenamiento que incluya dominio clínico.

## Límites

- Nueve imágenes, una sola semilla de selección, sin verdad de campo.
- No se probó la cabeza `MOCO_PAD6`; la segmentación no depende de la cabeza.
- `measure_masks.py` espera las respuestas JSON del servicio, que no se versionan porque
  contienen las máscaras en base64; las cifras derivadas están en `mediciones.json`.
