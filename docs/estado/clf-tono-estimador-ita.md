# Estado: el estimador de ITA y el anclaje de la transformacion tonal | 2026-11-04

> **Registro histórico:** conserva el contrato/diagnóstico de su fecha; no es instrucción de lanzamiento vigente. Para decisiones y cifras actuales consultar [ESTADO](../ESTADO.md) y [CIFRAS](../CIFRAS.md). Las afirmaciones de causa, dosis ITA realizada o disponibilidad de máscaras deben leerse con las correcciones posteriores.

Consolida la investigacion del 2026-11-04 sobre por que el brazo tonal daba nulo y que se
puede anclar. Cada afirmacion lleva su estado: **VERIFICADO**, **NO VERIFICADO** o
**INFERENCIA**. Las inferencias que luego se midieron quedan marcadas como retiradas.

Companion: [`clf-paridad-p2bis.md`](clf-paridad-p2bis.md) (el contraste y su cierre) y
[`tono-analisis-primario-v1.md`](tono-analisis-primario-v1.md) (el plan de analisis).

## Resumen en una linea

El estimador de ITA **si** mide melanina (Spearman -0,758 contra verdad de campo fisica). Lo que
no se puede es etiquetar **categorias** de Fitzpatrick por imagen, ni anclar a la etiqueta
`fitspatrick` de PAD, que es un atributo del paciente y no del pixel.

## La cadena, en orden

### 1. La causa raiz del nulo. VERIFICADO

`tone_augment_lab.sample_ita_delta` devuelve `Uniforme(-25, +25)` derivado de un hash,
**desacoplado de la imagen**. Corbin & Marques (IEEE Access 11:78339) ec. 7 hace lo contrario:
`ita_delta = ITA_medido - ITA_objetivo`.

Los coeficientes **ya eran correctos**: `b += ita_delta*0.50` y `L -= ita_delta*0.12` coinciden
exacto con sus ecuaciones 8 y 9.

Consecuencias medidas sobre las seis semillas materializadas:

| | |
|---|---|
| mediana \|ΔITA\| | 12,5° — que es exactamente la mediana de \|U(-25,25)\| |
| p95 \|ΔITA\| | 23,8° — que es exactamente 0,95·25 |
| b\* cambia de **signo** | **73 %** de las imagenes (72,8-73,2 % en las seis) |
| recorte de gamut | 25 % |

El signo de b\* separa amarillo de azul. La piel es amarilla. Voltearlo no da otro fototipo: da un
color no fisiologico. Al SSL se le pidio invariancia frente a una **corrupcion**.

### 2. Los detectores de piel. VERIFICADO

`fitzpatrick.estimate_fst` define piel por **negacion** (no lesion, no borde), lo que retiene pelo,
reflejos y burbujas. Los dos papers usan **deteccion positiva**. Modulo nuevo
`src/dermssl/tone_augment_fst.py` (26 pruebas) implementa ambos.

Tasa de ITA indeterminado sobre 300 imagenes del pool:

| metodo | `ok` | indeterminado | sin piel |
|---|---:|---:|---:|
| negacion (actual) | 52,0 % | 46,7 % | 0,0 % |
| **YCbCr (Corbin)** | **68,0 %** | **22,3 %** | 9,7 % |
| dominante (Bencevic) | 49,3 % | 50,7 % | 0,0 % |

Dos defectos corregidos al implementar:

- **En la fuente.** Las ecuaciones 5 y 6 de Corbin, impresas con `>=`, **rechazan piel real**
  (piel clara da Cr 149,2 contra un limite de 176,6). La regla canonica de Chai & Ngan usa `<=`.
  Se usa `<=`, documentado en el modulo, con un test que falla si alguien restaura la direccion
  impresa.
- **Propio.** El Otsu devolvia el centro del bin ganador, que cae por debajo del valor oscuro que
  debe capturar. Va el borde superior.

### 3. Contra la etiqueta de PAD: no funciona. VERIFICADO

PAD-UFES-20 trae fototipo en la columna **`fitspatrick`** (mal escrita en el dataset; un grep por
"fitz" la pierde). Sobre 400 imagenes, linea base trivial (decir siempre FST2) = **58,6 %**:

| metodo | cobertura | acierto | ±1 FST |
|---|---:|---:|---:|
| negacion (actual) | 83,0 % | 20,8 % | 61,1 % |
| YCbCr (Corbin) | 89,5 % | 20,9 % | 60,1 % |
| Bencevic reducido | 78,8 % | 23,5 % | 69,2 % |
| Bencevic + CLAHE | 78,5 % | 22,0 % | 70,4 % |
| Bencevic COMPLETO | 79,0 % | 20,9 % | 70,9 % |

Cinco configuraciones, todas ~35 puntos **bajo** una constante. Completar Bencevic (CLAHE +
Dullrazor, reusando el `elongated_hair_mask` que el proyecto ya tenia) no mejoro el acierto.

**Recalibrar los umbrales recupera mucho pero topa en la tasa base.** Ajustando cortes en una
mitad y midiendo en la otra: Groh importados 19,4 % → cuantiles 38,6 % → optimizados **53,3 %**,
contra 55,8 % de la constante. Los cortes optimizados salen `[68.3, -44.5, -47.5, -65, -75]`: FST2
absorbe casi todo el rango. **El optimizador convergio al predictor constante.**

### 4. INFERENCIA RETIRADA: "ordena bien pero clasifica mal"

Lo afirme apoyandome en el 70,9 % dentro de ±1 categoria, **sin compararlo contra la base trivial
de ±1, que es 95,1 %** (decir siempre FST2 ya cubre FST 1, 2 y 3). El estimador esta por debajo de
la constante tambien en ±1.

Medido como corresponde, con correlacion de rangos contra `fitspatrick`:

| detector | Spearman | p |
|---|---:|---:|
| YCbCr | +0,027 | 0,50 |
| Bencevic | -0,035 | 0,41 |

Cero senal contra esa etiqueta, y el del YCbCr con el signo invertido.

### 5. La prueba que resuelve la ambiguedad. VERIFICADO

La medicion anterior no separaba "el estimador es malo" de "la etiqueta es ruidosa". S-SYNTH si:
tiene **melanina e iluminacion controladas** (50 valores de `mel` entre 0,01 y 0,50 × 19 entornos
de luz) y mascara de lesion. Muestra de 450, `variant=full`:

| detector | Spearman ITA vs melanina | p | cobertura |
|---|---:|---:|---:|
| **YCbCr** | **-0,758** | 1,15e-84 | **99,6 %** |
| Bencevic | -0,638 | 4,61e-47 | 88,7 % |

La mediana de ITA cae monotona de **64,6 (mel 0,01) a -45,1 (mel 0,50)**: 113 grados siguiendo la
melanina. Relacion senal/ruido (rango entre melaninas sobre IQR dentro de una melanina fija) =
**5,53**.

**Mismo codigo: -0,758 contra melanina fisica, +0,027 contra `fitspatrick`.** La diferencia esta en
la etiqueta, no en el estimador. El campo de PAD es un atributo **del paciente**, no del tono
visible en esa foto.

Corroboracion independiente: una sesion previa (engram #1993 local / #2305 VPS) midio Pearson
**-0,705** contra la melanina verdadera usando el CSV publicado de Bencevic, sin bajar imagenes.
Dos rutas distintas, misma conclusion.

### 6. El limite que sobrevive. VERIFICADO

El IQR **dentro de una melanina fija** es de ~20°, que es el ruido de iluminacion sobre los 19
entornos. Los cortes de Groh miden entre 12 y 23° de ancho: **la incertidumbre de una sola imagen
es comparable al ancho de una categoria entera**. Por eso la clasificacion de 6 bandas por imagen
falla aunque el estimador funcione, y por eso Bencevic colapsa a 3 bandas y reporta 57 % de
exactitud balanceada, que describe como a la par del desempeno humano.

Cuadra con lo ya medido por el proyecto: el ITA estimado tiene ~22 % de componente de iluminacion.
Con rho -0,758 la melanina explica ~57 % de la varianza de rango, la iluminacion ~22 %, el resto
lesion, sangre, pelo y rotacion.

## Que queda habilitado y que no

| | estado |
|---|---|
| Coeficientes de Corbin (ecs. 8-9) | **validado**, ya estaban bien |
| YCbCr como detector de piel | **elegido con criterio medido**: mejor correlacion y mejor cobertura |
| ITA como medida **continua** en grados | **validado** contra verdad de campo fisica |
| ITA como etiqueta **categorica** FST por imagen | **refutado**, y no se arregla recalibrando |
| Anclar a `fitspatrick` de PAD | **refutado**, la etiqueta no describe la imagen |
| Pool con fototipos IV-VI | **refutado**, ~3 % y robusto al metodo de medicion |

**Oportunidad nueva, no explotada todavia:** S-SYNTH permite validar **la transformacion misma**
contra verdad de campo. Se aplica el desplazamiento a una imagen de melanina conocida y se
comprueba que el ITA resultante coincide con el de imagenes reales a la melanina objetivo. Ningun
otro dataset lo permite, porque ninguno tiene el parametro fisico controlado.

## Donde esta todo

| Que | Donde |
|---|---|
| Modulo nuevo con los dos detectores | `src/dermssl/tone_augment_fst.py` |
| Pruebas (26, en verde) | `tests/test_tone_augment_fst.py` |
| Modulo v1, **congelado, no modificar** | `src/dermssl/tone_augment_lab.py` |
| Magnitud real de la transformacion | UNABIA `~/work/p2bis-20261103/tone_magnitude_stats.json` |
| Scripts de medicion | UNABIA `/tmp/{diag_lab,diag_ita,cmp_detectors,val_pad,val_pad2,calib,order,ssynth_test}.py` |
| S-SYNTH | UNABIA `~/work/ssynth-20261103/` (`ssynth_index.jsonl`, `extracted/output_10k`) |
| PAD-UFES-20 con `fitspatrick` | UNABIA `~/work/pad_ufes_20/metadata.csv` |
| Papers | `Anteproyecto/bibliografia/Pakzad2022_CIRCLe.pdf`, `.../Importantes/CorbinMarques2023_skin_classifier_bias.pdf`, `.../Importantes/Bencevic2024_skin_color_segmentation_bias.pdf` |

**Engram.** El hallazgo principal esta en los dos, bajo **claves de proyecto distintas**:
engram local bajo `proyecto-de-grado` (**#2048**), engram del equipo bajo
`proyecto-grado-ssl-lesiones` (**#2322**). Buscar en el local filtrando por
`proyecto-grado-ssl-lesiones` **no devuelve nada**. Cadena completa: #2045 (causa raiz), #2046
(validacion PAD), #2047 (retractacion), #2048 (S-SYNTH resuelve).

## Decision abierta para la maestra

La Fase 1 del plan cambia lo que se puede **afirmar**: de "simulamos cambio de fototipo" a
"desplazamos el ITA en grados, validado contra melanina". Es honesto y ahora esta respaldado por
verdad de campo, pero no es una afirmacion sobre fototipos.

Para sostener una afirmacion sobre fototipos haria falta un dataset con FST real (DDI: 656
imagenes, FST I-VI, biopsia, emparejado por diseno). Y queda el hueco de motivacion: no se
encontro ningun estudio publicado de distribucion de fototipos en Santander, y Sanclemente et al.
2008 (n=911, Antioquia) concluye que Fitzpatrick no correlaciona bien con la MED medida en
poblacion hispana.
