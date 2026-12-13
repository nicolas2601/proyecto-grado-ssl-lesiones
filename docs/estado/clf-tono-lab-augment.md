# Sesion: impl  |  2026-11-03

> **Registro histórico:** conserva el contrato/diagnóstico de su fecha; no es instrucción de lanzamiento vigente. Para decisiones y cifras actuales consultar [ESTADO](../ESTADO.md) y [CIFRAS](../CIFRAS.md). Las afirmaciones de causa, dosis ITA realizada o disponibilidad de máscaras deben leerse con las correcciones posteriores.

## Tarea

Construir el modulo de **augmentacion tonal en CIELAB de dos canales** que consumira el trainer
de la Via A: mueve L\* **y** b\* de la piel predicha con la geometria de Corbin, suaviza el borde
lesion/piel, preserva la lesion pixel a pixel y reporta el efecto realizado en los dos canales.

Fase 2 de `odd/tasks/v8-via-a-entrenamiento-tonal.md`. Sin esto no hay trainer.

## Por que un modulo nuevo y no una edicion

`src/dermssl/tone_normalization.py` esta revisado por `revisor-pipeline-ml` y su contrato
prohibe modificarlo. Ademas hace otra cosa: **normaliza** hacia un objetivo estimado de los
datos (quita variacion, para inferencia). Esto **aumenta** (agrega variacion, para
entrenamiento). Son los dos lados de `circle.py` vs `tone_normalization.py` que el propio
docstring de ese modulo distingue. Mezclarlos en un archivo borraria esa distincion.

Lo que si se reusa, sin reimplementar: `srgb_to_lab`, `lab_to_srgb`, y los validadores de
mascara e imagen del modulo revisado. **No escribir una segunda validacion de mascara.**

## Lo que dice el paper, literal

Corbin & Marques, IEEE Access 11:78339-78350 (2023), seccion III-A2, ecuaciones 7-9:

```
ita_delta = ITA - ITA'
b = b + (ita_delta * 0,50)      (ec. 8)
L = L - (ita_delta * 0,12)      (ec. 9)
```

Y su Fig. 9: entrada = imagen + mascara + FST actual + FST'; convertir a CIE-LAB; ajustar L y B
**solo en los pixeles no-mascara**; salida = imagen actualizada. Paso 6 de su pipeline:
**filtrado gaussiano del borde** entre lesion y piel transformada, antes de recombinar con el
area de lesion original.

Dos cosas que nuestra implementacion actual no hace: **mover b\*** (pesa 4x mas que L\*) y
**suavizar el borde**.

## La desviacion declarada, y por que

Corbin obtiene `ita_delta` restando el ITA actual del objetivo. **Nosotros no podemos**: medido
el 2026-11-03 sobre 3.000 imagenes del pool, el **44,3 % da `ita_indeterminate`** porque su b\*
mediano es 0,74 (p05 -7,84), bajo el piso `MIN_B_FOR_ITA = 5.0`. No es un bug: la fraccion de
piel es 0,77 identica en los grupos ok y fallido. Es dermatoscopia con luz polarizada o fluido
de inmersion, donde el angulo ITA se satura y solo reporta el signo de b\*.

Hipotesis refutada en el camino, no reabrir: el campo del dermatoscopio no es la causa. Pasar
`border_mask = ~field_validity_mask` mueve la tasa de 44,5 % a 44,4 %.

**Entonces se conserva la geometria y se muestrea la magnitud.** La razon 0,50/0,12 es como
co-se-mueven b\* y L\* a lo largo del eje de tonos; para una augmentacion no hace falta un FST
objetivo, hace falta diversidad acotada. `ita_delta` se muestrea de un rango en vez de derivarse
de un ITA medido. Funciona en el 100 % del pool.

**Esto es una adaptacion, no una reproduccion. Se declara en el reporte, no se descubre despues.**

## El tope

Corbin restringe el salto a **maximo 2 tipos FST** y dice que mas alla los resultados eran
visualmente malos. Traducido a grados con la tabla de rangos ITA que el mismo cita (T1 >55,
T2 41-55, T3 28-41, T4 19-28, T5 10-19, T6 <=10), dos pasos adyacentes abarcan entre 18 y 27
grados. Se fija `MAX_ABS_ITA_DELTA = 25.0`.

**Es una eleccion declarada, no un optimo medido.** No se calibra mirando macro-F1.

## La tension que hay que resolver bien: suavizado vs preservacion

El suavizado gaussiano de Corbin y el contrato de preservacion de lesion del proyecto se
contradicen si se implementan ingenuamente: difuminar el borde con un alfa simetrico **mete
color transformado dentro de la lesion**, que es exactamente lo que el contrato existe para
impedir.

Resolucion obligatoria: el alfa de mezcla se calcula sobre la mascara de piel y luego se
**fuerza a cero sobre la lesion**. Resultado: en piel profunda alfa ~ 1 (transformado completo),
cerca del borde alfa < 1 (transicion gradual del lado de la piel), sobre la lesion alfa = 0
(original exacto, pixel a pixel). Cumple el paso 6 de Corbin sin tocar un solo pixel de lesion.

## Entra

| Pieza | Que aporta |
|---|---|
| `src/dermssl/tone_normalization.py` | `srgb_to_lab`/`lab_to_srgb` via `circle`/`fitzpatrick`, validadores de mascara e imagen, y el **formato de registro** a imitar (`applied`, `fallback_reason`, `*_requested`, `*_applied`, `*_realized`, `gamut_clipped_pixels`). **No modificar.** |
| `src/dermssl/circle.py:106` | `shift_skin_tone`: el patron de preservacion de lesion y el rechazo de mascara ausente o degenerada |
| `src/dermssl/moco_tone_views.py` | `tone_assignment`: el patron de muestreo por hash de (semilla, paso, imagen) que **no consume el RNG de muestreo**. El muestreo de `ita_delta` sigue ese patron |
| `src/dermssl/mask_manifest.py` | `build_mask_record`, `mask_sha256`: el contrato de procedencia de mascara |
| scipy | `ndimage.gaussian_filter`. Ya es dependencia de `src/dermssl/` (10 modulos la usan, incluido `pilot_adapters.py`) |

## Sale

1. `src/dermssl/tone_augment_lab.py` con:
   - `sample_ita_delta(seed, step, image_sha256, *, max_abs)` determinista por hash.
   - `augment_skin_tone(img, lesion_mask, valid_fov=None, *, ita_delta, feather_sigma, max_abs_ita_delta)`
     que devuelve `(imagen, registro)`.
   - `augment_skin_tone_from_mask_record(...)` con verificacion de procedencia, espejando
     `normalize_skin_tone_from_mask_record`.
   - `summarize_augmentation_records(records)`.
2. `tests/test_tone_augment_lab.py`.
3. El bloque Reporte de este archivo.

El registro debe traer, **para los dos canales**: `delta_l_requested/applied/realized`,
`delta_b_requested/applied/realized`, `gamut_clipped_pixels`, `capped`, `feather_sigma`,
`skin_fraction`, `lesion_fraction`, `applied`, `fallback_reason`. Sin eso un nulo no es
interpretable.

## Criterios (binarios)

1. **Magnitud cero es identidad exacta.** `ita_delta = 0` devuelve la imagen byte a byte.
2. **La lesion se preserva pixel a pixel** para cualquier `ita_delta` y cualquier
   `feather_sigma`. Se verifica con igualdad exacta sobre los pixeles de lesion, no con
   tolerancia.
3. **Mascara ausente o degenerada no transforma el marco completo**: identidad contada, con
   `fallback_reason`, igual que hace el modulo revisado. Nunca una edicion silenciosa.
4. El cociente entre el desplazamiento solicitado de b\* y el de L\* es 0,50/0,12, verificable
   sobre una imagen sintetica sin recorte de gamut.
5. `|ita_delta|` por encima de `MAX_ABS_ITA_DELTA` se recorta y el registro lo marca.
6. **b\* negativo no rompe nada** y queda registrado: el 44 % del pool tiene b\* cerca de cero o
   negativo, y un desplazamiento puede cambiarle el signo. Se mide y se publica, no se evita.
7. El muestreo de `ita_delta` es determinista en (semilla, paso, `image_sha256`) y **no consume
   ningun estado RNG mutable**.
8. El efecto realizado se reporta en los dos canales, no solo el solicitado.
9. `ruff check .` pasa y los tests de frescura de tablas pasan.
10. Revision de `revisor-pipeline-ml` **antes** de conectarlo al trainer.

## Fuera de alcance

- **No modificar `src/dermssl/tone_normalization.py` ni `circle.py`.** Si parece necesario, el
  contrato esta mal: decirlo en Bloqueos.
- **No escribir el trainer.** Es la fase 3, con su propio contrato.
- **No entrenar nada, no lanzar corridas, no tocar GPU.**
- **No calibrar `MAX_ABS_ITA_DELTA`, `feather_sigma` ni los pesos 0,50/0,12 mirando macro-F1.**
  Los pesos vienen del paper; el tope y el sigma se declaran antes.
- **No componer con la supresion de fondo.** El brazo B esta cerrado en negativo: -7,75 pp en
  PAD con 9/9 intervalos excluyendo cero.
- **No derivar FST ni hacer ninguna afirmacion de fototipo o equidad.** Los terciles de ITA del
  pool caen en 48,05 y 67,61: es todo piel clara. Bencevic et al. (CMPB 245:108044, 2024)
  descartan ISIC para evaluar sesgo por esa misma razon.
- **No tocar `pad_test` ni `ham_holdout`.** No cambiar gates. No commitear.

## Limites que se arrastran al reporte

- Adaptacion de Corbin a SSL, no reproduccion. Sus +5,6 pp de AUC no son la expectativa.
- `ita_delta` muestreado, no derivado de un ITA medido, porque el ITA es indefinido en el 44 %
  del pool. Declarado arriba con su medicion.
- Las mascaras que este modulo consume vienen del teacher 026, que entreno sobre el **99,36 %**
  de las imagenes del pool. Su calidad medida es cota superior por memorizacion.
- La circularidad mascara->tono esta medida: el gap entre el ITA con mascara y sin mascara es
  **2,5x mayor en el tercil mas oscuro** (mediana 0,867 contra 0,341).

## Densidad: caveman alto

Verificado y no verificado siempre separados, con el comando que lo demuestra.

---
## Reporte  (lo completa la sesion al terminar)
Verificado: <con que comando>
No verificado: <y por que>
Bloqueos:
