# CIFRAS — registro de resultados y procedencia

Cifras activas incluidas aquí deben tener JSON fuente local identificable y SHA-256 completo. El hash acredita identidad del archivo local leído, no validez científica ni estado vivo del clúster. Capturas con fecha no se tratan como seguimiento continuo. No incluir valores heredados sin fuente exacta.

| ID | Estimando/cifra | Valor, unidad y denominador | Fuente JSON exacta / dueño | SHA-256 completo | Corrida/fecha | Estado y límite |
|---|---|---|---|---|---|---|
| F1 | Sensibilidad DDI PAD→DDI, gap clara−oscura, control | −0,15603741496598644; n=656, grupos 208/241/207 | `docs/estado/evidencia-auditoria-20261105/ddi-v2-round-result.json`, `trained_on.pad_adapt.arms.control` / `scripts/evaluate_ddi_tone_gap.py` | `13cc380ea6d5c0119db523a80b17987fc9b250eed93199b470f4352d74c55397` | Lector logístico reajustado sobre rasgos cacheados; corte evaluación 2026-11-05 | Puntual/descriptivo. No es FST causal ni resultado de tres semillas de encoder. |
| F2 | Sensibilidad DDI PAD→DDI, gap clara−oscura, tono w=1 | −0,09353741496598644; n=656 | mismo JSON, `trained_on.pad_adapt.arms.tono_w1` | `13cc380ea6d5c0119db523a80b17987fc9b250eed93199b470f4352d74c55397` | mismo análisis | Sensibilidad oscura 31/48→28/48; clara 24/49. La reducción puntual de brecha viene con pérdida en grupo oscuro. |
| F3 | Cambio pareado del valor absoluto de brecha DDI | media −0,049071500998097387; IC95 [−0,13044871133488786; +0,0625]; 85,5% estrechan; B=2000 | mismo JSON, `trained_on.pad_adapt.bootstrap.absolute_gap_change_treated_minus_control` | `13cc380ea6d5c0119db523a80b17987fc9b250eed93199b470f4352d74c55397` | bootstrap pareado sobre filas DDI, 2026-11-05 | IC cruza cero; no hay mejoría confirmada. Muestra imágenes; independencia clínica por paciente no acreditada en este análisis. |
| F4 | Cambio firmado de la brecha DDI | media +0,061875316542830266; IC95 [0; +0,13953488372093015]; B=2000 | mismo JSON, `trained_on.pad_adapt.bootstrap.gap_change_treated_minus_control` | `13cc380ea6d5c0119db523a80b17987fc9b250eed93199b470f4352d74c55397` | mismo bootstrap | Estimando distinto del cambio absoluto; no etiquetar como estrechamiento de disparidad. |
| F5 | Medibilidad ITA×diagnóstico, HAM | OR 0,3041125541125541; p 9,249407606485107e−22; n=2004 | `resultados/segmentacion/v8/ita_measurability_vs_diagnosis/summary.json`, `cohorts[0].readings.primary_with_akiec` / `scripts/measure_ita_measurability_vs_diagnosis.py` | `462dc3498a878176d82a2a2423aabee7ce547600b64300d3e3e0254dacebc31d` | Cohorte HAM, evaluación previamente registrada | Asociación por imagen; Fisher no modela agrupación por lesión ni causalidad. |
| F6 | Medibilidad ITA×etiqueta, ISIC pool | OR 0,5468788551690106; p 0,009907860139091326; 594 etiquetadas/1500 | mismo JSON, `cohorts[1].reading` | `462dc3498a878176d82a2a2423aabee7ce547600b64300d3e3e0254dacebc31d` | Cohorte ISIC 2019, condicional al 39,6% etiquetado | Concordancia de dirección; independencia entre cohortes/personas no acreditada. |
| F7 | Macro-F1 PAD, contraste tonal | control 0,6063311423774919; tono 0,5934029479416876; delta −0,012928194435804286; IC95 [−0,024882626962272315; −0,0014723992173186796]; n=1134 | `docs/estado/evidencia-auditoria-20261105/delta_tono.source.json`, `pad_adapt.PRIMARY_full_set` / `source-fit-revision-20261104/delta_tono.py` (lector remoto) | `e2b3903138578fa7997f8fed0ad36bcb9221c1a56db92f37ff517d30c4ea9a8a` (bytes del JSON fuente remoto preservados) | Encoder s42, 6000 pasos; 3 semillas de CV del lector; captura UNABIA 2026-11-05 | JSON individual cotejado por SHA contra captura anterior y consulta SSH actual. No variabilidad entre semillas SSL. |
| F8 | Macro-F1 HAM, contraste tonal | control 0,513984060916227; tono 0,5027819307259946; delta −0,011202130190232307; IC95 [−0,031527429385610144; +0,0063738688097267964]; n=1528 | `docs/estado/evidencia-auditoria-20261105/delta_tono.source.json`, `ham_dev.PRIMARY_full_set` | `e2b3903138578fa7997f8fed0ad36bcb9221c1a56db92f37ff517d30c4ea9a8a` | misma comparación s42 | IC cruza cero. |
| F9 | Preparación config no-constancia w=1 | gate `passed`; changed fields: 5 declarados; output tratado inexistente al recibo | `docs/estado/evidencia-auditoria-20261105/nocc-preparacion-verificada.json` / `scripts/prepare_tone_nocc_config.py` | `df4b6e9ed143de7cb0ca16b9838df5d509198900204d7736e343e30fb59b5643` | recibo 2026-11-05T11:01:08−05:00; prerequisitos reportados COMPLETE/6000 | Acredita preparación y gate de configuración, no lanzamiento ni resultado. No equivale a estado vivo posterior. |

## Cifras no acreditadas en este registro

- Dosis nominal media absoluta 12,5: los manifiestos remotos referidos no tienen copia individual/hash aquí. Tratar como cifra histórica provisional hasta preservar JSON/manifiestos exactos. No confundir con cambio ITA realizado.
- Macro-F1 v7, Run 008 y tablas de segmentación quedan fuera de este registro activo hasta añadir JSON exacto, campo/estimando, denominador, fecha/versión y hash fuente. No inferir de README resumidos.
- No sustituir el SHA completo por prefijo. No usar hash del bundle como si fuera hash del JSON anidado.

## Cambios de lectura retirados

| ID | Afirmación previa | Lectura respaldada |
|---|---|---|
| R1 | `fraction_narrowing_the_gap=0` significaba que DDI no cerraba brecha | Campo antiguo usó delta firmado. Leer F3 (absoluto), F1/F2 y sensibilidades; efecto no confirmado y hay daño oscuro. |
| R2 | 12,5° era delta ITA medido en píxeles | No demostrado; valor disponible corresponde a parámetro nominal de transformación. |
| R3 | Constancia de color causa el negativo SSL | Hipótesis motivadora; F9 solo registra preparación, no resultado de ablación tratada. |
| R4 | Negativo en máscaras “limpias” excluye segmentación | No; métricas de forma no son ground truth anatómica y no descartan máscaras compactas desplazadas. |

## Registro de fuentes hashadas

El estado anterior se conserva en `estado/ESTADO-anterior-al-corte-20261105.md`, SHA256 `7e74d643e15602ea77d1dea82d4d4cad891c389f4601b8d090b12e47835ac322`; sus métricas no se promocionan a actuales aquí.
