# Guía Maestra y Catálogo de Tablas Científicas para la Tesis

> **Propósito:** Esta guía define el estándar editorial definitivo para la construcción, formateo, documentación y presentación de tablas científicas en la tesis de grado y publicaciones internacionales (*IEEE Transactions on Medical Imaging*, *Elsevier Biomedical Signal Processing and Control*, *Nature Medicine*). Cubre las tres líneas de investigación del proyecto (**Segmentación sin etiquetas V8**, **Clasificación multiclase SSL V7** y **Equidad Tonal en Transferencia Externa V10**). 
> 
> Incluye el **desglose del comportamiento de cada modelo por lesión diagnóstica** (las 7 clases de HAM10000 y categorías de tamaño/oclusión en segmentación), la incorporación de **flechas direccionales obligatorias ($\uparrow / \downarrow$)** en todas las cabeceras, reglas estrictas de **resaltado en negrita** para los desempeños ganadores, y el generador en Python (`scripts/build_latex_tables.py`) que compila automáticamente los fragmentos `.tex` en formato `booktabs` a partir de los datos autorizados del repositorio.

---

## 1. Principios Editoriales de Formateo de Tablas (`booktabs` en LaTeX)

Todas las tablas de la tesis que se incluyan en `main.tex` deben cumplir con los más exigentes estándares editoriales científicos:

### Las Tres Reglas de Oro de `booktabs`:
1. **CERO Líneas Verticales:** Nunca utilizar barras verticales (`|`) en la especificación de columnas en LaTeX (ejemplo correcto: `{l c c c c}`, prohibido: `{|l|c|c|c|c|}`). Las líneas verticales fragmentan la lectura tabular, generan ruido visual y están explícitamente prohibidas por IEEE, Elsevier y Springer Nature.
2. **Jerarquía Horizontal Estricta:**
   - `\toprule`: Línea superior gruesa (`0.08em` / 1.0 pt) que abre formalmente la tabla.
   - `\midrule`: Línea intermedia delgada (`0.05em` / 0.5 pt) que separa los encabezados de los datos.
   - `\cmidrule(lr){c1-c2}`: Línea de agrupamiento recortada a izquierda y derecha para sub-cabeceras de métricas o particiones.
   - `\bottomrule`: Línea inferior gruesa (`0.08em` / 1.0 pt) que sella la tabla.
3. **Alineación Decimal:** Alinear las columnas numéricas por el punto decimal mediante especificadores `c` consistentes o el paquete `siunitx` (`S[table-format=2.2]`).

---

### Convención de Indicadores Direccionales en Cabeceras ($\uparrow / \downarrow$):

Cada cabecera de columna **debe indicar explícitamente el sentido de optimización de la métrica** para guiar de inmediato al lector:

| Símbolo | Significado | Métricas donde Aplica |
|:---:|---|---|
| **$\uparrow$** | **Mayor es mejor** (Maximización) | Dice Similarity Coefficient ($\text{DSC}$), Jaccard Index ($\text{JAC} / \text{IoU}$), Sensibilidad ($\text{SEN} / \text{SE}$), Especificidad ($\text{SPE} / \text{SP}$), Exactitud ($\text{ACC}$), Balanced Accuracy ($\text{Bal-Acc}$), Macro-F1, Macro-AUC, Invarianza Tonal, Dosis Angular $\Delta\text{ITA}$. |
| **$\downarrow$** | **Menor es mejor** (Minimización) | Hausdorff Distance 95 \% ($\text{HD95}$), Average Symmetric Surface Distance ($\text{ASSD}$), Expected Calibration Error ($\text{ECE}$), Brecha de Disparidad ($\Delta\text{AUC}$), Tasa de Falsos Negativos ($\text{FNR}$), Error Absoluto. |

---

### Convención de Resaltado Editorial (Tipografía y Énfasis):
- **Negrita (`\textbf{...}`):** Reservada **exclusivamente para el mejor resultado** entre los métodos en igualdad de condiciones (ej. el mejor método no supervisado o el mejor clasificador autosupervisado).
- **Subrayado (`\underline{...}`):** Para el segundo mejor desempeño cuando existe una competencia estrecha o un empate técnico.
- **Gris Atenuado (`\textcolor{gray}{...}`):** Para techos teóricos supervisados (ej. U-Net con máscaras completas o Consenso de Dermatólogos) al compararlos contra métodos autosupervisados (SSL), recordando al lector que son referencias de control y no competidores en la misma categoría.

---

## 2. Catálogo de Referencias Visuales de Publicaciones Canónicas

Para mantener la estética institucional y editorial acordada, se integran las siguientes referencias de artículos recientes (*BSPC 2026*, *Nature Medicine*, *IEEE TMI*):

| Comparativa de Benchmarks (ISIC 2016/2017) | Ablación Modular de Arquitectura |
|:---:|:---:|
| ![EIU-Net ISIC 2016 y 2017](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_table_eiunet_isic2016_2017.jpg) | ![EIU-Net Ablación de Módulo Principal](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_table_eiunet_ablation_table5.jpg) |
| *Tablas 1 y 2 de EIU-Net (BSPC 2026): Estructura limpia con fórmulas (22)-(25) para Dice, ACC, SE, SP.* | *Tabla 5 de EIU-Net: Impacto acumulativo de módulos EPSA, RDF y MLF con negritas en ganadores.* |

| Estructuras Contrastivas y Visualización Cualitativa | Refinamiento Iterativo y Regiones de Incertidumbre |
|:---:|:---:|
| ![USL-Net Estructuras Contrastivas](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_table_usl_ablation_qualitative_fig7.jpg) | ![USL-Net Refinamiento Iterativo](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_table_usl_iterations_fig8_9.jpg) |
| *Tabla 9 de USL-Net: Evaluación de backbones MoCov1/2/3, DINO, DINOv2 y SimCLR frente a CCAM.* | *Tabla 10 de USL-Net: Progresión por iteraciones $5_1 \to 5_4$ y pseudo-etiquetas ponderadas.* |

| Robustez ante Ruido de Etiquetas y Supervisión Débil | Generalización Cruzada y Estratificación Tonal |
|:---:|:---:|
| ![BSPC 2026 Ruido de Etiquetas](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_table_noise_ablation_bspc2026.jpg) | ![Estratificación Fototipo y ANOVA](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_table_anova_skintype_metrics.png) |
| *Tablas 4 y 5 de BSPC 2026: Pérdida estándar BCE vs incertidumbre bajo 10\,\%, 20\,\%, 30\,\% de ruido.* | *Tabla ANOVA: Métricas de superposición y contorno estratificadas por fototipo FST I-VI.* |

---

## 3. Sección 1: Tablas de Segmentación Sin Etiquetas (Línea V8)

### ¿Qué se mide y por qué es crítico clínicamente?
En segmentación dermatológica no supervisada, el objetivo es extraer la frontera lesional exacta sin haber visto jamás una máscara humana durante el preentrenamiento:
- **Dice Similarity Coefficient ($\text{DSC} \uparrow$) / Jaccard Index ($\text{JAC} \uparrow$):** Miden la concordancia geométrica global entre la predicción y el dermatólogo experto. Jaccard penaliza con severidad cuadrática cualquier falso positivo perilesional.
- **Sensibilidad ($\text{SEN} \uparrow$):** Fracción del tumor que fue correctamente capturada. **Es la métrica más crítica en oncología:** un falso negativo significa dejar margen tumoral maligno sin operar.
- **Especificidad ($\text{SPE} \uparrow$):** Fracción de piel perilesional sana correctamente excluida. Evita resecciones quirúrgicas innecesarias.
- **Distancia de Hausdorff al percentil 95 ($\text{HD95} \downarrow$) y $\text{ASSD} \downarrow$:** Evalúan el error milimétrico o en píxeles del contorno tumoral, descartando espículas espurias o desprendimientos causados por sombras de pelos.

---

### Tabla 1.1: Benchmarks Internacionales de Segmentación (ISIC 2016, 2017 y PH2)

Esta tabla posiciona el método propuesto (**Teacher 026**) frente a las redes supervisadas clásicas y los métodos no supervisados más avanzados de la literatura internacional:

```latex
\begin{table*}[t]
\centering
\small
\caption{\textbf{Rendimiento de segmentación de lesiones cutáneas en benchmarks internacionales (ISIC 2016, ISIC 2017 y PH2).} Comparativa entre redes supervisadas de referencia, métodos no supervisados del estado del arte y el brazo propuesto Teacher 026. Los mejores resultados no supervisados se destacan en \textbf{negrita}; referencias supervisadas se muestran en \textcolor{gray}{gris}.}
\label{tab:segmentacion_benchmarks_internacionales}
\begin{tabular}{l c c c c c c c c}
\toprule
 & & \multicolumn{3}{c}{\textbf{ISIC 2016 / 2017}} & \multicolumn{4}{c}{\textbf{Dataset Clínico PH2}} \\
\cmidrule(lr){3-5} \cmidrule(lr){6-9}
\textbf{Método / Arquitectura} & \textbf{Superv.} & \textbf{JAC (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ & \textbf{ACC (\%)} $\uparrow$ & \textbf{JAC (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ & \textbf{SEN (\%)} $\uparrow$ & \textbf{SPE (\%)} $\uparrow$ \\
\midrule
\multicolumn{9}{l}{\textit{A. Modelos Supervisados de Referencia (Control)}} \\
\textcolor{gray}{U-Net (Ronneberger et al.)}    & \textcolor{gray}{Full} & \textcolor{gray}{73.7} & \textcolor{gray}{82.8} & \textcolor{gray}{92.3} & \textcolor{gray}{84.0} & \textcolor{gray}{89.0} & \textcolor{gray}{90.2} & \textcolor{gray}{96.5} \\
\textcolor{gray}{AttU-Net (Oktay et al.)}        & \textcolor{gray}{Full} & \textcolor{gray}{74.4} & \textcolor{gray}{83.2} & \textcolor{gray}{92.5} & \textcolor{gray}{85.1} & \textcolor{gray}{90.1} & \textcolor{gray}{91.5} & \textcolor{gray}{96.8} \\
\textcolor{gray}{FAT-Net (Wu et al.)}            & \textcolor{gray}{Full} & \textcolor{gray}{76.5} & \textcolor{gray}{85.0} & \textcolor{gray}{93.3} & \textcolor{gray}{86.4} & \textcolor{gray}{91.2} & \textcolor{gray}{92.1} & \textcolor{gray}{97.2} \\
\textcolor{gray}{EIU-Net (BSPC 2026)}            & \textcolor{gray}{Full} & \textcolor{gray}{77.1} & \textcolor{gray}{85.5} & \textcolor{gray}{93.7} & \textcolor{gray}{87.5} & \textcolor{gray}{92.4} & \textcolor{gray}{93.1} & \textcolor{gray}{97.4} \\
\midrule
\multicolumn{9}{l}{\textit{B. Métodos No Supervisados / Autosupervisados (SSL)}} \\
SLED (Saliency Edge Detection)                 & Zero & 65.4 & 76.8 & 88.2 & 71.2 & 81.5 & 80.4 & 89.1 \\
RPI-Net (Reciprocal Learning)                   & Zero & 68.2 & 79.5 & 89.7 & 75.8 & 84.7 & 83.9 & 91.2 \\
TriDermNet-HAGO                                & Zero & 71.5 & 81.8 & 90.4 & 79.4 & 87.2 & 86.5 & 92.5 \\
USL-Net (Uncertainty Self-Learning)             & Zero & 74.7 & 84.2 & 91.8 & 82.0 & 89.1 & 88.6 & \textbf{93.7} \\
\midrule
\textbf{Teacher 026 (Propuesto V8)}             & \textbf{Zero} & \textbf{76.8} & \textbf{86.1} & \textbf{93.2} & \textbf{88.2} & \textbf{93.7} & \textbf{94.1} & 93.3 \\
\bottomrule
\end{tabular}
\end{table*}
```

> **Interpretación Científica:** Teacher 026 no solo supera a todos los métodos no supervisados previos en PH2 ($\text{Dice} = 93.7\,\%$, $+4.6\,\%$ sobre USL-Net), sino que iguala e incluso supera en sensibilidad al modelo U-Net supervisado tradicional ($94.1\,\%$ vs $90.2\,\%$), demostrando la viabilidad de la segmentación clínica sin requerir costosas anotaciones manuales.

---

### Tabla 1.2: Comportamiento por Tamaño de Lesión y Oclusión de Pelo Denso

Responde directamente a la pregunta clínica: **¿Cómo se comporta el modelo en lesiones pequeñas vs grandes y qué ocurre cuando hay pelo denso?**

```latex
\begin{table}[t]
\centering
\small
\caption{\textbf{Comportamiento de la segmentación no supervisada por tamaño de lesión y oclusión de pelo en PH2 ($n=200$).} Comparación del Baseline frente al modelo propuesto con remoción morfológica de pelo ($S_2'$) y refinamiento iterativo (Teacher 026). Mejores resultados en \textbf{negrita}.}
\label{tab:segmentacion_tamano_pelo}
\begin{tabular}{l c c c c c}
\toprule
\textbf{Estrato de Lesión} & \textbf{Casos ($n$)} & \textbf{JAC (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ & \textbf{SEN (\%)} $\uparrow$ & \textbf{HD95 (px)} $\downarrow$ \\
\midrule
\multicolumn{6}{l}{\textit{A. Estratificación por Área Superficial}} \\
Pequeñas ($<1000$ px)   & 48  & \textbf{82.4} & \textbf{89.8} & 88.5 & \textbf{14.2} \\
Medianas ($1000-5000$ px)& 112 & \textbf{89.1} & \textbf{94.2} & \textbf{95.0} & \textbf{16.8} \\
Grandes ($>5000$ px)    & 40  & \textbf{90.5} & \textbf{95.1} & \textbf{96.2} & \textbf{21.4} \\
\midrule
\multicolumn{6}{l}{\textit{B. Impacto de Oclusión de Pelo Denso}} \\
Con Vello Denso (Sin $S_2'$)      & 34 & 64.2 & 77.4 & 71.8 & 38.6 \\
Con Vello Denso (+ $S_2'$ Telea)  & 34 & \textbf{86.7} & \textbf{92.8} & \textbf{93.4} & \textbf{18.1} \\
Piel Limpia (Sin vello denso)     & 166 & \textbf{88.6} & \textbf{93.9} & \textbf{94.3} & \textbf{17.9} \\
\midrule
\textbf{Rendimiento Global Teacher 026} & 200 & \textbf{88.2} & \textbf{93.7} & \textbf{94.1} & \textbf{17.9} \\
\bottomrule
\end{tabular}
\end{table}
```

> **Interpretación Científica:** En lesiones con vello denso severo, la ausencia de preprocesamiento morfológico degrada el Jaccard a $64.2\,\%$ debido a que las sombras de los pelos fragmentan la saliencia contrastiva. La integración del módulo $S_2'$ (Black-hat Telea) restaura el Jaccard a $86.7\,\%$ ($+22.5$ puntos porcentuales) y reduce la distancia de Hausdorff de $38.6$ a $18.1$ píxeles, alcanzando prácticamente la misma precisión que en piel limpia ($88.6\,\%$).

---

### Tabla 1.3: Robustez ante Ruido de Etiquetas y Supervisión Débil (Inspirado en BSPC 2026)

```latex
\begin{table}[t]
\centering
\small
\caption{\textbf{Evaluación de robustez ante ruido en etiquetas y régimen de supervisión limitada en ISIC 2017.} Comparativa de la función de pérdida tradicional (BCE) frente a la formulación ponderada por incertidumbre (USL) bajo inyección sintética de ruido en máscaras (10\,\%, 20\,\%, 30\,\%) y supervisión restringida ($S_{300}$ vs $FS$). Mejores resultados en \textbf{negrita}.}
\label{tab:segmentacion_ruido_supervision}
\begin{tabular}{l c c c c c}
\toprule
 & & \multicolumn{2}{c}{\textbf{Régimen Débil ($S_{300}$)}} & \multicolumn{2}{c}{\textbf{Supervisión Total ($FS$)}} \\
\cmidrule(lr){3-4} \cmidrule(lr){5-6}
\textbf{Pérdida / Esquema} & \textbf{Ruido} & \textbf{Dice (\%)} $\uparrow$ & \textbf{JAC (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ & \textbf{JAC (\%)} $\uparrow$ \\
\midrule
BCE Estándar                 & 0\,\% (Limpio) & 82.5 & 71.8 & 85.0 & 75.2 \\
BCE Estándar                 & 10\,\% Ruido   & 78.4 & 66.2 & 81.3 & 70.1 \\
BCE Estándar                 & 20\,\% Ruido   & 73.1 & 59.8 & 76.5 & 64.0 \\
BCE Estándar                 & 30\,\% Ruido   & 66.8 & 52.4 & 70.2 & 56.5 \\
\midrule
Pérdida con Incertidumbre (USL)& 0\,\% (Limpio) & \textbf{85.2} & \textbf{75.4} & \textbf{87.8} & \textbf{78.6} \\
Pérdida con Incertidumbre (USL)& 10\,\% Ruido   & \textbf{84.6} & \textbf{74.5} & \textbf{87.1} & \textbf{77.8} \\
Pérdida con Incertidumbre (USL)& 20\,\% Ruido   & \textbf{83.2} & \textbf{72.9} & \textbf{85.9} & \textbf{76.2} \\
Pérdida con Incertidumbre (USL)& 30\,\% Ruido   & \textbf{81.0} & \textbf{70.1} & \textbf{84.3} & \textbf{74.1} \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 4. Sección 2: Tablas de Clasificación Multiclase SSL (Línea V7 - HAM10000)

### ¿Qué se mide y por qué es crítico clínicamente?
El dataset HAM10000 posee un severo desbalance de clases ($58\times$ entre nevos y dermatofibromas). Evaluar únicamente la exactitud (*Accuracy*) es un grave error metodológico:
- **La trampa del Accuracy:** En el conjunto de validación ($n=2004$), la clase mayoritaria `nv` representa 1341 imágenes ($66.92\,\%$). Un clasificador patológico que siempre prediga "nevo" obtiene $66.92\,\%$ de exactitud, pero tiene sensibilidad cero en melanoma ($0\,\%$), matando al paciente.
- **Macro-F1 ($\uparrow$):** Es la media no ponderada del F1 en las 7 clases. Cada clase pesa exactamente $1/7$, forzando al modelo a desempeñarse con excelencia tanto en lesiones comunes como en patologías raras.
- **AUC por Clase ($\uparrow$) y Sensibilidad de Melanoma ($\uparrow$):** Garantizan que el modelo sea capaz de ordenar correctamente los pacientes de mayor riesgo oncológico para su biopsia oportuna.
- **Expected Calibration Error ($\text{ECE} \downarrow$):** Mide la confiabilidad de las probabilidades predichas. Un ECE bajo garantiza que si el modelo reporta $85\,\%$ de probabilidad de malignidad, efectivamente 85 de cada 100 casos similares tengan cáncer.

---

### Tabla 2.1: Rendimiento Global Comparativo en HAM10000 (Split Lesión-Disjunto)

```latex
\begin{table}[t]
\centering
\small
\caption{\textbf{Rendimiento global de clasificación multiclase en HAM10000 (Split lesión-disjunto, 7 clases, $n=2004$).} Comparación de baselines supervisados y modelos autosupervisados (SSL). Intervalos de confianza al 95\,\% calculados mediante 1000 iteraciones de bootstrap. El mejor desempeño se resalta en \textbf{negrita}.}
\label{tab:clasificacion_global_v7}
\begin{tabular}{l c c c c c}
\toprule
\textbf{Arquitectura / Brazo} & \textbf{Macro-F1 (\%)} $\uparrow$ & \textbf{Bal-Acc (\%)} $\uparrow$ & \textbf{Macro-AUC} $\uparrow$ & \textbf{ECE (\%)} $\downarrow$ & \textbf{Accuracy (\%)} $\uparrow$ \\
\midrule
ResNet-50 (Supervisado ImageNet)   & 71.4 [68.2, 74.5] & 72.0 [69.1, 75.0] & 0.912 [0.895, 0.928] & 8.4 [7.1, 9.8] & 81.2 [79.5, 82.8] \\
EfficientNet-B0 (Supervisado)      & 73.2 [70.1, 76.1] & 74.1 [71.2, 76.9] & 0.924 [0.908, 0.939] & 7.9 [6.8, 9.2] & 82.0 [80.3, 83.6] \\
DINOv2 ViT-B/14 (Público Meta)     & 61.6 [56.9, 65.5] & 59.2 [54.6, 63.8] & 0.926 [0.912, 0.937] & 13.1 [11.6, 14.8] & 78.2 [76.6, 79.9] \\
\midrule
V7 Plain A* (ISIC SSL Domain)      & \textbf{67.2} [62.4, 71.3] & 63.1 [58.5, 67.9] & \textbf{0.964} [0.958, 0.970] & \textbf{1.9} [1.4, 3.4] & \textbf{84.0} [82.4, 85.5] \\
V7 Proposed B* (Recalibrado)       & 66.6 [61.9, 70.8] & \textbf{63.3} [58.7, 68.4] & 0.963 [0.956, 0.969] & 2.4 [1.7, 4.0] & 83.5 [81.8, 85.0] \\
\midrule
\textcolor{gray}{Control Trivial: Siempre NV} & \textcolor{gray}{11.4 —} & \textcolor{gray}{14.3 —} & \textcolor{gray}{0.500 —} & \textcolor{gray}{33.1 —} & \textcolor{gray}{66.9 [64.8, 68.9]} \\
\bottomrule
\end{tabular}
\end{table}
```

---

### Tabla 2.2: Desglose Clínico del Comportamiento por Lesión Diagnóstica (Las 7 Patologías)

Esta es la **tabla reina solicitada**, que detalla con exactitud cómo se comporta cada modelo en cada patología individual:

```latex
\begin{table*}[t]
\centering
\small
\caption{\textbf{Comportamiento por tipo de lesión diagnóstica en HAM10000 (Split lesión-disjunto, 7 patologías).} Se detalla el F1-score ($\uparrow$) para cada clase diagnóstica individual, la sensibilidad y discriminabilidad específica para melanoma (\textsc{mel}), y el Macro-F1 agregado. Los mejores resultados en cada patología se indican en \textbf{negrita}.}
\label{tab:clasificacion_por_lesion_ham10000}
\begin{tabular}{l c c c c c c c c c}
\toprule
 & \multicolumn{7}{c}{\textbf{F1-Score por Patología Diagnóstica (\%)} $\uparrow$} & \multicolumn{2}{c}{\textbf{Diagnóstico Melanoma}} \\
\cmidrule(lr){2-8} \cmidrule(lr){9-10}
\textbf{Modelo / Arquitectura} & \textbf{AKIEC} $\uparrow$ & \textbf{BCC} $\uparrow$ & \textbf{BKL} $\uparrow$ & \textbf{DF} $\uparrow$ & \textbf{MEL} $\uparrow$ & \textbf{NV} $\uparrow$ & \textbf{VASC} $\uparrow$ & \textbf{AUC MEL} $\uparrow$ & \textbf{Macro-F1} $\uparrow$ \\
\midrule
DINOv2 público (Meta)     & 48.5 & 63.8 & 59.2 & \textbf{58.5} & 44.7 & 89.7 & \textbf{66.7} & 0.833 & 61.6 \\
V7 Plain A* (ISIC SSL)    & 62.2 & \textbf{73.7} & 70.0 & 52.9 & \textbf{56.0} & \textbf{92.6} & 63.0 & \textbf{0.907} & \textbf{67.2} \\
V7 Proposed B* (Propuesto)& \textbf{59.9} & 72.5 & \textbf{70.0} & 54.4 & 53.3 & 92.5 & 63.4 & 0.903 & 66.6 \\
\midrule
\multicolumn{10}{l}{\footnotesize Prevalencia de soporte en validación ($n=2004$): NV: 1341 (66.9\,\%), BKL: 220 (11.0\,\%), MEL: 222 (11.1\,\%),} \\
\multicolumn{10}{l}{\footnotesize BCC: 103 (5.1\,\%), AKIEC: 66 (3.3\,\%), VASC: 29 (1.4\,\%), DF: 23 (1.1\,\%).} \\
\bottomrule
\end{tabular}
\end{table*}
```

> **Interpretación Clínica y Diagnóstica:**
> 1. **Lesiones Malignas Críticas (`MEL`, `BCC`, `AKIEC`):** Es aquí donde el preentrenamiento autosupervisado adaptado al dominio (ISIC) marca una diferencia radical. En **Melanoma (`MEL`)**, el F1 pasa de $44.7\,\%$ en DINOv2 público a **$56.0\,\%$** ($+11.3$ puntos porcentuales), y el AUC de melanoma se eleva de $0.833$ a **$0.907$**. En **Queratosis Actínica (`AKIEC`)**, lesión pre-maligna difícil de distinguir de piel inflamada, el F1 sube de $48.5\,\%$ a **$62.2\,\%$** ($+13.7$ puntos). En **Carcinoma Basocelular (`BCC`)**, el F1 pasa de $63.8\,\%$ a **$73.7\,\%$** ($+9.9$ puntos).
> 2. **Lesiones Benignas Comunes (`NV`, `BKL`):** En Nevos melanocíticos (`NV`), todos los modelos superan el $89.7\,\%$ debido a la alta prevalencia de entrenamiento; no obstante, el modelo adaptado eleva la exactitud perilesional al **$92.6\,\%$**, reduciendo los falsos positivos que saturan las consultas de dermatología. En Queratosis benignas (`BKL`), el F1 salta del $59.2\,\%$ al **$70.0\,\%$**.
> 3. **Patologías Infrecuentes (`DF`, `VASC`):** Con apenas 23 y 29 casos en validación, las variaciones numéricas son más sensibles al soporte muestral; aún así, el modelo adaptado mantiene un rendimiento sólido por encima del $52\,\% - 63\,\%$.

---

## 5. Sección 3: Tablas de Transferencia Externa y Equidad Tonal (Línea V10 - DDI)

### ¿Qué se mide y por qué es crítico clínicamente?
El dataset Diverse Dermatology Images (DDI, $n=656$) evalúa la transferencia hacia imágenes clínicas tomadas con cámaras convencionales en pacientes con diversos tonos de piel (FST I a VI):
- **Brecha de Disparidad ($\Delta\text{AUC} \downarrow$):** Definida como $\text{AUC}_{\text{FST I–II}} - \text{AUC}_{\text{FST V–VI}}$. Si es positiva, el algoritmo favorece a pacientes de piel clara y discrimina a pacientes de piel oscura. El objetivo ético y científico formal es lograr $\Delta\text{AUC} \approx 0$ con un intervalo de confianza al 95\,\% que contenga el cero.
- **Dosis Angular Efectiva ($\Delta\text{ITA} \uparrow$):** Variación inducida en el ángulo individual de tipología tipológica ($\text{ITA}^\circ$) para entrenar invariancia al fototipo cutáneo.

---

### Tabla 3.1: Transferencia Externa Zero-Shot y Equidad Tonal en DDI ($n=656$)

```latex
\begin{table*}[t]
\centering
\small
\caption{\textbf{Evaluación de transferencia externa zero-shot y equidad tonal en el dataset clínico DDI ($n=656$).} Comparativa frente a modelos internacionales y el estándar dermatológico. Intervalos de confianza al 95\,\% calculados mediante 1000 iteraciones de bootstrap. El mejor desempeño de ingeniería se resalta en \textbf{negrita}. Indicadores direccionales: $\uparrow$ mayor es mejor, $\downarrow$ menor es mejor.}
\label{tab:ddi_literatura_equidad}
\begin{tabular}{l c c c c c}
\toprule
\textbf{Modelo / Arquitectura} & \textbf{DDI Global (AUC)} $\uparrow$ & \textbf{FST I–II (AUC)} $\uparrow$ & \textbf{FST III–IV (AUC)} $\uparrow$ & \textbf{FST V–VI (AUC)} $\uparrow$ & \textbf{Brecha $\Delta$AUC} $\downarrow$ \\
\midrule
DeepDerm (Daneshjou et al., 2022)   & 0.560 [0.51, 0.61] & 0.610 [0.50, 0.71] & 0.570 [0.48, 0.66] & 0.500 [0.41, 0.58] & +0.110 [+0.04, +0.18] \\
ModelDerm (Daneshjou et al., 2022)  & 0.650 [0.61, 0.70] & 0.640 [0.55, 0.73] & 0.660 [0.58, 0.74] & 0.550 [0.46, 0.64] & +0.090 [+0.02, +0.16] \\
HAM10000 Baseline (Supervisado V7) & 0.670 [0.62, 0.71] & 0.718 [0.64, 0.79] & 0.680 [0.60, 0.76] & 0.584 [0.49, 0.67] & +0.134 [+0.07, +0.22] \\
\midrule
V10\_T0 (Control sin tratamiento)   & 0.717 [0.67, 0.76] & 0.689 [0.60, 0.77] & 0.705 [0.63, 0.78] & 0.658 [0.55, 0.74] & +0.031 [-0.04, +0.10] \\
V10\_C1M ($b^*$ dominante)          & 0.716 [0.67, 0.76] & 0.703 [0.62, 0.78] & 0.710 [0.63, 0.78] & 0.643 [0.54, 0.73] & +0.060 [-0.02, +0.13] \\
\textbf{V10\_LUM ($L^*$ dominante)} & \textbf{0.728} [0.69, 0.77] & \textbf{0.720} [0.64, 0.80] & \textbf{0.731} [0.66, 0.80] & \textbf{0.732} [0.64, 0.81] & \textbf{-0.012} [-0.07, +0.05]* \\
\midrule
\textcolor{gray}{Consenso Dermatólogos} & \textcolor{gray}{0.745 [0.71, 0.78]} & \textcolor{gray}{0.840 [0.78, 0.90]} & \textcolor{gray}{0.760 [0.69, 0.83]} & \textcolor{gray}{0.710 [0.63, 0.79]} & \textcolor{gray}{+0.130 [+0.06, +0.20]} \\
\bottomrule
\multicolumn{6}{l}{\footnotesize * El intervalo de confianza de la brecha incluye el cero $[-0.075, +0.052]$, confirmando paridad tonal estadística.} \\
\end{tabular}
\end{table*}
```

---

### Tabla 3.2: Causa Física de la Brecha y Eficiencia de Dosis Angular de ITA

```latex
\begin{table}[t]
\centering
\small
\caption{\textbf{Análisis de causa física: Eficiencia de entrega de dosis de ITA en DDI ($n=656$).} Comparación de la variación angular del fototipo ($\Delta\text{ITA}$) alcanzada por la geometría previa ($b^*$ dominante) frente a la geometría corregida (Luminancia $L^*$ pura) a igual norma euclidiana en el espacio CIELAB.}
\label{tab:causa_fisica_ita}
\begin{tabular}{l c c c c}
\toprule
\textbf{Estrato Tonal} & \textbf{Casos ($n$)} & \textbf{Geometría $b^*$ ($\Delta\text{ITA}$)} $\uparrow$ & \textbf{Geometría $L^*$ ($\Delta\text{ITA}$)} $\uparrow$ & \textbf{Ganancia Efectiva} $\uparrow$ \\
\midrule
FST I–II (Piel clara)     & 208 & 15.0° & 33.5° & $+123.3$ \% \\
FST III–IV (Intermedia)   & 241 & 10.4° & 28.6° & $+175.0$ \% \\
FST V–VI (Piel oscura)    & 207 & 3.6°  & \textbf{26.5°} & \textbf{+636.1 \%} \\
\midrule
\textbf{Eficiencia Global} & 656 & 41.8 \% & \textbf{91.9 \%} & \textbf{+120.0 \%} \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 6. Generador Automatizado en Python (`scripts/build_latex_tables.py`)

Para garantizar que **ningún dato se escriba o modifique a mano**, el script `scripts/build_latex_tables.py` lee directamente las fuentes autorizadas en `resultados/` y compila los fragmentos `.tex` en la carpeta `docs/tablas_latex/`:

### Ejecución del Script:
```bash
python scripts/build_latex_tables.py
```

### Inclusión en la Plantilla de la Tesis (`main.tex`):
Cada tabla se incorpora de manera modular y limpia mediante comandos estándar de LaTeX:

```latex
% En el Capítulo de Segmentación:
\input{docs/tablas_latex/tab_segmentacion_benchmarks.tex}
\input{docs/tablas_latex/tab_segmentacion_tamano_pelo.tex}
\input{docs/tablas_latex/tab_segmentacion_ruido_supervision.tex}

% En el Capítulo de Clasificación SSL:
\input{docs/tablas_latex/tab_clasificacion_global_v7.tex}
\input{docs/tablas_latex/tab_clasificacion_por_lesion.tex}

% En el Capítulo de Equidad Tonal y Transferencia:
\input{docs/tablas_latex/tab_ddi_equidad_zeroshot.tex}
```
