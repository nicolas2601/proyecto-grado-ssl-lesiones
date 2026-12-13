# Compendio Maestro y Catálogo de Figuras Científicas para la Tesis

> **Principio Fundamental de Autenticidad (MANDATORIO):**
> Toda figura anatómica, espectral o cuantitativa de la tesis **DEBE originarse a partir de datos, imágenes y checkpoints reales**. Queda prohibido simular máscaras morfológicas, sintetizar curvas de rendimiento o inventar intervalos de error cuando existen los pesos sellados de **Teacher 026** (`best_teacher_model.pt`) y los bancos clínicos autoritativos (`PH2`, `DDI`, `BOSQUE`, `HAM10000`).
>
> **Regla de Limpieza Visual (Cero Ruido y Cero Solapamiento):**
> La figura solo debe contener los **títulos y etiquetas estrictamente necesarios** para que el lector no se desoriente. Las explicaciones metodológicas, justificaciones y discusiones pertenecen al cuerpo del texto o al pie de figura (`caption`), nunca flotando dentro de los gráficos compitiendo con los datos.

---

## 1. Reglas Globales de Composición Visual y Tipografía (Escala 1:1)

### Regla de Oro Tipográfica
En la plantilla de tesis (`main.tex`), el cuerpo de texto principal está fijado en **11 pt** y los títulos de sección en **12 pt**.

1. **Principio de Escala 1:1:** Al insertar una figura en LaTeX con `\includegraphics[width=\textwidth]{...}`, el ancho de la figura en Matplotlib (`figsize`) debe ajustarse al ancho real de la caja de texto (`\textwidth` $\approx$ 6.5 a 7.5 pulgadas en texto normal, o 9.5 a 11.5 pulgadas para figuras apaisadas completas).
2. **Configuración rcParams:**
   ```python
   plt.rcParams.update({
       "font.family": "serif",
       "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
       "font.size": 11,          # Cuerpo base
       "axes.titlesize": 11,     # Títulos de paneles y columnas
       "axes.labelsize": 10.5,   # Etiquetas de ejes
       "figure.titlesize": 12,   # Título general
   })
   ```
3. **Control de Espaciado Anti-Colisión:**
   - Spines delgados: `linewidth = 0.45 pt`.
   - Etiquetas de fila: `labelpad >= 14` y margen izquierdo `left >= 0.16` para evitar colisión de texto con los marcos.
   - Separación entre paneles: `wspace >= 0.12` y `hspace >= 0.16`.

### Paletas Institucionales
```python
# Paleta Institucional Cappuccino (main.tex)
CAPP_PALETTE = {
    "cappdark":      "#4B3832",  # Tono oscuro principal (marcos, texto, curvas guía)
    "cappwine":      "#854442",  # Vino tinto para contrastes y modelos propuestos
    "capptan":       "#BE9B7B",  # Marrón canela para elementos secundarios
    "cappcream":     "#FFF4E6",  # Crema suave para rellenos e ICs
    "cappnearblack": "#3C2F2F",  # Texto principal y ejes
    "white":         "#FFFFFF",  # Fondo obligatorio
    "gris":          "#AAA39E",  # Rejillas y líneas de azar
}

# Paleta Fitzpatrick (Exclusiva para Fototipos / Tonos de Piel)
FST_BANDS = {
    "V_VI": "#5C3D2C",  # ITA < 10°
    "IV":   "#8D6346",  # 10° <= ITA < 28°
    "III":  "#BA8D68",  # 28° <= ITA < 41°
    "I_II": "#E4C5A8",  # 41° <= ITA < 55°
    "pale": "#F3DFC9",  # ITA >= 55°
}
```

---

## 2. Sección de Análisis Tonal, ITA y Fototipo (Benčević et al., 2024)

### Referencia Editorial Canónica:
![Benčević & Figuras de Tesis — Densidades y Bandas Fitzpatrick](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_bencevic_thesis_composite.jpg)

### Figura Generada para la Tesis (Datos 100 % Reales):
![Análisis Tonal Benčević con Datos Reales](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/figura_ita_bencevic_distribuciones.png)

* **Archivos:**
  - PNG (300 dpi): [`docs/figuras_analisis/figura_ita_bencevic_distribuciones.png`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_ita_bencevic_distribuciones.png)
  - PDF vectorial: [`docs/figuras_analisis/figura_ita_bencevic_distribuciones.pdf`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_ita_bencevic_distribuciones.pdf)
  - SVG vectorial: [`docs/figuras_analisis/figura_ita_bencevic_distribuciones.svg`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_ita_bencevic_distribuciones.svg)
* **Estructura en Tríos de Paneles:**
  - **Panel A (Densidades Continuas KDE):** Distribución comparativa del ángulo de tipología individual ($\text{ITA} = \arctan((L^* - 50)/b^*)$) entre el banco dermatoscópico (`BOSQUE`) y el clínico (`DDI`), con sombreado al 20 %.
  - **Panel B (Dispersión $L^*$ vs Bandas ITA):** Los 656 pacientes reales de DDI graficados sobre las 4 franjas verticales coloreadas en los tonos reales de piel (FST V–VI en `#5C3D2C`, FST IV en `#8D6346`, FST III en `#BA8D68`, FST I–II en `#E4C5A8`), con puntos de borde oscuro y relleno blanco para máximo contraste.
  - **Panel C (Espacio Conjunto ITA vs Score Predicho):** Escala logarítmica horizontal con cruces (`+`) estratificadas por fototipo, evaluando independencia entre tonalidad y sospecha diagnóstica.

---

## 3. Sección de Segmentación Anatómica y Pelos Densos (Teacher 026 Real)

### Referencia Editorial Canónica (La Organización del Tercero):
![Referencia 3 — Organización Matricial de Métodos y Pelos](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_seg_methods_table_hair_comparison.jpg)

### Figuras Complementarias de Segmentación:
| Superposición de Contornos en Cuadrícula | Incertidumbre en Pseudo-Etiquetas | Mapas de Atención y Saliencia |
|---|---|---|
| ![Cuadrícula A-P](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_seg_multicase_grid.jpg) | ![Incertidumbre](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_seg_uncertainty_pseudolabels.jpg) | ![Mapas de Atención](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_seg_attention_saliency.jpg) |

### Figura Generada para la Tesis (Máscaras y Pesos Reales de Teacher 026):
![Auditoría de Pelos Densos y Máscara Real Teacher 026](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/figura_segmentacion_pelos_densos_teacher026.png)

* **Archivos:**
  - PNG (300 dpi): [`docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.png`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.png)
  - PDF vectorial: [`docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.pdf`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.pdf)
  - SVG vectorial: [`docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.svg`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.svg)
* **Organización Matricial Limpia (Sin Solapamiento):**
  - **Fila 1 — Pelos Extremos (ID 308161, FST VI):** Oclusión real del **79.2 % de la superficie** por pelos gruesos cruzados. Teacher 026 aísla la lesión neoplásica (área 9.1 %) sin desviar su borde.
  - **Fila 2 — Pelos Densos (ID 100521, FST II):** **59.6 % de pelo** sobre lesión maligna. Núcleo tumoral delimitado limpiamente.
  - **Fila 3 — Lesión Mediana (ID 100141, FST IV):** **38.8 % de pelo** en piel intermedia. Margen anatómico exacto (área 23.9 %).
  - **Fila 4 — Lesión Grande (ID 100231, FST III):** **20.8 % de pelo** en lesión extensa (área 41.7 %).
* **Columnas Secuenciales:**
  1. `1. Original` (con pelos reales)
  2. `2. Máscara de Pelos` (filtro Black-hat con kernel elíptico)
  3. `3. Inpainting Telea` (reconstrucción suave de pigmento)
  4. `4. Probabilidad SSL` (mapa continuo $\in [0, 1]$ de Teacher 026)
  5. `5. Máscara Teacher 026` (máscara binaria oficial al umbral 0.50)
  6. `6. Contorno Superpuesto` (borde vino `#854442` sobre la imagen con pelos)

---

## 4. Sección de Evaluación Diagnóstica y Curvas ROC (Daneshjou et al., 2022)

### Referencias Editoriales:
| Fig 1: Matriz ROC y Fotos con Regla | Fila Inferior: Patologías Frecuentes |
|---|---|
| ![Daneshjou Fig 1](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_daneshjou_fig1_rocs.jpg) | ![Daneshjou Row 2](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_daneshjou_row2_common_diseases.jpg) |

### Figura Generada para la Tesis (Cuadrícula 2×3 con IC 95 %):
![Curvas ROC 2x3 DDI con IC 95%](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/figura_rocs_2x3_daneshjou_ddi.png)

* **Archivos:**
  - PNG (300 dpi): [`docs/figuras_analisis/figura_rocs_2x3_daneshjou_ddi.png`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_rocs_2x3_daneshjou_ddi.png)
  - PDF vectorial: [`docs/figuras_analisis/figura_rocs_2x3_daneshjou_ddi.pdf`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_rocs_2x3_daneshjou_ddi.pdf)
  - SVG vectorial: [`docs/figuras_analisis/figura_rocs_2x3_daneshjou_ddi.svg`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_rocs_2x3_daneshjou_ddi.svg)
* **Organización en Pares de 3 Columnas (2×3):**
  - **Fila 1 (Paneles A, B, C):** DDI · Todas las lesiones (`Todos los tonos`, `FST I–II`, `FST V–VI`).
  - **Fila 2 (Paneles D, E, F):** DDI · Patologías frecuentes (`Todos los tonos`, `FST I–II`, `FST V–VI`).
* **Componentes de cada Panel Cuadrado (Aspect Ratio 1:1):**
  1. Diagonal de azar punteada ($y=x$).
  2. Curvas empíricas de los modelos.
  3. Consenso de dermatólogos certificados (`•`).
  4. Leyenda inferior derecha con **IC 95 % por bootstrap**: `V10 C1M: AUC = 0.72 (0.67, 0.76)`.

---

## 5. Sección de Comparación con Intervalos de Confianza (Daneshjou Fig 2)

### Referencia Editorial:
![Daneshjou Fig 2 — Barras Agrupadas e Intervalos Bootstrap](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_daneshjou_fig2_bars.jpg)

### Estructura de Diseño:
* Paneles divididos en tríos de barras (`FST I–II`, `FST V–VI`, `Global`).
* Barras de error simétricas representando el intervalo de confianza al 95 % calculado mediante 1.000 iteraciones de bootstrap estratificado.
* Líneas horizontales punteadas marcando el benchmark alcanzado por dermatólogos certificados para cada estrato.

---

## 6. Sección de Discriminación y Calibración Clínica Conjunta (Arquetipo 2×3 ROC + Calibración)

### Referencia Editorial Canónica:
![Discriminación y Calibración Clínica](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_clinical_2x3_roc_calibration.jpg)

* **Estructura (6 paneles organizados en pares de 3):**
  - **Paneles A, B, D, E:** Curvas ROC con áreas bajo la curva (AUROC) y sus intervalos de confianza al 95 % en la leyenda inferior derecha (`AUROC = 0.799, 95% CI: 0.722–0.877`).
  - **Paneles C, F:** Curvas de calibración clínica (riesgo observado vs predicho) en escala logarítmica con la diagonal ideal de 45° ($y = x$). Permite verificar el Error Esperado de Calibración (ECE) y la fiabilidad de las probabilidades predichas.

---

## 7. Sección de Desglose Multiclase y Subgrupos con Intervalos (Nature Medicine Style)

### Referencia Editorial Canónica:
![Boxplots por Diagnóstico y Tendencias de Subgrupo con IC 95%](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_nature_boxplots_subgroup_ci.jpg)

* **Estructura:**
  - **Paneles Superiores (a, b):** Curva ROC global y Curva Precision-Recall (PR) con Precision Promedio (AP) e incertidumbre ($\pm$ std).
  - **Panel Central (c):** Diagramas de caja (*Boxplots*) horizontales agrupados por patología clínica (las 7 clases de HAM10000 / ISIC), comparando modelos con línea vertical discontinua de baseline global.
  - **Paneles Inferiores (d, e, f — Pares de 3 Columnas):** Análisis de tendencias por subgrupos (ej. grupos de edad, tiempo de evolución o fototipos) con puntos centrales y **bigotes verticales de intervalo de confianza al 95 %**.

---

## 8. Sección de Strip Plots con Jitter y Corchetes de Significancia

### Referencias Editoriales:
| Jittered Strip Plots con Media, IC 95% y Significancia | Forest Plot y Curvas Clínicas |
|---|---|
| ![Strip plots con significancia](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_clinical_lasso_km_stripplots.jpg) | ![Composite Forest y Curvas](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_clinical_composite_forest_km.jpg) |

* **Estructura de Strip Plots (Paneles F a L):**
  - Puntos de datos individuales con dispersión horizontal (*jitter*) y transparencia (`alpha=0.4–0.6`).
  - Barra transversal central gruesa con la media / mediana.
  - Bigotes verticales con el intervalo de confianza al 95 %.
  - Corchetes horizontales superiores con el valor de significancia estadística (`*` $p < 0.05$, `**` $p < 0.01$, `***` $p < 0.001$, `ns` no significativo).

---

## 9. Sección de Evaluación Multi-Criterio y Ablaciones SSL (DINOv2 — Meta AI)

### Referencias Editoriales:
| Fig 5: Radar Chart y Tabla Formal booktabs | Fig 6: Curvas de Ablación de Resolución |
|---|---|
| ![DINOv2 Fig 5](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_dinov2_fig5_radar.png) | ![DINOv2 Fig 6](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_dinov2_fig6_resolution.jpg) |

### Estructura de Diseño:
* **Radar Chart Polar:** Escalas radiales concéntricas tenues, con modelo baseline en línea punteada marrón y modelo propuesto con relleno suave (`alpha=0.15`).
* **Tabla Formal en LaTeX (`booktabs`):** Sin líneas verticales divisorias, doble línea horizontal principal (`\toprule`, `\midrule`, `\bottomrule`), mejores desempeños en negrita.
* **Curvas de Pasos y Resolución:** Doble eje Y (`Accuracy (%)` y `mIoU`), marcadores geométricos discretos (`^`, `s`) y rejilla sutil.

---

## 10. Sección de Colaboración Humano-IA (Tschandl et al., Nature Medicine 2020)

* **Referencia:** *Human–computer collaboration for skin cancer recognition*, Nature Medicine 26, 1229–1234 (2020). [DOI: 10.1038/s41591-020-0942-0](https://doi.org/10.1038/s41591-020-0942-0)
* **Estructura Visual:** Gráficos de pendientes pareadas (*Slope graphs*) comparando el desempeño del clínico *Sin IA* vs *Con IA* a lo largo de 3 niveles de experiencia (principiantes, residentes y especialistas certificados), con la línea de referencia del modelo en solitario.

---

## 11. Scripts Reproducibles del Proyecto

* **Análisis Tonal e ITA Benčević (Datos Reales):** [`scripts/generar_figura_ita_bencevic.py`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/scripts/generar_figura_ita_bencevic.py)
* **Segmentación Limpia con Teacher 026 (Pelos Reales):** [`scripts/generar_figura_segmentacion_tamano_pelos_reales_026.py`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/scripts/generar_figura_segmentacion_tamano_pelos_reales_026.py)
* **Cuadrícula ROC 2×3 estilo Daneshjou (IC 95 %):** [`scripts/generar_figura_rocs_2x3_daneshjou.py`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/scripts/generar_figura_rocs_2x3_daneshjou.py)
* **Forest Plot de Brecha Tonal e IC 95 %:** [`scripts/generar_figura_forest_plot_ic95.py`](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/scripts/generar_figura_forest_plot_ic95.py)
