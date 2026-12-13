# Guía maestra de diapositivas y libreto para sustentación (10 minutos)

**Proyecto:** Algoritmo de aprendizaje autosupervisado para la clasificación de lesiones cutáneas en imágenes dermatológicas aplicado al contexto clínico de Santander  
**Autores:** María Paula Saavedra Martínez · Nicolás Santiago Moreno Monroy  
**Dirección:** Andrés Felipe Jerez Ariza · **Codirección:** Karen Yaneth Sánchez Quiroga (KAUST)  
**Formato objetivo:** 12 diapositivas principales (`9 min 35 s` efectivos + `25 s` de margen) + 4 diapositivas de respaldo (`R1–R4`).

---

## 0. Reglas críticas de coherencia antes de editar las diapositivas

Antes de ajustar texto o gráficas, los dos expositores deben mantener estas cinco reglas para evitar contradicciones ante el jurado:

1. **Un único corte experimental en el discurso principal.** Presentar el flujo cerrado hasta **`v10.0` (224 px) → `v10.1.0` (448 px, 8 vistas $D_4$)** y el prototipo **VERA (TRL 3)**. Las mejoras posteriores ya verificadas en el repositorio (`v10.4.0` lector multidominio que corrigió el colapso hacia `nv` en fotografía clínica, `v10.5.0` inferencia de 1 vista a `2,35 s`, `v10.4.1` relevo del segmentador y el entrenamiento dual-domain 50/50) deben mostrarse **únicamente** si se rotulan de manera explícita como *evolución posterior al cierre* o en la **Diapositiva de Respaldo R3**. No afirmar en una misma presentación *"vamos en v10.4.1"* y *"queda pendiente verificar 448 px"*.
2. **Aclarar qué línea base se usa en cada gráfica.**
   - Slides de adaptación SSL: línea base y modelo propuesto **`MoCo quota4 CLS4`** (`0,6746` PAD / `0,6205` HAM).
   - Prueba de supresión de fondo (`Imagen completa vs. Fondo suprimido`): se ejecutó sobre **`MoCo M0 CLS`** (`0,6438` PAD / `0,6020` HAM). Rotular explícitamente `(base: MoCo M0 CLS)` para que el jurado no vea una caída artificial respecto a `0,6746`.
3. **Evidencia visual real en lugar de esquemas decorativos.** En segmentación y transformación tonal se deben proyectar fotografías reales del proyecto: **Ground Truth (`GT`) frente a la predicción del segmentador en anatomía difícil / dermatoscopia con pelos**, y **pares reales antes y después de aplicar la luminancia CIELAB con su mapa residual píxel a píxel**.
4. **Higiene de comparaciones y transparencia de datos.** Declarar explícitamente que `pad_adapt` (`1.134` imágenes) entra sin etiquetas en preentrenamiento (evaluación de desarrollo transductiva), que la evaluación ciega clínica recae en `pad_test` (`1.142`) y las externas (`DDI 656`, `BOSQUE 151`), y que `ISIC 2018 (n=2.594)` en segmentación del `Teacher 026` no tiene acreditada independencia estricta por paciente (`583` IDs solapados detectados posteriormente en auditoría).
5. **Revisión de figuras existentes antes de insertarlas.**
   - **NO usar sin editar:** `docs/figuras_analisis/04_decisiones_integracion.png` (tiene texto superpuesto en el bloque central y usa un delta de v7 `−0,0129`), `docs/figuras_analisis/06_arquitectura_sistema.png` (cajas superpuestas y nombra `PERMA` en lugar de `VERA`), `docs/figuras_analisis/diagrama_pipeline_completo_bloques.png` (mezcla CCAM con bloques v7 y tiene etiquetas encimadas) ni `resultados/entrega_pau/3_tono/fig_t5_tone_pairs.png` (corresponde a CIRCLe v7 con halo visible).
   - **SÍ usar directamente (con los pies de figura indicados abajo):** `docs/figuras_analisis/01_rejilla_clasificacion.png`, `docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.png` *(recortando o limpiando el pequeño solape de título en columnas 5–6)*, `resultados/segmentacion/v8/pad_ufes_clinical_tisage/before_after_8_worst_failures.png`, `docs/figuras_analisis/figura_antes_despues_transformacion_real.png` y `docs/figuras_analisis/figura-qa-lum-real-diferente.png`.

---

## 1. Mapa de metodología CRISP-ML(Q) como cadena de compuertas (hilo transversal)

La metodología no debe presentarse como una lista estática de seis pasos, sino como un sistema de **compuertas de calidad (Q)** donde la salida estadística de un módulo habilita o bloquea su paso a producción en **VERA**:

| Fase CRISP-ML(Q) | Módulo | Pregunta científica | Criterio de compuerta | Resultado medido | Decisión en VERA |
|---|---|---|---|---|---|
| **1–2. Datos y calidad** | Partición sin fuga | ¿El diseño aísla paciente/lesión y separa modalidades? | Cero solapamiento de `lesion_id` / `patient_id` + control pHash/dHash | `HAM dev 1.528` (`1.152`), `PAD dev 1.134` (`682`), reservas `2.003 / 1.142` | **Aprobado** |
| **3A. Modelado SSL** | `DINOv2 + MoCo-v3 (12+4)` | ¿La adaptación autosupervisada mejora la separabilidad lineal frente a DINOv2 público? | Lector lineal congelado `CLS4` (`3 semillas × 3 CV`) en `F1 macro` | PAD `0,5868 → 0,6746`; HAM `0,5049 → 0,6205` | **Entra a VERA** |
| **3B. Segmentación** | `Teacher 026 (ResNet-34 U-Net)` | ¿Suprimir el fondo con la máscara mejora la clasificación? | `F1 macro` con fondo suprimido $\ge$ imagen completa (`MoCo M0 CLS`) | PAD `0,6438 → 0,5631` (`−0,0806`); HAM `0,6020 → 0,5552` (`−0,0468`) | **No entra al clasificador** *(se conserva para tono y auditoría)* |
| **3C. Tono CIELAB** | Aumento en luminancia | ¿El aumento acoplado reduce la brecha por fototipo sin dañar `F1` y superando al control? | Bootstrap pareado `10.000` en `DDI` con `IC 95 %` que excluya `0` frente al control | Mejora frente a cromático (`−0,0613 [−0,1107; −0,0136]`), pero **cruza cero** frente a control (`−0,0336 [−0,0755; +0,0055]`) | **No entra a VERA** *(evidencia exploratoria no confirmada)* |
| **4–5. Evaluación y despliegue** | `448 px + D4` + `VERA` | ¿Escalar resolución y vistas mejora sensibilidad crítica y pasa paridad CPU/ONNX? | Evaluación única en reservas + paridad PyTorch/ONNX | PAD `0,648 → 0,695` (`MEL 19/25`); HAM `0,643 → 0,655` (`MEL 142/223`); paridad `~10⁻⁶` | **Entra a VERA (TRL 3)** |

---

## 2. Guion detallado por diapositiva (`9 min 35 s`)

### Diapositiva 1 · Portada y motivación clínica con precisión estadística (`0:00 – 0:35` · `35 s` · Expone: A)
- **Título sugerido:** *Desigualdad de desempeño por tono de piel y escasez de etiquetas clínicas motivan un enfoque autosupervisado para Santander*
- **Qué mostrar en pantalla:**
  - Bloque izquierdo: tres cifras de contexto bien legibles:
    - Mundial: **6,64 millones** de casos de carcinoma queratinocítico (Zhou et al., 2025).
    - Santander (área metropolitana de Bucaramanga): **124,2 casos por 100.000 personas-año** en CBC (Uribe et al., 2018).
    - Colombia (referencia preliminar citada en el informe): **11.064** casos atendidos de melanoma en 2024 *(verificar cita exacta en el informe antes de proyectar)*.
  - Bloque derecho: una barra comparativa limpia del estudio en Bogotá sobre **BOSQUE** (Morales-Forero et al., 2025, `arXiv:2507.14176`, `n=165`): caída de Precisión entre fototipos claros (`I–III`, `n=107`) y oscuros (`IV–VI`, `n=58`) de **`40,0` a `45,7` puntos porcentuales** en cinco redes supervisadas; **ResNet-50: `0,897 → 0,484`**. Nota al pie discreta: *«Cifras en Precisión dependientes de la prevalencia de malignidad del corte (73,8 % en I–III vs. 32,8 % en IV–VI)»*.
- **Qué decir (libreto):**
  > «El cáncer de piel tiene alta incidencia en Colombia y en Santander, donde se reportaron 124,2 casos de carcinoma basocelular por cada 100.000 personas-año. Al intentar automatizar el tamizaje, el aprendizaje supervisado enfrenta dos obstáculos: pocas imágenes locales con diagnóstico confirmado por biopsia y caída de desempeño al transferir modelos entre poblaciones. En Bogotá, Morales-Forero y colaboradores mostraron sobre el conjunto BOSQUE que cinco redes supervisadas perdían entre 40 y 45,7 puntos porcentuales de precisión al pasar de fototipos claros a oscuros —en particular ResNet-50 bajó de 0,897 a 0,484—, efecto donde además influye el desbalance de prevalencia entre subgrupos. Nuestro trabajo aborda ese problema desde el aprendizaje autosupervisado.»
- **Escudo frente al jurado:** Evita decir «400–500 de accuracy» (error común al confundir decimales con puntos porcentuales y *Precision* con *Accuracy*) y demuestra dominio metodológico sobre el estudio de Bogotá.

---

### Diapositiva 2 · Pregunta científica, objetivos y alcance TRL 3 (`0:35 – 1:10` · `35 s` · Expone: A)
- **Título sugerido:** *Objetivo científico: evaluar qué separabilidad clínica emerge sin etiquetas bajo un prototipo TRL 3*
- **Qué mostrar en pantalla:**
  - Pregunta de investigación textual (en caja compacta).
  - Cuatro objetivos resumidos (`O1` caracterización sin fuga → `O2` adaptación SSL bimodal → `O3` evaluación con métricas robustas y externas → `O4` prototipo VERA).
  - Sello visual claro: **No es un dispositivo diagnóstico (TRL 3)** — herramienta de apoyo al tamizaje; contraste rápido: *Clasificación diferencial fina (6–7 clases)* frente a detección binaria simple.
- **Qué decir (libreto):**
  > «La pregunta que guió la investigación fue cómo diseñar un algoritmo autosupervisado para clasificar lesiones cutáneas en el contexto clínico de Santander. Para responderla planteamos cuatro objetivos concatenados: caracterizar los datos y controlar fugas, adaptar una representación visual sin usar etiquetas clínicas, evaluarla frente a métricas reconocidas en dermatoscopia y fotografía clínica externa, e integrarla en un prototipo web de laboratorio en nivel TRL 3. No pretendemos reemplazar al especialista ni construir un detector binario simple de manchas; evaluamos si una representación autosupervisada soporta clasificación diferencial multi-clase.»
- **Escudo frente al jurado:** Fija desde el minuto 1 que es una tesis científica (probar hipótesis bajo TRL 3), no una venta comercial de software.

---

### Diapositiva 3 · Metodología CRISP-ML(Q) y arquitectura modular por compuertas (`1:10 – 2:00` · `50 s` · Expone: A)
- **Título sugerido:** *CRISP-ML(Q) como cadena de compuertas: cada módulo debía demostrar ganancia bajo control para ingresar a VERA*
- **Qué mostrar en pantalla:**
  - Diagrama horizontal de **3 carriles con compuertas de decisión** (reconstruido limpio en reemplazo de `04_decisiones_integracion.png`, usando la tabla de la Sección 1):
    - Carril superior (**Verde · Aceptado**): `Imagen completa` → `Codificador DINOv2 + MoCo-v3 (12+4)` → `CLS4 (3.072 d)` → `Regresión logística balanceada` → **VERA**.
    - Carril medio (**Rojo · No integrado a clasificación**): `Segmentador Teacher 026` → prueba `x ⊙ M` → **F1 cae `−0,0806` PAD / `−0,0468` HAM** → queda fuera de la entrada del clasificador.
    - Carril inferior (**Ámbar · Exploratorio no integrado**): `Aumento CIELAB (Luminancia)` acoplado con máscara → **mejora frente a cromático (`IC95 [−0,1107; −0,0136]`), pero cruza `0` frente a control (`[−0,0755; +0,0055]`)** → queda fuera del entrenamiento final.
- **Qué decir (libreto):**
  > «Adaptamos CRISP-ML(Q) no como una lista descriptiva de etapas, sino como compuertas de calidad experimentales. El proyecto construyó tres bloques modulares: un codificador visual autosupervisado, un segmentador semisupervisado y un operador físico de transformación tonal en CIELAB. La arquitectura final en VERA solo conserva el codificador y el lector lineal sobre imagen completa. Eso no ocurrió por recorte de alcance: la compuerta de segmentación demostró que eliminar el fondo destruye contexto útil y cae 8,1 puntos en PAD, y la compuerta tonal no superó con significancia estadística al grupo control. Ese filtro experimental es el eje metodológico de la tesis.»
- **Escudo frente al jurado:** Responde por adelantado la pregunta más obvia al comparar el módulo de segmentación/tono con la inferencia de VERA.

---

### Diapositiva 4 · Datos, control de fugas y separación de modalidades (`2:00 – 2:45` · `45 s` · Expone: B)
- **Título sugerido:** *Nueve colecciones bajo partición estricta por paciente/lesión, control de duplicados y reservas ciegas*
- **Qué mostrar en pantalla:**
  - Tres columnas claras:
    1. **Pool SSL sin etiquetas (`34.754`):** `33.620` dermatoscopias ISIC (`19.548` ISIC 2020 + `14.072` ISIC 2019) + `1.134` fotos clínicas (`pad_adapt`).
    2. **Desarrollo (`StratifiedGroupKFold`):** `HAM7: 1.528 imgs / 1.152 lesiones` · `PAD6: 1.134 imgs / 682 pacientes` *(con etiqueta visible: desarrollo PAD transductivo)*.
    3. **Evaluación cerrada y externa (sin reentrenar):** Reservas `HAM 2.003` · `PAD 1.142` · Externas clínicas `DDI 656` · `BOSQUE 151`.
  - Regla técnica visible al pie: agrupación obligatoria por `lesion_id` / `patient_id` + deduplicación perceptual `pHash / dHash` + pesos balanceados por clase (desbalance HAM ~58:1 entre `nv` y `df`).
- **Qué decir (libreto):**
  > «En dermatología, una misma lesión suele tener múltiples fotografías; si se parte por imagen y no por paciente o lesión, las métricas se inflan artificialmente. Validamos el particionado agrupado y deduplicación perceptual con pHash y dHash. El preentrenamiento autosupervisado usó 34.754 imágenes sin etiqueta diagnóstica: 33.620 dermatoscopias de ISIC y 1.134 fotografías clínicas de PAD. Dejamos explícito que el desarrollo en PAD es transductivo porque el codificador vio esas 1.134 fotos sin etiqueta; la evaluación independiente de generalización clínica recae en las 1.142 reservas de PAD, las 2.003 de HAM, y en dos conjuntos externos jamás vistos: DDI y BOSQUE.»
- **Escudo frente al jurado:** Desactiva de raíz cualquier crítica por *data leakage* o transductividad en PAD.

---

### Diapositiva 5 · Diseño matemático del clasificador SSL (`2:45 – 3:45` · `60 s` · Expone: B)
- **Título sugerido:** *MoCo-v3 sobre DINOv2 ViT-B/14 congelado parcialmente: contraste simétrico bimodal por pasos y lectura lineal CLS4*
- **Qué mostrar en pantalla (distribución 40/60 tipo *Exploded View*):**
  - **Columna izquierda (40 % · clave numerada `1..4`):**
    1. **Base congelada (`0–7`):** `DINOv2 ViT-B/14` (`12` bloques, `d=768`), entrada y bloques `0–7` congelados.
    2. **Adaptación (`8–11` + `norm`):** solo se entrenan los últimos `4` bloques con **InfoNCE simétrica** ($\tau = 0{,}2$, profesor EMA $m = 0{,}99$, negativos en lote):
       $$\mathcal{L}_{\text{MoCo}} = \frac{1}{2}\Big[\text{CE}\big(\text{sim}(q_1,k_2)/\tau\big) + \text{CE}\big(\text{sim}(q_2,k_1)/\tau\big)\Big]$$
    3. **Presupuesto por pasos (`6.000` pasos, no por épocas):** `AdamW` (`lr_backbone = 1e-5`, `lr_head = 1e-4`, `wd = 0,05`), `batch = 16` (**12 ISIC + 4 PAD**), `RandomResizedCrop(0,4–1,0) + HFlip`, semillas `42–44`. *Nota corta visible:* por la cuota `12+4` sobre `33.620` ISIC vs `1.134` PAD (`29,6:1`), `6.000` pasos equilibran el gradiente (`~2,1×` ISIC vs `~21,2×` PAD) sin olvidar `DINOv2`.
    4. **Lector lineal (`CLS4`):** concatenación de `[CLS]` `8–11` normalizada $\ell_2$ ($\mathbf{z}\in\mathbb{R}^{3072}$) + regresión logística balanceada (`L-BFGS`, `C = 30`).
  - **Columna derecha (60 % · diagrama explotado por capas):** pila vertical/isométrica de 4 planos con líneas guía y puntos de acento en **Bloques 8–11** y **Concatenación CLS4** (`768 × 4 = 3.072 d`), dejando proyector/predictor (`768→2048→256`) atenuados y tachados al pasar a inferencia.
- **Qué decir (libreto):**
  > «Partimos de DINOv2 ViT-B/14 preentrenado en 142 millones de imágenes naturales. Congelamos los bloques 0 a 7 y adaptamos solo los últimos cuatro bajo una pérdida InfoNCE simétrica con temperatura 0,2 y profesor EMA con momento 0,99. Nótese que entrenamos por pasos —6.000 actualizaciones— y no por épocas: primero, porque nuestra cuota 12 más 4 extrae cuatro fotos clínicas por cada doce dermatoscopias de un conjunto 30 veces mayor, haciendo que PAD reciba unas 21 pasadas equivalentes frente a 2 de ISIC y evitando que una época única pierda sentido; y segundo, porque en preentrenamiento continuo un presupuesto acotado de pasos adapta el dominio sin destruir los rasgos base de DINOv2. Finalmente congelamos el codificador, concatenamos los cuatro CLS finales en 3.072 dimensiones y ajustamos una regresión logística balanceada con C igual a 30 mediante optimización L-BFGS.»
- **Escudo frente al jurado:** Cierra todos los huecos de reproducibilidad matemática señalados en las *Fichas* (línea 83) y responde de inmediato por qué el clasificador SSL trabaja por pasos (mientras la U-Net de segmentación se entrenó `300` épocas sobre `156` máscaras) y la cabeza logística converge determinísticamente sin épocas.

---

### Diapositiva 6 · Resultados de desarrollo y ablación justa de componentes (`3:45 – 4:45` · `60 s` · Expone: B)
- **Título sugerido:** *La adaptación MoCo-v3 + cuota 12+4 + CLS4 gana de forma consistente frente a DINOv2 público y otras estrategias SSL*
- **Qué mostrar en pantalla:**
  - Figura principal: **[01_rejilla_clasificacion.png](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/01_rejilla_clasificacion.png)** (`docs/figuras_analisis/01_rejilla_clasificacion.png`), que compara lado a lado PAD y HAM separando muestreo uniforme (`M0`) frente a cuota `12+4`, último bloque (`CLS`) frente a `CLS4` y estudiante frente a `EMA`.
  - Mini tabla comparativa limpia al costado (`F1 macro`, desarrollo OOF `3 semillas × 3 CV`):
    - **PAD-UFES-20:** `DINOv2 público (CLS) 0,5868` → `MoCo M0 (CLS) 0,6438` → `MoCo 12+4 (CLS) 0,6630` → **`MoCo 12+4 (CLS4) 0,6746` (`+0,088`)** · *Otros SSL:* `VICReg 0,6381`, `BT+VICReg 0,6369`. *(Contexto fuera de arquitectura ViT: `SimSiam ResNet-50 0,5318`; banco supervisado máx. `0,6128`)*.
    - **HAM10000:** `DINOv2 público (CLS) 0,5049` → `MoCo M0 (CLS) 0,6020` → **`MoCo 12+4 (CLS4) 0,6205` (`+0,116`)** *(banco supervisado máx. `0,5168`)*.
- **Qué decir (libreto):**
  > «En validación agrupada de desarrollo, la adaptación con MoCo-v3 eleva el F1 macro de 0,5868 a 0,6746 en PAD y de 0,5049 a 0,6205 en HAM. La gráfica de rejilla permite aislar cada decisión: primero, adaptar con MoCo en igualdad de bloque CLS ya sube más de 5,7 puntos en PAD y 9,7 en HAM; segundo, añadir la cuota 12+4 aporta la ganancia clínica que se ve en los rombos inferiores sin degradar dermatoscopia; y tercero, concatenar los cuatro bloques finales CLS4 añade el salto final manteniendo además un ECE bajo de 0,034 y 0,035. Como referencia de contexto, las arquitecturas supervisadas del banco con ajuste fino se quedaron por debajo debido al desbalance y al tamaño reducido de muestra.»
- **Escudo frente al jurado:** Separa limpiamente la ganancia de MoCo de la ganancia de `CLS4` y de la cuota `12+4`, y aclara por qué `SimSiam R50` o el banco supervisado son referencia de contexto y no comparación pareada.

---

### Diapositiva 7 · Compuerta 1: Segmentación semisupervisada — Evidencia GT real vs. segmentador y prueba de recorte (`4:45 – 5:55` · `70 s` · Expone: A)
- **Título sugerido:** *El segmentador aprende bordes con pelos en dermatoscopia (`Dice 0,832`), falla en foto clínica (`0,584`) y recortar empeora la clasificación*
- **Qué mostrar en pantalla (3 piezas visuales integradas):**
  1. **Flujo real en dermatoscopia con artefactos:** **[figura_segmentacion_pelos_densos_teacher026.png](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_segmentacion_pelos_densos_teacher026.png)** (`Original → Máscara de pelos Black-hat → Inpainting Telea → Probabilidad SSL → Máscara Teacher 026 → Contorno`), junto a los parámetros: `ResNet-34 U-Net`, `156 máscaras PH2 + 34.115 ISIC`, `DermLIP + SLIC`, `EMA 0,99`, banda de incertidumbre `]0,35 ; 0,65[`. Métricas dermatoscópicas: `PH2 val (n=39): Dice 0,9375`; `ISIC 2018 (n=2.594): Dice 0,8320 [0,8248; 0,8394], IoU 0,7483` *(con nota honesta: sin acreditación de independencia por paciente en ese corte; referencia inter-anotadores IMA++ 0,7948)*.
  2. **Evidencia visual GT vs. Segmentador en anatomía difícil (foto clínica PAD, `n=313`):** **[before_after_8_worst_failures.png](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/resultados/segmentacion/v8/pad_ufes_clinical_tisage/before_after_8_worst_failures.png)** *(destacando **Verde: Zenodo GT** vs. **Rojo punteado: Teacher 026** en `NOSE`, `HAND`, `FACE`)* + métrica real del grupo: **`Dice clínico 0,5844 [0,5527; 0,6153]`** (`anatomía difícil 0,5344`, `piel plana 0,6127`, `14,1 %` de casos con `Dice < 0,20`).
  3. **Prueba de compuerta hacia el clasificador (`MoCo M0 CLS`):** barra simple mostrando `Imagen completa 0,644 / 0,602` → `Fondo suprimido 0,563 / 0,555` (**`−0,0806` PAD / `−0,0468` HAM**) · `Recorte dilatado 0,633 / 0,609`.
- **Qué decir (libreto):**
  > «Para el módulo de segmentación adaptamos el esquema semisupervisado de TiSage con ResNet-34 U-Net, remoción morfológica de pelos, prior de DermLIP con superpíxeles SLIC y aprendizaje de profesor EMA ignorando la banda incierta entre 0,35 y 0,65. En las fotos reales de arriba vemos que en dermatoscopia con vello denso el Teacher 026 limpia artefactos y traza contornos precisos —alcanzando Dice 0,938 en validación PH2 y 0,832 en ISIC 2018—. Sin embargo, al auditarlo contra Ground Truth experto en fotografía clínica de anatomía difícil como nariz, manos y rostro, la línea roja muestra por qué un segmentador entrenado solo en dermatoscopia cae a Dice 0,584 y falla por debajo de 0,20 en el 14 % de los casos. Y aún en condiciones controladas, la compuerta de la derecha demostró que suprimir el fondo cae −0,081 en PAD y −0,047 en HAM frente a la imagen completa. Por ambos motivos científicos, VERA clasifica la imagen completa.»
- **Escudo frente al jurado:** Mostrar el **GT verde contra la predicción roja real** en nariz/mano/cara demuestra rigor clínico, honestidad absoluta sobre límites de dominio y justifica doblemente la compuerta.

---

### Diapositiva 8 · Compuerta 2: Medición de tono y transformación física en luminancia (`5:55 – 7:05` · `70 s` · Expone: A)
- **Título sugerido:** *Aumento CIELAB acoplado por máscara: evidencia visual antes/después y por qué la compuerta lo mantuvo exploratorio*
- **Qué mostrar en pantalla (3 piezas visuales integradas):**
  1. **Ecuación y advertencia del ITA:** $\text{ITA} = \arctan\!\big((L^* - 50)/b^*\big)\cdot \frac{180}{\pi}$ medido en el anillo sano (`mediana 57,0° HAM / 46,9° PAD`), aclarando explícitamente que **describe la colorimetría del conjunto y no reemplaza el FST clínico** en evaluación.
  2. **Evidencia visual antes y después real (en reemplazo de esquemas abstractos):**
     - Panel superior: **[figura_antes_despues_transformacion_real.png](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura_antes_despues_transformacion_real.png)** (3 casos reales inclinando hacia fototipo oscuro y claro, demostrando cómo `m = 0` sin acople produce *efecto parche*, mientras `V10_C1M_LUM` con acople `m = 0,8609` preserva textura y borde).
     - Panel inferior: **[figura-qa-lum-real-diferente.png](file:///c:/Users/mpaul/Documents/ProyectoDeGrado/docs/figuras_analisis/figura-qa-lum-real-diferente.png)** (casos reales aclarado `−22,81°` y oscurecido `+20,55°` comparando `V10_T0 vs C1 vs C1M vs C1M_LUM` con mapa residual `inferno` `|dif|` cuantificando `piel 0,082` vs `lesión 0,069`).
  3. **Resultado estadístico de la compuerta (Bootstrap `10.000` en DDI):**
     - `V10_C1M_LUM` alcanza AUC global **`0,7349`** (vs `0,7168` control) y mejora FST V–VI frente al brazo cromático con margen (`0,6476 → 0,6882`, reducción de brecha **`−0,0613 [−0,1107; −0,0136]` ✓**).
     - **Pero frente al control sin aumento tonal (`V10_T0`), el IC 95 % cruza cero (`−0,0336 [−0,0755; +0,0055]` ✗)** y en desarrollo mantiene `F1` neutro (`−0,0005 PAD / −0,0061 HAM`).
- **Qué decir (libreto):**
  > «Usamos las máscaras para construir aumentos contrafactuales de tono en espacio CIELAB. En estas fotografías reales se observa primero por qué hacía falta la máscara con acople físico: perturbar solo el fondo sin acople genera un parche artificial alrededor de la lesión, mientras que el operador acoplado V10_C1M_LUM modifica la luminancia de la piel —aquí aclarada 22,8° arriba y oscurecida 20,6° abajo— respetando el contraste interno en el mapa residual. Al medir equidad en DDI con 10.000 remuestreos bootstrap, el eje puro de luminancia redujo significativamente la brecha frente al eje cromático con un intervalo de menos 0,111 a menos 0,014, y elevó el AUC en piel V–VI a 0,688. Sin embargo, al compararlo directamente contra el modelo control sin transformación tonal, el intervalo cruza el cero. Siguiendo nuestra regla de pre-especificación, reportamos este hallazgo como evidencia exploratoria prometedora sin introducirlo aún en la inferencia final.»
- **Escudo frente al jurado:** Responde exactamente por qué existe todo un módulo de tono visualmente impecable y por qué no entró a VERA todavía.

---

### Diapositiva 9 · Evaluación final en reservas ciegas (448 px + D4) y análisis por clase (`7:05 – 7:55` · `50 s` · Expone: B)
- **Título sugerido:** *Aumento a 448 px y ocho vistas $D_4$ recupera melanomas en las reservas ciegas, con frontera difícil en `nv/mel` y `SCC`*
- **Qué mostrar en pantalla:**
  - Gráfica comparativa `224 px (1 vista) → 448 px (8 vistas D4)`:
    - **PAD-UFES-20 (`target_test`, `n=1.142`):** `F1 macro 0,648 → 0,695` (`0,6945`); recall de melanoma **`16/25 → 19/25`**.
    - **HAM10000 (`holdout`, `n=2.003`):** `F1 macro 0,643 → 0,655` (`0,6550`); recall de melanoma **`137/223 → 142/223`**.
  - Desempeño por clase en `448+D4`: fortalezas en **`nv` (`F1 0,895`)** y **`bcc` (`F1 0,816`)**; límites explícitos en **melanoma vs. nevus** y en **carcinoma escamocelular clínico (`SCC F1 0,371`)**. *(Asegurar el JSON o log de respaldo de estas cifras fuera de clase por si el jurado pide soporte exacto por subclase).*
- **Qué decir (libreto):**
  > «En la única evaluación abierta sobre los conjuntos reservados finales, aumentar la resolución a 448 píxeles —1.024 parches de 14 por 14— y promediar ocho orientaciones del grupo diedral D4 elevó el F1 macro de 0,648 a 0,695 en PAD y de 0,643 a 0,655 en HAM, rescatando melanomas críticos: de 16 a 19 de 25 en fotografía clínica y de 137 a 142 de 223 en dermatoscopia. Por diagnóstico, el lector es muy sólido en nevus y basocelular, pero evidencia dos límites reales: el solapamiento morfológico entre melanoma temprano y nevus atípico, y el carcinoma escamocelular clínico, cuya apariencia en teléfono se confunde con queratosis actínica y basocelular.»
- **Escudo frente al jurado:** Convierte los puntos débiles por clase en diagnóstico técnico preciso, base para la conversación clínica (y la respuesta sobre YOLO en respaldo).

---

### Diapositiva 10 · Generalización externa sin reentrenar: DDI y BOSQUE (`7:55 – 8:45` · `50 s` · Expone: A)
- **Título sugerido:** *Transferencia zero-shot en DDI y BOSQUE: desempeño competitivo global pero sensibilidad al umbral y dominio fotográfico*
- **Qué mostrar en pantalla:**
  - **Izquierda · DDI (`n=656`, Stanford, `224 px` sin ajuste sobre DDI):**
    - AUC global **`0,7168 [0,6739; 0,7603]`** frente a literatura publicada sobre imágenes clínicas (*DeepDerm 0,560*, *ModelDerm 0,650*, *base HAM10000 0,670*; referencia no pareada).
    - Desglose por fototipo: `I–II: 0,6891` (`sens 89,8 %`) · `III–IV: 0,7828` · `V–VI: 0,6584` (`sens 64,6 %`).
  - **Derecha · BOSQUE (`n=151`, Colombia, `V10_T0`, `224 px`):**
    - Referencia supervisada publicada (Morales-Forero et al., 2025, `n=165`): ResNet-50 Precisión `0,897 → 0,484`.
    - Nuestro modelo SSL (`n=151`): mostrar **ambas lecturas** en tabla limpia:
      - *Umbral fijo `0,5`*: Precisión `0,930` (`I–III`) / `0,928` (`IV–VI`), Sensibilidad `0,684 / 0,619`.
      - *Umbral invariante Youden (`ham_dev`, primario)*: Sensibilidad **`0,831` / `0,778`**, PPV estandarizado **`0,854 / 0,850`**, AUC-ROC **`0,865 / 0,794`**.
- **Qué decir (libreto):**
  > «Al evaluar sin reentrenar en dos cohortes clínicas externas, DDI y BOSQUE, la representación autosupervisada obtiene 0,7168 de AUC en DDI, por encima de referencias publicadas entrenadas de forma supervisada sobre HAM10000, aunque con una caída de sensibilidad del 89,8 % al 64,6 % en fototipos V y VI que confirma la brecha clínica pendiente. En la cohorte colombiana BOSQUE, mientras el ResNet-50 publicado cae de 0,897 a 0,484 en precisión, nuestro modelo mantiene una precisión de 0,930 y 0,928 bajo umbral 0,5, y —más importante metodológicamente porque la precisión depende de la prevalencia— sostiene sensibilidad de 0,831 en claros y 0,778 en oscuros usando el umbral invariante de Youden, con AUC de 0,865 y 0,794.»
- **Escudo frente al jurado:** Anticipa el debate sobre `Precisión` vs. `Sensibilidad/Youden` en BOSQUE y no oculta la brecha en `DDI V–VI`.

---

### Diapositiva 11 · Integración en VERA como instrumento verificable (`8:45 – 9:15` · `30 s` · Expone: B)
- **Título sugerido:** *Prototipo VERA (O4): ejecución reproducible en CPU/ONNX alineada con las compuertas validadas*
- **Qué mostrar en pantalla:**
  - Capturas limpias de **VERA** (React/TS + FastAPI + ONNX Runtime CPU, Docker de solo lectura y sin almacenamiento de historia clínica ni datos personales).
  - Tarjeta de verificación ingenieril:
    - Reproducción determinista en el corte de despliegue base (`224 px`): mediana **`0,42 s`**, paridad PyTorch vs. ONNX **`1,26 × 10⁻⁶`**.
    - Nota clara de cierre de versión: *En el despliegue evaluado como prototipo final de tesis, la inferencia ejecuta el codificador congelado con imagen completa conforme a las compuertas 1 y 2. Las calibraciones posteriores del lector multidominio e inferencia en 1 vista a 448 px hacen parte de la evolución del repositorio.*
  - **Evidencia de ingeniería de respaldo:** `3 semillas SSL`, pruebas automatizadas en entorno CI e historial versionado con hashes `SHA-256` por artefacto.
- **Qué decir (libreto):**
  > «Finalmente integramos el pipeline aprobado en VERA como prototipo de apoyo en nivel TRL 3. No almacena datos personales ni historias clínicas e incluye aviso clínico explícito. Técnicamente corre en CPU mediante ONNX Runtime en contenedores de solo lectura, con paridad numérica verificada frente a PyTorch del orden de 10⁻⁶ y mediana de 0,42 segundos en la configuración base de 224 píxeles. De acuerdo con nuestras compuertas, VERA sirve el codificador adaptado sobre imagen completa; las capas posteriores de lector multidominio y optimización de latencia a 448 px quedan documentadas en el repositorio como continuidad técnica.»
- **Escudo frente al jurado:** Mantiene 100 % consistente la relación entre la cifra de latencia (`0,42 s`), la resolución y el diagrama de compuertas sin chocar con `v10.4 / v10.5`.

---

### Diapositiva 12 · Conclusiones demostradas, límites y trabajo futuro (`9:15 – 9:40` · `25 s` · Expone: A)
- **Título sugerido:** *Conclusiones sustentadas, límites declarados y hoja de ruta clínica para Santander*
- **Qué mostrar en pantalla (3 columnas concretas):**
  1. **Lo demostrado:** Adaptación SSL `DINOv2 + MoCo-v3 (12+4, CLS4)` supera consistentemente al backbone público sin etiquetas clínicas (`+8,8 pp` PAD, `+11,6 pp` HAM en desarrollo) y generaliza sin colapso severo en `BOSQUE` (`AUC 0,865 / 0,794`).
  2. **Límites declarados:** Prototipo **TRL 3**; muestra reducida en `MEL` clínico (`25` en prueba) y `SCC`; brecha abierta en `DDI V–VI`; segmentación dermatoscópica insuficiente en fotografía clínica de anatomía difícil (`Dice 0,5844`).
  3. **Trabajo futuro:** (i) Estudio clínico prospectivo en Santander con comité de ética y dermatoscopia/fotografía pareada; (ii) réplica confirmatoria del aumento por luminancia `V10_C1M_LUM`; (iii) segmentación clínica entrenada en dominio dual y capa de calibración/incertidumbre.
- **Qué decir (libreto):**
  > «En conclusión, demostramos que adaptar parcialmente DINOv2 mediante aprendizaje contrastivo bimodal sin etiquetas mejora de forma reproducible la clasificación frente a la base pública y transfiere de manera competitiva a conjuntos clínicos externos. Igualmente importante, demostramos cuantitativamente por qué ni la supresión de fondo ni la perturbación tonal actual debían integrarse al clasificador. El sistema queda en TRL 3 con límites transparentes y un camino claro hacia la validación ética prospectiva en Santander y el cierre confirmatorio en fotografía clínica y pieles oscuras.»

---

## 3. Diapositivas de respaldo (`R1–R4`, usar solo en preguntas)

### R1 · Auditoría estadística de BOSQUE y teorema de Bayes (para preguntas sobre Bogotá / ResNet-50)
- **Cifras exactas verificadas (`arXiv:2507.14176`, `n=165`):**
  - Grupo `Light (I–III, n=107)`: `79` malignos = **prevalencia `73,8 %`**. Grupo `Dark (IV–VI, n=58)`: `19` malignos = **prevalencia `32,8 %`**.
  - Con idéntica `Sensibilidad = 0,886` y `Especificidad = 0,714`, el teorema de Bayes produce automáticamente `Precision = 0,897 → 0,602` (`−29,6 pp`), explicando el **`71,5 %`** de la caída reportada por ResNet-50 (`0,897 → 0,484`).
  - Las métricas invariantes a prevalencia en la Tabla 2 de ese paper (`Sensibilidad p=0,095`, `Especificidad p=0,104`, `AUC-ROC p=0,090`) **no fueron estadísticamente significativas** en ninguna de las cinco arquitecturas.
  - Por ello nuestro protocolo en BOSQUE exige umbral invariante (`Youden`) junto con `PPV` estandarizado a prevalencia fija y `AUC-ROC`.

### R2 · ¿Por qué no usar YOLO? Detección binaria vs. clasificación diferencial multi-clase
- **Argumento técnico de 25 segundos:**
  1. **Problema distinto:** YOLO resuelve localización con caja delimitadora y discriminación de alto contraste entre lesión y piel sana o clases muy separables. Nuestro problema es diagnóstico diferencial fino entre **6 o 7 patologías** donde *nevus atípico* y *melanoma temprano* se solapan en la regla ABCDE.
  2. **Restricción de datos e higiene:** Con apenas `27` melanomas clínicos en desarrollo (`25` en test) y desbalance `58:1` en dermatoscopia, detectores/clasificadores totalmente supervisados se sobreajustan a iluminación o encuadre si no existe partición estricta por paciente y congelamiento de representación.
  3. **Regla metodológica:** Usar detectores supervisados dentro de la fase de representación rompería la hipótesis de aprendizaje autosupervisado sin etiquetas.

### R3 · Continuidad técnica ya verificada en el repositorio posterior al corte de tesis
- **Resumen verificable de `origin/main` (por si preguntan cómo sigue VERA hoy):**
  - **`v10.4.0` (lector multidominio HAM7, `C=3`, `cell:2:3`):** detectó que el lector entrenado solo en `ham_dev` predecía `nv` en el 95 % de melanomas de DDI (`AUC V–VI 0,494`); al reajustar únicamente el lector lineal con datos mixtos (sin reentrenar el codificador MoCo), el AUC en DDI subió de **`0,666 → 0,743`** y en fototipos **V–VI de `0,494 → 0,705`**.
  - **`v10.5.0` (1 vista a 448 px):** redujo el costo computacional 8× llevando la mediana de `/api/analyze` en CPU (2 vCPU) de **`17,72 s → 2,35 s`** sin pérdida significativa en `milk_dev` (`Δbacc = −0,007 [−0,024; +0,006]`) y con paridad ONNX `1,28 × 10⁻⁶`.
  - **Segmentación clínica dual-domain 50/50 (3 semillas `42–44`):** ante la caída clínica de Teacher `026` (`0,5844`), el nuevo esquema unificado alcanzó en validación/test clínico `Dice 0,7406 ± 0,0021` (`anatomía difícil 0,7100`) y `0,8451 ± 0,0034` en dermatoscopia (`resultados/segmentacion/v8/unified_50_50_protocol_a/multi_seed_3x_summary.json`).

### R4 · Referencias completas a incluir (corrigiendo omisiones de la Slide 22 actual)
Agregar explícitamente a las 10 referencias existentes del PDF:
1. **TiSage / LUTSeg (citado en segmentación):** Sanchez, K., Hinojosa, C., Ávila, A. A., Riano-Rojas, A. C., Romero, D. H., Páez, J. C., Llinás, M., & Ghanem, B. *LUTSeg: A Longitudinal Multi-Expert Dataset for Ulcer Tissue Segmentation* (LNCS; base metodológica de TiSage citada en `docs/60-guia-presentacion-cientifica.md`).
2. **CIRCLe (consistencia tonal):** Pakzad, A., Abhishek, K., & Hamarneh, G. (2022). *CIRCLe: Color Invariant Representation Learning for Unbiased Classification of Skin Lesions*. ISIC Workshop / ECCV.
3. **BOSQUE (paper y dataset):** Morales-Forero, A., Rueda, S., Herrera, A., Bassetto, S., & Coatanea, E. (2025). *Predictive Representativity: Uncovering Racial Bias in AI-based Skin Cancer Detection*. `arXiv:2507.14176` · Dataset BOSQUE: Jaramillo Arboleda et al. (2025), Harvard Dataverse `doi:10.7910/DVN/AQEPIN`.
4. **DINOv2:** Oquab, M. et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. `arXiv:2304.07193` (TMLR 2024).
5. **DDI:** Daneshjou, R. et al. (2022). *Disparities in dermatology AI performance on a diverse, curated clinical image set*. *Science Advances*, `arXiv:2203.08807`.
6. **ITA / Estimación de fototipo:** Groh, M. et al. (2021). *Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset*. CVPR Workshops (y límites reportados en Alipour et al., *Skin Research and Technology*, 2026).
7. **CRISP-ML(Q):** Studer, S. et al. (2021). *Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology*. *Machine Learning and Knowledge Extraction*, `arXiv:2003.05155`.
8. **Epidemiología local y global:** Zhou, W. et al. (2025); Uribe, C. J. et al. (2018) sobre registro poblacional de cáncer en Bucaramanga. *(Verificar también en Slide 22 la referencia exacta de DermLIP / PanDerm si se mantiene mencionada en la diapositiva de segmentación).*

---

## 4. Diseño visual y distribución por diapositiva (patrón *Exploded View* adaptado)

Esta sección traslada la gramática visual inspeccionada en la plantilla de referencia [`Exploded View`](https://gamma.app/docs/Exploded-View-hil24ome5kdtvgs) (32 láminas revisadas) al contexto científico de la tesis.

> **Nota sobre capturas de pantalla:** al inspeccionar el enlace de Gamma en el navegador se pudo auditar por completo la estructura de sus 32 diapositivas (`CSS grid` de 600 pistas, tipografía y proporciones), pero Gamma bloquea la captura automática de imagen debido a subframes *cross-origin* (`gammausercontent.app`). Por esta razón se documentan aquí la retícula exacta, las proporciones de cada diseño y sus diagramas estructurales; si se desea archivar capturas manuales locales, se sugiere guardarlas en `docs/sustentacion/referencias_gamma/`.

### 4.1 Reglas visuales maestras tomadas de *Exploded View* (adaptadas al perfil de la tesis)
1. **Fondo editorial claro y sin cajas pesadas:** fondo blanco cálido (`#FAF0E6` / `#FDF5E6` de la tesis, equivalente funcional al `#F6F5F0` de la plantilla), **sin rellenos sólidos grises ni sombras 3D** alrededor de cada párrafo. Las zonas se separan por espacio en blanco y **líneas finas (`hairline rules`, 1 px)**.
2. **Un solo color de acento dominante + rampa de tintes suaves:**
   - En la tesis, usar **`cappwine` (`#854442`) o `cappdark` (`#4B3832`)** exclusivamente para el **dato ganador / capa activa / título superior / puntos de llamada** (equivalente al azul `#2743D8` de Gamma).
   - Todo lo secundario (series base, comparadores anteriores, texto de apoyo) pasa a **tinte suave (`#BE9B7B` / gris cálido `#65564b`)** o contorno fino sin relleno. Así el ojo del jurado detecta en menos de 1 segundo qué parte del diagrama cambió o ganó.
3. **Jerarquía tipográfica fija en 3 niveles:**
   - **Titular superior con conclusión** separado por una línea horizontal de lado a lado (`.heading.rule`, equivale a la regla bajo el título).
   - **Antetítulo técnico (`eyebrow` en mayúscula/monoespaciada corta):** `03 · COMPUERTAS`, `DATOS`, `EVIDENCIA GT`, `DECISIÓN`.
   - **Texto corporal mínimo:** máximo 10–14 palabras por bloque o bala; las explicaciones detalladas se dicen oralmente, no se leen en la pantalla.
4. **Rejilla asimétrica con riel lateral (`.note`):** en gráficas densas, colocar la figura ocupando **70 % izquierdo** y un riel derecho del **30 %** con máximo 2 micro-bloques (`HALLAZGO CLAVE` y `DECISIÓN`) separados por línea fina.

### 4.2 Mapa exacto de distribución para las 12 diapositivas principales

| Slide | Arquetipo *Exploded View* equivalente | Distribución espacial exacta en la lámina | Qué lleva color sólido (foco) vs. tinte tenue |
|---|---|---|---|
| **1. Portada y problema** | `ev001` (Portada explotada) + `ev014` (barra focal) | `[Título compacto + 3 cifras izq. 45 %]` \| `[Barra BOSQUE Bogotá + nota prevalencia der. 55 %]` | ResNet-50 `0,484` y cifra Santander en acento sólido; resto en tinte suave |
| **2. Pregunta y alcance** | `ev003` (Claim asimétrico) + `ev002` (4 cols) | Arriba: pregunta en 2 líneas (`65 %` ancho) · Abajo: 4 columnas `O1–O4` con numeral fino + sello `TRL 3` | Solo etiqueta `TRL 3 · SSL 6–7 clases` y numerales `01–04` en acento |
| **3. Metodología CRISP-ML(Q)** | `ev024` (Pipeline horizontal) + `ev008` (Bloques con regla) | Arriba: cinta horizontal de las 6 fases CRISP-ML(Q) · Centro: **3 carriles horizontales con compuerta final** (`SSL` / `Segmentación` / `Tono`) | Solo carril `SSL → VERA` en acento sólido; carriles descartados con sello `NO ENTRA` y cifra delta |
| **4. Datos y fuga** | `ev022` (3 bandas horizontales) / 3 cols con separador | 3 columnas iguales (`33 / 33 / 33`) separadas por líneas verticales finas (`Pool SSL 34.754` \| `Dev agrupado` \| `Reservas + Externas`) + pie de regla `pHash/lesion_id` | Etiquetas de conteo `1.142`, `2.003`, `656`, `151` y advertencia `PAD dev transductivo` |
| **5. Clasificador SSL (Por qué pasos)** | `ev006` (Clave `40 %` izq. + Capas apiladas `60 %` der.) | Izq. (`40 %`): lista numerada `1..4` con ecuación InfoNCE y pastilla *«6.000 pasos vs. épocas»* · Der. (`60 %`): pila explotada `0–7` → **`8–11`** → `CLS4 3072d` → `C=30` | Solo bloques **`8–11`** y **`CLS4`** en color sólido; `0–7` congelados y proyector descartado en contorno fino |
| **6. Resultados Dev SSL** | `ev012` / `ev014` (Split `70 / 30` gráfico + riel) | Izq. (`68 %`): `01_rejilla_clasificacion.png` · Der. (`32 %`): riel con 3 micro-bloques (`+8,8 pp PAD`, `+11,6 pp HAM`, `Comparación justa vs SimSiam/Banco`) | Rombos/cuadros `MoCo 12+4 CLS4` en acento; baselines en contorno |
| **7. Segmentación (GT real)** | `ev008` (3 pasos narrativos izq.) + `ev032` (2 placas der.) | Izq. (`38 %`): 3 bloques (`TiSage + SLIC`, `Caída clínica 0,5844`, `Compuerta −0,0806`) · Der. (`62 %`): arriba `figura_segmentacion_pelos_densos_teacher026.png`, abajo `before_after_8_worst_failures.png` | Verde (`GT`) vs Rojo (`Teacher 026`) y cifra `−0,0806 PAD` |
| **8. Tono CIELAB (Antes/Después)** | `ev008` + `ev032` (Galería asimétrica + riel) | Izq. (`38 %`): fórmula ITA + límite FST, acople `m=0,8609`, veredicto Bootstrap (`✓ vs cromático / ✗ vs control`) · Der. (`62 %`): arriba `figura_antes_despues_transformacion_real.png`, abajo `figura-qa-lum-real-diferente.png` | Barra `V10_C1M_LUM −0,0613` en verde/acento y aviso `IC cruza 0 vs control` |
| **9. Reservas 448 px + D4** | `ev018` (Comparación simétrica 50/50) | 2 columnas con línea central (`224 px 1 vista` izq. vs `448 px 8 vistas D4` der.) + tira inferior de 3 clases clave (`nv 0,895 · bcc 0,816 · límite nv/mel y SCC 0,371`) | Valores `0,695` (`19/25`), `0,655` (`142/223`) en acento sólido; `224 px` en tinte suave |
| **10. Externas DDI y BOSQUE** | `ev011` (Bento superior + split 50/50 inferior) | Arriba: 3 KPIs rápidos (`DDI AUC 0,7168`, `BOSQUE AUC 0,865 / 0,794`, `Zero-shot`) · Abajo 50/50: barra `DDI I–II vs V–VI` izq. \| tabla `ResNet-50 vs SSL (Umbral 0,5 y Youden)` der. | Barras propias en acento; comparadores publicados en tinte tenue |
| **11. VERA (TRL 3)** | `ev032` + `ev031` (Placas UI + 3 KPIs ingenieriles) | Centro-izq. (`60 %`): 2 pantallas limpias de VERA + flujo `Imagen completa → ONNX CPU` · Der. (`40 %`) + pie: 3 cifras grandes (`0,42 s`, `1,26×10⁻⁶`, `0 datos guardados`) + nota de corte `224 px` | Indicadores numéricos de verificación y sello `Sin almacenamiento clínico` |
| **12. Conclusiones y Santander** | `ev026` (Grilla limpia `3 columnas` / `2×2`) | 3 columnas con borde fino superior (`Lo demostrado` \| `Límites declarados` \| `Ruta clínica Santander`) con máx. 3 viñetas cortas cada una | Solo la columna `Ruta clínica` / `Aval ético Santander` resaltada con línea superior gruesa |

### 4.3 Boceto de referencia para las 2 láminas más importantes de explicar (Slides 3 y 5)

```text
DIAPOSITIVA 3 · CRISP-ML(Q) COMO CADENA DE COMPUERTAS
--------------------------------------------------------------------------------
[01 COMPRENSIÓN] -> [02 DATOS (sin fuga)] -> [03 MODELADO / COMPUERTAS] -> [04 EVAL] -> [05 VERA]
--------------------------------------------------------------------------------
  CARRIL A (SSL Bimodal):  DINOv2 + MoCo-v3 (12+4, CLS4)  -->  +8,8/+11,6 pp  --> [ ENTRA A VERA ]
  CARRIL B (Segmentación): Teacher 026 (x ⊙ M, fondo negro) --> −0,0806 PAD    --> [ NO ENTRA     ]
  CARRIL C (Tono CIELAB):  V10_C1M_LUM (Bootstrap DDI)    --> IC cruza 0     --> [ EXPLORATORIO ]
```

```text
DIAPOSITIVA 5 · EXPLODED VIEW DEL CLASIFICADOR SSL (POR QUÉ PASOS Y NO ÉPOCAS)
--------------------------------------------------------------------------------
  CLAVE DEL MODELO (40%)               |  CAPAS EXPLOTADAS DINOv2 ViT-B/14 (60%)
  1. Bloques 0-7 congelados            |   [ Entrada 224x224 ] -> [ Bloques 0-7 (candado) ]
  2. InfoNCE en 8-11 (tau=0,2, m=0,99) |          └─> [ Bloques 8-11 (ACENTO: entrenables) ]
  3. 6.000 pasos (lote 12+4):          |                 ├─(train)─> Proj/Pred 256d (descartado)
     33.620 ISIC vs 1.134 PAD (29,6:1) |                 └─(infer)─> [ CLS4 = 3.072d (norm L2) ]
     -> ~2,1x ISIC vs ~21,2x PAD       |                                     └─> LogReg (C=30, L-BFGS)
  4. Lector lineal sin épocas (L-BFGS) |
```

