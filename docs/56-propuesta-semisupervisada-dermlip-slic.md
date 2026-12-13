# Propuesta Técnica: Segmentación Semisupervisada de Lesiones Cutáneas mediante Calibración Semántica de Superpíxeles con DermLIP y Destilación Docente-Estudiante

> Nota de trazabilidad (2026-10-24): consultar el addendum al final antes de usar la atribución de Run 05 o presentar la relación con TiSage como reproducción.

**Fecha:** 2026-10-20  
**Versión:** 1.0 (Diseño de Variante Semisupervisada)  
**Autores del proyecto:** Nicolás Santiago Moreno Monroy, María Paula Saavedra  
**Directores / Asesores:** Andrés Jerez, Karen Sánchez (KAUST)  
**Marco Metodológico:** CRISP-ML(Q) — Fase 3 (Modeling) y Fase 4 (Evaluation)  

---

## 1. Contexto y Justificación Científica

### 1.1 Limitaciones observadas en la línea no supervisada (SLED v8)
La auditoría experimental del método **SLED** (Run 05, evaluado formalmente sobre los 2.594 casos de ISIC 2018 Task 1 con referencia experta) demostró que la descomposición por superpíxeles mediante **SLIC** (*Simple Linear Iterative Clustering*) es excepcionalmente eficaz para capturar discontinuidades y adherirse a los bordes morfológicos reales de las lesiones cutáneas (logrando especificidad de 0.9710 y exactitud de 0.9081).

No obstante, SLED exhibe una limitación conceptual crítica en su clasificador no supervisado: utiliza un ensamble de *Isolation Forest* operando exclusivamente sobre estadísticas de color en espacios de bajo nivel (RGB y HSV). Como consecuencia directa:
1. **Lesiones hipopigmentadas o amelanóticas:** Al presentar tonalidades rosadas o similares a la piel periférica normal, el detector de anomalías de color falla al distinguirlas del fondo sano.
2. **Artefactos periféricos:** Vellos residuales, marcas de dermatoscopio o burbujas de gel generan anomalías cromáticas locales que son clasificadas erróneamente como lesión (falsos positivos de borde).

### 1.2 La oportunidad del paradigma Semisupervisado (Inspiración TiSage)
El trabajo reciente **TiSage** (*Semi-Supervised Tissue Segmentation with Multi-Scale Semantic Guidance*, Sánchez & Hinojosa, KAUST) demostró que un *Vision-Language Model* (VLM) médico preentrenado puede actuar como un calibrador semántico multiescala para guiar la propagación de etiquetas en un esquema Docente-Estudiante (*Teacher-Student*), logrando un rendimiento competitivo utilizando únicamente un porcentaje mínimo de máscaras anotadas (1% a 10%).

### 1.3 Nuestra contribución: Especialización Dermatoscópica mediante DermLIP
Mientras que TiSage recurre a modelos generalistas como MedSigLIP (entrenados principalmente sobre literatura biomédica amplia y microscopía), nosotros proponemos una arquitectura semisupervisada construida específicamente para dermatoscopía basada en **DermLIP** (`redlessone/DermLIP_PanDerm-base-w-PubMed-256`):
* **Backbone Visual (PanDerm):** Preentrenado sobre más de **2 millones de imágenes reales de piel** y dermatoscopía.
* **Corpus Multimodal (Derm1M):** Alineado con más de **1 millón de pares imagen-texto** indexados bajo una ontología clínica de 390 patologías dermatológicas y 130 descriptores diagnósticos.
* **Fusión Espacial SLIC-DermLIP:** Reemplazar el Isolation Forest de SLED por una proyección semántica multiescala que evalúa cada superpíxel contra conceptos clínicos dermatológicos explícitos.

---

## 2. Formulación Arquitectónica

```mermaid
flowchart TD
    subgraph Input ["1. Entrada Multimodal"]
        Img["Imagen Dermatoscópica (x)"]
    end

    subgraph Spatial ["2. Descomposición Morfológica (SLIC)"]
        SLIC_C["Superpíxeles Gruesos (SLIC-C)"]
        SLIC_F["Superpíxeles Finos (SLIC-F)"]
    end

    subgraph Semantic ["3. Calibrador Semántico (DermLIP)"]
        PanDerm["Encoder Visual PanDerm"]
        PubMed["Encoder Texto PubMedBERT"]
        Prompts["Banco de Prompts Clínicos (P+, P-)"]
        CosSim["Similitud Coseno por Región"]
        CalibMask["Mapa de Probabilidad Semántica S(x)"]
    end

    subgraph SemiSupervised ["4. Esquema Docente-Estudiante (EMA)"]
        Teacher["Docente EMA (θ_teacher)"]
        Student["Estudiante Entrenable (θ_student)"]
        Fusion["Fusión en Logits: P_calib = σ(z_teacher + γ · z_dermlip)"]
        Uncertainty["Compuerta de Incertidumbre α(x)"]
        CutMix["Dual CutMix (propuesto; pendiente)"]
    end

    subgraph Losses ["5. Optimización"]
        L_sup["Loss Supervisada (DL: 5% - 10%)"]
        L_unsup["Loss No Supervisada Ponderada (DU: 90% - 95%)"]
    end

    Img --> SLIC_C & SLIC_F & PanDerm
    Prompts --> PubMed
    PanDerm & PubMed --> CosSim
    SLIC_C & SLIC_F & CosSim --> CalibMask
    
    Img --> Teacher & Student
    Teacher & CalibMask --> Fusion
    Fusion --> Uncertainty
    Uncertainty & CutMix --> L_unsup
    Student --> L_sup & L_unsup
```

### 2.1 Descomposición Multiescala en Superpíxeles (SLIC)
Dada una imagen $I \in \mathbb{R}^{H \times W \times 3}$, se generan dos particiones de superpíxeles disjuntos mediante SLIC:
1. **Escala fina:** $K_{fine} \approx 600$ superpíxeles, compacidad $m = 20$. Preserva micro-bordes y muescas pigmentadas.
2. **Escala gruesa:** $K_{coarse} \approx 150$ superpíxeles, compacidad $m = 25$. Agrupa regiones homogéneas centrales y piel periférica.

Cada superpíxel $R_k \subset \{1, \dots, H\} \times \{1, \dots, W\}$ define una máscara binaria local $M_k \in \{0, 1\}^{H \times W}$.

### 2.2 Calibrador Semántico Denso DermLIP (Extracción Espacial sin Bounding Boxes)
Para evitar la fuga de contexto que provocan los recortes rectangulares de superpíxeles irregulares (que en lesiones oscuras o complejas contaminan la autoatención global del ViT e inflan los bordes periféricos), se adopta una **extracción densa de tokens espaciales** en un único pase hacia adelante (inspirada en la formulación de TiSage y MaskCLIP):

1. La imagen completa $I \in \mathbb{R}^{3 \times 224 \times 224}$ se proyecta a través del encoder visual PanDerm (`CAEVisionTransformer`).
2. Se extraen los tokens espaciales tras la última capa de normalización antes del pooling global:
   $$\mathbf{F}_{patch} = \text{visual.norm}(\text{blocks}(I))[:, 1:, :] \in \mathbb{R}^{196 \times 768}$$
3. Se proyectan al espacio conjunto multimodal de 512 dimensiones mediante la cabeza lineal y se normalizan en la hiperesfera:
   $$\mathbf{E}_{dense} = \text{normalize}(\text{head}(\mathbf{F}_{patch})) \in \mathbb{R}^{14 \times 14 \times 512}$$
4. Similitud coseno densa con los prototipos clínicos ($\mathbf{t}^+, \mathbf{t}^-$):
   $$z_{dense}(h, w) = \frac{\mathbf{E}_{dense}(h, w)^\top \mathbf{t}^+ - \mathbf{E}_{dense}(h, w)^\top \mathbf{t}^-}{\tau}$$
   $$P_{dense}(x) = \text{interpolate}\big(\sigma(z_{dense}), \, \text{size}=(H, W), \, \text{mode}=\text{bilinear}\big) \in [0, 1]^{H \times W}$$

#### Agrupamiento Regional sobre Superpíxeles SLIC
Para ajustar la activación semántica continua a las discontinuidades morfológicas reales sin introducir dilatación contextual, cada superpíxel $R_k$ acumula el promedio estricto de los píxeles contenidos en su máscara binaria $M_k$:
$$P_{sem}(R_k) = \frac{1}{|R_k|} \sum_{(u, v) \in R_k} P_{dense}(u, v)$$
$$S(x) = \frac{1}{2} \left( \sum_{k \in \text{fine}} P_{sem}(R_k) \cdot \mathbb{I}(x \in R_k) + \sum_{j \in \text{coarse}} P_{sem}(R_j) \cdot \mathbb{I}(x \in R_j) \right)$$

Este procedimiento:
* Reduce el costo computacional de $\approx 600$ forward passes por imagen a **1 solo forward pass ($\approx 15 \text{ ms}$)**.
* Garantiza **cero fuga de contexto** en los bordes de la lesión.

#### Banco de Prompts Dermatoscópicos Formales
Definimos dos bancos de conceptos clínicos derivados de los criterios de dermoscopia de 7 puntos y el patrón de red pigmentada:

* **Conceptos de Lesión ($\mathcal{T}^+$):**
  1. `"a dermoscopic image of atypical pigment network with irregular mesh"`
  2. `"dermoscopic view of irregular dark brown globules and dots"`
  3. `"a skin lesion showing focal blue-white veil and structureless areas"`
  4. `"dermoscopic appearance of erythematous vascular blush and polymorphous vessels"`
  5. `"a clinical dermoscopic photograph of cutaneous malignant melanoma lesion"`
  6. `"dermoscopic view of pigmented basal cell carcinoma with arborizing vessels"`

* **Conceptos de Piel Sana Circundante ($\mathcal{T}^-$):**
  1. `"a dermoscopic photo of normal healthy surrounding human skin"`
  2. `"uniform pale background skin with natural dermatoglyphic lines"`
  3. `"healthy cutaneous tissue with homogeneous epidermal surface"`
  4. `"benign peripheral skin without pigmentary alterations"`

Los textos se proyectan con el encoder de texto clínico:
$$\mathbf{t}_i^+ = g_{PubMed}(\tau_i^+), \quad \mathbf{t}_j^- = g_{PubMed}(\tau_j^-)$$

#### Puntuación Semántica Regional
La probabilidad regional de que el superpíxel $R_k$ pertenezca a la lesión se define mediante la similitud coseno promedio normalizada:
$$s_k^+ = \frac{1}{|\mathcal{T}^+|} \sum_{i} \mathbf{v}_k^\top \mathbf{t}_i^+, \quad s_k^- = \frac{1}{|\mathcal{T}^-|} \sum_{j} \mathbf{v}_k^\top \mathbf{t}_j^-$$
$$P_{sem}(R_k) = \frac{\exp(s_k^+ / \tau)}{\exp(s_k^+ / \tau) + \exp(s_k^- / \tau)}$$
donde $\tau$ es el hiperparámetro de temperatura (por defecto $\tau = 0.07$).

La proyección al espacio de píxeles para la escala $s \in \{fine, coarse\}$ es:
$$S_s(x) = \sum_{k} P_{sem}(R_k) \cdot \mathbb{I}(x \in R_k)$$
El mapa final del calibrador resulta del promedio multiescala:
$$S(x) = \frac{1}{2} \left( S_{fine}(x) + S_{coarse}(x) \right) \in [0, 1]^{H \times W}$$

---

## 3. Marco Docente-Estudiante Semisupervisado

### 3.1 Partición de Datos y Límites de Independencia
La preparación exige manifiestos explícitos y verificables antes de entrenar:
* **Subconjunto etiquetado ($\mathcal{D}_L$):** se acepta el árbol local de la distribución oficial o, solo con autorización explícita para este proyecto, el snapshot exacto de `ahishamm/ph2_masks` en la revisión `24c39c79b6543aa6ffed7c80617b9f335dfe77a9`, con SHA-256 del parquet fijado. El manifiesto registra hashes de fuente y archivos, fila de origen, revisión, URL y fecha de autorización. La tarjeta de HF sigue sin una licencia verificable; la autorización de la usuaria no sustituye los términos del titular. El manifiesto conserva licencia `unverified` y restricciones conservadoras de no uso comercial ni redistribución. La división determinista se hace por `case_group_id`/lesión; para 200 casos y proporción 80/20 produce 160/40. La fuente no acredita `patient_id`, por lo que la independencia por paciente permanece **no acreditada** y no se afirma independencia respecto de ISIC.
* **Gate de máscaras PH2:** la auditoría de metadatos del snapshot fijado encontró cinco de 200 máscaras con cobertura mayor al 90% (IMD240, IMD411, IMD413, IMD417 e IMD424); dos exceden el límite duro del 95%. Las máscaras típicas de cobertura baja y mediana se alinean visualmente con la lesión; las cinco altas requieren adjudicación de inclusión de piel/FOV. El preparador registra ID, fila, cobertura y motivo, y no escribe un manifiesto de entrenamiento mientras haya casos pendientes. El snapshot queda en estado **no-go para entrenamiento** hasta resolver esos casos o elegir explícitamente otra política con denominadores preservados.
* **Pool no etiquetado ($\mathcal{D}_U$):** debe entregarse con `--unlabeled-manifest`; el entrenamiento verifica cada ruta, decodificación y SHA-256, y rechaza solapamientos por ID/grupo, hash exacto y hash perceptual con PH2. Un pool ISIC 2019 solo puede usarse después de congelar ese manifiesto y verificar los metadatos de procedencia; su tamaño no se fija aquí como hecho hasta verificar la entrada real.
* **Evaluación:** ISIC 2018 Task 1 aún no está acreditado como holdout independiente. Los 2.011 casos son candidatos provisionales, no una cohorte independiente congelada. `--clean-only` exige un manifiesto y recibo cuyo SHA-256 coincida exactamente; el recibo vincula contenido, pero no prueba por sí solo autenticidad criptográfica ni independencia clínica.

### 3.2 Calibración de Pseudo-Etiquetas Docentes
Para una imagen no etiquetada $x \in \mathcal{D}_U$:
1. El docente EMA genera una predicción sobre la vista débil $x_w$:
   $$z_{teacher}(x_w) = f_{\theta_{teacher}}(x_w) \in \mathbb{R}^{H \times W}$$
2. El calibrador DermLIP proyecta el logit semántico:
   $$z_{dermlip}(x) = \text{logit}(S(x)) = \ln \left( \frac{S(x) + \epsilon}{1 - S(x) + \epsilon} \right)$$
3. **Fusión Semántica en Logits:**
   $$z_{fused}(x) = z_{teacher}(x_w) + \gamma \cdot z_{dermlip}(x)$$
   $$\hat{y}_{calib}(x) = \sigma(z_{fused}(x))$$
   donde $\gamma = 0.5$ regula la influencia del prior del Foundation Model.

### 3.3 Compuerta de Incertidumbre Adaptativa ($\alpha(x)$)
Para evitar que regiones ambiguas (como vellos residuales o burbujas) degraden el entrenamiento del estudiante, ponderamos la pérdida no supervisada según el acuerdo y la entropía del píxel:
$$H(p) = -p \log_2(p) - (1-p) \log_2(1-p)$$
$$\alpha(x) = \exp \left( - \frac{H(\hat{y}_{calib}(x))}{\kappa} \right)$$
El parámetro de escala se fija formalmente en $\kappa = \ln(2) \approx 0.693147$. De esta forma:
* Píxeles de certeza máxima ($H \to 0$): $\alpha \to 1.0$.
* Píxeles de máxima ambigüedad clínica ($H \to 1.0$): $\alpha \to e^{-1/\ln(2)} \approx 0.236$, penalizando fuertemente pseudo-etiquetas ruidosas.

---

## 4. Función de Pérdida Global

El estudiante se optimiza mediante la combinación de dos términos:
$$\mathcal{L}_{total} = \mathcal{L}_{sup}(\mathcal{D}_L) + \lambda_u(t) \cdot \mathcal{L}_{unsup}(\mathcal{D}_U)$$

### 4.1 Pérdida Supervisada ($\mathcal{L}_{sup}$)
Sobre el subconjunto pequeño etiquetado $\mathcal{D}_L$:
$$\mathcal{L}_{sup} = \mathcal{L}_{BCE}(p_{student}(x_l), y_l) + \mathcal{L}_{Dice}(p_{student}(x_l), y_l)$$

### 4.2 Pérdida No Supervisada Guiada ($\mathcal{L}_{unsup}$)
Sobre vistas con aumentaciones fotométricas fuertes $x_s$:
$$\mathcal{L}_{unsup} = \frac{1}{|D_U|} \sum_{x \in D_U} \frac{1}{HW} \sum_{i,j} \alpha_{i,j}(x) \cdot \ell_{BCE}\Big( p_{student}(x_s)_{i,j}, \, \mathbb{I}(\hat{y}_{calib}(x)_{i,j} > 0.5) \Big)$$

En el prototipo actual, $\lambda_u$ crece linealmente como `min(epoch / 5, 1)`. La curva sigmoide de 10 épocas mencionada en borradores anteriores no está implementada. Las vistas comparten el mismo flip horizontal; las perturbaciones fuertes actuales son fotométricas. Dual CutMix sigue siendo una propuesta y no forma parte de la ecuación implementada.

---

## 5. Protocolo Experimental y Métricas de Validación

### 5.1 Cohorte candidata de evaluación
El evaluador conserva `patient_independence_accredited=false` y etiqueta la cohorte filtrada como `provisional_disjoint_candidates`. No se presentarán los resultados como evaluación independiente hasta congelar y acreditar el manifiesto de evaluación contra el inventario de aprendizaje y los grupos paciente/lesión disponibles.

### 5.2 Experimentos de Ablación Planificados
Para demostrar el rigor de la contribución frente al estado del arte, el diseño contempla cuatro configuraciones experimentales comparativas:

| Variante | Régimen | Anotaciones | Backbone / Calibrador | Objetivo de la Comparación |
|---|---|---|---|---|
| **Baseline Supervisado Reducido** | Supervisado | 5% / 10% | ViT / DPT estándar | Límite inferior sin guía SSL |
| **SLED v8 (No supervisado)** | No supervisado | 0% | SLIC + Isolation Forest | Cuantificar el beneficio del prior semántico frente al color puro |
| **TiSage Original (KAUST)** | Semisupervisado | 5% / 10% | MedSigLIP-448 + SLIC | Baseline directo de literatura con VLM generalista |
| **DermLIP-SLED (Propuesta)** | Semisupervisado | 5% / 10% | PanDerm-base + PubMedBERT + SLIC | Brazo propuesto: beneficio de la especialización dermatoscópica |

### 5.3 Métricas Formales
1. **Overlap anatómico:** Mean Dice y Mean IoU (Jaccard).
2. **Diagnóstico binario:** Sensibilidad (Recall), Especificidad y Exactitud global.
3. **Fidelidad de borde:** Distancia de Hausdorff al 95% (HD95 en píxeles).
4. **Pruebas de significancia:** el código ofrece bootstrap pareado sobre IDs comunes con 1.000 remuestreos e IC del 95%; la interpretación inferencial queda limitada a la cohorte y unidad de muestreo realmente compartidas. Si no se aporta `--reference-cases`, no se ejecuta comparación pareada.

---

## 6. Viabilidad Técnica y Estado de Implementación

1. **Preparación PH2:** `scripts/prepare_ph2_dataset.py` ofrece dos entradas explícitas: `--source-dir` para los 200 casos de la distribución oficial extraída, o `--source-hf` para la revisión y parquet SHA-256 fijados arriba. El portal oficial requiere registro; el paquete oficial no está disponible en este repositorio ni hay una API oficial verificada. La descarga HF usa la URL del commit inmutable, no `main`, y actualmente responde sin token; el esquema debe contener imagen y máscara. El manifiesto histórico en `data/ph2/manifest.json` no satisface el contrato nuevo.
2. **Entrenamiento Docente-Estudiante:**
   * El modo guiado por DermLIP es el predeterminado; `--disable-dermlip` identifica una ablación distinta. Fallas de generación de guía se anotan por `image_id` en `input_failures.jsonl` y detienen el batch, sin reemplazo silencioso por una probabilidad neutral.
   * Cada ejecución requiere una carpeta de salida nueva. El manifiesto PH2, manifiesto no etiquetado, particiones, configuración, hashes de código y semilla forman una identidad única; los checkpoints guardan estado teacher/student/optimizer para reanudar solo con identidad coincidente.
3. **Módulos existentes:**
   * `src/dermssl/segmentation_methods/dermlip_slic/calibrator.py`: Calibrador semántico denso con soporte para extracción espacial PanDerm, umbralización adaptativa Otsu y filtrado morfológico.
   * `src/dermssl/segmentation_methods/dermlip_slic/trainer.py`: Motor Docente-Estudiante con actualización EMA, pérdidas supervisadas (BCE + Dice) y no supervisadas ponderadas por entropía ($\kappa = \ln(2)$).

**Estado operativo:** el código está preparado para preflight y pilotos locales, pero no está listo para una corrida científica hasta disponer de la distribución oficial local PH2 y de un manifiesto del pool no etiquetado que pase la validación. Las pruebas unitarias no sustituyen estos gates ni acreditan independencia clínica.


## Addendum de trazabilidad experimental y alcance de la inspiración TiSage — 2026-10-24

Esta nota conserva la propuesta y su cronología, y precisa qué afirmaciones quedan respaldadas por los artefactos auditados. Para la revisión de fidelidad y del evaluador, consultar los informes de coordinación T-002 `REVISION-1-FIDELIDAD.md` y `PROPUESTA-EVALUADOR-PAIRED-BOOTSTRAP-REV2.md`.

- La atribución de las cifras de especificidad 0,9710 y exactitud 0,9081 a “SLED Run 05” sobre 2.594 casos no queda acreditada por los artefactos auditados. Esta nota no declara falsas esas cifras ni propone otra atribución. Hasta enlazar método, configuración, identidad de corrida y resultado verificables, no deben usarse como justificación experimental de esta propuesta.
- TiSage es una inspiración para la propuesta, no una reproducción acreditada. El refinamiento SLIC local descrito no demuestra una implementación fiel de TiSage; el nombre legado `--tisage-slic` tampoco constituye evidencia científica. Para esa operación concreta se usa “refinamiento SLIC local”.
- La comparación de 32 casos con una cifra de 158, o el porcentaje derivado de ambas, no acredita una ablación controlada ni un efecto causal de SLIC. La revisión T-002 indica que la referencia pareada de Run008 es Run007; la asociación de 158 casos con SLED Run05 no está acreditada. Cualquier atribución de 158 a un antecedente `.005` queda pendiente de cotejar el artefacto exacto y su hash, y debe permanecer separada de Run007/Run008.
- Los valores p históricos y los indicadores genéricos de mejora no constituyen inferencia confirmatoria. La corrección del evaluador permanece en T-002; este addendum no afirma que el código esté corregido ni modifica resultados históricos.
